//! Opt-in ANN integration for [`crate::SqliteVecIndex`] (UV2-31..34).
//!
//! The exact path stays the default. [`SqliteVecIndex::set_ann_enabled`] turns the published
//! HNSW namespace into the first search step; every unsafe condition (no library directory,
//! missing/stale publication, generation or dimension mismatch, corpus drift, backend error,
//! filtered result set too small) falls back to the existing exact path and is counted in
//! [`SqliteVecIndex::ann_query_stats`].
//!
//! # Building
//!
//! [`SqliteVecIndex::rebuild_ann_index`] reads the **published SQLite generation** of one
//! `(space, model)` pair, decodes every live vector into `f32` (reusing the same `f16`/`f32`/
//! `i8` layouts as the matrix and row-scan paths), fills a new `AnnNamespace` whose generation
//! is the SQLite generation id, and publishes it only after a complete, durable build. A failed
//! build is discarded and the previously published ANN generation keeps answering; if the
//! SQLite generation changes while the build runs, the build is discarded instead of publishing
//! stale data.
//!
//! # Corpus parity
//!
//! HNSW is fed one fixed dimension per namespace: the dominant `(model, element_dim)` pair of
//! the generation, exactly like [`crate::matrix`]. Before an approximate answer is served, the
//! number of live candidates the exact path would score is compared with the namespace
//! membership recorded at build time. Any drift (incremental upsert, delete, a corpus whose
//! rows mix dimensions) makes the exact path answer, so ANN can never hide a vector the exact
//! path would return.
//!
//! # Incremental delta sync
//!
//! [`SqliteVecIndex::sync_ann_delta`] keeps the published generation current instead of forcing
//! a rebuild. The generation directory persists `keys.txt` (every HNSW key plus the SQLite
//! `vec_map` logical version that produced it) and `sync.txt` (the `space_journal` watermark,
//! member count and highest key). A sync diffs the live member set against the key snapshot,
//! deletes keys that left the corpus (including a reused `vec_rowid` whose version changed)
//! before upserting their replacement, flushes the payload, replaces `keys.txt`, and only then
//! advances the watermark. A crash before that last write replays the delta; the operations are
//! idempotent. Both files are atomic (`tmp` + rename), so a partial write is never observed.
//!
//! Every committed upsert/delete in the published generation triggers a best-effort sync
//! (`sync_ann_after_commit`). A sync error never rolls back or corrupts the SQLite generation:
//! it marks the namespace untrusted and [`AnnQueryStats::sync_failed`] explains the exact
//! fallback until a later sync succeeds. A new SQLite generation invalidates the watermark by
//! construction (the watermark lives inside the generation directory) and sync reports
//! [`AnnSyncStatus::SkippedGenerationMismatch`]; the exact path answers until
//! [`SqliteVecIndex::rebuild_ann_index`] publishes the matching namespace.
//!
//! # Filters and tombstones
//!
//! ANN hits are machine keys (`vec_map.vec_rowid`), and every hit is re-validated in SQLite
//! against the published generation, the tombstone journal and the caller's `AssetFilter`
//! before it can be returned. Filtered queries over-fetch candidates; when too few survivors
//! remain the exact path answers instead.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value};
use uv_core::{
    KnnQuery, ModelId, Neighbor, Space, UvError, bytes_to_i8_vec, l2_norm_f32,
    truncate_and_l2_normalize,
};
use uv_db::{IndexGenerationRepo, SpaceJournalRepo, SqliteResultExt, append_asset_filter_clauses};

use super::{
    ANN_KEYS_FILE, ANN_SYNC_FILE, AnnConfig, AnnHit, AnnIndex, AnnNamespace, AnnStore, AnnVector,
    HnswAnnIndex, MANIFEST_FILE, Manifest, write_atomic,
};
use crate::f16::decode_f16_bytes;
use crate::vec_index::{bytes_to_f32_vec, decode_query_f32, tombstone_predicate, vec_table};

/// SQL predicate (with `?4` = element dimension) for a row the exact path can score.
///
/// Storage may keep a shorter Matryoshka element (`m.dim`) plus a longer f16 full blob; the exact
/// path truncates either one to the query dimension, so a full blob at least as long as the target
/// dimension is a valid candidate even when `m.dim` is smaller.
const EXACT_CANDIDATE_SQL: &str = "(f.embedding_f16 IS NOT NULL AND LENGTH(f.embedding_f16) >= ?4 * 2) \
     OR (f.embedding_f16 IS NULL AND m.dim >= ?4)";

/// SQL predicate (with `?4` = element dimension) for membership in one ANN namespace.
///
/// HNSW namespaces hold exactly one dimension, so a row belongs only when its effective element
/// dimension (full blob length, else `m.dim`) equals it.
const ANN_MEMBER_SQL: &str = "COALESCE(LENGTH(f.embedding_f16) / 2, m.dim) = ?4";

/// Final state of one [`crate::SqliteVecIndex::rebuild_ann_index`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnBuildStatus {
    /// A new generation was created, flushed and published.
    Published,
    /// The same generation was already published with the same content and dimension.
    AlreadyPublished,
    /// The database is in memory (or has no file path), so there is no `<library>/ann/` root.
    SkippedNoLibraryRoot,
    /// The database has no schema-9 published generation (legacy layout).
    SkippedNoPublishedGeneration,
    /// The generation has no decodable live vector for this `(space, model)`.
    SkippedEmptyCorpus,
    /// Another connection published a different SQLite generation during the build.
    SkippedGenerationChanged,
}

/// Report returned by [`crate::SqliteVecIndex::rebuild_ann_index`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnBuildReport {
    /// Embedding space that was (or would have been) built.
    pub space: Space,
    /// Embedding model that was (or would have been) built.
    pub model: ModelId,
    /// Final state of the call.
    pub status: AnnBuildStatus,
    /// Generation id shared with the SQLite index, when one was resolved.
    pub generation: Option<i64>,
    /// Components per vector of the namespace.
    pub dim: usize,
    /// Vectors written to the namespace (`0` when skipped).
    pub vectors: usize,
    /// Live rows that could not be decoded or had a (near) zero norm.
    pub skipped: usize,
    /// Namespace directory, when the database has a library root.
    pub ann_dir: Option<PathBuf>,
}

impl AnnBuildReport {
    /// Whether an ANN generation is searchable after this call.
    pub fn is_published(&self) -> bool {
        matches!(
            self.status,
            AnnBuildStatus::Published | AnnBuildStatus::AlreadyPublished
        )
    }

    fn skipped(
        space: Space,
        model: ModelId,
        status: AnnBuildStatus,
        generation: Option<i64>,
        ann_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            space,
            model,
            status,
            generation,
            dim: 0,
            vectors: 0,
            skipped: 0,
            ann_dir,
        }
    }
}

/// Observability counters for the opt-in ANN search path.
///
/// `queries` counts calls made while ANN is enabled. Every other field is a fallback reason;
/// `served` counts approximate answers. A call that is served does not increment a fallback
/// counter, and a fallback call never increments `served`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnnQueryStats {
    /// Queries evaluated while ANN was enabled.
    pub queries: u64,
    /// Queries answered by the published HNSW namespace.
    pub served: u64,
    /// The database has no file-backed library root (in-memory index).
    pub no_library_root: u64,
    /// The database has no published schema-9 generation.
    pub no_generation: u64,
    /// No ANN generation is published for this `(space, model)`.
    pub no_published_index: u64,
    /// ANN and SQLite publish different generation ids.
    pub generation_mismatch: u64,
    /// The live corpus no longer matches the namespace membership (upsert/delete/dim drift).
    pub corpus_mismatch: u64,
    /// A delta sync failed; ANN is untrusted until a later sync succeeds.
    pub sync_failed: u64,
    /// Query dimension, full-query dimension or ANN dimension disagree.
    pub dim_mismatch: u64,
    /// Opening or searching the HNSW namespace failed; the exact path answered.
    pub backend_error: u64,
    /// HNSW returned fewer usable hits than the exact path could provide.
    pub insufficient: u64,
}

impl AnnQueryStats {
    /// Total number of fallbacks recorded.
    pub fn fallbacks(&self) -> u64 {
        self.no_library_root
            + self.no_generation
            + self.no_published_index
            + self.generation_mismatch
            + self.corpus_mismatch
            + self.sync_failed
            + self.dim_mismatch
            + self.backend_error
            + self.insufficient
    }
}

/// Watermark of the `space_journal` and membership consumed by one ANN generation.
///
/// It is persisted as [`ANN_SYNC_FILE`] inside the generation directory, so publishing a new
/// SQLite generation (and therefore a new ANN generation) starts from a fresh watermark.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnnSyncWatermark {
    /// ANN/SQLite generation the watermark belongs to.
    pub generation: i64,
    /// Highest `space_journal.id` already applied (`0` when the journal is empty/absent).
    pub journal_id: i64,
    /// Number of live rows the exact path would score at the namespace dimension.
    pub members: usize,
    /// Highest `vec_map.vec_rowid` included in the snapshot.
    pub max_vec_rowid: Option<i64>,
}

/// Final state of one [`crate::SqliteVecIndex::sync_ann_delta`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnSyncStatus {
    /// Delta applied and the watermark advanced.
    Applied,
    /// The watermark already matched, or the delta was empty; the watermark was advanced.
    UpToDate,
    /// The database is in memory (or has no file path), so there is no `<library>/ann/` root.
    SkippedNoLibraryRoot,
    /// The database has no schema-9 published generation.
    SkippedNoPublishedGeneration,
    /// No ANN generation is published for this `(space, model)`.
    SkippedNoPublishedIndex,
    /// ANN and SQLite publish different generation ids; nothing was read or written.
    SkippedGenerationMismatch,
    /// Another connection published a different SQLite generation during the sync.
    SkippedGenerationChanged,
}

/// Report returned by [`crate::SqliteVecIndex::sync_ann_delta`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnSyncReport {
    /// Embedding space that was (or would have been) synced.
    pub space: Space,
    /// Embedding model that was (or would have been) synced.
    pub model: ModelId,
    /// Final state of the call.
    pub status: AnnSyncStatus,
    /// Generation id shared with the SQLite index, when one was resolved.
    pub generation: Option<i64>,
    /// Components per vector of the namespace.
    pub dim: usize,
    /// Keys inserted or replaced in the HNSW graph.
    pub upserted: usize,
    /// Keys logically deleted from the HNSW graph.
    pub deleted: usize,
    /// Live rows that could not be decoded and stay out of the namespace.
    pub skipped: usize,
    /// Live rows the exact path would score at this dimension.
    pub members: usize,
    /// Watermark before this call, when one was readable.
    pub previous: Option<AnnSyncWatermark>,
    /// Watermark after this call, when the sync completed.
    pub watermark: Option<AnnSyncWatermark>,
    /// Namespace directory, when the database has a library root.
    pub ann_dir: Option<PathBuf>,
}

impl AnnSyncReport {
    /// Whether the call applied changes to the published HNSW graph.
    pub fn applied(&self) -> bool {
        self.status == AnnSyncStatus::Applied
    }

    fn skipped(
        space: Space,
        model: ModelId,
        status: AnnSyncStatus,
        generation: Option<i64>,
    ) -> Self {
        Self {
            space,
            model,
            status,
            generation,
            dim: 0,
            upserted: 0,
            deleted: 0,
            skipped: 0,
            members: 0,
            previous: None,
            watermark: None,
            ann_dir: None,
        }
    }
}

/// Observability counters for the incremental ANN delta sync.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnnSyncStats {
    /// Calls made to [`crate::SqliteVecIndex::sync_ann_delta`], including automatic ones.
    pub attempts: u64,
    /// Calls that changed the published HNSW graph.
    pub applied: u64,
    /// Calls whose watermark already matched or whose delta was empty.
    pub up_to_date: u64,
    /// Calls skipped because ANN is unavailable or the generation mismatched.
    pub skipped: u64,
    /// Calls that failed; ANN is marked untrusted until a later success.
    pub failed: u64,
    /// Keys inserted or replaced across all successful calls.
    pub upserted: u64,
    /// Keys logically deleted across all successful calls.
    pub deleted: u64,
    /// Live rows skipped because they could not be decoded.
    pub skipped_vectors: u64,
}

pub(crate) struct CachedAnn {
    generation: i64,
    index: Arc<HnswAnnIndex>,
}

/// ANN state owned by [`crate::SqliteVecIndex`].
pub(crate) struct AnnState {
    library_root: Option<PathBuf>,
    enabled: AtomicBool,
    cache: Mutex<HashMap<(Space, &'static str), CachedAnn>>,
    stats: Mutex<AnnQueryStats>,
    sync_stats: Mutex<AnnSyncStats>,
    /// `(space, model)` pairs whose last delta sync failed; queries fall back until a success.
    sync_failed: Mutex<HashSet<(Space, &'static str)>>,
    /// Models seen through the public API. Deletes have only the persisted model string, so this
    /// maps it back to the `&'static str` carried by `ModelId`.
    models: Mutex<HashMap<(Space, &'static str), ModelId>>,
    /// Deletes whose `ModelId` was not known yet. The next query for the same namespace resolves
    /// the model from its `KnnQuery` and runs the pending delta before answering.
    pending_sync: Mutex<Vec<(Space, String)>>,
    /// Serializes delta syncs so two writers cannot interleave HNSW mutations.
    sync_lock: Mutex<()>,
}

impl AnnState {
    pub(crate) fn new(library_root: Option<PathBuf>) -> Self {
        Self {
            library_root,
            enabled: AtomicBool::new(false),
            cache: Mutex::new(HashMap::new()),
            stats: Mutex::new(AnnQueryStats::default()),
            sync_stats: Mutex::new(AnnSyncStats::default()),
            sync_failed: Mutex::new(HashSet::new()),
            models: Mutex::new(HashMap::new()),
            pending_sync: Mutex::new(Vec::new()),
            sync_lock: Mutex::new(()),
        }
    }

    fn record(&self, update: impl FnOnce(&mut AnnQueryStats)) {
        if let Ok(mut stats) = self.stats.lock() {
            update(&mut stats);
        }
    }

    fn remember_model(&self, space: Space, model: ModelId) {
        if let Ok(mut models) = self.models.lock() {
            models.insert((space, model.as_str()), model);
        }
    }

    fn model_for(&self, space: Space, model: &str) -> Option<ModelId> {
        if let Some(model) = self
            .models
            .lock()
            .ok()
            .and_then(|models| models.get(&(space, model)).copied())
        {
            return Some(model);
        }
        self.cache.lock().ok().and_then(|cache| {
            cache
                .get(&(space, model))
                .map(|entry| entry.index.namespace().model)
        })
    }

    fn mark_sync_failed(&self, space: Space, model: ModelId) {
        if let Ok(mut failed) = self.sync_failed.lock() {
            failed.insert((space, model.as_str()));
        }
    }

    fn clear_sync_failed(&self, space: Space, model: ModelId) {
        if let Ok(mut failed) = self.sync_failed.lock() {
            failed.remove(&(space, model.as_str()));
        }
    }

    fn sync_failed(&self, space: Space, model: ModelId) -> bool {
        self.sync_failed
            .lock()
            .map(|failed| failed.contains(&(space, model.as_str())))
            .unwrap_or(false)
    }

    fn queue_pending_sync(&self, space: Space, model: &str) {
        if let Ok(mut pending) = self.pending_sync.lock()
            && !pending
                .iter()
                .any(|(queued_space, queued_model)| *queued_space == space && queued_model == model)
        {
            pending.push((space, model.to_owned()));
        }
    }

    fn has_pending_sync(&self, space: Space, model: ModelId) -> bool {
        self.pending_sync
            .lock()
            .map(|pending| {
                pending.iter().any(|(queued_space, queued_model)| {
                    *queued_space == space && queued_model == model.as_str()
                })
            })
            .unwrap_or(false)
    }

    fn clear_pending_sync(&self, space: Space, model: ModelId) {
        if let Ok(mut pending) = self.pending_sync.lock() {
            pending.retain(|(queued_space, queued_model)| {
                !(*queued_space == space && queued_model == model.as_str())
            });
        }
    }

    fn record_sync(&self, report: &AnnSyncReport) {
        if let Ok(mut stats) = self.sync_stats.lock() {
            match report.status {
                AnnSyncStatus::Applied => stats.applied += 1,
                AnnSyncStatus::UpToDate => stats.up_to_date += 1,
                AnnSyncStatus::SkippedNoLibraryRoot
                | AnnSyncStatus::SkippedNoPublishedGeneration
                | AnnSyncStatus::SkippedNoPublishedIndex
                | AnnSyncStatus::SkippedGenerationMismatch
                | AnnSyncStatus::SkippedGenerationChanged => stats.skipped += 1,
            }
            stats.upserted = stats
                .upserted
                .saturating_add(u64::try_from(report.upserted).unwrap_or(u64::MAX));
            stats.deleted = stats
                .deleted
                .saturating_add(u64::try_from(report.deleted).unwrap_or(u64::MAX));
            stats.skipped_vectors = stats
                .skipped_vectors
                .saturating_add(u64::try_from(report.skipped).unwrap_or(u64::MAX));
        }
        if matches!(
            report.status,
            AnnSyncStatus::Applied
                | AnnSyncStatus::UpToDate
                | AnnSyncStatus::SkippedNoPublishedIndex
        ) {
            self.clear_sync_failed(report.space, report.model);
        }
        // Any completed attempt consumed the deferred delete (or proved that no delta can be
        // applied until a new generation exists).
        self.clear_pending_sync(report.space, report.model);
    }

    fn record_sync_attempt(&self) {
        if let Ok(mut stats) = self.sync_stats.lock() {
            stats.attempts = stats.attempts.saturating_add(1);
        }
    }

    fn record_sync_error(&self, space: Space, model: ModelId) {
        if let Ok(mut stats) = self.sync_stats.lock() {
            stats.failed = stats.failed.saturating_add(1);
        }
        self.mark_sync_failed(space, model);
    }

    fn cached_index(
        &self,
        store: &AnnStore,
        space: Space,
        model: ModelId,
        generation: i64,
    ) -> Result<Arc<HnswAnnIndex>, UvError> {
        self.remember_model(space, model);
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| UvError::Other("ANN cache lock poisoned".to_owned()))?;
        let key = (space, model.as_str());
        if let Some(entry) = cache.get(&key)
            && entry.generation == generation
        {
            return Ok(Arc::clone(&entry.index));
        }
        let index = Arc::new(store.open_generation(AnnNamespace::new(space, model, generation))?);
        cache.insert(
            key,
            CachedAnn {
                generation,
                index: Arc::clone(&index),
            },
        );
        Ok(index)
    }

    fn invalidate(&self, space: Space, model: ModelId) {
        if let Ok(mut cache) = self.cache.lock() {
            cache.remove(&(space, model.as_str()));
        }
    }

    fn sync_guard(&self) -> Result<std::sync::MutexGuard<'_, ()>, UvError> {
        self.sync_lock
            .lock()
            .map_err(|_| UvError::Other("ANN sync lock poisoned".to_owned()))
    }
}

/// Derives `<library>` from the path of an open database. In-memory databases have no root.
pub(crate) fn library_root_for(conn: &Connection) -> Option<PathBuf> {
    let path = conn.path()?;
    if path.is_empty() {
        return None;
    }
    if path == ":memory:" || path.starts_with("file::memory:") {
        return None;
    }
    let parent = Path::new(path).parent()?;
    if parent.as_os_str().is_empty() {
        return None;
    }
    Some(parent.to_path_buf())
}

impl crate::SqliteVecIndex {
    /// Enables or disables the opt-in ANN search step. Defaults to `false`.
    pub fn set_ann_enabled(&self, enabled: bool) {
        self.ann.enabled.store(enabled, Ordering::Relaxed);
    }

    /// Whether the ANN search step is enabled.
    pub fn ann_enabled(&self) -> bool {
        self.ann.enabled.load(Ordering::Relaxed)
    }

    /// Library directory derived from the database path (`None` for in-memory databases).
    pub fn ann_library_root(&self) -> Option<&Path> {
        self.ann.library_root.as_deref()
    }

    /// Ann generation currently published for `(space, model)`, if any.
    ///
    /// This reads the `<library>/ann/.../published` pointer. It is independent from the SQLite
    /// generation and is validated against it on every query.
    pub fn ann_published_generation(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<Option<i64>, UvError> {
        self.ann.remember_model(space, model);
        let Some(root) = &self.ann.library_root else {
            return Ok(None);
        };
        AnnStore::open(root)?.published_generation(space, model)
    }

    /// Snapshot of the ANN fallback counters.
    pub fn ann_query_stats(&self) -> AnnQueryStats {
        self.ann
            .stats
            .lock()
            .map(|stats| *stats)
            .unwrap_or_default()
    }

    /// Resets the ANN fallback counters.
    pub fn reset_ann_query_stats(&self) {
        if let Ok(mut stats) = self.ann.stats.lock() {
            *stats = AnnQueryStats::default();
        }
    }

    /// Snapshot of the incremental delta-sync counters.
    pub fn ann_sync_stats(&self) -> AnnSyncStats {
        self.ann
            .sync_stats
            .lock()
            .map(|stats| *stats)
            .unwrap_or_default()
    }

    /// Resets the incremental delta-sync counters (a pending failure flag is kept).
    pub fn reset_ann_sync_stats(&self) {
        if let Ok(mut stats) = self.ann.sync_stats.lock() {
            *stats = AnnSyncStats::default();
        }
    }

    /// Watermark persisted for the published ANN generation of `(space, model)`.
    ///
    /// Returns `None` when no ANN generation is published or the watermark file is absent.
    pub fn ann_sync_watermark(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<Option<AnnSyncWatermark>, UvError> {
        self.ann.remember_model(space, model);
        let Some(root) = &self.ann.library_root else {
            return Ok(None);
        };
        let store = AnnStore::open(root)?;
        let Some(generation) = store.published_generation(space, model)? else {
            return Ok(None);
        };
        let namespace = AnnNamespace::new(space, model, generation);
        read_sync_watermark(&store.namespace_dir(namespace).join(ANN_SYNC_FILE))
    }

    /// Applies the `space_journal`/membership delta to the published ANN generation.
    ///
    /// The call reads the SQLite published generation, the live member set at the namespace
    /// dimension and the persisted [`ANN_SYNC_FILE`] watermark. New or re-versioned keys are
    /// decoded and upserted, keys that left the live set are deleted (tombstoned), the HNSW
    /// payload is flushed, [`ANN_KEYS_FILE`] is replaced atomically, and only then is the
    /// watermark advanced. A crash or error anywhere before that last write leaves the previous
    /// watermark in place, so the next call replays the same idempotent delta.
    ///
    /// A new SQLite generation (or a publication pointing at another generation) is never
    /// modified: the report is a `SkippedGeneration*` status and queries keep using the exact
    /// path until [`Self::rebuild_ann_index`] publishes a matching namespace. Sync failures mark
    /// the namespace untrusted, so `try_ann_knn` falls back to exact until a later call succeeds.
    pub fn sync_ann_delta(&self, space: Space, model: ModelId) -> Result<AnnSyncReport, UvError> {
        self.ann.remember_model(space, model);
        self.ann.record_sync_attempt();
        let _guard = self.ann.sync_guard()?;
        match self.sync_ann_delta_locked(space, model) {
            Ok(report) => {
                self.ann.record_sync(&report);
                Ok(report)
            }
            Err(error) => {
                self.ann.record_sync_error(space, model);
                Err(error)
            }
        }
    }

    /// Best-effort automatic sync after a committed write into the published generation.
    ///
    /// The SQLite mutation is already committed, so a sync error must not turn it into a failed
    /// operation. The namespace is marked untrusted instead: queries answer from the exact path
    /// and the next automatic/manual sync retries the same idempotent delta.
    pub(crate) fn sync_ann_after_commit(&self, space: Space, model: ModelId) {
        if self.ann.library_root.is_none() {
            return;
        }
        if let Err(error) = self.sync_ann_delta(space, model) {
            tracing::warn!(
                space = space.as_str(),
                model = model.as_str(),
                error = %error,
                "ANN delta sync failed; the exact path answers until the next successful sync"
            );
        }
    }

    /// Syncs every `(space, model)` affected by a delete, when its model id is already known.
    ///
    /// `delete_asset` only sees the persisted model string. Namespaces built or queried by this
    /// handle register their [`ModelId`], which lets the post-commit sync run without changing
    /// the `uv-db` schema. Unknown model strings are queued and resolved from the next
    /// [`KnnQuery`] against that namespace, which carries the `ModelId`; queries already fall
    /// back on the membership mismatch in the meantime.
    pub(crate) fn sync_ann_targets_after_commit(&self, targets: &[(Space, String)]) {
        if self.ann.library_root.is_none() {
            return;
        }
        for (space, model) in targets {
            if let Some(model) = self.ann.model_for(*space, model) {
                self.sync_ann_after_commit(*space, model);
            } else {
                self.ann.queue_pending_sync(*space, model);
                tracing::debug!(
                    space = space.as_str(),
                    model = model.as_str(),
                    "ANN delta sync deferred until the namespace is queried"
                );
            }
        }
    }

    /// Builds and publishes the ANN generation matching the SQLite published generation.
    ///
    /// The whole build is read from one SQLite snapshot. Vectors are upserted in batches, the
    /// HNSW payload is flushed, and only then is the publication pointer flipped. Any failure
    /// discards the new generation and leaves the previous publication intact. Callers may run
    /// this while search is live; until the pointer flips, search keeps using the old
    /// generation (or falls back to exact when the SQLite generation already changed).
    pub fn rebuild_ann_index(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<AnnBuildReport, UvError> {
        self.ann.remember_model(space, model);
        let Some(root) = self.ann.library_root.clone() else {
            return Ok(AnnBuildReport::skipped(
                space,
                model,
                AnnBuildStatus::SkippedNoLibraryRoot,
                None,
                None,
            ));
        };
        let store = AnnStore::open(&root)?;

        let Some(snapshot) = self.read_ann_build_snapshot(space, model)? else {
            return Ok(AnnBuildReport::skipped(
                space,
                model,
                AnnBuildStatus::SkippedNoPublishedGeneration,
                None,
                None,
            ));
        };

        let namespace = AnnNamespace::new(space, model, snapshot.generation);
        let ann_dir = store.namespace_dir(namespace);

        let mut vectors: Vec<(AnnKeyRecord, Vec<f32>)> = Vec::with_capacity(snapshot.rows.len());
        let mut skipped = 0_usize;
        for row in &snapshot.rows {
            match decode_ann_vector(snapshot.dim, &row.embedding, row.full_blob.as_deref()) {
                Some(vector) if l2_norm_f32(&vector) > 1e-6 => {
                    vectors.push((row.record(), vector));
                }
                _ => skipped += 1,
            }
        }
        let watermark = AnnSyncWatermark {
            generation: snapshot.generation,
            journal_id: snapshot.journal_id,
            members: snapshot.rows.len(),
            max_vec_rowid: snapshot.rows.last().map(|row| row.vec_rowid),
        };

        let base_report = |status, vectors, skipped| AnnBuildReport {
            space,
            model,
            status,
            generation: Some(snapshot.generation),
            dim: snapshot.dim,
            vectors,
            skipped,
            ann_dir: Some(ann_dir.clone()),
        };

        if vectors.is_empty() {
            return Ok(base_report(AnnBuildStatus::SkippedEmptyCorpus, 0, skipped));
        }

        if store.is_published(namespace)? {
            let existing = store.open_generation(namespace)?;
            let metadata = existing.metadata()?;
            if metadata.dim == snapshot.dim && metadata.len == vectors.len() {
                // Only seed a missing sidecar. An existing snapshot may describe a later
                // in-memory state than the payload; overwriting it here would hide that drift
                // from the next delta sync.
                if !ann_dir.join(ANN_KEYS_FILE).is_file() || !ann_dir.join(ANN_SYNC_FILE).is_file()
                {
                    write_ann_sync_files(&ann_dir, watermark, key_records(&vectors))?;
                }
                return Ok(base_report(
                    AnnBuildStatus::AlreadyPublished,
                    vectors.len(),
                    skipped,
                ));
            }
            return Err(UvError::Other(format!(
                "ANN generation {} is already published with {} vectors at dim {}; \
                 discard it explicitly or publish a new SQLite generation before rebuilding",
                namespace.label(),
                metadata.len,
                metadata.dim
            )));
        }

        let index = match store.create(namespace, snapshot.dim, AnnConfig::default()) {
            Ok(index) => index,
            Err(error) => {
                discard_unpublished(&store, namespace);
                return Err(error);
            }
        };

        let result = (|| -> Result<(), UvError> {
            for chunk in vectors.chunks(ANN_BUILD_BATCH) {
                let batch: Vec<AnnVector<'_>> = chunk
                    .iter()
                    .map(|(record, vector)| AnnVector::new(record.key, vector))
                    .collect();
                index.upsert(&batch)?;
            }
            index.flush()?;

            // A concurrent reindex may have flipped the SQLite pointer while this build ran.
            // Publishing then would advertise a generation search is no longer allowed to read.
            let current = self.with_conn(IndexGenerationRepo::published_generation_if_supported)?;
            if current != Some(snapshot.generation) {
                return Err(GenerationChanged.into());
            }
            write_ann_sync_files(&ann_dir, watermark, key_records(&vectors))?;
            store.publish(namespace)
        })();

        match result {
            Ok(()) => {
                drop(index);
                self.ann.invalidate(space, model);
                self.ann.clear_sync_failed(space, model);
                self.ann.clear_pending_sync(space, model);
                Ok(base_report(
                    AnnBuildStatus::Published,
                    vectors.len(),
                    skipped,
                ))
            }
            Err(error) => {
                drop(index);
                if error_is_generation_changed(&error) {
                    discard_unpublished(&store, namespace);
                    return Ok(base_report(
                        AnnBuildStatus::SkippedGenerationChanged,
                        vectors.len(),
                        skipped,
                    ));
                }
                discard_unpublished(&store, namespace);
                Err(error)
            }
        }
    }

    /// Tries the published HNSW namespace. `Ok(None)` means "use the exact path"; the reason
    /// has already been counted in [`Self::ann_query_stats`].
    pub(crate) fn try_ann_knn(
        &self,
        q: &KnnQuery<'_>,
        full_query_f32: Option<&[f32]>,
    ) -> Result<Option<Vec<Neighbor>>, UvError> {
        if !self.ann_enabled() {
            return Ok(None);
        }
        self.ann.record(|stats| stats.queries += 1);

        // A delete is committed before the namespace is known to this handle (for example,
        // after a reopen). The query carries the `ModelId`, so run the deferred delta first.
        if self.ann.has_pending_sync(q.space, q.model)
            && let Err(error) = self.sync_ann_delta(q.space, q.model)
        {
            self.ann.clear_pending_sync(q.space, q.model);
            tracing::warn!(
                space = q.space.as_str(),
                model = q.model.as_str(),
                error = %error,
                "deferred ANN delta sync failed; using the exact path"
            );
        }

        let Some(root) = self.ann.library_root.clone() else {
            self.ann.record(|stats| stats.no_library_root += 1);
            return Ok(None);
        };
        let Some(generation) =
            self.with_conn(IndexGenerationRepo::published_generation_if_supported)?
        else {
            self.ann.record(|stats| stats.no_generation += 1);
            return Ok(None);
        };
        let store = AnnStore::open(&root)?;
        let Some(ann_generation) = store.published_generation(q.space, q.model)? else {
            self.ann.record(|stats| stats.no_published_index += 1);
            return Ok(None);
        };
        if ann_generation != generation {
            self.ann.record(|stats| stats.generation_mismatch += 1);
            return Ok(None);
        }
        if self.ann.sync_failed(q.space, q.model) {
            self.ann.record(|stats| stats.sync_failed += 1);
            return Ok(None);
        }

        let index = match self
            .ann
            .cached_index(&store, q.space, q.model, ann_generation)
        {
            Ok(index) => index,
            Err(error) => {
                tracing::warn!(
                    space = q.space.as_str(),
                    model = q.model.as_str(),
                    error = %error,
                    "ANN namespace failed to open; using the exact path"
                );
                self.ann.record(|stats| stats.backend_error += 1);
                return Ok(None);
            }
        };

        let dim = index.dim();
        if dim == 0 || dim != ann_query_dim(q, full_query_f32) {
            self.ann.record(|stats| stats.dim_mismatch += 1);
            return Ok(None);
        }
        let Some(query) = ann_query_vector(q, full_query_f32, dim)? else {
            self.ann.record(|stats| stats.dim_mismatch += 1);
            return Ok(None);
        };

        let counts = self.with_conn(|conn| ann_candidate_counts(conn, q, generation, dim))?;
        if counts.exact != counts.members {
            self.ann.record(|stats| stats.corpus_mismatch += 1);
            return Ok(None);
        }
        let metadata = match index.metadata() {
            Ok(metadata) => metadata,
            Err(error) => {
                tracing::warn!(error = %error, "ANN metadata unavailable; using the exact path");
                self.ann.record(|stats| stats.backend_error += 1);
                return Ok(None);
            }
        };
        if metadata.len != counts.members {
            self.ann.record(|stats| stats.corpus_mismatch += 1);
            return Ok(None);
        }
        if counts.members == 0 {
            return Ok(Some(Vec::new()));
        }

        // Filtered queries cannot push the predicate into HNSW; over-fetch and keep only the
        // survivors validated by SQLite. Anything short of the exact result size falls back.
        let expected = q.k.min(counts.members);
        let fetch = if q.filter.is_some() {
            q.k.saturating_mul(16)
                .max(256)
                .min(counts.members)
                .max(expected)
        } else {
            expected.max(metadata.config.ef_search).min(counts.members)
        };

        let result = match index.search(&query, fetch) {
            Ok(result) => result,
            Err(error) => {
                tracing::warn!(error = %error, "ANN search failed; using the exact path");
                self.ann.record(|stats| stats.backend_error += 1);
                return Ok(None);
            }
        };

        let survivors =
            self.with_conn(|conn| validate_ann_hits(conn, q, generation, dim, &result.hits))?;

        let available = if q.filter.is_some() {
            self.with_conn(|conn| ann_filtered_candidate_count(conn, q, generation, dim))?
        } else {
            counts.members
        };
        let needed = q.k.min(available);
        if survivors.len() < needed {
            self.ann.record(|stats| stats.insufficient += 1);
            return Ok(None);
        }

        let hits: Vec<Neighbor> = result
            .hits
            .into_iter()
            .filter(|hit| survivors.contains(&hit.key))
            .take(q.k)
            .map(|hit| Neighbor {
                vec_rowid: hit.key,
                distance: hit.distance.clamp(0.0, 2.0),
            })
            .collect();
        self.ann.record(|stats| stats.served += 1);
        Ok(Some(hits))
    }

    /// Applies the delta between the persisted key snapshot and the live member set.
    fn sync_ann_delta_locked(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<AnnSyncReport, UvError> {
        let Some(root) = self.ann.library_root.clone() else {
            return Ok(AnnSyncReport::skipped(
                space,
                model,
                AnnSyncStatus::SkippedNoLibraryRoot,
                None,
            ));
        };
        let store = AnnStore::open(&root)?;

        let Some(generation) =
            self.with_read_conn(IndexGenerationRepo::published_generation_if_supported)?
        else {
            return Ok(AnnSyncReport::skipped(
                space,
                model,
                AnnSyncStatus::SkippedNoPublishedGeneration,
                None,
            ));
        };
        let Some(ann_generation) = store.published_generation(space, model)? else {
            return Ok(AnnSyncReport::skipped(
                space,
                model,
                AnnSyncStatus::SkippedNoPublishedIndex,
                Some(generation),
            ));
        };
        if ann_generation != generation {
            return Ok(AnnSyncReport::skipped(
                space,
                model,
                AnnSyncStatus::SkippedGenerationMismatch,
                Some(generation),
            ));
        }

        let namespace = AnnNamespace::new(space, model, generation);
        let ann_dir = store.namespace_dir(namespace);
        let manifest = Manifest::read(&ann_dir.join(MANIFEST_FILE))?;
        manifest.validate(namespace)?;
        let dim = manifest.dim;
        let sync_path = ann_dir.join(ANN_SYNC_FILE);
        let keys_path = ann_dir.join(ANN_KEYS_FILE);

        let previous = read_sync_watermark(&sync_path)?;
        let counters =
            self.with_read_conn(|conn| ann_sync_counters(conn, space, model, generation, dim))?;

        // Cheap no-op: the journal, member count and highest key all match the persisted
        // watermark, and the key snapshot survived. No vector is decoded.
        if let Some(previous) = previous
            && previous.generation == generation
            && previous.journal_id == counters.journal_id
            && previous.members == counters.members
            && previous.max_vec_rowid == counters.max_vec_rowid
            && keys_path.is_file()
        {
            return Ok(AnnSyncReport {
                space,
                model,
                status: AnnSyncStatus::UpToDate,
                generation: Some(generation),
                dim,
                upserted: 0,
                deleted: 0,
                skipped: 0,
                members: counters.members,
                previous: Some(previous),
                watermark: Some(previous),
                ann_dir: Some(ann_dir),
            });
        }

        let snapshot = self.with_read_conn(|conn| {
            let tx = conn.unchecked_transaction().map_db()?;
            let snapshot = load_ann_sync_state(&tx, space, model, generation, dim)?;
            tx.commit().map_db()?;
            Ok(snapshot)
        })?;

        let mut old = read_key_records(&keys_path)?.unwrap_or_default();
        let live: HashMap<i64, AnnKeyRecord> = snapshot
            .records
            .iter()
            .map(|record| (record.key, record.clone()))
            .collect();

        let index = self.ann.cached_index(&store, space, model, generation)?;
        let metadata = index.metadata()?;
        if metadata.dim != dim {
            return Err(UvError::Other(format!(
                "ANN namespace {} has dimension {}, expected {dim}",
                namespace.label(),
                metadata.dim
            )));
        }
        // A crash between the payload save and the key-snapshot save leaves the two counts
        // different. In that case the snapshot is not trusted, but keys that left the live set
        // are still deleted before every live key is re-upserted.
        let trust_snapshot = old.len() == metadata.len;
        let mut removed: Vec<i64> = old
            .keys()
            .filter(|key| !live.contains_key(key))
            .copied()
            .collect();
        let changed: Vec<i64> = live
            .iter()
            .filter(|(key, record)| old.get(key).is_some_and(|previous| previous != *record))
            .map(|(key, _)| *key)
            .collect();
        let mut added: Vec<i64> = if trust_snapshot {
            live.iter()
                .filter(|(key, record)| old.get(key) != Some(*record))
                .map(|(key, _)| *key)
                .collect()
        } else {
            old.clear();
            live.keys().copied().collect()
        };
        removed.sort_unstable();
        added.sort_unstable();

        // Changed keys are removed first: a replacement that fails to decode/insert must never
        // leave the previous vector at the same `vec_rowid` visible.
        let mut delete_keys = removed;
        delete_keys.extend(changed);
        delete_keys.sort_unstable();
        delete_keys.dedup();

        let mut deleted = 0_usize;
        for chunk in delete_keys.chunks(ANN_SYNC_BATCH) {
            let mut present = Vec::with_capacity(chunk.len());
            for key in chunk {
                if index.contains(*key)? {
                    present.push(*key);
                }
            }
            if present.is_empty() {
                continue;
            }
            index.delete(&present)?;
            deleted = deleted.saturating_add(present.len());
        }

        let mut upserted = 0_usize;
        let mut skipped = 0_usize;
        let mut next: HashMap<i64, AnnKeyRecord> = if trust_snapshot {
            live.iter()
                .filter(|(key, record)| old.get(key) == Some(record))
                .map(|(key, record)| (*key, record.clone()))
                .collect()
        } else {
            HashMap::new()
        };

        for chunk in added.chunks(ANN_SYNC_BATCH) {
            let rows = self.with_read_conn(|conn| {
                load_ann_vectors_for_keys(conn, space, model, generation, dim, chunk)
            })?;
            let mut vectors: Vec<(i64, Vec<f32>)> = Vec::with_capacity(chunk.len());
            for key in chunk {
                let Some((embedding, full_blob)) = rows.get(key) else {
                    // The row disappeared between the snapshot and this batch; the next sync
                    // will observe the new state.
                    skipped = skipped.saturating_add(1);
                    continue;
                };
                match decode_ann_vector(dim, embedding, full_blob.as_deref()) {
                    Some(vector) if l2_norm_f32(&vector) > 1e-6 => {
                        vectors.push((*key, vector));
                    }
                    _ => {
                        skipped = skipped.saturating_add(1);
                    }
                }
            }
            if vectors.is_empty() {
                continue;
            }
            let batch: Vec<AnnVector<'_>> = vectors
                .iter()
                .map(|(key, vector)| AnnVector::new(*key, vector))
                .collect();
            index.upsert(&batch)?;
            upserted = upserted.saturating_add(vectors.len());
            for (key, _) in &vectors {
                if let Some(record) = live.get(key) {
                    next.insert(*key, record.clone());
                }
            }
        }

        if upserted > 0 || deleted > 0 {
            index.flush()?;
        }

        // A concurrent reindex may have published another SQLite generation while this sync
        // ran. Its vectors were never applied here, so the watermark must not advance.
        let current =
            self.with_read_conn(IndexGenerationRepo::published_generation_if_supported)?;
        if current != Some(generation) {
            return Ok(AnnSyncReport {
                space,
                model,
                status: AnnSyncStatus::SkippedGenerationChanged,
                generation: Some(generation),
                dim,
                upserted,
                deleted,
                skipped,
                members: snapshot.records.len(),
                previous,
                watermark: None,
                ann_dir: Some(ann_dir),
            });
        }

        let watermark = AnnSyncWatermark {
            generation,
            journal_id: snapshot.journal_id,
            members: snapshot.records.len(),
            max_vec_rowid: snapshot.max_vec_rowid,
        };
        write_key_records(&keys_path, &next)?;
        write_sync_watermark(&sync_path, watermark)?;

        let status = if upserted > 0 || deleted > 0 {
            AnnSyncStatus::Applied
        } else {
            AnnSyncStatus::UpToDate
        };
        Ok(AnnSyncReport {
            space,
            model,
            status,
            generation: Some(generation),
            dim,
            upserted,
            deleted,
            skipped: snapshot.records.len().saturating_sub(next.len()),
            members: snapshot.records.len(),
            previous,
            watermark: Some(watermark),
            ann_dir: Some(ann_dir),
        })
    }

    /// Reads the published generation, the dominant dimension and every decodable row of
    /// `(space, model)` from one SQLite snapshot.
    fn read_ann_build_snapshot(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<Option<AnnBuildSnapshot>, UvError> {
        self.with_conn(|conn| {
            let tx = conn.unchecked_transaction().map_db()?;
            let Some(generation) = IndexGenerationRepo::published_generation_if_supported(&tx)?
            else {
                return Ok(None);
            };
            let dim = dominant_ann_dim(&tx, space, model, generation)?;
            let Some(dim) = dim else {
                return Ok(None);
            };
            let rows = load_ann_build_rows(&tx, space, model, generation, dim)?;
            let journal_id = SpaceJournalRepo::latest_id_if_supported(&tx)?.unwrap_or(0);
            tx.commit().map_db()?;
            Ok(Some(AnnBuildSnapshot {
                generation,
                journal_id,
                dim,
                rows,
            }))
        })
    }
}

/// Batch size for the initial HNSW fill. Each backend upsert persists the whole payload, so a
/// larger batch limits filesystem churn during a rebuild.
const ANN_BUILD_BATCH: usize = 2_048;

/// Batch size for incremental delta upserts/deletes.
const ANN_SYNC_BATCH: usize = 1_024;

const ANN_SYNC_FORMAT: &str = "uv-ann-sync-1";
const ANN_KEYS_FORMAT: &str = "uv-ann-keys-1";

struct AnnBuildSnapshot {
    generation: i64,
    journal_id: i64,
    dim: usize,
    rows: Vec<AnnBuildRow>,
}

struct AnnBuildRow {
    vec_rowid: i64,
    embedding: Vec<u8>,
    full_blob: Option<Vec<u8>>,
    created_at: i64,
    asset_id: i64,
    ref_kind: String,
    ref_id: Option<i64>,
    scene_id: Option<i64>,
    frame_id: Option<i64>,
    ts_ms: Option<i64>,
}

impl AnnBuildRow {
    fn record(&self) -> AnnKeyRecord {
        AnnKeyRecord {
            key: self.vec_rowid,
            created_at: self.created_at,
            asset_id: self.asset_id,
            ref_kind: self.ref_kind.clone(),
            ref_id: self.ref_id,
            scene_id: self.scene_id,
            frame_id: self.frame_id,
            ts_ms: self.ts_ms,
        }
    }
}

/// Identity of one key inside an ANN generation, used to detect replacement at the same
/// `vec_rowid` (SQLite may reuse the highest deleted rowid).
#[derive(Clone, Debug, PartialEq, Eq)]
struct AnnKeyRecord {
    key: i64,
    created_at: i64,
    asset_id: i64,
    ref_kind: String,
    ref_id: Option<i64>,
    scene_id: Option<i64>,
    frame_id: Option<i64>,
    ts_ms: Option<i64>,
}

struct AnnSyncCounters {
    journal_id: i64,
    members: usize,
    max_vec_rowid: Option<i64>,
}

struct AnnSyncState {
    journal_id: i64,
    records: Vec<AnnKeyRecord>,
    max_vec_rowid: Option<i64>,
}

/// Raw `(element embedding, optional full blob)` read for an incremental upsert.
type AnnStoredVector = (Vec<u8>, Option<Vec<u8>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AnnCandidateCounts {
    /// Rows the exact path would score for a query at `dim`.
    exact: usize,
    /// Rows whose element dimension is `dim` (the namespace membership rule).
    members: usize,
}

/// Dominant element dimension of `(space, model)` in `generation`, preferring `vec_full_blobs`.
fn dominant_ann_dim(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
) -> Result<Option<usize>, UvError> {
    let mut sql = String::from(
        "
        SELECT COALESCE(LENGTH(f.embedding_f16) / 2, m.dim) AS elem_dim
        FROM vec_map m
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE m.space = ?1 AND m.model_id = ?2 AND m.generation = ?3
        ",
    );
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    sql.push_str(
        " GROUP BY elem_dim
          ORDER BY COUNT(*) DESC, elem_dim DESC
          LIMIT 1",
    );
    let dim: Option<i64> = conn
        .query_row(
            &sql,
            params![space.as_str(), model.as_str(), generation],
            |row| row.get(0),
        )
        .optional()
        .map_db()?;
    Ok(dim
        .and_then(|dim| usize::try_from(dim).ok())
        .filter(|dim| *dim > 0))
}

fn load_ann_build_rows(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
    dim: usize,
) -> Result<Vec<AnnBuildRow>, UvError> {
    let table = vec_table(space);
    let mut sql = format!(
        "
        SELECT m.vec_rowid, v.embedding, f.embedding_f16,
               m.created_at, m.asset_id, m.ref_kind, m.ref_id, m.scene_id, m.frame_id, m.ts_ms
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE m.space = ?1 AND m.model_id = ?2 AND m.generation = ?3
          AND {ANN_MEMBER_SQL}
        "
    );
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    sql.push_str(" ORDER BY m.vec_rowid");

    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(
            params![space.as_str(), model.as_str(), generation, dim as i64],
            |row| {
                Ok(AnnBuildRow {
                    vec_rowid: row.get(0)?,
                    embedding: row.get(1)?,
                    full_blob: row.get(2)?,
                    created_at: row.get(3)?,
                    asset_id: row.get(4)?,
                    ref_kind: row.get(5)?,
                    ref_id: row.get(6)?,
                    scene_id: row.get(7)?,
                    frame_id: row.get(8)?,
                    ts_ms: row.get(9)?,
                })
            },
        )
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(rows)
}

/// Cheap snapshot used to skip a sync when nothing relevant changed.
fn ann_sync_counters(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
    dim: usize,
) -> Result<AnnSyncCounters, UvError> {
    let tx = conn.unchecked_transaction().map_db()?;
    let journal_id = SpaceJournalRepo::latest_id_if_supported(&tx)?.unwrap_or(0);
    let table = vec_table(space);
    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.generation = ?3".to_owned(),
        ANN_MEMBER_SQL.to_owned(),
    ];
    if let Some(predicate) = tombstone_predicate(&tx, "m")? {
        clauses.push(predicate);
    }
    let sql = format!(
        "
        SELECT COUNT(*), MAX(m.vec_rowid)
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE {}
        ",
        clauses.join(" AND ")
    );
    let (members, max_vec_rowid): (i64, Option<i64>) = tx
        .query_row(
            &sql,
            params![space.as_str(), model.as_str(), generation, dim as i64],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .map_db()?;
    tx.commit().map_db()?;
    Ok(AnnSyncCounters {
        journal_id,
        members: count_to_usize(members),
        max_vec_rowid,
    })
}

/// Full member snapshot read from one transaction, including the journal watermark.
fn load_ann_sync_state(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
    dim: usize,
) -> Result<AnnSyncState, UvError> {
    let records = load_ann_sync_records(conn, space, model, generation, dim)?;
    let journal_id = SpaceJournalRepo::latest_id_if_supported(conn)?.unwrap_or(0);
    let max_vec_rowid = records.last().map(|record| record.key);
    Ok(AnnSyncState {
        journal_id,
        records,
        max_vec_rowid,
    })
}

fn load_ann_sync_records(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
    dim: usize,
) -> Result<Vec<AnnKeyRecord>, UvError> {
    let table = vec_table(space);
    let mut sql = format!(
        "
        SELECT m.vec_rowid, m.created_at, m.asset_id, m.ref_kind, m.ref_id,
               m.scene_id, m.frame_id, m.ts_ms
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE m.space = ?1 AND m.model_id = ?2 AND m.generation = ?3
          AND {ANN_MEMBER_SQL}
        "
    );
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    sql.push_str(" ORDER BY m.vec_rowid");
    let mut stmt = conn.prepare(&sql).map_db()?;
    let records = stmt
        .query_map(
            params![space.as_str(), model.as_str(), generation, dim as i64],
            |row| {
                Ok(AnnKeyRecord {
                    key: row.get(0)?,
                    created_at: row.get(1)?,
                    asset_id: row.get(2)?,
                    ref_kind: row.get(3)?,
                    ref_id: row.get(4)?,
                    scene_id: row.get(5)?,
                    frame_id: row.get(6)?,
                    ts_ms: row.get(7)?,
                })
            },
        )
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(records)
}

fn load_ann_vectors_for_keys(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
    dim: usize,
    keys: &[i64],
) -> Result<HashMap<i64, AnnStoredVector>, UvError> {
    let table = vec_table(space);
    let mut args: Vec<Value> = vec![
        Value::Text(space.as_str().to_owned()),
        Value::Text(model.as_str().to_owned()),
        Value::Integer(generation),
        Value::Integer(dim as i64),
    ];
    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.generation = ?3".to_owned(),
        ANN_MEMBER_SQL.to_owned(),
    ];
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        clauses.push(predicate);
    }
    let placeholders: Vec<String> = keys
        .iter()
        .map(|key| {
            args.push(Value::Integer(*key));
            format!("?{}", args.len())
        })
        .collect();
    clauses.push(format!("m.vec_rowid IN ({})", placeholders.join(", ")));
    let sql = format!(
        "
        SELECT m.vec_rowid, v.embedding, f.embedding_f16
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE {}
        ",
        clauses.join(" AND ")
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(params_from_iter(args), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Vec<u8>>(1)?,
                row.get::<_, Option<Vec<u8>>>(2)?,
            ))
        })
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(rows
        .into_iter()
        .map(|(key, embedding, full_blob)| (key, (embedding, full_blob)))
        .collect())
}

fn read_sync_watermark(path: &Path) -> Result<Option<AnnSyncWatermark>, UvError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    match parse_sync_watermark(&text) {
        Some(watermark) => Ok(Some(watermark)),
        None => {
            tracing::warn!(
                path = %path.display(),
                "invalid ANN sync watermark; replaying the delta from scratch"
            );
            Ok(None)
        }
    }
}

fn parse_sync_watermark(text: &str) -> Option<AnnSyncWatermark> {
    let mut format = None;
    let mut generation = None;
    let mut journal_id = None;
    let mut members = None;
    let mut max_vec_rowid = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (key, value) = line.split_once('=')?;
        match key {
            "format" => format = Some(value.to_owned()),
            "generation" => generation = value.parse::<i64>().ok(),
            "journal_id" => journal_id = value.parse::<i64>().ok(),
            "members" => members = value.parse::<usize>().ok(),
            "max_vec_rowid" => {
                max_vec_rowid = if value == "-" {
                    Some(None)
                } else {
                    value.parse::<i64>().ok().map(Some)
                };
            }
            _ => {}
        }
    }
    if format.as_deref() != Some(ANN_SYNC_FORMAT) {
        return None;
    }
    let generation = generation.filter(|generation| *generation >= 0)?;
    let journal_id = journal_id.filter(|journal_id| *journal_id >= 0)?;
    if let Some(Some(key)) = max_vec_rowid
        && key < 0
    {
        return None;
    }
    Some(AnnSyncWatermark {
        generation,
        journal_id,
        members: members?,
        max_vec_rowid: max_vec_rowid?,
    })
}

fn write_sync_watermark(path: &Path, watermark: AnnSyncWatermark) -> Result<(), UvError> {
    let max_vec_rowid = watermark
        .max_vec_rowid
        .map_or_else(|| "-".to_owned(), |key| key.to_string());
    let text = format!(
        "format={ANN_SYNC_FORMAT}\ngeneration={}\njournal_id={}\nmembers={}\nmax_vec_rowid={max_vec_rowid}\n",
        watermark.generation, watermark.journal_id, watermark.members
    );
    write_atomic(path, &text)
}

fn read_key_records(path: &Path) -> Result<Option<HashMap<i64, AnnKeyRecord>>, UvError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    match parse_key_records(&text) {
        Ok(records) => Ok(Some(records)),
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "invalid ANN key snapshot; re-upserting every live key"
            );
            Ok(None)
        }
    }
}

fn parse_key_records(text: &str) -> Result<HashMap<i64, AnnKeyRecord>, UvError> {
    let mut format = None;
    let mut records = HashMap::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        if let Some((key, value)) = line.split_once('=')
            && key == "format"
        {
            format = Some(value.to_owned());
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 8 {
            return Err(UvError::Other(format!(
                "invalid ANN key snapshot line {}: {line:?}",
                index + 1
            )));
        }
        let key = fields[0]
            .parse::<i64>()
            .ok()
            .filter(|key| *key >= 0)
            .ok_or_else(|| {
                UvError::Other(format!(
                    "invalid ANN key snapshot key on line {}: {line:?}",
                    index + 1
                ))
            })?;
        let created_at = fields[1].parse::<i64>().map_err(|_| {
            UvError::Other(format!(
                "invalid ANN key snapshot version on line {}: {line:?}",
                index + 1
            ))
        })?;
        let asset_id = fields[2].parse::<i64>().map_err(|_| {
            UvError::Other(format!(
                "invalid ANN key snapshot asset on line {}: {line:?}",
                index + 1
            ))
        })?;
        let ref_id = parse_optional_i64(fields[4]).ok_or_else(|| {
            UvError::Other(format!(
                "invalid ANN key snapshot ref on line {}: {line:?}",
                index + 1
            ))
        })?;
        let scene_id = parse_optional_i64(fields[5]).ok_or_else(|| {
            UvError::Other(format!(
                "invalid ANN key snapshot scene on line {}: {line:?}",
                index + 1
            ))
        })?;
        let frame_id = parse_optional_i64(fields[6]).ok_or_else(|| {
            UvError::Other(format!(
                "invalid ANN key snapshot frame on line {}: {line:?}",
                index + 1
            ))
        })?;
        let ts_ms = parse_optional_i64(fields[7]).ok_or_else(|| {
            UvError::Other(format!(
                "invalid ANN key snapshot timestamp on line {}: {line:?}",
                index + 1
            ))
        })?;
        records.insert(
            key,
            AnnKeyRecord {
                key,
                created_at,
                asset_id,
                ref_kind: fields[3].to_owned(),
                ref_id,
                scene_id,
                frame_id,
                ts_ms,
            },
        );
    }
    if let Some(format) = format
        && format != ANN_KEYS_FORMAT
    {
        return Err(UvError::Other(format!(
            "unsupported ANN key snapshot format {format:?}"
        )));
    }
    Ok(records)
}

fn parse_optional_i64(value: &str) -> Option<Option<i64>> {
    if value == "-" {
        Some(None)
    } else {
        value.parse::<i64>().ok().map(Some)
    }
}

fn render_optional_i64(value: Option<i64>) -> String {
    value.map_or_else(|| "-".to_owned(), |value| value.to_string())
}

fn write_key_records(path: &Path, records: &HashMap<i64, AnnKeyRecord>) -> Result<(), UvError> {
    let mut ordered: Vec<&AnnKeyRecord> = records.values().collect();
    ordered.sort_by_key(|record| record.key);
    let mut text = format!("format={ANN_KEYS_FORMAT}\n");
    for record in ordered {
        writeln!(
            text,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            record.key,
            record.created_at,
            record.asset_id,
            record.ref_kind,
            render_optional_i64(record.ref_id),
            render_optional_i64(record.scene_id),
            render_optional_i64(record.frame_id),
            render_optional_i64(record.ts_ms),
        )
        .map_err(|error| UvError::Other(format!("failed to format ANN key snapshot: {error}")))?;
    }
    write_atomic(path, &text)
}

fn write_ann_sync_files(
    dir: &Path,
    watermark: AnnSyncWatermark,
    records: Vec<AnnKeyRecord>,
) -> Result<(), UvError> {
    let keys: HashMap<i64, AnnKeyRecord> = records
        .into_iter()
        .map(|record| (record.key, record))
        .collect();
    write_key_records(&dir.join(ANN_KEYS_FILE), &keys)?;
    write_sync_watermark(&dir.join(ANN_SYNC_FILE), watermark)
}

fn key_records(vectors: &[(AnnKeyRecord, Vec<f32>)]) -> Vec<AnnKeyRecord> {
    vectors.iter().map(|(record, _)| record.clone()).collect()
}

/// Decodes one stored row to `f32` at `dim`, mirroring [`decode_row_into`] but keeping `f32`.
fn decode_ann_vector(dim: usize, raw: &[u8], full_blob: Option<&[u8]>) -> Option<Vec<f32>> {
    if dim == 0 {
        return None;
    }
    if let Some(blob) = full_blob {
        if blob.len() != dim * 2 {
            return None;
        }
        return Some(decode_f16_bytes(blob));
    }
    if raw.len() == dim * 4 {
        let vector = bytes_to_f32_vec(raw).ok()?;
        if vector.iter().all(|value| value.is_finite()) {
            Some(vector)
        } else {
            None
        }
    } else if raw.len() == dim * 2 {
        Some(decode_f16_bytes(raw))
    } else if raw.len() == dim {
        Some(bytes_to_i8_vec(raw).into_iter().map(f32::from).collect())
    } else {
        None
    }
}

/// Dimension the ANN scores at: the full Matryoshka query when present, else the truncated one.
fn ann_query_dim(q: &KnnQuery<'_>, full_query_f32: Option<&[f32]>) -> usize {
    match full_query_f32 {
        Some(full) if !full.is_empty() => full.len(),
        _ => q.dim,
    }
}

fn ann_query_vector(
    q: &KnnQuery<'_>,
    full_query_f32: Option<&[f32]>,
    dim: usize,
) -> Result<Option<Vec<f32>>, UvError> {
    if let Some(full) = full_query_f32 {
        if full.is_empty() || full.len() != dim {
            return Ok(None);
        }
        return Ok(Some(truncate_and_l2_normalize(full, dim)?));
    }
    if q.dim != dim {
        return Ok(None);
    }
    Ok(Some(truncate_and_l2_normalize(&decode_query_f32(q)?, dim)?))
}

fn ann_candidate_counts(
    conn: &Connection,
    q: &KnnQuery<'_>,
    generation: i64,
    dim: usize,
) -> Result<AnnCandidateCounts, UvError> {
    let table = vec_table(q.space);
    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.generation = ?3".to_owned(),
        format!("({EXACT_CANDIDATE_SQL})"),
    ];
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        clauses.push(predicate);
    }
    let sql = format!(
        "
        SELECT COUNT(*),
               COALESCE(SUM(CASE
                 WHEN {ANN_MEMBER_SQL} THEN 1
                 ELSE 0
               END), 0)
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE {}
        ",
        clauses.join(" AND ")
    );
    let (exact, members): (i64, i64) = conn
        .query_row(
            &sql,
            params![q.space.as_str(), q.model.as_str(), generation, dim as i64],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .map_db()?;
    Ok(AnnCandidateCounts {
        exact: count_to_usize(exact),
        members: count_to_usize(members),
    })
}

fn ann_filtered_candidate_count(
    conn: &Connection,
    q: &KnnQuery<'_>,
    generation: i64,
    dim: usize,
) -> Result<usize, UvError> {
    let Some(filter) = q.filter else {
        return Ok(0);
    };
    let table = vec_table(q.space);
    let mut args: Vec<Value> = vec![
        Value::Text(q.space.as_str().to_owned()),
        Value::Text(q.model.as_str().to_owned()),
        Value::Integer(generation),
        Value::Integer(dim as i64),
    ];
    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.generation = ?3".to_owned(),
        ANN_MEMBER_SQL.to_owned(),
    ];
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        clauses.push(predicate);
    }
    append_asset_filter_clauses(filter, &mut clauses, &mut args);
    let sql = format!(
        "
        SELECT COUNT(*)
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        JOIN assets a ON a.id = m.asset_id
        WHERE {}
        ",
        clauses.join(" AND ")
    );
    let count: i64 = conn
        .query_row(&sql, params_from_iter(args), |row| row.get(0))
        .map_db()?;
    Ok(count_to_usize(count))
}

/// Returns the subset of ANN keys that still belong to the live, published, filtered corpus.
fn validate_ann_hits(
    conn: &Connection,
    q: &KnnQuery<'_>,
    generation: i64,
    dim: usize,
    hits: &[AnnHit],
) -> Result<HashSet<i64>, UvError> {
    if hits.is_empty() {
        return Ok(HashSet::new());
    }
    let table = vec_table(q.space);
    let mut args: Vec<Value> = vec![
        Value::Text(q.space.as_str().to_owned()),
        Value::Text(q.model.as_str().to_owned()),
        Value::Integer(generation),
        Value::Integer(dim as i64),
    ];
    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.generation = ?3".to_owned(),
        ANN_MEMBER_SQL.to_owned(),
    ];
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        clauses.push(predicate);
    }

    let mut keys: Vec<i64> = hits.iter().map(|hit| hit.key).collect();
    keys.sort_unstable();
    keys.dedup();
    let placeholders: Vec<String> = keys
        .into_iter()
        .map(|key| {
            args.push(Value::Integer(key));
            format!("?{}", args.len())
        })
        .collect();
    clauses.push(format!("m.vec_rowid IN ({})", placeholders.join(", ")));

    let join_assets = if let Some(filter) = q.filter {
        append_asset_filter_clauses(filter, &mut clauses, &mut args);
        "JOIN assets a ON a.id = m.asset_id"
    } else {
        ""
    };

    let sql = format!(
        "
        SELECT m.vec_rowid
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        {join_assets}
        WHERE {}
        ",
        clauses.join(" AND ")
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(params_from_iter(args), |row| row.get::<_, i64>(0))
        .map_db()?
        .collect::<Result<HashSet<_>, _>>()
        .map_db()?;
    Ok(rows)
}

fn count_to_usize(value: i64) -> usize {
    usize::try_from(value.max(0)).unwrap_or(usize::MAX)
}

fn discard_unpublished(store: &AnnStore, namespace: AnnNamespace) {
    // Never touch a pointer that flipped to this namespace: only a failed, unpublished build
    // may be cleaned up. A publication error or a surprising state leaves the pointer alone.
    if let Ok(false) = store.is_published(namespace) {
        let _ = store.discard(namespace);
    }
}

/// Sentinel used to distinguish "another generation was published during the build" from a
/// real I/O or backend failure.
#[derive(Debug)]
struct GenerationChanged;

impl std::fmt::Display for GenerationChanged {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SQLite index generation changed during the ANN build")
    }
}

impl std::error::Error for GenerationChanged {}

impl From<GenerationChanged> for UvError {
    fn from(_: GenerationChanged) -> Self {
        UvError::Other("SQLite index generation changed during the ANN build".to_owned())
    }
}

fn error_is_generation_changed(error: &UvError) -> bool {
    matches!(
        error,
        UvError::Other(message) if message == "SQLite index generation changed during the ANN build"
    )
}
