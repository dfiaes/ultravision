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
//! # Filters and tombstones
//!
//! ANN hits are machine keys (`vec_map.vec_rowid`), and every hit is re-validated in SQLite
//! against the published generation, the tombstone journal and the caller's `AssetFilter`
//! before it can be returned. Filtered queries over-fetch candidates; when too few survivors
//! remain the exact path answers instead.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value};
use uv_core::{
    KnnQuery, ModelId, Neighbor, Space, UvError, bytes_to_i8_vec, l2_norm_f32,
    truncate_and_l2_normalize,
};
use uv_db::{IndexGenerationRepo, SqliteResultExt, append_asset_filter_clauses};

use super::{AnnConfig, AnnHit, AnnIndex, AnnNamespace, AnnStore, AnnVector, HnswAnnIndex};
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
            + self.dim_mismatch
            + self.backend_error
            + self.insufficient
    }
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
}

impl AnnState {
    pub(crate) fn new(library_root: Option<PathBuf>) -> Self {
        Self {
            library_root,
            enabled: AtomicBool::new(false),
            cache: Mutex::new(HashMap::new()),
            stats: Mutex::new(AnnQueryStats::default()),
        }
    }

    fn record(&self, update: impl FnOnce(&mut AnnQueryStats)) {
        if let Ok(mut stats) = self.stats.lock() {
            update(&mut stats);
        }
    }

    fn cached_index(
        &self,
        store: &AnnStore,
        space: Space,
        model: ModelId,
        generation: i64,
    ) -> Result<Arc<HnswAnnIndex>, UvError> {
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

        let mut vectors: Vec<(i64, Vec<f32>)> = Vec::with_capacity(snapshot.rows.len());
        let mut skipped = 0_usize;
        for row in &snapshot.rows {
            match decode_ann_vector(snapshot.dim, &row.embedding, row.full_blob.as_deref()) {
                Some(vector) if l2_norm_f32(&vector) > 1e-6 => {
                    vectors.push((row.vec_rowid, vector));
                }
                _ => skipped += 1,
            }
        }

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
                    .map(|(key, vector)| AnnVector::new(*key, vector))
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
            store.publish(namespace)
        })();

        match result {
            Ok(()) => {
                drop(index);
                self.ann.invalidate(space, model);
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
            tx.commit().map_db()?;
            Ok(Some(AnnBuildSnapshot {
                generation,
                dim,
                rows,
            }))
        })
    }
}

/// Batch size for the initial HNSW fill. Each backend upsert persists the whole payload, so a
/// larger batch limits filesystem churn during a rebuild.
const ANN_BUILD_BATCH: usize = 2_048;

struct AnnBuildSnapshot {
    generation: i64,
    dim: usize,
    rows: Vec<AnnBuildRow>,
}

struct AnnBuildRow {
    vec_rowid: i64,
    embedding: Vec<u8>,
    full_blob: Option<Vec<u8>>,
}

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
        SELECT m.vec_rowid, v.embedding, f.embedding_f16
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
                })
            },
        )
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(rows)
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
