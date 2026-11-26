//! Approximate nearest-neighbour base (UV2-31..34).
//!
//! The module defines the [`AnnIndex`] seam used by search, plus [`AnnStore`], which owns the
//! persistent HNSW namespaces under `<library>/ann/`. The concrete backend is
//! [`HnswAnnIndex`] (usearch, a single-file HNSW implementation) with the plan's defaults:
//! `M = 32`, `ef_construction = 200`, `ef_search = 64`.
//!
//! # Namespaces and published generations
//!
//! One directory per `(space, model, generation)`:
//!
//! ```text
//! <library>/ann/<space>/<model>/g<generation>/
//!   manifest.txt       // format, space, model, generation, dim, HNSW config
//!   index.usearch      // usearch HNSW payload (vectors + graph)
//!   tombstones.log     // append-only logical deletions: "+<key>" / "-<key>"
//!   keys.txt           // atomic snapshot of member keys + their SQLite logical version
//!   sync.txt           // atomic `space_journal` watermark for this generation
//!
//! <library>/ann/<space>/<model>/published   // one line: the generation search may read
//! ```
//!
//! Callers build a **new** generation id (the same id that
//! [`crate::SqliteVecIndex`] published), fill it through [`AnnIndex::upsert`] or
//! [`AnnIndex::rebuild`], and then call [`AnnStore::publish`]. Until that pointer flips,
//! [`AnnStore::open_published`] keeps returning the previous generation, so a half-built ANN
//! is never served. A handle already open stays pinned to its own generation; reopening is
//! what observes the new publication. If no generation is published, `open_published` returns
//! `None` and the caller must use the exact path explicitly.
//!
//! # Upserts, deletions and tombstones
//!
//! [`AnnIndex::upsert`] replaces an existing key (usearch rejects duplicate keys, so the
//! backend removes the old node first). [`AnnIndex::delete`] records a tombstone in the
//! append-only log **and** removes the node from the HNSW graph; the tombstone is replayed on
//! reopen and defensively filters results, so a deletion is visible even if an older payload
//! is restored. Upserting a tombstoned key appends a `-<key>` record and makes it visible
//! again. Machine keys are `i64` `vec_map.vec_rowid` values, matching [`crate::SqliteVecIndex`].
//!
//! # Incremental delta sync
//!
//! A published generation is kept current after each committed upsert/delete in the published
//! SQLite generation. [`crate::SqliteVecIndex::sync_ann_delta`] compares the live member set
//! with `keys.txt`, upserts new/re-versioned keys, deletes keys that left the corpus, flushes
//! the payload, replaces `keys.txt`, and only then advances `sync.txt`. The watermark records
//! the `space_journal` id, member count and highest key; a crash before the atomic watermark
//! write replays the same idempotent delta. A new SQLite generation never mutates the old
//! namespace, and a failed sync leaves the previous publication intact while marking it
//! untrusted, so search uses the exact path until a later sync succeeds.
//!
//! # Exact fallback
//!
//! [`AnnIndex::search`] returns [`AnnSearchResult::mode`]: [`AnnSearchMode::Hnsw`] for an
//! approximate answer or [`AnnSearchMode::ExactFallback`] with an explicit
//! [`AnnFallbackReason`]. ANN is bypassed when it is disabled at runtime, when the backend
//! errors, or when an approximate answer cannot fill the requested `k` while live vectors
//! remain. [`AnnIndex::search_exact`] always performs the exact cosine scan over the live
//! vectors, which is what the recall gate compares against.
//!
//! # Persistence guarantees
//!
//! Mutations save the HNSW file through a temporary file + atomic rename and append the
//! tombstone log before returning. [`AnnIndex::flush`] is the explicit durability barrier;
//! dropping the handle also performs a best-effort save. A published namespace whose payload
//! is missing or corrupt is reported as an error instead of silently degrading to an empty
//! index.
//!
//! # Integration with [`crate::SqliteVecIndex`]
//!
//! [`crate::SqliteVecIndex`] keeps the exact path as its default. `set_ann_enabled(true)` makes
//! it try the published namespace first, and `rebuild_ann_index(space, model)` builds the
//! namespace from the **SQLite published generation** (see [`crate::AnnBuildReport`]). Query
//! results are accepted only when the ANN generation still matches the SQLite generation and
//! the live corpus membership; every other case falls back to the exact matrix/row scan and is
//! counted in [`crate::AnnQueryStats`]. An in-memory database has no `<library>/ann/` root and
//! reports the build as [`crate::AnnBuildStatus::SkippedNoLibraryRoot`].

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use uv_core::{ModelId, Space, UvError};

mod hnsw;
mod service;

pub use hnsw::HnswAnnIndex;
pub use service::{
    AnnBuildReport, AnnBuildStatus, AnnQueryStats, AnnSyncReport, AnnSyncStats, AnnSyncStatus,
    AnnSyncWatermark,
};
pub(crate) use service::{AnnState, library_root_for};

/// Directory name under the library root that owns every ANN artifact.
pub const ANN_DIR_NAME: &str = "ann";

/// Marker written to every namespace manifest.
pub const ANN_FORMAT: &str = "uv-ann-1";

/// HNSW connectivity (`M`) from the 2.0 plan.
pub const DEFAULT_ANN_M: usize = 32;

/// HNSW construction expansion (`ef_construction`) from the 2.0 plan.
pub const DEFAULT_ANN_EF_CONSTRUCTION: usize = 200;

/// HNSW query expansion (`ef_search`) from the 2.0 plan.
pub const DEFAULT_ANN_EF_SEARCH: usize = 64;

const MANIFEST_FILE: &str = "manifest.txt";
const INDEX_FILE: &str = "index.usearch";
const INDEX_TMP_FILE: &str = "index.usearch.tmp";
const TOMBSTONE_FILE: &str = "tombstones.log";
const PUBLISHED_FILE: &str = "published";

/// Atomic file that records how far a generation has consumed `space_journal`.
pub const ANN_SYNC_FILE: &str = "sync.txt";

/// Atomic snapshot of the keys (and their SQLite logical versions) inside a generation.
pub const ANN_KEYS_FILE: &str = "keys.txt";

/// HNSW parameters used by an [`AnnIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnConfig {
    /// Connectivity (`M`): neighbours kept per node and layer.
    pub m: usize,
    /// Size of the candidate list while inserting (`ef_construction`).
    pub ef_construction: usize,
    /// Size of the candidate list while searching (`ef_search`).
    pub ef_search: usize,
}

impl AnnConfig {
    /// Builds a configuration. Call [`AnnConfig::validate`] before using it.
    pub const fn new(m: usize, ef_construction: usize, ef_search: usize) -> Self {
        Self {
            m,
            ef_construction,
            ef_search,
        }
    }

    /// Rejects configurations usearch cannot honour or that would produce a useless graph.
    pub fn validate(&self) -> Result<(), UvError> {
        if !(2..=512).contains(&self.m) {
            return Err(UvError::InvalidInput(format!(
                "ANN connectivity M must be in 2..=512, got {}",
                self.m
            )));
        }
        if self.ef_construction < self.m {
            return Err(UvError::InvalidInput(format!(
                "ANN ef_construction ({}) must be >= M ({})",
                self.ef_construction, self.m
            )));
        }
        if self.ef_search == 0 {
            return Err(UvError::InvalidInput(
                "ANN ef_search must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Default for AnnConfig {
    fn default() -> Self {
        Self {
            m: DEFAULT_ANN_M,
            ef_construction: DEFAULT_ANN_EF_CONSTRUCTION,
            ef_search: DEFAULT_ANN_EF_SEARCH,
        }
    }
}

/// Identity of one persistent ANN namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnnNamespace {
    /// Embedding space.
    pub space: Space,
    /// Embedding model version.
    pub model: ModelId,
    /// Published index generation (`index_state.published_generation`).
    pub generation: i64,
}

impl AnnNamespace {
    /// Creates a namespace identity.
    pub const fn new(space: Space, model: ModelId, generation: i64) -> Self {
        Self {
            space,
            model,
            generation,
        }
    }

    /// Rejects generation ids that cannot be used as a directory component.
    pub fn validate(&self) -> Result<(), UvError> {
        if self.generation < 0 {
            return Err(UvError::InvalidInput(format!(
                "ANN generation must be non-negative, got {}",
                self.generation
            )));
        }
        if self.model.as_str().is_empty() {
            return Err(UvError::InvalidInput(
                "ANN model id must not be empty".to_owned(),
            ));
        }
        Ok(())
    }

    /// Human-readable identity used in error messages.
    pub fn label(&self) -> String {
        format!(
            "{}:{}:g{}",
            self.space.as_str(),
            self.model.as_str(),
            self.generation
        )
    }

    /// Directory name of this generation.
    pub fn dir_name(&self) -> String {
        format!("g{}", self.generation)
    }

    /// Filesystem-safe model component.
    pub fn model_component(&self) -> String {
        sanitize_component(self.model.as_str())
    }
}

/// One vector to insert into an [`AnnIndex`].
#[derive(Clone, Copy, Debug)]
pub struct AnnVector<'a> {
    /// Machine key. The search layer uses `vec_map.vec_rowid`.
    pub key: i64,
    /// Embedding components. The length must equal the index dimension.
    pub vector: &'a [f32],
}

impl<'a> AnnVector<'a> {
    /// Creates an insertion payload.
    pub const fn new(key: i64, vector: &'a [f32]) -> Self {
        Self { key, vector }
    }
}

/// One approximate or exact result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnHit {
    /// Machine key supplied at insertion time.
    pub key: i64,
    /// Cosine distance (`1 - cosine`), lower is better, matching `Neighbor::distance`.
    pub distance: f32,
}

/// Whether a result came from HNSW or from the exact fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnSearchMode {
    /// Approximate answer produced by the HNSW graph.
    Hnsw,
    /// Exact linear scan, used when ANN is disabled or cannot answer safely.
    ExactFallback,
}

/// Why [`AnnIndex::search`] bypassed the HNSW graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnnFallbackReason {
    /// ANN was disabled at runtime (for example by an operator or a diagnostic).
    Disabled,
    /// The backend returned an error; the exact scan still answered the query.
    Backend {
        /// Backend error text.
        message: String,
    },
    /// HNSW returned fewer hits than live vectors could provide.
    IncompleteResults {
        /// Hits returned by the approximate search.
        returned: usize,
        /// Hits the live vectors could provide (`min(k, live_vectors)`).
        expected: usize,
    },
}

/// Result of one ANN query, including the generation it was served from.
#[derive(Clone, Debug, PartialEq)]
pub struct AnnSearchResult {
    /// Hit list ordered by ascending distance, best first.
    pub hits: Vec<AnnHit>,
    /// Approximate or exact.
    pub mode: AnnSearchMode,
    /// Present only when `mode == ExactFallback`.
    pub fallback_reason: Option<AnnFallbackReason>,
    /// Generation this result belongs to.
    pub generation: i64,
}

impl AnnSearchResult {
    /// Whether the result came from the exact fallback.
    pub fn is_exact_fallback(&self) -> bool {
        self.mode == AnnSearchMode::ExactFallback
    }
}

/// Snapshot of an ANN namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnMetadata {
    /// Namespace identity (space, model, generation).
    pub namespace: AnnNamespace,
    /// Components per vector.
    pub dim: usize,
    /// HNSW parameters.
    pub config: AnnConfig,
    /// Live vectors currently searchable.
    pub len: usize,
    /// Logical deletions recorded in the tombstone log.
    pub tombstones: usize,
    /// Whether the approximate path is currently enabled.
    pub ann_enabled: bool,
}

/// Operations required from an ANN backend plus the exact fallback.
///
/// Implementations must be safe to share across threads. `key` is opaque to the index but
/// must be unique per live vector; `vec_rowid` is the intended key.
pub trait AnnIndex: Send + Sync {
    /// Namespace this handle is pinned to.
    fn namespace(&self) -> AnnNamespace;

    /// Current counters and configuration.
    fn metadata(&self) -> Result<AnnMetadata, UvError>;

    /// Inserts or replaces vectors. The returned state is durable before `Ok`.
    fn upsert(&self, items: &[AnnVector<'_>]) -> Result<(), UvError>;

    /// Deletes keys idempotently (tombstone + graph removal).
    fn delete(&self, keys: &[i64]) -> Result<(), UvError>;

    /// Replaces the whole index content and clears the tombstone log.
    fn rebuild(&self, items: &[AnnVector<'_>]) -> Result<(), UvError>;

    /// Approximate search, with an explicit exact fallback.
    fn search(&self, query: &[f32], k: usize) -> Result<AnnSearchResult, UvError>;

    /// Exact cosine scan over the live vectors (also used by the recall gate).
    fn search_exact(&self, query: &[f32], k: usize) -> Result<Vec<AnnHit>, UvError>;

    /// Explicit durability barrier for the HNSW payload.
    fn flush(&self) -> Result<(), UvError>;

    /// Whether `key` is a live vector.
    fn contains(&self, key: i64) -> Result<bool, UvError>;

    /// Enables or bypasses the HNSW path at runtime. Not persisted.
    fn set_ann_enabled(&self, enabled: bool) -> Result<(), UvError>;
}

/// Owns `<library>/ann/` and the per-`(space, model)` publication pointers.
#[derive(Clone, Debug)]
pub struct AnnStore {
    ann_dir: PathBuf,
}

impl AnnStore {
    /// Opens (and creates) the ANN directory under `library_root`.
    pub fn open(library_root: impl AsRef<Path>) -> Result<Self, UvError> {
        let ann_dir = library_root.as_ref().join(ANN_DIR_NAME);
        fs::create_dir_all(&ann_dir)?;
        Ok(Self { ann_dir })
    }

    /// Root directory owned by this store.
    pub fn ann_dir(&self) -> &Path {
        &self.ann_dir
    }

    /// Directory of one generation.
    pub fn namespace_dir(&self, namespace: AnnNamespace) -> PathBuf {
        self.ann_dir
            .join(namespace.space.as_str())
            .join(namespace.model_component())
            .join(namespace.dir_name())
    }

    /// Publication pointer of one `(space, model)` pair.
    pub fn publication_path(&self, space: Space, model: ModelId) -> PathBuf {
        self.ann_dir
            .join(space.as_str())
            .join(sanitize_component(model.as_str()))
            .join(PUBLISHED_FILE)
    }

    /// Creates a fresh generation. An existing **published** generation is never replaced.
    pub fn create(
        &self,
        namespace: AnnNamespace,
        dim: usize,
        config: AnnConfig,
    ) -> Result<HnswAnnIndex, UvError> {
        namespace.validate()?;
        config.validate()?;
        if dim == 0 {
            return Err(UvError::InvalidInput(
                "ANN index dimension must be greater than zero".to_owned(),
            ));
        }
        if self.is_published(namespace)? {
            return Err(UvError::Other(format!(
                "cannot replace the published ANN generation {}; build a new generation first",
                namespace.label()
            )));
        }
        let dir = self.namespace_dir(namespace);
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        HnswAnnIndex::create(namespace, dir, dim, config)
    }

    /// Opens an explicit generation, published or not (used by builders and tests).
    pub fn open_generation(&self, namespace: AnnNamespace) -> Result<HnswAnnIndex, UvError> {
        namespace.validate()?;
        let dir = self.namespace_dir(namespace);
        if !dir.is_dir() {
            return Err(UvError::Other(format!(
                "ANN namespace {} is not built",
                namespace.label()
            )));
        }
        HnswAnnIndex::open(namespace, dir)
    }

    /// Generation that search is allowed to read for `(space, model)`.
    pub fn published_generation(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<Option<i64>, UvError> {
        let path = self.publication_path(space, model);
        let contents = match fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let value = contents.trim();
        if value.is_empty() {
            return Ok(None);
        }
        let generation = value.parse::<i64>().map_err(|_| {
            UvError::Other(format!(
                "invalid ANN publication pointer {}: {:?}",
                path.display(),
                value
            ))
        })?;
        if generation < 0 {
            return Err(UvError::Other(format!(
                "invalid ANN publication pointer {}: negative generation {generation}",
                path.display()
            )));
        }
        Ok(Some(generation))
    }

    /// Opens the currently published generation, or `None` when none was ever published.
    ///
    /// `None` is the explicit signal for the caller to use the exact path. A pointer that
    /// references a missing or corrupt namespace is an error, never an empty result.
    pub fn open_published(
        &self,
        space: Space,
        model: ModelId,
    ) -> Result<Option<HnswAnnIndex>, UvError> {
        let Some(generation) = self.published_generation(space, model)? else {
            return Ok(None);
        };
        self.open_generation(AnnNamespace::new(space, model, generation))
            .map(Some)
    }

    /// Atomically points `(space, model)` at `namespace`.
    pub fn publish(&self, namespace: AnnNamespace) -> Result<(), UvError> {
        namespace.validate()?;
        let dir = self.namespace_dir(namespace);
        if !dir.is_dir() {
            return Err(UvError::Other(format!(
                "cannot publish ANN namespace {}: directory {} does not exist",
                namespace.label(),
                dir.display()
            )));
        }
        Manifest::read(&dir.join(MANIFEST_FILE))?.validate(namespace)?;
        write_atomic(
            &self.publication_path(namespace.space, namespace.model),
            &format!("{}\n", namespace.generation),
        )
    }

    /// Whether `namespace` is the current publication for its `(space, model)`.
    pub fn is_published(&self, namespace: AnnNamespace) -> Result<bool, UvError> {
        Ok(self.published_generation(namespace.space, namespace.model)?
            == Some(namespace.generation))
    }

    /// Removes a generation directory. If it was published, the pointer is removed first so
    /// search can never observe a dangling publication.
    pub fn discard(&self, namespace: AnnNamespace) -> Result<(), UvError> {
        namespace.validate()?;
        if self.is_published(namespace)? {
            let pointer = self.publication_path(namespace.space, namespace.model);
            match fs::remove_file(&pointer) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let dir = self.namespace_dir(namespace);
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }
}

/// Persisted header of one namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Manifest {
    space: Space,
    model: String,
    generation: i64,
    dim: usize,
    config: AnnConfig,
}

impl Manifest {
    fn new(namespace: AnnNamespace, dim: usize, config: AnnConfig) -> Self {
        Self {
            space: namespace.space,
            model: namespace.model.as_str().to_owned(),
            generation: namespace.generation,
            dim,
            config,
        }
    }

    fn render(&self) -> String {
        format!(
            "format={ANN_FORMAT}\nspace={}\nmodel={}\ngeneration={}\ndim={}\nconnectivity={}\nef_construction={}\nef_search={}\n",
            self.space.as_str(),
            self.model,
            self.generation,
            self.dim,
            self.config.m,
            self.config.ef_construction,
            self.config.ef_search
        )
    }

    fn parse(text: &str) -> Result<Self, UvError> {
        let mut format = None;
        let mut space = None;
        let mut model = None;
        let mut generation = None;
        let mut dim = None;
        let mut m = None;
        let mut ef_construction = None;
        let mut ef_search = None;

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(UvError::Other(format!(
                    "invalid ANN manifest line: {line:?}"
                )));
            };
            match key {
                "format" => format = Some(value.to_owned()),
                "space" => space = Some(parse_space(value)?),
                "model" => model = Some(value.to_owned()),
                "generation" => {
                    generation = Some(value.parse::<i64>().map_err(|_| {
                        UvError::Other(format!("invalid ANN manifest generation: {value:?}"))
                    })?)
                }
                "dim" => {
                    dim = Some(value.parse::<usize>().map_err(|_| {
                        UvError::Other(format!("invalid ANN manifest dimension: {value:?}"))
                    })?)
                }
                "connectivity" => {
                    m = Some(value.parse::<usize>().map_err(|_| {
                        UvError::Other(format!("invalid ANN manifest connectivity: {value:?}"))
                    })?)
                }
                "ef_construction" => {
                    ef_construction = Some(value.parse::<usize>().map_err(|_| {
                        UvError::Other(format!("invalid ANN manifest ef_construction: {value:?}"))
                    })?)
                }
                "ef_search" => {
                    ef_search = Some(value.parse::<usize>().map_err(|_| {
                        UvError::Other(format!("invalid ANN manifest ef_search: {value:?}"))
                    })?)
                }
                _ => {}
            }
        }

        let format =
            format.ok_or_else(|| UvError::Other("ANN manifest has no format".to_owned()))?;
        if format != ANN_FORMAT {
            return Err(UvError::Other(format!(
                "unsupported ANN manifest format {format:?}, expected {ANN_FORMAT:?}"
            )));
        }
        let space = space.ok_or_else(|| UvError::Other("ANN manifest has no space".to_owned()))?;
        let model = model.ok_or_else(|| UvError::Other("ANN manifest has no model".to_owned()))?;
        let generation = generation
            .ok_or_else(|| UvError::Other("ANN manifest has no generation".to_owned()))?;
        let dim = dim.ok_or_else(|| UvError::Other("ANN manifest has no dimension".to_owned()))?;
        let config = AnnConfig::new(
            m.ok_or_else(|| UvError::Other("ANN manifest has no connectivity".to_owned()))?,
            ef_construction
                .ok_or_else(|| UvError::Other("ANN manifest has no ef_construction".to_owned()))?,
            ef_search.ok_or_else(|| UvError::Other("ANN manifest has no ef_search".to_owned()))?,
        );
        config.validate()?;
        if dim == 0 {
            return Err(UvError::Other(
                "ANN manifest dimension must be greater than zero".to_owned(),
            ));
        }
        Ok(Self {
            space,
            model,
            generation,
            dim,
            config,
        })
    }

    fn write(&self, path: &Path) -> Result<(), UvError> {
        write_atomic(path, &self.render())
    }

    fn read(path: &Path) -> Result<Self, UvError> {
        let text = fs::read_to_string(path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                UvError::Other(format!("ANN namespace has no manifest: {}", path.display()))
            } else {
                UvError::Io(error)
            }
        })?;
        Self::parse(&text)
    }

    fn validate(&self, namespace: AnnNamespace) -> Result<(), UvError> {
        if self.space != namespace.space
            || self.model != namespace.model.as_str()
            || self.generation != namespace.generation
        {
            return Err(UvError::Other(format!(
                "ANN manifest does not match namespace {}: space={}, model={}, generation={}",
                namespace.label(),
                self.space.as_str(),
                self.model,
                self.generation
            )));
        }
        Ok(())
    }
}

/// Writes `contents` to `path` through a sibling temporary file and an atomic rename.
fn write_atomic(path: &Path, contents: &str) -> Result<(), UvError> {
    let file_name = path
        .file_name()
        .ok_or_else(|| UvError::Other(format!("invalid ANN file path: {}", path.display())))?;
    let tmp = path.with_file_name(format!("{}.tmp", file_name.to_string_lossy()));
    {
        let mut file = File::create(&tmp)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Reads the append-only tombstone log. A truncated final line from a crash is ignored.
fn read_tombstones(path: &Path) -> Result<HashSet<i64>, UvError> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(error) => return Err(error.into()),
    };
    let ends_with_newline = text.ends_with('\n');
    let lines: Vec<&str> = text.lines().collect();
    let mut tombstones = HashSet::new();
    for (index, line) in lines.iter().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parsed = line
            .split_once(['+', '-'])
            .filter(|(prefix, _)| prefix.is_empty())
            .and_then(|(_, value)| value.parse::<i64>().ok())
            .filter(|key| *key >= 0)
            .map(|key| (line.starts_with('+'), key));
        let Some((deleted, key)) = parsed else {
            if index + 1 == lines.len() && !ends_with_newline {
                break;
            }
            return Err(UvError::Other(format!(
                "invalid ANN tombstone record in {}: {line:?}",
                path.display()
            )));
        };
        if deleted {
            tombstones.insert(key);
        } else {
            tombstones.remove(&key);
        }
    }
    Ok(tombstones)
}

/// Appends `+key` (deleted) or `-key` (resurrected) records and syncs them.
fn append_tombstones(path: &Path, keys: &[i64], deleted: bool) -> Result<(), UvError> {
    if keys.is_empty() {
        return Ok(());
    }
    let operation = if deleted { '+' } else { '-' };
    let mut buffer = String::with_capacity(keys.len() * 8);
    for key in keys {
        writeln!(buffer, "{operation}{key}").map_err(|error| {
            UvError::Other(format!("failed to format ANN tombstone record: {error}"))
        })?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(buffer.as_bytes())?;
    file.sync_data()?;
    Ok(())
}

fn parse_space(value: &str) -> Result<Space, UvError> {
    match value {
        "visual" => Ok(Space::Visual),
        "audio" => Ok(Space::Audio),
        "text" => Ok(Space::Text),
        "face" => Ok(Space::Face),
        other => Err(UvError::Other(format!(
            "invalid ANN manifest space: {other:?}"
        ))),
    }
}

/// Keeps path components inside `<library>/ann/` and stable on Windows.
fn sanitize_component(value: &str) -> String {
    let mut sanitized = String::with_capacity(value.len());
    for character in value.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_' | '@') {
            sanitized.push(character);
        } else {
            sanitized.push('_');
        }
    }
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        sanitized = "model".to_owned();
    }
    sanitized.truncate(120);
    sanitized
}

fn lock_read<'a, T>(lock: &'a RwLock<T>, what: &str) -> Result<RwLockReadGuard<'a, T>, UvError> {
    lock.read()
        .map_err(|_| UvError::Other(format!("{what} ANN lock poisoned")))
}

fn lock_write<'a, T>(lock: &'a RwLock<T>, what: &str) -> Result<RwLockWriteGuard<'a, T>, UvError> {
    lock.write()
        .map_err(|_| UvError::Other(format!("{what} ANN lock poisoned")))
}

fn path_str(path: &Path) -> Result<&str, UvError> {
    path.to_str()
        .ok_or_else(|| UvError::Other(format!("ANN path is not valid UTF-8: {}", path.display())))
}

fn validate_vector(key: i64, vector: &[f32], dim: usize) -> Result<(), UvError> {
    if key < 0 {
        return Err(UvError::InvalidInput(format!(
            "ANN key must be non-negative, got {key}"
        )));
    }
    if vector.len() != dim {
        return Err(UvError::InvalidInput(format!(
            "ANN vector dimension {} does not match index dimension {dim}",
            vector.len()
        )));
    }
    validate_finite_unit(vector, "ANN vector")
}

fn validate_query(query: &[f32], dim: usize) -> Result<(), UvError> {
    if query.len() != dim {
        return Err(UvError::InvalidInput(format!(
            "ANN query dimension {} does not match index dimension {dim}",
            query.len()
        )));
    }
    validate_finite_unit(query, "ANN query")
}

fn validate_finite_unit(values: &[f32], what: &str) -> Result<(), UvError> {
    let mut norm_sq = 0.0_f64;
    for &value in values {
        if !value.is_finite() {
            return Err(UvError::InvalidInput(format!(
                "{what} contains a non-finite component"
            )));
        }
        let value = f64::from(value);
        norm_sq += value * value;
    }
    if norm_sq <= 1e-12 {
        return Err(UvError::InvalidInput(format!(
            "{what} has (near) zero norm"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use uv_core::model_ids;

    #[test]
    fn default_config_matches_the_plan() {
        let config = AnnConfig::default();
        assert_eq!(config.m, 32);
        assert_eq!(config.ef_construction, 200);
        assert_eq!(config.ef_search, 64);
        config.validate().unwrap();
    }

    #[test]
    fn config_rejects_degenerate_graphs() {
        assert!(AnnConfig::new(1, 200, 64).validate().is_err());
        assert!(AnnConfig::new(32, 16, 64).validate().is_err());
        assert!(AnnConfig::new(32, 200, 0).validate().is_err());
    }

    #[test]
    fn manifest_round_trips_and_rejects_foreign_namespaces() {
        let namespace = AnnNamespace::new(Space::Visual, model_ids::EMBED_GEMMA2_VISION, 7);
        let manifest = Manifest::new(namespace, 768, AnnConfig::default());
        let parsed = Manifest::parse(&manifest.render()).unwrap();
        assert_eq!(parsed, manifest);
        parsed.validate(namespace).unwrap();

        let other = AnnNamespace::new(Space::Audio, model_ids::EMBED_GEMMA2_AUDIO, 7);
        assert!(parsed.validate(other).is_err());
    }

    #[test]
    fn sanitize_component_is_path_safe() {
        assert_eq!(sanitize_component("a/b\\c:d"), "a_b_c_d");
        assert_eq!(sanitize_component(".."), "model");
        assert_eq!(sanitize_component(""), "model");
        assert_eq!(sanitize_component("é"), "_");
    }

    #[test]
    fn tombstone_log_replays_the_last_operation() {
        let dir = std::env::temp_dir().join(format!("uv_ann_tombstones_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(TOMBSTONE_FILE);

        append_tombstones(&path, &[1, 2, 3], true).unwrap();
        append_tombstones(&path, &[2], false).unwrap();
        let tombstones = read_tombstones(&path).unwrap();
        assert_eq!(tombstones, HashSet::from([1, 3]));

        let _ = fs::remove_dir_all(&dir);
    }
}
