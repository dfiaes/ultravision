//! usearch-backed persistent HNSW implementation of [`super::AnnIndex`].

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};
use uv_core::UvError;

use super::{
    AnnConfig, AnnFallbackReason, AnnHit, AnnIndex, AnnMetadata, AnnNamespace, AnnSearchMode,
    AnnSearchResult, AnnVector, INDEX_FILE, INDEX_TMP_FILE, MANIFEST_FILE, Manifest,
    TOMBSTONE_FILE, append_tombstones, lock_read, lock_write, path_str, read_tombstones,
    validate_query, validate_vector,
};

struct Inner {
    index: Index,
    tombstones: HashSet<i64>,
    dirty: bool,
    ann_enabled: bool,
}

/// Persistent HNSW index for one `(space, model, generation)` namespace.
///
/// The handle is pinned to its generation. Use [`super::AnnStore::open_published`] to read the
/// generation the store currently publishes, and [`super::AnnStore::publish`] to move the
/// pointer after a new generation is fully built.
pub struct HnswAnnIndex {
    namespace: AnnNamespace,
    dir: PathBuf,
    dim: usize,
    config: AnnConfig,
    inner: RwLock<Inner>,
}

impl HnswAnnIndex {
    pub(crate) fn create(
        namespace: AnnNamespace,
        dir: PathBuf,
        dim: usize,
        config: AnnConfig,
    ) -> Result<Self, UvError> {
        namespace.validate()?;
        config.validate()?;
        if dim == 0 {
            return Err(UvError::InvalidInput(
                "ANN index dimension must be greater than zero".to_owned(),
            ));
        }
        fs::create_dir_all(&dir)?;
        Manifest::new(namespace, dim, config).write(&dir.join(MANIFEST_FILE))?;
        fs::write(dir.join(TOMBSTONE_FILE), [])?;

        let index = new_index(dim, config)?;
        save_index(&index, &dir)?;

        Ok(Self {
            namespace,
            dir,
            dim,
            config,
            inner: RwLock::new(Inner {
                index,
                tombstones: HashSet::new(),
                dirty: false,
                ann_enabled: true,
            }),
        })
    }

    pub(crate) fn open(namespace: AnnNamespace, dir: PathBuf) -> Result<Self, UvError> {
        namespace.validate()?;
        let manifest = Manifest::read(&dir.join(MANIFEST_FILE))?;
        manifest.validate(namespace)?;

        let index = Index::restore(path_str(&dir.join(INDEX_FILE))?)
            .map_err(|error| usearch_error("restore", error))?;
        if index.dimensions() != manifest.dim {
            return Err(UvError::Other(format!(
                "ANN payload dimension {} does not match manifest dimension {} for {}",
                index.dimensions(),
                manifest.dim,
                namespace.label()
            )));
        }
        if index.connectivity() != manifest.config.m {
            return Err(UvError::Other(format!(
                "ANN payload connectivity {} does not match manifest M {} for {}",
                index.connectivity(),
                manifest.config.m,
                namespace.label()
            )));
        }
        if index.expansion_search() != manifest.config.ef_search {
            index.change_expansion_search(manifest.config.ef_search);
        }
        if index.expansion_add() != manifest.config.ef_construction {
            index.change_expansion_add(manifest.config.ef_construction);
        }

        let tombstones = read_tombstones(&dir.join(TOMBSTONE_FILE))?;
        let mut repaired = false;
        for key in &tombstones {
            if index.contains(key_to_usearch(*key)) {
                index
                    .remove(key_to_usearch(*key))
                    .map_err(|error| usearch_error("repair delete", error))?;
                repaired = true;
            }
        }

        let index_handle = Self {
            namespace,
            dir,
            dim: manifest.dim,
            config: manifest.config,
            inner: RwLock::new(Inner {
                index,
                tombstones,
                dirty: repaired,
                ann_enabled: true,
            }),
        };
        if repaired {
            index_handle.flush()?;
        }
        Ok(index_handle)
    }

    /// Directory that owns this namespace's payload and tombstones.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Components per vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// HNSW parameters loaded from the manifest.
    pub fn config(&self) -> AnnConfig {
        self.config
    }

    fn validate_items(&self, items: &[AnnVector<'_>]) -> Result<(), UvError> {
        for item in items {
            validate_vector(item.key, item.vector, self.dim)?;
        }
        Ok(())
    }
}

impl AnnIndex for HnswAnnIndex {
    fn namespace(&self) -> AnnNamespace {
        self.namespace
    }

    fn metadata(&self) -> Result<AnnMetadata, UvError> {
        let inner = lock_read(&self.inner, "read")?;
        Ok(AnnMetadata {
            namespace: self.namespace,
            dim: self.dim,
            config: self.config,
            len: inner.index.size(),
            tombstones: inner.tombstones.len(),
            ann_enabled: inner.ann_enabled,
        })
    }

    fn upsert(&self, items: &[AnnVector<'_>]) -> Result<(), UvError> {
        if items.is_empty() {
            return Ok(());
        }
        self.validate_items(items)?;
        let mut inner = lock_write(&self.inner, "write")?;
        ensure_capacity(&mut inner, items.len())?;

        let mut resurrected = Vec::new();
        for item in items {
            let key = key_to_usearch(item.key);
            if inner.index.contains(key) {
                inner
                    .index
                    .remove(key)
                    .map_err(|error| usearch_error("replace", error))?;
            }
            inner
                .index
                .add(key, item.vector)
                .map_err(|error| usearch_error("add", error))?;
            if inner.tombstones.remove(&item.key) {
                resurrected.push(item.key);
            }
        }

        inner.dirty = true;
        save_index(&inner.index, &self.dir)?;
        inner.dirty = false;
        drop(inner);

        // Persist the resurrection only after the vector payload is safely stored. A crash
        // between the two leaves the old tombstone in force, which hides the key rather than
        // exposing a deleted vector.
        append_tombstones(&self.dir.join(TOMBSTONE_FILE), &resurrected, false)
    }

    fn delete(&self, keys: &[i64]) -> Result<(), UvError> {
        if keys.is_empty() {
            return Ok(());
        }
        for key in keys {
            if *key < 0 {
                return Err(UvError::InvalidInput(format!(
                    "ANN key must be non-negative, got {key}"
                )));
            }
        }
        let mut inner = lock_write(&self.inner, "write")?;

        // The log is written first: if the process dies before the graph removal, reopening
        // replays the tombstone and repairs the payload.
        append_tombstones(&self.dir.join(TOMBSTONE_FILE), keys, true)?;
        for key in keys {
            inner.tombstones.insert(*key);
            inner
                .index
                .remove(key_to_usearch(*key))
                .map_err(|error| usearch_error("delete", error))?;
        }

        inner.dirty = true;
        save_index(&inner.index, &self.dir)?;
        inner.dirty = false;
        Ok(())
    }

    fn rebuild(&self, items: &[AnnVector<'_>]) -> Result<(), UvError> {
        self.validate_items(items)?;
        let mut inner = lock_write(&self.inner, "write")?;
        inner
            .index
            .reset()
            .map_err(|error| usearch_error("reset", error))?;
        inner.tombstones.clear();
        ensure_capacity(&mut inner, items.len())?;

        for item in items {
            let key = key_to_usearch(item.key);
            if inner.index.contains(key) {
                inner
                    .index
                    .remove(key)
                    .map_err(|error| usearch_error("rebuild replace", error))?;
            }
            inner
                .index
                .add(key, item.vector)
                .map_err(|error| usearch_error("rebuild add", error))?;
        }

        inner.dirty = true;
        save_index(&inner.index, &self.dir)?;
        inner.dirty = false;
        drop(inner);

        fs::write(self.dir.join(TOMBSTONE_FILE), [])?;
        Ok(())
    }

    fn search(&self, query: &[f32], k: usize) -> Result<AnnSearchResult, UvError> {
        validate_query(query, self.dim)?;
        let generation = self.namespace.generation;
        if k == 0 {
            return Ok(AnnSearchResult {
                hits: Vec::new(),
                mode: AnnSearchMode::Hnsw,
                fallback_reason: None,
                generation,
            });
        }

        let inner = lock_read(&self.inner, "read")?;
        if !inner.ann_enabled {
            let hits = exact_hits(&inner, query, k)?;
            return Ok(exact_result(hits, AnnFallbackReason::Disabled, generation));
        }

        let live = inner.index.size();
        if live == 0 {
            return Ok(AnnSearchResult {
                hits: Vec::new(),
                mode: AnnSearchMode::Hnsw,
                fallback_reason: None,
                generation,
            });
        }

        let expected = k.min(live);
        // Retrieve at least `ef_search` candidates: the graph explored that many, and keeping
        // the full list before truncating to `k` costs nothing extra for the caller.
        let fetch = expected.max(self.config.ef_search).min(live);
        let searched: Result<Vec<AnnHit>, UvError> = if inner.tombstones.is_empty() {
            inner
                .index
                .search(query, fetch)
                .map(|matches| matches_to_hits(matches.keys, matches.distances))
                .map_err(|error| usearch_error("search", error))
        } else {
            let filter_fetch = fetch.saturating_mul(4).clamp(fetch, 256);
            inner
                .index
                .filtered_search(query, filter_fetch, |key| {
                    i64::try_from(key)
                        .map(|key| !inner.tombstones.contains(&key))
                        .unwrap_or(false)
                })
                .map(|matches| matches_to_hits(matches.keys, matches.distances))
                .map_err(|error| usearch_error("filtered search", error))
        };

        let mut hits: Vec<AnnHit> = match searched {
            Ok(hits) => hits,
            Err(error) => {
                let hits = exact_hits(&inner, query, k)?;
                return Ok(AnnSearchResult {
                    hits,
                    mode: AnnSearchMode::ExactFallback,
                    fallback_reason: Some(AnnFallbackReason::Backend {
                        message: error.to_string(),
                    }),
                    generation,
                });
            }
        };

        hits.retain(|hit| !inner.tombstones.contains(&hit.key));
        sort_hits(&mut hits);
        if hits.len() < expected {
            let exact = exact_hits(&inner, query, expected)?;
            return Ok(exact_result(
                exact,
                AnnFallbackReason::IncompleteResults {
                    returned: hits.len(),
                    expected,
                },
                generation,
            ));
        }
        hits.truncate(expected);
        Ok(AnnSearchResult {
            hits,
            mode: AnnSearchMode::Hnsw,
            fallback_reason: None,
            generation,
        })
    }

    fn search_exact(&self, query: &[f32], k: usize) -> Result<Vec<AnnHit>, UvError> {
        validate_query(query, self.dim)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let inner = lock_read(&self.inner, "read")?;
        exact_hits(&inner, query, k)
    }

    fn flush(&self) -> Result<(), UvError> {
        let mut inner = lock_write(&self.inner, "write")?;
        save_index(&inner.index, &self.dir)?;
        inner.dirty = false;
        Ok(())
    }

    fn contains(&self, key: i64) -> Result<bool, UvError> {
        if key < 0 {
            return Ok(false);
        }
        let inner = lock_read(&self.inner, "read")?;
        Ok(inner.index.contains(key_to_usearch(key)))
    }

    fn set_ann_enabled(&self, enabled: bool) -> Result<(), UvError> {
        let mut inner = lock_write(&self.inner, "write")?;
        inner.ann_enabled = enabled;
        Ok(())
    }
}

impl Drop for HnswAnnIndex {
    fn drop(&mut self) {
        let Ok(mut inner) = self.inner.write() else {
            return;
        };
        if inner.dirty {
            match save_index(&inner.index, &self.dir) {
                Ok(()) => inner.dirty = false,
                Err(error) => {
                    tracing::warn!(
                        namespace = %self.namespace.label(),
                        error = %error,
                        "failed to persist ANN index on drop"
                    );
                }
            }
        }
    }
}

fn new_index(dim: usize, config: AnnConfig) -> Result<Index, UvError> {
    let options = IndexOptions {
        dimensions: dim,
        metric: MetricKind::Cos,
        quantization: ScalarKind::F32,
        connectivity: config.m,
        expansion_add: config.ef_construction,
        expansion_search: config.ef_search,
        multi: false,
    };
    Index::new(&options).map_err(|error| usearch_error("create", error))
}

fn ensure_capacity(inner: &mut Inner, extra: usize) -> Result<(), UvError> {
    let needed = inner.index.size().saturating_add(extra);
    if inner.index.capacity() < needed {
        inner
            .index
            .reserve(needed)
            .map_err(|error| usearch_error("reserve", error))?;
    }
    Ok(())
}

fn save_index(index: &Index, dir: &Path) -> Result<(), UvError> {
    let tmp = dir.join(INDEX_TMP_FILE);
    index
        .save(path_str(&tmp)?)
        .map_err(|error| usearch_error("save", error))?;
    {
        let file = std::fs::OpenOptions::new().write(true).open(&tmp)?;
        file.sync_all()?;
    }
    fs::rename(&tmp, dir.join(INDEX_FILE))?;
    Ok(())
}

fn exact_hits(inner: &Inner, query: &[f32], k: usize) -> Result<Vec<AnnHit>, UvError> {
    let live = inner.index.size();
    if live == 0 || k == 0 {
        return Ok(Vec::new());
    }
    let matches = inner
        .index
        .exact_search(query, live)
        .map_err(|error| usearch_error("exact search", error))?;
    let mut hits = matches_to_hits(matches.keys, matches.distances);
    hits.retain(|hit| !inner.tombstones.contains(&hit.key));
    sort_hits(&mut hits);
    hits.truncate(k);
    Ok(hits)
}

fn matches_to_hits(keys: Vec<u64>, distances: Vec<f32>) -> Vec<AnnHit> {
    keys.into_iter()
        .zip(distances)
        .filter_map(|(key, distance)| i64::try_from(key).ok().map(|key| AnnHit { key, distance }))
        .collect()
}

fn sort_hits(hits: &mut [AnnHit]) {
    hits.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.key.cmp(&b.key))
    });
}

fn exact_result(hits: Vec<AnnHit>, reason: AnnFallbackReason, generation: i64) -> AnnSearchResult {
    AnnSearchResult {
        hits,
        mode: AnnSearchMode::ExactFallback,
        fallback_reason: Some(reason),
        generation,
    }
}

fn key_to_usearch(key: i64) -> u64 {
    u64::try_from(key).unwrap_or(0)
}

fn usearch_error(context: &str, error: impl std::fmt::Display) -> UvError {
    UvError::Other(format!("ANN usearch {context}: {error}"))
}
