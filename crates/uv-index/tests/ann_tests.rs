//! UV2-31..34: ANN seam, persistent HNSW, incremental tombstones, reopen and recall gate.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use uv_core::{Space, model_ids};
use uv_index::{
    AnnConfig, AnnFallbackReason, AnnIndex, AnnNamespace, AnnSearchMode, AnnStore, AnnVector,
};

struct TempDir {
    dir: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_ann_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn next_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) | 0x3f80_0000;
    f32::from_bits(bits) - 1.5
}

fn random_unit_vectors(count: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            let mut vector: Vec<f32> = (0..dim).map(|_| next_f32(&mut state)).collect();
            normalize(&mut vector);
            vector
        })
        .collect()
}

/// Deterministic clustered corpus, a closer stand-in for real embedding manifolds than
/// uniform random vectors (which are a near worst case for HNSW at `ef_search = 64`).
fn clustered_vectors(
    count: usize,
    dim: usize,
    centers: &[Vec<f32>],
    noise: f32,
    seed: u64,
) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..count)
        .map(|index| {
            let center = &centers[index % centers.len()];
            debug_assert_eq!(center.len(), dim);
            let mut vector: Vec<f32> = center
                .iter()
                .map(|value| *value + noise * next_f32(&mut state))
                .collect();
            normalize(&mut vector);
            vector
        })
        .collect()
}

fn normalize(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum::<f64>()
        .sqrt();
    for value in vector {
        *value = (*value as f64 / norm) as f32;
    }
}

fn items(vectors: &[Vec<f32>]) -> Vec<AnnVector<'_>> {
    vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| AnnVector::new(i64::try_from(index).unwrap(), vector))
        .collect()
}

fn exact_top_keys(corpus: &[Vec<f32>], query: &[f32], k: usize) -> Vec<i64> {
    let query_norm = query
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum::<f64>()
        .sqrt();
    let mut scored: Vec<(f64, usize)> = corpus
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            let dot = vector
                .iter()
                .zip(query)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum::<f64>();
            let norm = vector
                .iter()
                .map(|value| {
                    let value = f64::from(*value);
                    value * value
                })
                .sum::<f64>()
                .sqrt();
            (dot / (norm * query_norm), index)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(k);
    scored
        .into_iter()
        .map(|(_, index)| i64::try_from(index).unwrap())
        .collect()
}

#[test]
fn recall_at_10_on_10k_deterministic_corpus_meets_gate() {
    const DIM: usize = 64;
    const N: usize = 10_000;
    const QUERIES: usize = 50;
    const K: usize = 10;

    let dir = TempDir::new("recall");
    let store = AnnStore::open(dir.path()).unwrap();
    let namespace = AnnNamespace::new(Space::Visual, model_ids::EMBED_GEMMA2_VISION, 1);
    let index = store.create(namespace, DIM, AnnConfig::default()).unwrap();

    let centers = random_unit_vectors(128, DIM, 0x5eed_1234);
    let corpus = clustered_vectors(N, DIM, &centers, 0.25, 0x1111_2222);
    let insert = items(&corpus);
    index.upsert(&insert).unwrap();
    index.flush().unwrap();
    assert_eq!(index.metadata().unwrap().len, N);

    let queries = clustered_vectors(QUERIES, DIM, &centers, 0.25, 0x3333_4444);
    let mut matches = 0_usize;
    for query in &queries {
        let result = index.search(query, K).unwrap();
        assert_eq!(result.mode, AnnSearchMode::Hnsw);
        let got: HashSet<i64> = result.hits.iter().map(|hit| hit.key).collect();
        let expected = exact_top_keys(&corpus, query, K);
        matches += expected.iter().filter(|key| got.contains(key)).count();
    }

    let recall = matches as f64 / (QUERIES * K) as f64;
    eprintln!("ANN recall@{K} = {recall:.4} over {N} deterministic {DIM}d vectors");
    assert!(
        recall >= 0.98,
        "ANN recall@{K} = {recall:.4}, expected >= 0.98"
    );
}

#[test]
fn persistent_namespace_reopens_without_loss_and_survives_10k_deletes() {
    const DIM: usize = 32;
    const N: usize = 10_000;

    let dir = TempDir::new("persistence");
    let store = AnnStore::open(dir.path()).unwrap();
    let namespace = AnnNamespace::new(Space::Visual, model_ids::EMBED_GEMMA2_VISION, 1);
    let index = store.create(namespace, DIM, AnnConfig::default()).unwrap();

    let corpus = random_unit_vectors(N, DIM, 0x1234_5678);
    let insert = items(&corpus);
    index.upsert(&insert).unwrap();
    assert_eq!(index.metadata().unwrap().len, N);
    assert_eq!(index.search(&corpus[42], 1).unwrap().hits[0].key, 42);
    drop(index);

    let reopened = store.open_generation(namespace).unwrap();
    let metadata = reopened.metadata().unwrap();
    assert_eq!(metadata.len, N);
    assert_eq!(metadata.tombstones, 0);
    assert_eq!(reopened.search(&corpus[42], 1).unwrap().hits[0].key, 42);

    let all_keys: Vec<i64> = (0..N).map(|index| i64::try_from(index).unwrap()).collect();
    for chunk in all_keys.chunks(1_000) {
        reopened.delete(chunk).unwrap();
    }

    let metadata = reopened.metadata().unwrap();
    assert_eq!(metadata.len, 0);
    assert_eq!(metadata.tombstones, N);
    assert!(reopened.search(&corpus[0], 10).unwrap().hits.is_empty());
    assert!(reopened.search_exact(&corpus[0], 10).unwrap().is_empty());
    assert!(!reopened.contains(0).unwrap());
    drop(reopened);

    let reopened = store.open_generation(namespace).unwrap();
    let metadata = reopened.metadata().unwrap();
    assert_eq!(metadata.len, 0);
    assert_eq!(metadata.tombstones, N);
    assert!(reopened.search(&corpus[0], 10).unwrap().hits.is_empty());

    let replacement = [AnnVector::new(0, &corpus[0])];
    reopened.upsert(&replacement).unwrap();
    let metadata = reopened.metadata().unwrap();
    assert_eq!(metadata.len, 1);
    assert_eq!(metadata.tombstones, N - 1);
    assert!(reopened.contains(0).unwrap());
    assert_eq!(reopened.search(&corpus[0], 1).unwrap().hits[0].key, 0);
}

#[test]
fn exact_fallback_is_explicit_and_matches_bruteforce() {
    const DIM: usize = 16;
    const N: usize = 256;

    let dir = TempDir::new("fallback");
    let store = AnnStore::open(dir.path()).unwrap();
    let namespace = AnnNamespace::new(Space::Text, model_ids::EMBED_GEMMA2_TEXT, 1);
    let index = store.create(namespace, DIM, AnnConfig::default()).unwrap();
    let corpus = random_unit_vectors(N, DIM, 0xfeed_face);
    index.upsert(&items(&corpus)).unwrap();

    let query = &corpus[7];
    let approximate = index.search(query, 10).unwrap();
    assert_eq!(approximate.mode, AnnSearchMode::Hnsw);
    assert_eq!(approximate.hits[0].key, 7);

    index.set_ann_enabled(false).unwrap();
    let fallback = index.search(query, 10).unwrap();
    assert_eq!(fallback.mode, AnnSearchMode::ExactFallback);
    assert!(fallback.is_exact_fallback());
    assert_eq!(fallback.fallback_reason, Some(AnnFallbackReason::Disabled));

    let exact = index.search_exact(query, 10).unwrap();
    assert_eq!(fallback.hits, exact);
    let got: Vec<i64> = fallback.hits.iter().map(|hit| hit.key).collect();
    assert_eq!(got, exact_top_keys(&corpus, query, 10));

    index.set_ann_enabled(true).unwrap();
    assert_eq!(index.search(query, 10).unwrap().mode, AnnSearchMode::Hnsw);
}

#[test]
fn published_generation_gates_search_and_old_handles_stay_pinned() {
    let dir = TempDir::new("generations");
    let store = AnnStore::open(dir.path()).unwrap();
    let space = Space::Visual;
    let model = model_ids::EMBED_GEMMA2_VISION;

    assert!(store.open_published(space, model).unwrap().is_none());

    let first = AnnNamespace::new(space, model, 1);
    let index_one = store.create(first, 4, AnnConfig::default()).unwrap();
    let one = [vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    index_one.upsert(&items(&one)).unwrap();
    store.publish(first).unwrap();

    assert_eq!(store.published_generation(space, model).unwrap(), Some(1));
    let published = store.open_published(space, model).unwrap().unwrap();
    assert_eq!(published.namespace().generation, 1);
    assert_eq!(published.metadata().unwrap().len, 2);
    assert_eq!(
        published
            .search(&[1.0, 0.0, 0.0, 0.0], 1)
            .unwrap()
            .generation,
        1
    );

    // Recreating the published generation would replace live data.
    assert!(store.create(first, 4, AnnConfig::default()).is_err());

    let second = AnnNamespace::new(space, model, 2);
    let index_two = store.create(second, 4, AnnConfig::default()).unwrap();
    let two = [vec![0.0, 0.0, 1.0, 0.0]];
    index_two.upsert(&items(&two)).unwrap();

    // A built but unpublished generation is never served.
    let still_first = store.open_published(space, model).unwrap().unwrap();
    assert_eq!(still_first.namespace().generation, 1);
    assert_eq!(still_first.metadata().unwrap().len, 2);

    store.publish(second).unwrap();
    let current = store.open_published(space, model).unwrap().unwrap();
    assert_eq!(current.namespace().generation, 2);
    assert_eq!(current.metadata().unwrap().len, 1);
    assert_eq!(
        current.search(&[0.0, 0.0, 1.0, 0.0], 1).unwrap().hits[0].key,
        0
    );

    // Existing handles are pinned to their generation; reopening observes publication.
    assert_eq!(index_one.namespace().generation, 1);
    assert_eq!(index_one.metadata().unwrap().len, 2);
}

#[test]
fn tombstones_hide_deleted_keys_and_upsert_resurrects_them() {
    const DIM: usize = 8;
    const N: usize = 100;

    let dir = TempDir::new("tombstones");
    let store = AnnStore::open(dir.path()).unwrap();
    let namespace = AnnNamespace::new(Space::Audio, model_ids::EMBED_GEMMA2_AUDIO, 3);
    let index = store.create(namespace, DIM, AnnConfig::default()).unwrap();
    let corpus = random_unit_vectors(N, DIM, 0x0dd_ba11);
    index.upsert(&items(&corpus)).unwrap();

    let deleted: Vec<i64> = (0..N)
        .step_by(2)
        .map(|key| i64::try_from(key).unwrap())
        .collect();
    index.delete(&deleted).unwrap();

    let metadata = index.metadata().unwrap();
    assert_eq!(metadata.len, 50);
    assert_eq!(metadata.tombstones, 50);
    for key in &deleted {
        let query = &corpus[usize::try_from(*key).unwrap()];
        let result = index.search(query, 10).unwrap();
        assert!(
            result.hits.iter().all(|hit| hit.key != *key),
            "deleted key {key} must be excluded"
        );
        assert!(!index.contains(*key).unwrap());
    }

    let mut replacement = vec![0.0_f32; DIM];
    replacement[0] = 1.0;
    index
        .upsert(&[AnnVector::new(deleted[0], &replacement)])
        .unwrap();
    let metadata = index.metadata().unwrap();
    assert_eq!(metadata.tombstones, 49);
    assert!(index.contains(deleted[0]).unwrap());
    let hit = index.search(&replacement, 1).unwrap();
    assert_eq!(hit.hits[0].key, deleted[0]);
    assert!(hit.hits[0].distance < 1e-4);

    drop(index);
    let reopened = store.open_generation(namespace).unwrap();
    assert_eq!(reopened.metadata().unwrap().tombstones, 49);
    assert!(reopened.contains(deleted[0]).unwrap());
    assert!(!reopened.contains(deleted[1]).unwrap());
}

#[test]
fn rebuild_replaces_content_and_clears_tombstones() {
    const DIM: usize = 12;
    const N: usize = 20;

    let dir = TempDir::new("rebuild");
    let store = AnnStore::open(dir.path()).unwrap();
    let namespace = AnnNamespace::new(Space::Face, model_ids::FACE_ARCFACE_R100, 4);
    let index = store.create(namespace, DIM, AnnConfig::default()).unwrap();
    let corpus = random_unit_vectors(N, DIM, 0xabcd_0001);
    index.upsert(&items(&corpus)).unwrap();

    let deleted: Vec<i64> = (0..10).map(i64::from).collect();
    index.delete(&deleted).unwrap();
    assert_eq!(index.metadata().unwrap().tombstones, 10);

    let fresh = random_unit_vectors(3, DIM, 0xabcd_0002);
    index.rebuild(&items(&fresh)).unwrap();
    let metadata = index.metadata().unwrap();
    assert_eq!(metadata.len, 3);
    assert_eq!(metadata.tombstones, 0);

    drop(index);
    let reopened = store.open_generation(namespace).unwrap();
    let metadata = reopened.metadata().unwrap();
    assert_eq!(metadata.len, 3);
    assert_eq!(metadata.tombstones, 0);
    assert!(reopened.contains(0).unwrap());
    assert!(reopened.contains(2).unwrap());
    assert!(!reopened.contains(10).unwrap());
}

#[test]
fn namespace_paths_are_scoped_by_space_model_and_generation() {
    let dir = TempDir::new("layout");
    let store = AnnStore::open(dir.path()).unwrap();
    let namespace = AnnNamespace::new(Space::Visual, model_ids::EMBED_GEMMA2_VISION, 9);
    let expected = dir
        .path()
        .join("ann")
        .join("visual")
        .join("embed.embeddinggemma2.vision@1.0@fp16")
        .join("g9");
    assert_eq!(store.namespace_dir(namespace), expected);
    assert_eq!(
        store.publication_path(Space::Visual, model_ids::EMBED_GEMMA2_VISION),
        dir.path()
            .join("ann")
            .join("visual")
            .join("embed.embeddinggemma2.vision@1.0@fp16")
            .join("published")
    );
}
