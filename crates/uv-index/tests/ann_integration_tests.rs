//! UV2-31..34: opt-in ANN integration with `SqliteVecIndex`.
//!
//! Every test uses a real SQLite file (except the in-memory case), a deterministic clustered
//! corpus, and no wall-clock sleeps or timing assertions.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::Connection;
use uv_core::{
    AssetFilter, AssetKind, KnnQuery, RefKind, Space, VectorIndex, VectorItem, i8_slice_to_bytes,
    model_ids,
};
use uv_index::{
    ANN_KEYS_FILE, ANN_SYNC_FILE, AnnBuildStatus, AnnIndex, AnnNamespace, AnnStore, AnnSyncStatus,
    SqliteVecIndex,
};

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_ann_integration_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn db_path(&self) -> PathBuf {
        self.dir.join("library.db")
    }

    fn root(&self) -> &std::path::Path {
        &self.dir
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn seed_assets(conn: &Connection, count: usize) -> Vec<i64> {
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .expect("seed volume");
    let mut ids = Vec::with_capacity(count);
    for id in 1..=count as i64 {
        conn.execute(
            "INSERT INTO assets
               (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
                created_at, updated_at)
             VALUES (?1, 'v1', ?2, ?2, ?3, 1024, 1000, 'ready', 1000, 1000)",
            rusqlite::params![
                id,
                format!("asset-{id}.jpg"),
                if id % 2 == 0 { "video" } else { "photo" }
            ],
        )
        .expect("seed asset");
        ids.push(id);
    }
    ids
}

fn next_unit(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) | 0x3f80_0000;
    f32::from_bits(bits) - 1.5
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

/// Deterministic, well-separated clusters: exact and HNSW agree on the top-k set.
fn clustered(count: usize, dim: usize, clusters: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| {
            let mut center: Vec<f32> = (0..dim).map(|_| next_unit(&mut state)).collect();
            normalize(&mut center);
            center
        })
        .collect();
    (0..count)
        .map(|index| {
            let center = &centers[index % clusters];
            let mut vector: Vec<f32> = center
                .iter()
                .map(|value| *value + 0.08 * next_unit(&mut state))
                .collect();
            normalize(&mut vector);
            vector
        })
        .collect()
}

/// The `i8[dim]` layout stored in `vec_<space>.embedding` and produced by `embed_query`.
fn quantized(values: &[f32]) -> Vec<u8> {
    i8_slice_to_bytes(
        &values
            .iter()
            .map(|value| (value * 127.0).round().clamp(-127.0, 127.0) as i8)
            .collect::<Vec<_>>(),
    )
}

fn item(space: Space, model: uv_core::ModelId, asset: i64, values: &[f32]) -> VectorItem {
    VectorItem {
        space,
        model,
        dim: values.len(),
        data: quantized(values),
        ref_kind: RefKind::Photo,
        ref_id: Some(asset),
        asset,
        scene: None,
        frame: None,
        ts_ms: None,
    }
}

fn knn(
    index: &SqliteVecIndex,
    space: Space,
    model: uv_core::ModelId,
    values: &[f32],
    k: usize,
    filter: Option<&AssetFilter>,
) -> Vec<i64> {
    let bytes = quantized(values);
    index
        .knn(&KnnQuery {
            space,
            model,
            vector: &bytes,
            dim: values.len(),
            k,
            filter,
        })
        .expect("knn")
        .into_iter()
        .map(|neighbor| neighbor.vec_rowid)
        .collect()
}

fn knn_exact(
    index: &SqliteVecIndex,
    space: Space,
    model: uv_core::ModelId,
    values: &[f32],
    k: usize,
    filter: Option<&AssetFilter>,
) -> Vec<i64> {
    index.set_ann_enabled(false);
    let hits = knn(index, space, model, values, k, filter);
    index.set_ann_enabled(true);
    hits
}

fn as_set(values: &[i64]) -> HashSet<i64> {
    values.iter().copied().collect()
}

#[test]
fn ann_matches_exact_on_a_clustered_multi_space_corpus() {
    const DIM: usize = 24;
    const N: usize = 500;
    const K: usize = 10;
    const QUERIES: usize = 16;

    let tmp = TempDbDir::new("recall");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();

    let visual_model = model_ids::EMBED_GEMMA2_VISION;
    let text_model = model_ids::EMBED_GEMMA2_TEXT;
    let visual = clustered(N, DIM, 8, 0x1111_2222);
    let text = clustered(N, DIM, 8, 0x3333_4444);

    let mut items = Vec::with_capacity(2 * N);
    for (offset, values) in visual.iter().enumerate() {
        items.push(item(Space::Visual, visual_model, offset as i64 + 1, values));
    }
    for (offset, values) in text.iter().enumerate() {
        items.push(item(Space::Text, text_model, offset as i64 + 1, values));
    }
    index.upsert(&items).unwrap();

    let visual_report = index
        .rebuild_ann_index(Space::Visual, visual_model)
        .unwrap();
    assert_eq!(visual_report.status, AnnBuildStatus::Published);
    assert_eq!(visual_report.generation, Some(1));
    assert_eq!(visual_report.dim, DIM);
    assert_eq!(visual_report.vectors, N);
    assert_eq!(visual_report.skipped, 0);
    assert!(visual_report.is_published());

    let text_report = index.rebuild_ann_index(Space::Text, text_model).unwrap();
    assert_eq!(text_report.status, AnnBuildStatus::Published);
    assert_eq!(text_report.vectors, N);
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, visual_model)
            .unwrap(),
        Some(1)
    );
    assert_eq!(
        index
            .ann_published_generation(Space::Text, text_model)
            .unwrap(),
        Some(1)
    );

    // The exact path is the default and is unaffected by an existing publication.
    assert!(!index.ann_enabled());

    let expect_served = |index: &SqliteVecIndex, space, model, corpus: &[Vec<f32>]| {
        index.set_ann_enabled(true);
        index.reset_ann_query_stats();
        let mut matches = 0_usize;
        for query_index in (0..QUERIES).map(|q| (q * 37) % N) {
            let values = &corpus[query_index];
            let exact = knn_exact(index, space, model, values, K, None);
            let approximate = knn(index, space, model, values, K, None);
            assert_eq!(
                as_set(&approximate),
                as_set(&exact),
                "{space:?} query {query_index}: ANN and exact top-{K} must be the same rows"
            );
            matches += exact.iter().filter(|row| approximate.contains(row)).count();
        }
        assert_eq!(
            index.ann_query_stats().served,
            QUERIES as u64,
            "every clustered query must be served by HNSW"
        );
        let recall = matches as f64 / (QUERIES * K) as f64;
        assert!(recall >= 0.98, "recall@{K} = {recall}");
    };

    expect_served(&index, Space::Visual, visual_model, &visual);
    expect_served(&index, Space::Text, text_model, &text);

    // AssetFilter is applied after the ANN candidate over-fetch; only photos may survive.
    let filter = AssetFilter {
        kinds: Some(vec![AssetKind::Photo]),
        ..Default::default()
    };
    let skip_even = &visual[4];
    index.reset_ann_query_stats();
    let exact = knn_exact(
        &index,
        Space::Visual,
        visual_model,
        skip_even,
        K,
        Some(&filter),
    );
    let approximate = knn(
        &index,
        Space::Visual,
        visual_model,
        skip_even,
        K,
        Some(&filter),
    );
    assert_eq!(as_set(&approximate), as_set(&exact));
    assert_eq!(approximate.len(), K);
    assert!(index.ann_query_stats().served >= 1);

    // Filters that exclude every vector still answer with an empty list, from ANN or exact.
    let none = AssetFilter {
        kinds: Some(vec![AssetKind::Photo]),
        min_rating: Some(5),
        ..Default::default()
    };
    index.reset_ann_query_stats();
    let exact = knn_exact(
        &index,
        Space::Visual,
        visual_model,
        skip_even,
        K,
        Some(&none),
    );
    let approximate = knn(
        &index,
        Space::Visual,
        visual_model,
        skip_even,
        K,
        Some(&none),
    );
    assert!(exact.is_empty());
    assert!(approximate.is_empty());
}

#[test]
fn ann_survives_reopen_and_a_new_generation_forces_rebuild() {
    const DIM: usize = 16;
    const N: usize = 200;
    const K: usize = 8;

    let tmp = TempDbDir::new("reopen");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let first = clustered(N, DIM, 6, 0xaaaa_0001);
    let items: Vec<VectorItem> = first
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&items).unwrap();
    let report = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(report.status, AnnBuildStatus::Published);

    let first_query = &first[11];
    let exact_first = knn_exact(&index, Space::Visual, model, first_query, K, None);
    index.reset_ann_query_stats();
    let served_first = knn(&index, Space::Visual, model, first_query, K, None);
    assert_eq!(as_set(&served_first), as_set(&exact_first));
    assert!(index.ann_query_stats().served >= 1);

    // Reopening the database reuses the persisted ANN generation.
    drop(index);
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(1)
    );
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let reopened = knn(&index, Space::Visual, model, first_query, K, None);
    assert_eq!(as_set(&reopened), as_set(&exact_first));
    assert_eq!(index.ann_query_stats().served, 1);

    // Publish a different SQLite generation: the old ANN publication is now stale.
    let builder = index.start_build(None).unwrap();
    let generation_two = builder.generation();
    assert!(generation_two > 1);
    let second = clustered(N, DIM, 6, 0xbbbb_0002);
    let items: Vec<VectorItem> = second
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    builder.upsert(&items).unwrap();
    builder.publish().unwrap();

    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(1),
        "publishing a SQLite generation does not move the ANN pointer"
    );
    let second_query = &second[11];
    let exact_second = knn_exact(&index, Space::Visual, model, second_query, K, None);
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let stale_answer = knn(&index, Space::Visual, model, second_query, K, None);
    assert_eq!(
        as_set(&stale_answer),
        as_set(&exact_second),
        "generation mismatch must fall back to the exact generation-2 scan"
    );
    assert!(index.ann_query_stats().generation_mismatch >= 1);
    assert_eq!(index.ann_query_stats().served, 0);

    let rebuilt = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(rebuilt.status, AnnBuildStatus::Published);
    assert_eq!(rebuilt.generation, Some(generation_two));
    assert_eq!(rebuilt.vectors, N);
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(generation_two)
    );

    index.reset_ann_query_stats();
    let fresh = knn(&index, Space::Visual, model, second_query, K, None);
    assert_eq!(as_set(&fresh), as_set(&exact_second));
    assert_eq!(index.ann_query_stats().served, 1);
    assert_eq!(index.ann_query_stats().generation_mismatch, 0);
}

#[test]
fn deleted_vectors_are_never_returned_by_the_ann_path() {
    const DIM: usize = 12;
    const N: usize = 100;
    const K: usize = 10;

    let tmp = TempDbDir::new("tombstone");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let corpus = clustered(N, DIM, 5, 0xcccc_0003);
    let items: Vec<VectorItem> = corpus
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&items).unwrap();
    assert_eq!(
        index
            .rebuild_ann_index(Space::Visual, model)
            .unwrap()
            .status,
        AnnBuildStatus::Published
    );

    let query = &corpus[0];
    // The first visual row belongs to asset 1; deleting it changes the live corpus.
    index.delete_asset(1).unwrap();
    let sync = index.ann_sync_stats();
    assert!(
        sync.applied >= 1 && sync.deleted >= 1,
        "delete_asset must apply the delta to the published ANN: {sync:?}"
    );
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let fresh = knn(&index, Space::Visual, model, query, K, None);
    assert!(
        !fresh.contains(&1),
        "deleted vec_rowid must never be returned"
    );
    assert!(
        index.ann_query_stats().served >= 1,
        "the incrementally updated ANN must answer without a rebuild"
    );
    assert_eq!(index.ann_query_stats().corpus_mismatch, 0);

    // Replaying from a lost watermark is idempotent: the live key set and the ANN already
    // agree, so no vector is inserted twice.
    let store = AnnStore::open(tmp.root()).unwrap();
    let namespace = AnnNamespace::new(Space::Visual, model, 1);
    let before = index
        .with_conn(|conn| {
            conn.query_row(
                "SELECT COUNT(*) FROM vec_map WHERE space = 'visual' AND generation = 1",
                [],
                |row| row.get::<_, i64>(0),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    std::fs::remove_file(store.namespace_dir(namespace).join(ANN_SYNC_FILE)).unwrap();
    let replay = index.sync_ann_delta(Space::Visual, model).unwrap();
    assert_eq!(replay.status, AnnSyncStatus::UpToDate);
    assert_eq!(replay.upserted, 0);
    assert_eq!(replay.deleted, 0);
    let after = index
        .with_conn(|conn| {
            conn.query_row(
                "SELECT COUNT(*) FROM vec_map WHERE space = 'visual' AND generation = 1",
                [],
                |row| row.get::<_, i64>(0),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    assert_eq!(before, after);
    index.reset_ann_query_stats();
    let replayed = knn(&index, Space::Visual, model, query, K, None);
    assert!(!replayed.contains(&1));
    assert_eq!(index.ann_query_stats().served, 1);

    // Rebuild the namespace from the current (post-delete) published generation.
    store.discard(namespace).unwrap();
    let report = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(report.status, AnnBuildStatus::Published);
    assert_eq!(report.vectors, N - 1);

    index.reset_ann_query_stats();
    let rebuilt = knn(&index, Space::Visual, model, query, K, None);
    assert!(
        !rebuilt.contains(&1),
        "a rebuilt ANN must not resurrect a tombstone"
    );
    assert!(index.ann_query_stats().served >= 1);
}

#[test]
fn in_memory_index_reports_ann_unavailable_and_keeps_exact_search() {
    const DIM: usize = 8;
    const N: usize = 20;

    let index = SqliteVecIndex::in_memory().unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let corpus = clustered(N, DIM, 4, 0xdddd_0004);
    let items: Vec<VectorItem> = corpus
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&items).unwrap();

    assert!(index.ann_library_root().is_none());
    index.set_ann_enabled(true);
    let report = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(report.status, AnnBuildStatus::SkippedNoLibraryRoot);
    assert_eq!(report.generation, None);
    assert_eq!(report.vectors, 0);
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        None
    );

    index.reset_ann_query_stats();
    let hits = knn(&index, Space::Visual, model, &corpus[3], 5, None);
    assert_eq!(hits.len(), 5, "the exact path must still answer");
    assert_eq!(hits[0], 4, "clustered self-match at vec_rowid 4");
    let stats = index.ann_query_stats();
    assert_eq!(stats.queries, 1);
    assert_eq!(stats.no_library_root, 1);
    assert_eq!(stats.served, 0);
}

#[test]
fn failed_rebuild_keeps_the_previous_ann_generation_published() {
    const DIM: usize = 10;
    const N: usize = 60;
    const K: usize = 6;

    let tmp = TempDbDir::new("failed_build");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let first = clustered(N, DIM, 4, 0xeeee_0005);
    let items: Vec<VectorItem> = first
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&items).unwrap();
    assert_eq!(
        index
            .rebuild_ann_index(Space::Visual, model)
            .unwrap()
            .status,
        AnnBuildStatus::Published
    );

    // A second SQLite generation is published; its ANN build will fail on purpose.
    let builder = index.start_build(None).unwrap();
    let generation_two = builder.generation();
    let second = clustered(N, DIM, 4, 0xffff_0006);
    let items: Vec<VectorItem> = second
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    builder.upsert(&items).unwrap();
    builder.publish().unwrap();

    let store = AnnStore::open(tmp.root()).unwrap();
    let blocked_dir = store.namespace_dir(AnnNamespace::new(Space::Visual, model, generation_two));
    std::fs::create_dir_all(blocked_dir.parent().unwrap()).unwrap();
    std::fs::write(&blocked_dir, b"blocked").unwrap();
    assert!(
        index.rebuild_ann_index(Space::Visual, model).is_err(),
        "a namespace path that is not a directory must fail the build"
    );

    // The previous publication is untouched and still points at generation 1.
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(1)
    );
    assert!(
        store
            .namespace_dir(AnnNamespace::new(Space::Visual, model, 1))
            .is_dir(),
        "the previous generation directory must survive a failed rebuild"
    );

    // Search remains correct: the stale ANN generation is bypassed for the exact generation 2.
    let query = &second[7];
    let exact = knn_exact(&index, Space::Visual, model, query, K, None);
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let fallback = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&fallback), as_set(&exact));
    assert!(index.ann_query_stats().generation_mismatch >= 1);

    // Removing the obstruction lets the same call publish generation 2.
    std::fs::remove_file(&blocked_dir).unwrap();
    let recovered = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(recovered.status, AnnBuildStatus::Published);
    assert_eq!(recovered.generation, Some(generation_two));
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(generation_two)
    );

    index.reset_ann_query_stats();
    let served = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&served), as_set(&exact));
    assert_eq!(index.ann_query_stats().served, 1);
}

#[test]
fn full_blob_longer_than_the_element_dim_builds_at_the_full_dimension() {
    const ELEMENT_DIM: usize = 32;
    const FULL_DIM: usize = 96;
    const N: usize = 80;
    const K: usize = 8;

    let tmp = TempDbDir::new("full_blob_dim");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();

    let model = model_ids::EMBED_GEMMA2_VISION;
    let full = clustered(N, FULL_DIM, 6, 0xabab_1234);
    let paired: Vec<(VectorItem, Option<Vec<f32>>)> = full
        .iter()
        .enumerate()
        .map(|(offset, values)| {
            let element = values[..ELEMENT_DIM].to_vec();
            (
                item(Space::Visual, model, offset as i64 + 1, &element),
                Some(values.clone()),
            )
        })
        .collect();
    let refs: Vec<(&VectorItem, Option<&[f32]>)> = paired
        .iter()
        .map(|(item, full)| (item, full.as_deref()))
        .collect();
    index.upsert_with_full_blobs(&refs).unwrap();

    // The stored Matryoshka element is shorter than the f16 full blob, exactly like the real
    // library (vec_map.dim = 256, full blob = 768). The ANN MUST follow the full dimension.
    let report = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(report.status, AnnBuildStatus::Published);
    assert_eq!(report.dim, FULL_DIM);
    assert_eq!(report.vectors, N);
    assert_eq!(report.skipped, 0);

    let mut query_bytes = full[5].clone();
    normalize(&mut query_bytes);
    let element_query = quantized(&query_bytes[..ELEMENT_DIM]);
    let query = KnnQuery {
        space: Space::Visual,
        model,
        vector: &element_query,
        dim: ELEMENT_DIM,
        k: K,
        filter: None,
    };
    index.set_ann_enabled(false);
    let exact: Vec<i64> = index
        .knn_with_full_query(&query, Some(&query_bytes))
        .unwrap()
        .into_iter()
        .map(|neighbor| neighbor.vec_rowid)
        .collect();
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let ann: Vec<i64> = index
        .knn_with_full_query(&query, Some(&query_bytes))
        .unwrap()
        .into_iter()
        .map(|neighbor| neighbor.vec_rowid)
        .collect();

    assert_eq!(as_set(&ann), as_set(&exact));
    assert_eq!(ann[0], exact[0], "the self vector must rank first");
    let stats = index.ann_query_stats();
    assert_eq!(stats.served, 1, "full-blob corpus must be served by ANN");
    assert_eq!(stats.fallbacks(), 0);
}

#[test]
fn incremental_upsert_is_served_without_rebuild() {
    const DIM: usize = 12;
    const N: usize = 120;
    const K: usize = 8;

    let tmp = TempDbDir::new("incremental_upsert");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N + 1);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let corpus = clustered(N + 1, DIM, 6, 0x5151_0001);

    let initial: Vec<VectorItem> = corpus[..N]
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&initial).unwrap();
    let report = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(report.status, AnnBuildStatus::Published);
    assert_eq!(report.generation, Some(1));

    let new_item = item(Space::Visual, model, N as i64 + 1, &corpus[N]);
    let rowids = index.upsert_with_full_blobs(&[(&new_item, None)]).unwrap();
    assert_eq!(rowids.len(), 1);
    let new_key = rowids[0];

    let sync = index.ann_sync_stats();
    assert!(
        sync.applied >= 1 && sync.upserted >= 1,
        "the post-commit hook must apply the delta: {sync:?}"
    );
    assert_eq!(
        index.published_generation().unwrap(),
        1,
        "the delta must not create a SQLite generation"
    );
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(1),
        "the delta must not rebuild or republish the ANN namespace"
    );

    let query = &corpus[N];
    let exact = knn_exact(&index, Space::Visual, model, query, K, None);
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let ann = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&ann), as_set(&exact));
    assert!(
        ann.contains(&new_key),
        "the newly ingested vector must be reachable through ANN"
    );
    let stats = index.ann_query_stats();
    assert_eq!(stats.served, 1);
    assert_eq!(stats.fallbacks(), 0);
}

#[test]
fn replaying_a_lost_watermark_does_not_duplicate_vectors() {
    const DIM: usize = 10;
    const N: usize = 80;

    let tmp = TempDbDir::new("watermark_replay");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N + 1);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let corpus = clustered(N + 1, DIM, 5, 0x5252_0002);
    let initial: Vec<VectorItem> = corpus[..N]
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&initial).unwrap();
    assert_eq!(
        index
            .rebuild_ann_index(Space::Visual, model)
            .unwrap()
            .status,
        AnnBuildStatus::Published
    );
    let extra = item(Space::Visual, model, N as i64 + 1, &corpus[N]);
    index.upsert_with_full_blobs(&[(&extra, None)]).unwrap();

    let store = AnnStore::open(tmp.root()).unwrap();
    let namespace = AnnNamespace::new(Space::Visual, model, 1);
    let before = store
        .open_generation(namespace)
        .unwrap()
        .metadata()
        .unwrap()
        .len;
    assert_eq!(before, N + 1);
    let watermark = index
        .ann_sync_watermark(Space::Visual, model)
        .unwrap()
        .expect("watermark after a successful sync");
    assert_eq!(watermark.generation, 1);
    assert_eq!(watermark.members, N + 1);

    // Simulate a crash that lost the watermark file after the payload was already updated.
    std::fs::remove_file(store.namespace_dir(namespace).join(ANN_SYNC_FILE)).unwrap();
    let replay = index.sync_ann_delta(Space::Visual, model).unwrap();
    assert_eq!(replay.status, AnnSyncStatus::UpToDate);
    assert_eq!(replay.upserted, 0);
    assert_eq!(replay.deleted, 0);
    assert_eq!(replay.watermark.map(|w| w.members), Some(N + 1));
    let after = store
        .open_generation(namespace)
        .unwrap()
        .metadata()
        .unwrap()
        .len;
    assert_eq!(after, before, "replay must not insert a duplicate vector");

    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let hits = knn(&index, Space::Visual, model, &corpus[N], 8, None);
    assert!(!hits.is_empty());
    assert_eq!(index.ann_query_stats().served, 1);
}

#[test]
fn failed_delta_sync_preserves_the_generation_and_forces_exact_fallback() {
    const DIM: usize = 10;
    const N: usize = 60;
    const K: usize = 6;

    let tmp = TempDbDir::new("failed_delta");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N + 1);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let corpus = clustered(N + 1, DIM, 5, 0x5353_0003);
    let initial: Vec<VectorItem> = corpus[..N]
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&initial).unwrap();
    assert_eq!(
        index
            .rebuild_ann_index(Space::Visual, model)
            .unwrap()
            .status,
        AnnBuildStatus::Published
    );

    let store = AnnStore::open(tmp.root()).unwrap();
    let namespace = AnnNamespace::new(Space::Visual, model, 1);
    let keys_path = store.namespace_dir(namespace).join(ANN_KEYS_FILE);
    std::fs::remove_file(&keys_path).unwrap();
    std::fs::create_dir(&keys_path).unwrap();

    let new_item = item(Space::Visual, model, N as i64 + 1, &corpus[N]);
    index.upsert_with_full_blobs(&[(&new_item, None)]).unwrap();

    let sync = index.ann_sync_stats();
    assert!(
        sync.failed >= 1,
        "the forced failure must be counted: {sync:?}"
    );
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model)
            .unwrap(),
        Some(1),
        "a failed sync must not move the publication pointer"
    );
    assert!(
        store.namespace_dir(namespace).is_dir(),
        "a failed sync must not discard the generation"
    );

    let query = &corpus[N];
    let exact = knn_exact(&index, Space::Visual, model, query, K, None);
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let fallback = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&fallback), as_set(&exact));
    let query_stats = index.ann_query_stats();
    assert_eq!(query_stats.served, 0);
    assert!(query_stats.sync_failed >= 1);

    // Removing the obstruction lets the same idempotent delta complete and re-enable ANN.
    std::fs::remove_dir_all(&keys_path).unwrap();
    let recovered = index.sync_ann_delta(Space::Visual, model).unwrap();
    assert_eq!(recovered.status, AnnSyncStatus::Applied);
    assert_eq!(recovered.watermark.map(|w| w.members), Some(N + 1));

    index.reset_ann_query_stats();
    let served = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&served), as_set(&exact));
    assert_eq!(index.ann_query_stats().served, 1);
    assert_eq!(index.ann_query_stats().sync_failed, 0);
    let metadata = store
        .open_generation(namespace)
        .unwrap()
        .metadata()
        .unwrap();
    assert_eq!(metadata.len, N + 1, "recovery must not duplicate vectors");
}

#[test]
fn a_new_sqlite_generation_invalidates_the_sync_watermark() {
    const DIM: usize = 10;
    const N: usize = 70;
    const K: usize = 6;

    let tmp = TempDbDir::new("generation_watermark");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let first = clustered(N, DIM, 5, 0x5454_0004);
    let items: Vec<VectorItem> = first
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&items).unwrap();
    assert_eq!(
        index
            .rebuild_ann_index(Space::Visual, model)
            .unwrap()
            .status,
        AnnBuildStatus::Published
    );
    assert_eq!(
        index
            .ann_sync_watermark(Space::Visual, model)
            .unwrap()
            .map(|watermark| watermark.generation),
        Some(1)
    );

    let builder = index.start_build(None).unwrap();
    let generation_two = builder.generation();
    let second = clustered(N, DIM, 5, 0x5555_0005);
    let replacement: Vec<VectorItem> = second
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    builder.upsert(&replacement).unwrap();
    builder.publish().unwrap();

    let skipped = index.sync_ann_delta(Space::Visual, model).unwrap();
    assert_eq!(skipped.status, AnnSyncStatus::SkippedGenerationMismatch);
    assert_eq!(skipped.generation, Some(generation_two));
    assert_eq!(skipped.upserted, 0);
    assert_eq!(skipped.deleted, 0);

    let query = &second[9];
    let exact = knn_exact(&index, Space::Visual, model, query, K, None);
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let fallback = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&fallback), as_set(&exact));
    assert_eq!(index.ann_query_stats().served, 0);
    assert!(index.ann_query_stats().generation_mismatch >= 1);

    let rebuilt = index.rebuild_ann_index(Space::Visual, model).unwrap();
    assert_eq!(rebuilt.status, AnnBuildStatus::Published);
    assert_eq!(rebuilt.generation, Some(generation_two));
    assert_eq!(
        index
            .ann_sync_watermark(Space::Visual, model)
            .unwrap()
            .map(|watermark| watermark.generation),
        Some(generation_two)
    );

    index.reset_ann_query_stats();
    let served = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&served), as_set(&exact));
    assert_eq!(index.ann_query_stats().served, 1);
}

#[test]
fn delete_after_reopen_applies_the_delta_on_the_next_ann_query() {
    const DIM: usize = 10;
    const N: usize = 60;
    const K: usize = 6;

    let tmp = TempDbDir::new("delete_after_reopen");
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index
        .with_conn(|conn| {
            seed_assets(conn, N);
            Ok(())
        })
        .unwrap();
    let model = model_ids::EMBED_GEMMA2_VISION;
    let corpus = clustered(N, DIM, 5, 0x5656_0006);
    let items: Vec<VectorItem> = corpus
        .iter()
        .enumerate()
        .map(|(offset, values)| item(Space::Visual, model, offset as i64 + 1, values))
        .collect();
    index.upsert(&items).unwrap();
    assert_eq!(
        index
            .rebuild_ann_index(Space::Visual, model)
            .unwrap()
            .status,
        AnnBuildStatus::Published
    );
    drop(index);

    // A fresh handle has no in-memory model registry, so the delete is deferred.
    let index = SqliteVecIndex::open(tmp.db_path()).unwrap();
    index.delete_asset(1).unwrap();

    let query = &corpus[0];
    let exact = knn_exact(&index, Space::Visual, model, query, K, None);
    assert!(!exact.contains(&1));
    index.set_ann_enabled(true);
    index.reset_ann_query_stats();
    let served = knn(&index, Space::Visual, model, query, K, None);
    assert_eq!(as_set(&served), as_set(&exact));
    assert_eq!(index.ann_query_stats().served, 1);
    assert!(
        index.ann_sync_stats().applied >= 1,
        "the query must resolve the deferred delete before answering"
    );
}
