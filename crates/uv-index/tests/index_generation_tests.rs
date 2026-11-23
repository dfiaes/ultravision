//! UV2-104: search reads only the published index generation, and publish is an atomic swap.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use uv_core::{
    AssetId, KnnQuery, RefKind, Space, VectorIndex, VectorItem, i8_slice_to_bytes, model_ids,
};
use uv_db::{IndexGenerationRepo, open_ro};
use uv_index::SqliteVecIndex;

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_index_gen_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn db_path(&self) -> PathBuf {
        self.dir.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn seed_assets(conn: &Connection, count: AssetId) -> Vec<AssetId> {
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    let mut ids = Vec::new();
    for id in 1..=count {
        conn.execute(
            "INSERT INTO assets
               (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status, created_at, updated_at)
             VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
            params![id, format!("asset-{id}.jpg")],
        )
        .unwrap();
        ids.push(id);
    }
    ids
}

fn item(asset: AssetId, values: [f32; 4]) -> VectorItem {
    VectorItem {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        dim: 4,
        data: i8_slice_to_bytes(&quantize(values)),
        ref_kind: RefKind::Photo,
        ref_id: Some(asset),
        asset,
        scene: None,
        frame: None,
        ts_ms: None,
    }
}

/// Mirrors `embed_query`'s quantized layout closely enough for ranking assertions.
fn quantize(values: [f32; 4]) -> Vec<i8> {
    values
        .iter()
        .map(|value| (value * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

fn query(values: [f32; 4]) -> Vec<u8> {
    i8_slice_to_bytes(&quantize(values))
}

fn top_asset(index: &SqliteVecIndex, values: [f32; 4]) -> AssetId {
    index
        .knn_matrix(Space::Visual, &values, 1)
        .unwrap()
        .first()
        .map(|(asset, _)| *asset)
        .expect("at least one result")
}

fn asset_of_row(index: &SqliteVecIndex, vec_rowid: i64) -> AssetId {
    index
        .with_conn(|conn| {
            conn.query_row(
                "SELECT asset_id FROM vec_map WHERE space = 'visual' AND vec_rowid = ?1",
                params![vec_rowid],
                |row| row.get(0),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap()
}

#[test]
fn interrupted_build_leaves_previous_generation_published_and_searchable() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2) = index
        .with_conn(|conn| {
            let ids = seed_assets(conn, 2);
            Ok((ids[0], ids[1]))
        })
        .unwrap();

    index
        .upsert_with_full_blobs(&[
            (&item(a1, [1.0, 0.0, 0.0, 0.0]), None),
            (&item(a2, [0.0, 1.0, 0.0, 0.0]), None),
        ])
        .unwrap();
    assert_eq!(top_asset(&index, [1.0, 0.0, 0.0, 0.0]), a1);

    let builder = index.start_build(Some("interrupted")).unwrap();
    let building = builder.generation();
    // The half-built generation would invert the ranking if search could see it.
    builder
        .upsert(&[
            item(a1, [0.0, 0.0, 0.0, 1.0]),
            item(a2, [1.0, 0.0, 0.0, 0.0]),
        ])
        .unwrap();
    // Crash / interrupted reindex: the handle is dropped without publishing.
    let _ = builder;

    assert_eq!(index.published_generation().unwrap(), 1);
    assert_eq!(
        top_asset(&index, [1.0, 0.0, 0.0, 0.0]),
        a1,
        "search must keep reading the published generation"
    );
    assert_eq!(
        index.stats().unwrap().visual_count,
        2,
        "building vectors are not counted as searchable"
    );

    let row = index
        .with_conn(|conn| IndexGenerationRepo::get(conn, building))
        .unwrap()
        .expect("dangling build row");
    assert_eq!(row.state, uv_db::GenerationState::Building);

    // The next build retires the interrupted one; the published pointer never moved.
    let next = index.start_build(None).unwrap();
    let retired = index
        .with_conn(|conn| IndexGenerationRepo::get(conn, building))
        .unwrap()
        .unwrap();
    assert_eq!(retired.state, uv_db::GenerationState::Retired);
    next.abandon().unwrap();
    assert_eq!(index.published_generation().unwrap(), 1);
    assert_eq!(top_asset(&index, [1.0, 0.0, 0.0, 0.0]), a1);
}

#[test]
fn publish_swaps_between_readers_without_mixed_results() {
    let tmp = TempDbDir::new("swap");
    let path = tmp.db_path();
    let writer = SqliteVecIndex::open(&path).unwrap();
    let (a1, a2, a3) = writer
        .with_conn(|conn| {
            let ids = seed_assets(conn, 3);
            Ok((ids[0], ids[1], ids[2]))
        })
        .unwrap();

    // Generation 1 knows a1/a2 only.
    writer
        .upsert_with_full_blobs(&[
            (&item(a1, [1.0, 0.0, 0.0, 0.0]), None),
            (&item(a2, [0.0, 1.0, 0.0, 0.0]), None),
        ])
        .unwrap();

    let reader = SqliteVecIndex::new(open_ro(&path).unwrap());
    reader.load_matrix(Space::Visual).unwrap();
    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query([1.0, 0.0, 0.0, 0.0]),
        dim: 4,
        k: 5,
        filter: None,
    };
    let before = reader.knn(&q).unwrap();
    assert_eq!(asset_of_row(&reader, before[0].vec_rowid), a1);

    // Build generation 2 with a new asset: a3 only exists there.
    let builder = writer.start_build(Some("swap-manifest")).unwrap();
    builder
        .upsert(&[
            item(a1, [0.0, 0.0, 1.0, 0.0]),
            item(a2, [0.0, 0.0, 0.0, 1.0]),
            item(a3, [1.0, 0.0, 0.0, 0.0]),
        ])
        .unwrap();

    // The long-lived reader with a resident generation-1 matrix is unaffected before the swap.
    let still_before = reader.knn(&q).unwrap();
    assert_eq!(asset_of_row(&reader, still_before[0].vec_rowid), a1);
    assert!(
        still_before
            .iter()
            .all(|hit| asset_of_row(&reader, hit.vec_rowid) != a3)
    );

    // A brand new read-only connection sees exactly the published generation, no half-index.
    let before_publish = SqliteVecIndex::new(open_ro(&path).unwrap());
    let hits = before_publish
        .knn_matrix(Space::Visual, &[1.0, 0.0, 0.0, 0.0], 10)
        .unwrap();
    assert!(hits.iter().all(|(asset, _)| *asset != a3));
    assert_eq!(before_publish.stats().unwrap().visual_count, 2);

    // Atomic swap.
    let generation = builder.generation();
    builder
        .publish_with_manifest(Some("swap-manifest"))
        .unwrap();
    assert_eq!(writer.published_generation().unwrap(), generation);

    // The resident reader notices the swapped generation and reloads instead of serving a stale
    // matrix from the retired generation.
    let after = reader.knn(&q).unwrap();
    assert_eq!(asset_of_row(&reader, after[0].vec_rowid), a3);

    let after_publish = SqliteVecIndex::new(open_ro(&path).unwrap());
    assert_eq!(
        top_asset(&after_publish, [1.0, 0.0, 0.0, 0.0]),
        a3,
        "new generation is visible after commit"
    );
    assert_eq!(
        after_publish.stats().unwrap().visual_count,
        3,
        "retired generation rows never appear as searchable"
    );

    let generations = writer.with_conn(IndexGenerationRepo::list).unwrap();
    let old = generations.iter().find(|row| row.id == 1).unwrap();
    let new = generations.iter().find(|row| row.id == generation).unwrap();
    assert_eq!(old.state, uv_db::GenerationState::Retired);
    assert_eq!(new.state, uv_db::GenerationState::Published);
    assert_eq!(new.base_generation, Some(1));
    assert_eq!(new.vector_count, 3);
}

#[test]
fn publish_replays_vectors_ingested_during_the_build() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2) = index
        .with_conn(|conn| {
            let ids = seed_assets(conn, 2);
            Ok((ids[0], ids[1]))
        })
        .unwrap();

    // Published generation 1.
    index.upsert(&[item(a1, [1.0, 0.0, 0.0, 0.0])]).unwrap();

    let builder = index.start_build(None).unwrap();
    let generation = builder.generation();
    // Builder re-embeds a1; ingest adds a2 to the still-published generation.
    builder.upsert(&[item(a1, [0.0, 1.0, 0.0, 0.0])]).unwrap();
    index.upsert(&[item(a2, [0.0, 0.0, 1.0, 0.0])]).unwrap();

    // Before the swap the delta is already searchable through the old generation.
    assert_eq!(top_asset(&index, [1.0, 0.0, 0.0, 0.0]), a1);
    assert_eq!(top_asset(&index, [0.0, 0.0, 1.0, 0.0]), a2);

    builder.publish().unwrap();

    assert_eq!(index.published_generation().unwrap(), generation);
    assert_eq!(
        top_asset(&index, [0.0, 1.0, 0.0, 0.0]),
        a1,
        "builder payload wins for the re-embedded row"
    );
    assert_eq!(
        top_asset(&index, [0.0, 0.0, 1.0, 0.0]),
        a2,
        "the vector ingested during the build survives the swap"
    );
    assert_eq!(
        index.stats().unwrap().visual_count,
        2,
        "no duplicate row for the same identity"
    );
    let row = index
        .with_conn(|conn| IndexGenerationRepo::get(conn, generation))
        .unwrap()
        .unwrap();
    assert_eq!(row.vector_count, 2);
}

#[test]
fn publish_requires_the_manifest_to_match() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let asset = index.with_conn(|conn| Ok(seed_assets(conn, 1)[0])).unwrap();
    index.upsert(&[item(asset, [1.0, 0.0, 0.0, 0.0])]).unwrap();

    let builder = index.start_build(Some("sha-a")).unwrap();
    let generation = builder.generation();
    builder
        .upsert(&[item(asset, [0.0, 1.0, 0.0, 0.0])])
        .unwrap();
    let _ = builder;

    let err = index
        .publish_generation_with_manifest(generation, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("requires the same"), "{err}");
    assert_eq!(index.published_generation().unwrap(), 1);

    let err = index
        .publish_generation_with_manifest(generation, Some("sha-b"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("manifest mismatch"), "{err}");
    assert_eq!(index.published_generation().unwrap(), 1);

    index
        .publish_generation_with_manifest(generation, Some("sha-a"))
        .unwrap();
    assert_eq!(index.published_generation().unwrap(), generation);
    assert_eq!(top_asset(&index, [0.0, 1.0, 0.0, 0.0]), asset);
}

#[test]
fn search_fails_clearly_when_no_generation_is_published() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let asset = index.with_conn(|conn| Ok(seed_assets(conn, 1)[0])).unwrap();
    index.upsert(&[item(asset, [1.0, 0.0, 0.0, 0.0])]).unwrap();

    index
        .with_conn(|conn| {
            conn.execute(
                "UPDATE index_state SET published_generation = NULL WHERE id = 1",
                [],
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();

    let matrix_err = index
        .knn_matrix(Space::Visual, &[1.0, 0.0, 0.0, 0.0], 1)
        .unwrap_err()
        .to_string();
    assert!(
        matrix_err.contains("no published index generation"),
        "{matrix_err}"
    );

    let knn_err = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query([1.0, 0.0, 0.0, 0.0]),
            dim: 4,
            k: 1,
            filter: None,
        })
        .unwrap_err()
        .to_string();
    assert!(
        knn_err.contains("no published index generation"),
        "{knn_err}"
    );
}

#[test]
fn legacy_database_without_index_state_keeps_searching_all_vectors() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2) = index
        .with_conn(|conn| {
            let ids = seed_assets(conn, 2);
            Ok((ids[0], ids[1]))
        })
        .unwrap();
    index.upsert(&[item(a1, [1.0, 0.0, 0.0, 0.0])]).unwrap();

    // Simulate a pre-schema-9 database: no generation pointer, no filter.
    index
        .with_conn(|conn| {
            conn.execute_batch("DROP TABLE index_state")
                .map_err(uv_db::db_err)
        })
        .unwrap();

    assert_eq!(top_asset(&index, [1.0, 0.0, 0.0, 0.0]), a1);

    // Writes still land on the default generation column and stay searchable.
    index.upsert(&[item(a2, [0.0, 1.0, 0.0, 0.0])]).unwrap();
    assert_eq!(top_asset(&index, [0.0, 1.0, 0.0, 0.0]), a2);
    assert_eq!(index.stats().unwrap().visual_count, 2);
}
