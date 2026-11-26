//! UV2-104 P0: tombstone-aware search, stable generation writes, and 10k delete stress.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, TransactionBehavior, params};
use uv_core::{
    AssetId, KnnQuery, RefKind, Space, VectorIndex, VectorItem, i8_slice_to_bytes, model_ids,
};
use uv_db::{
    IndexGenerationRepo, NewVectorEntry, SearchRepo, SpaceJournalRepo, VectorTombstoneFilter,
    db_check, now_unix_ms, open_ro, open_rw,
};
use uv_index::{DuplicateMatchKind, DuplicateOptions, SqliteVecIndex, find_duplicates};

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_tombstone_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self) -> PathBuf {
        self.dir.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn seed_assets(conn: &Connection, count: i64) -> Vec<AssetId> {
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    let tx = conn.unchecked_transaction().unwrap();
    {
        let mut stmt = tx
            .prepare(
                "INSERT INTO assets
                   (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
                    created_at, updated_at)
                 VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
            )
            .unwrap();
        for id in 1..=count {
            stmt.execute(params![id, format!("asset-{id}.jpg")])
                .unwrap();
        }
    }
    tx.commit().unwrap();
    (1..=count).collect()
}

fn item(asset: AssetId, values: [f32; 4]) -> VectorItem {
    VectorItem {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        dim: 4,
        data: i8_slice_to_bytes(&values.map(|value| (value * 127.0).round() as i8)),
        ref_kind: RefKind::Photo,
        ref_id: Some(asset),
        asset,
        scene: None,
        frame: None,
        ts_ms: None,
    }
}

fn query(values: [f32; 4]) -> Vec<u8> {
    i8_slice_to_bytes(&values.map(|value| (value * 127.0).round() as i8))
}

fn stored_entry(asset: AssetId, values: [f32; 4], created_at: i64) -> NewVectorEntry {
    NewVectorEntry {
        space: Space::Visual,
        embedding: query(values),
        ref_kind: RefKind::Photo,
        ref_id: Some(asset),
        asset_id: asset,
        scene_id: None,
        frame_id: None,
        ts_ms: None,
        model_id: model_ids::EMBED_GEMMA2_VISION.to_string(),
        dim: 4,
        created_at,
        full_blob_f16: None,
    }
}

fn knn(index: &SqliteVecIndex, values: [f32; 4], k: usize) -> Vec<uv_core::Neighbor> {
    index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query(values),
            dim: 4,
            k,
            filter: None,
        })
        .unwrap()
}

#[test]
fn public_generation_write_api_preserves_none_and_isolates_building() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let assets = index.with_conn(|conn| Ok(seed_assets(conn, 2))).unwrap();
    let a1 = item(assets[0], [1.0, 0.0, 0.0, 0.0]);
    let a2 = item(assets[1], [0.0, 1.0, 0.0, 0.0]);
    let full = [1.0_f32, 0.0, 0.0, 0.0];

    index
        .upsert_with_full_blobs_in_generation(None, &[(&a1, Some(&full))])
        .unwrap();
    index
        .upsert_in_generation(None, std::slice::from_ref(&a2))
        .unwrap();
    assert_eq!(index.stats().unwrap().visual_count, 2);

    let builder = index.start_build(None).unwrap();
    let generation = builder.generation();
    index
        .upsert_in_generation(Some(generation), &[item(assets[0], [0.0, 0.0, 1.0, 0.0])])
        .unwrap();
    assert_eq!(index.stats().unwrap().visual_count, 2);
    assert_eq!(index.published_generation().unwrap(), 1);

    let err = index
        .upsert_in_generation(Some(999), std::slice::from_ref(&a2))
        .unwrap_err();
    assert!(err.to_string().contains("does not exist"));
    builder.publish().unwrap();
    assert_eq!(index.published_generation().unwrap(), generation);
    assert_eq!(index.stats().unwrap().visual_count, 2);
    let hits = knn(&index, [0.0, 0.0, 1.0, 0.0], 1);
    assert_eq!(hits.len(), 1);
    assert!(hits[0].distance < 1e-4, "builder payload must win");
}

#[test]
fn tombstoned_stale_rows_are_hidden_from_matrix_sql_stats_and_catalog() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let asset = index.with_conn(|conn| Ok(seed_assets(conn, 1)[0])).unwrap();
    index
        .upsert_with_full_blobs(&[(
            &item(asset, [1.0, 0.0, 0.0, 0.0]),
            Some(&[1.0, 0.0, 0.0, 0.0]),
        )])
        .unwrap();
    assert_eq!(index.load_matrix(Space::Visual).unwrap().row_ids.len(), 1);

    let created_at: i64 = index
        .with_conn(|conn| {
            conn.query_row("SELECT created_at FROM vec_map", [], |row| row.get(0))
                .map_err(uv_db::db_err)
        })
        .unwrap();
    index.delete_asset(asset).unwrap();

    // Reintroduce the exact old version with its original timestamp, as a stale replay could.
    // Current SearchRepo writes now allocate a fresh logical version, so use the raw replay shape.
    index
        .with_conn(|conn| {
            let tx = conn.unchecked_transaction().map_err(uv_db::db_err)?;
            let generation = IndexGenerationRepo::current_write_generation(&tx)?;
            tx.execute(
                "INSERT INTO vec_visual (embedding) VALUES (?1)",
                params![query([1.0, 0.0, 0.0, 0.0])],
            )
            .map_err(uv_db::db_err)?;
            let rowid = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO vec_map
                   (space, vec_rowid, ref_kind, ref_id, asset_id, model_id, dim, created_at, generation)
                 VALUES ('visual', ?1, 'photo', ?2, ?2, ?3, 4, ?4, ?5)",
                params![rowid, asset, model_ids::EMBED_GEMMA2_VISION.as_str(), created_at, generation],
            )
            .map_err(uv_db::db_err)?;
            tx.execute(
                "INSERT INTO vec_full_blobs
                   (space, vec_rowid, asset_id, model_id, embedding_f16)
                 VALUES ('visual', ?1, ?2, ?3, ?4)",
                params![
                    rowid,
                    asset,
                    model_ids::EMBED_GEMMA2_VISION.as_str(),
                    uv_index::encode_f16_slice(&[1.0, 0.0, 0.0, 0.0])
                ],
            )
            .map_err(uv_db::db_err)?;
            tx.commit().map_err(uv_db::db_err)
        })
        .unwrap();

    assert!(knn_matrix_is_empty(&index));
    assert!(knn(&index, [1.0, 0.0, 0.0, 0.0], 10).is_empty());
    assert_eq!(index.stats().unwrap().visual_count, 0);
    assert!(
        index
            .with_conn(|conn| SearchRepo::load_vectors(
                conn,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION.as_str()
            ))
            .unwrap()
            .is_empty()
    );
    let journal_len = index
        .with_conn(|conn| {
            SpaceJournalRepo::list(conn, &VectorTombstoneFilter::asset(asset))
                .map(|entries| entries.len())
        })
        .unwrap();
    assert_eq!(journal_len, 1);
}

#[test]
fn equal_logical_millisecond_delete_reinsert_stays_visible_and_survives_replay() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let asset = index.with_conn(|conn| Ok(seed_assets(conn, 1)[0])).unwrap();
    index.upsert(&[item(asset, [1.0, 0.0, 0.0, 0.0])]).unwrap();

    // Force the deletion and the old version to share a logical millisecond ahead of the wall
    // clock. This also proves delete raises its timestamp instead of aborting on created_at.
    let logical_ms = now_unix_ms() + 60_000;
    index
        .with_conn(|conn| {
            conn.execute(
                "UPDATE vec_map SET created_at = ?1 WHERE asset_id = ?2",
                params![logical_ms, asset],
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    index.delete_asset(asset).unwrap();
    let journal = index
        .with_conn(|conn| SpaceJournalRepo::list(conn, &VectorTombstoneFilter::asset(asset)))
        .unwrap();
    assert_eq!(journal.len(), 1);
    assert_eq!(journal[0].deleted_at_ms, logical_ms);

    index.upsert(&[item(asset, [0.0, 1.0, 0.0, 0.0])]).unwrap();
    let recreated_at: i64 = index
        .with_conn(|conn| {
            conn.query_row(
                "SELECT created_at FROM vec_map WHERE asset_id = ?1",
                params![asset],
                |row| row.get(0),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    assert!(recreated_at > journal[0].deleted_at_ms);
    assert_eq!(index.stats().unwrap().visual_count, 1);
    assert_eq!(knn(&index, [0.0, 1.0, 0.0, 0.0], 1).len(), 1);
    assert_eq!(index.load_matrix(Space::Visual).unwrap().rows(), 1);

    let builder = index.start_build(None).unwrap();
    let generation = builder.generation();
    builder.publish().unwrap();
    let replayed_at: i64 = index
        .with_conn(|conn| {
            conn.query_row(
                "SELECT created_at FROM vec_map WHERE asset_id = ?1 AND generation = ?2",
                params![asset, generation],
                |row| row.get(0),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    assert_eq!(replayed_at, recreated_at);
    assert_eq!(knn(&index, [0.0, 1.0, 0.0, 0.0], 1).len(), 1);
}

#[test]
fn search_repo_delete_reinsert_with_one_timestamp_keeps_the_new_version() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let asset = index.with_conn(|conn| Ok(seed_assets(conn, 1)[0])).unwrap();
    let requested_at = now_unix_ms();

    index
        .with_conn(|conn| {
            SearchRepo::insert_vector(
                conn,
                &stored_entry(asset, [1.0, 0.0, 0.0, 0.0], requested_at),
            )
        })
        .unwrap();
    index
        .with_conn(|conn| SearchRepo::delete_vectors_for_asset(conn, asset, Space::Visual))
        .unwrap();
    index
        .with_conn(|conn| {
            SearchRepo::insert_vector(
                conn,
                &stored_entry(asset, [0.0, 1.0, 0.0, 0.0], requested_at),
            )
        })
        .unwrap();

    let (created_at, deleted_at): (i64, i64) = index
        .with_conn(|conn| {
            conn.query_row(
                "SELECT m.created_at, j.deleted_at_ms
                 FROM vec_map m CROSS JOIN space_journal j
                 WHERE m.asset_id = ?1 AND j.asset_id = ?1",
                params![asset],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    assert!(
        created_at > deleted_at,
        "{created_at} must follow {deleted_at}"
    );
    assert_eq!(index.stats().unwrap().visual_count, 1);
    assert_eq!(knn(&index, [0.0, 1.0, 0.0, 0.0], 1).len(), 1);
    assert_eq!(
        index
            .with_conn(|conn| {
                SearchRepo::load_vectors(
                    conn,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION.as_str(),
                )
            })
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn search_repo_delete_accepts_a_creation_version_ahead_of_the_wall_clock() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let asset = index.with_conn(|conn| Ok(seed_assets(conn, 1)[0])).unwrap();
    let logical_ms = now_unix_ms() + 60_000;
    index
        .with_conn(|conn| {
            SearchRepo::insert_vector(conn, &stored_entry(asset, [1.0, 0.0, 0.0, 0.0], logical_ms))
        })
        .unwrap();

    index
        .with_conn(|conn| SearchRepo::delete_vectors_for_asset(conn, asset, Space::Visual))
        .unwrap();
    let journal = index
        .with_conn(|conn| SpaceJournalRepo::list(conn, &VectorTombstoneFilter::asset(asset)))
        .unwrap();
    assert_eq!(journal.len(), 1);
    assert!(journal[0].deleted_at_ms >= logical_ms);
}

#[test]
fn duplicate_detection_sees_a_same_millisecond_reinserted_vector() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let assets = index.with_conn(|conn| Ok(seed_assets(conn, 2))).unwrap();
    let requested_at = now_unix_ms();
    index
        .with_conn(|conn| {
            SearchRepo::insert_vector(
                conn,
                &stored_entry(assets[0], [1.0, 0.0, 0.0, 0.0], requested_at),
            )?;
            SearchRepo::insert_vector(
                conn,
                &stored_entry(assets[1], [1.0, 0.0, 0.0, 0.0], requested_at),
            )
        })
        .unwrap();
    index
        .with_conn(|conn| SearchRepo::delete_vectors_for_asset(conn, assets[0], Space::Visual))
        .unwrap();
    index
        .with_conn(|conn| {
            SearchRepo::insert_vector(
                conn,
                &stored_entry(assets[0], [1.0, 0.0, 0.0, 0.0], requested_at),
            )
        })
        .unwrap();

    let groups = index
        .with_conn(|conn| find_duplicates(conn, &DuplicateOptions::default()))
        .unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].match_kind, DuplicateMatchKind::NearVisual);
    assert_eq!(groups[0].assets.len(), 2);
}

fn knn_matrix_is_empty(index: &SqliteVecIndex) -> bool {
    index
        .knn_matrix(Space::Visual, &[1.0, 0.0, 0.0, 0.0], 10)
        .unwrap()
        .is_empty()
}

#[test]
fn deletion_on_another_connection_invalidates_a_resident_reader_matrix() {
    let tmp = TempDbDir::new("reader_cache");
    let path = tmp.path();
    let writer = SqliteVecIndex::open(&path).unwrap();
    let asset = writer
        .with_conn(|conn| Ok(seed_assets(conn, 1)[0]))
        .unwrap();
    writer.upsert(&[item(asset, [1.0, 0.0, 0.0, 0.0])]).unwrap();
    let reader = SqliteVecIndex::new(open_ro(&path).unwrap());
    reader.load_matrix(Space::Visual).unwrap();
    assert_eq!(knn(&reader, [1.0, 0.0, 0.0, 0.0], 1).len(), 1);
    assert!(reader.is_matrix_cached(Space::Visual).unwrap());

    writer.delete_asset(asset).unwrap();
    assert!(knn(&reader, [1.0, 0.0, 0.0, 0.0], 1).is_empty());
    assert!(!reader.is_matrix_cached(Space::Visual).unwrap());
}

static PUBLISH_WRITE_BUSY: AtomicBool = AtomicBool::new(false);
static PUBLISH_WRITE_RELEASE: AtomicBool = AtomicBool::new(false);
static ABANDON_WRITE_BUSY: AtomicBool = AtomicBool::new(false);
static ABANDON_WRITE_RELEASE: AtomicBool = AtomicBool::new(false);

fn publish_write_busy(_: i32) -> bool {
    PUBLISH_WRITE_BUSY.store(true, Ordering::SeqCst);
    while !PUBLISH_WRITE_RELEASE.load(Ordering::SeqCst) {
        thread::yield_now();
    }
    true
}

fn abandon_write_busy(_: i32) -> bool {
    ABANDON_WRITE_BUSY.store(true, Ordering::SeqCst);
    while !ABANDON_WRITE_RELEASE.load(Ordering::SeqCst) {
        thread::yield_now();
    }
    true
}

fn wait_until_busy(flag: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if flag.load(Ordering::SeqCst) {
            return true;
        }
        thread::sleep(Duration::from_millis(5));
    }
    flag.load(Ordering::SeqCst)
}

#[test]
fn current_generation_is_resolved_after_begin_immediate() {
    let tmp = TempDbDir::new("generation_toctou");
    let path = tmp.path();
    let writer = SqliteVecIndex::open(&path).unwrap();
    let assets = writer.with_conn(|conn| Ok(seed_assets(conn, 2))).unwrap();
    writer
        .upsert(&[item(assets[0], [1.0, 0.0, 0.0, 0.0])])
        .unwrap();
    let builder = writer.start_build(None).unwrap();
    let generation = builder.generation();

    let reader = SqliteVecIndex::new(open_rw(&path).unwrap());
    reader
        .with_conn(|conn| {
            conn.busy_handler(Some(publish_write_busy))
                .map_err(uv_db::db_err)
        })
        .unwrap();
    let mut publisher = open_rw(&path).unwrap();
    let publish_tx = publisher
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .unwrap();
    IndexGenerationRepo::publish(&publish_tx, generation).unwrap();

    PUBLISH_WRITE_BUSY.store(false, Ordering::SeqCst);
    PUBLISH_WRITE_RELEASE.store(false, Ordering::SeqCst);
    let reader = Arc::new(reader);
    let upsert_reader = Arc::clone(&reader);
    let asset = assets[1];
    let upsert = thread::spawn(move || upsert_reader.upsert(&[item(asset, [0.0, 1.0, 0.0, 0.0])]));
    let was_busy = wait_until_busy(&PUBLISH_WRITE_BUSY);
    let committed = publish_tx.commit();
    PUBLISH_WRITE_RELEASE.store(true, Ordering::SeqCst);
    committed.unwrap();
    upsert.join().unwrap().unwrap();

    assert!(was_busy, "upsert must contend at BEGIN IMMEDIATE");
    assert_eq!(reader.stats().unwrap().visual_count, 2);
    let written_generation: i64 = reader
        .with_conn(|conn| {
            conn.query_row(
                "SELECT generation FROM vec_map WHERE asset_id = ?1",
                params![asset],
                |row| row.get(0),
            )
            .map_err(uv_db::db_err)
        })
        .unwrap();
    assert_eq!(written_generation, generation);
}

#[test]
fn building_generation_is_validated_after_begin_immediate() {
    let tmp = TempDbDir::new("building_toctou");
    let path = tmp.path();
    let writer = SqliteVecIndex::open(&path).unwrap();
    let assets = writer.with_conn(|conn| Ok(seed_assets(conn, 1))).unwrap();
    let builder = writer.start_build(None).unwrap();
    let generation = builder.generation();

    let reader = SqliteVecIndex::new(open_rw(&path).unwrap());
    reader
        .with_conn(|conn| {
            conn.busy_handler(Some(abandon_write_busy))
                .map_err(uv_db::db_err)
        })
        .unwrap();
    let mut publisher = open_rw(&path).unwrap();
    let abandon_tx = publisher
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .unwrap();
    IndexGenerationRepo::abandon(&abandon_tx, generation).unwrap();

    ABANDON_WRITE_BUSY.store(false, Ordering::SeqCst);
    ABANDON_WRITE_RELEASE.store(false, Ordering::SeqCst);
    let reader = Arc::new(reader);
    let upsert_reader = Arc::clone(&reader);
    let asset = assets[0];
    let upsert = thread::spawn(move || {
        upsert_reader.upsert_in_generation(Some(generation), &[item(asset, [1.0, 0.0, 0.0, 0.0])])
    });
    let was_busy = wait_until_busy(&ABANDON_WRITE_BUSY);
    let committed = abandon_tx.commit();
    ABANDON_WRITE_RELEASE.store(true, Ordering::SeqCst);
    committed.unwrap();
    let result = upsert.join().unwrap();

    assert!(was_busy, "builder upsert must contend at BEGIN IMMEDIATE");
    let error = result.unwrap_err().to_string();
    assert!(error.contains("expected building"), "{error}");
    assert_eq!(reader.stats().unwrap().visual_count, 0);
}

#[test]
fn ten_thousand_inserts_and_deletes_preserve_integrity_and_search() {
    const COUNT: i64 = 10_000;
    let index = SqliteVecIndex::in_memory().unwrap();
    let assets = index
        .with_conn(|conn| Ok(seed_assets(conn, COUNT)))
        .unwrap();
    let items: Vec<VectorItem> = assets
        .iter()
        .map(|&asset| item(asset, [1.0, 0.0, 0.0, 0.0]))
        .collect();
    let full = [1.0_f32, 0.0, 0.0, 0.0];
    for batch in items.chunks(250) {
        let paired: Vec<(&VectorItem, Option<&[f32]>)> = batch
            .iter()
            .map(|item| (item, Some(full.as_slice())))
            .collect();
        index.upsert_with_full_blobs(&paired).unwrap();
    }
    assert_eq!(index.stats().unwrap().visual_count, COUNT as u64);
    assert_eq!(knn(&index, [1.0, 0.0, 0.0, 0.0], 10).len(), 10);
    assert_eq!(
        index.load_matrix(Space::Visual).unwrap().row_ids.len(),
        COUNT as usize
    );

    for &asset in &assets {
        index.delete_asset(asset).unwrap();
    }

    assert!(knn(&index, [1.0, 0.0, 0.0, 0.0], 10).is_empty());
    assert!(
        index
            .knn_matrix(Space::Visual, &[1.0, 0.0, 0.0, 0.0], 10)
            .unwrap()
            .is_empty()
    );
    assert_eq!(index.stats().unwrap().visual_count, 0);
    index
        .with_conn(|conn| {
            for table in ["vec_map", "vec_visual", "vec_full_blobs"] {
                let remaining: i64 = conn
                    .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
                        row.get(0)
                    })
                    .map_err(uv_db::db_err)?;
                assert_eq!(remaining, 0, "{table} must be empty after 10k deletes");
            }
            assert_eq!(SpaceJournalRepo::latest_id(conn).unwrap(), Some(COUNT));
            assert_eq!(
                SpaceJournalRepo::list_since(conn, COUNT - 1, 10)
                    .unwrap()
                    .len(),
                1
            );
            assert!(db_check(conn).unwrap().integrity_ok);
            Ok(())
        })
        .unwrap();
}
