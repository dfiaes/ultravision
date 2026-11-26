//! UV2-104: index generation registry, atomic publish and 10k backup/restore.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use uv_core::{RefKind, Space};
use uv_db::{
    GenerationState, IndexGenerationRepo, LEGACY_GENERATION_ID, NewVectorEntry, SearchRepo,
    SpaceJournalOperation, SpaceJournalRepo, VectorTombstone, db_check, open_in_memory, open_ro,
    open_rw,
};

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_gen_test_{name}_{nanos}"));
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

/// Inserts one asset row without a vector.
fn seed_asset(conn: &Connection, asset_id: i64) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO assets
           (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status, created_at, updated_at)
         VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
        params![asset_id, format!("asset-{asset_id}.jpg")],
    )?;
    Ok(())
}

/// Inserts one visual vector for an existing asset, bypassing the repositories.
fn seed_vector_for_asset(
    conn: &Connection,
    asset_id: i64,
    generation: i64,
    embedding: &[u8],
) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO vec_visual (embedding) VALUES (?1)",
        params![embedding],
    )?;
    let rowid = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO vec_map
           (space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms,
            model_id, dim, created_at, generation)
         VALUES ('visual', ?1, 'photo', ?2, ?2, NULL, NULL, NULL, 'test-embed', 4, 1000, ?3)",
        params![rowid, asset_id, generation],
    )?;
    Ok(())
}

/// Inserts one asset/vector pair without going through the repositories, for speed.
fn seed_asset_vector(
    conn: &Connection,
    asset_id: i64,
    generation: i64,
    embedding: &[u8],
) -> rusqlite::Result<()> {
    seed_asset(conn, asset_id)?;
    seed_vector_for_asset(conn, asset_id, generation, embedding)
}

/// Bytes stored in `vec_visual` for one `(generation, asset)` pair.
fn stored_payload(conn: &Connection, generation: i64, asset_id: i64) -> Vec<u8> {
    conn.query_row(
        "SELECT v.embedding
         FROM vec_map m JOIN vec_visual v ON v.rowid = m.vec_rowid
         WHERE m.generation = ?1 AND m.asset_id = ?2 AND m.space = 'visual'",
        params![generation, asset_id],
        |row| row.get(0),
    )
    .unwrap()
}

fn seeded_in_memory() -> Connection {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset_vector(&conn, 1, LEGACY_GENERATION_ID, &[0u8; 16]).unwrap();
    conn
}

#[test]
fn migration_seeds_a_single_published_generation_and_keeps_existing_rows() {
    let conn = seeded_in_memory();

    assert_eq!(IndexGenerationRepo::published_generation(&conn).unwrap(), 1);
    assert_eq!(
        IndexGenerationRepo::current_write_generation(&conn).unwrap(),
        1
    );
    let generation = IndexGenerationRepo::get(&conn, 1).unwrap().unwrap();
    assert_eq!(generation.state, GenerationState::Published);
    assert_eq!(generation.base_generation, None);
    assert_eq!(
        generation.asset_count, 0,
        "counts captured at migration time"
    );
    assert_eq!(generation.vector_count, 0);

    // A row inserted after migration is tagged with the published generation.
    let tagged: i64 = conn
        .query_row("SELECT generation FROM vec_map", [], |row| row.get(0))
        .unwrap();
    assert_eq!(tagged, 1);
}

#[test]
fn publish_retires_previous_generation_and_rolls_back_on_failure() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset_vector(&conn, 1, 1, &[0u8; 16]).unwrap();

    let build = IndexGenerationRepo::start_build(&conn, Some("deadbeef")).unwrap();
    assert_ne!(build, 1);
    seed_asset_vector(&conn, 2, build, &[1u8; 16]).unwrap();
    IndexGenerationRepo::record_counts(&conn, build, 2, 2).unwrap();

    // Publishing an unknown generation must not touch the current pointer.
    let err = IndexGenerationRepo::publish(&conn, 99)
        .unwrap_err()
        .to_string();
    assert!(err.contains("does not exist"), "{err}");
    assert_eq!(IndexGenerationRepo::published_generation(&conn).unwrap(), 1);

    IndexGenerationRepo::publish_with_manifest(&conn, build, Some("deadbeef")).unwrap();

    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );
    let old = IndexGenerationRepo::get(&conn, 1).unwrap().unwrap();
    let new = IndexGenerationRepo::get(&conn, build).unwrap().unwrap();
    assert_eq!(old.state, GenerationState::Retired);
    assert_eq!(new.state, GenerationState::Published);
    assert_eq!(new.base_generation, Some(1));
    assert_eq!(
        new.vector_count, 2,
        "recomputed from vec_map after replaying the base delta"
    );
    assert_eq!(new.manifest_sha256.as_deref(), Some("deadbeef"));
    assert_eq!(
        stored_payload(&conn, build, 1),
        [0u8; 16],
        "asset 1 was only in the previous generation and is replayed"
    );
    assert_eq!(stored_payload(&conn, build, 2), [1u8; 16]);

    // Re-publishing a retired generation is rejected and changes nothing.
    assert!(IndexGenerationRepo::publish(&conn, 1).is_err());
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );
}

static INSERT_LOCK_OBSERVED: AtomicBool = AtomicBool::new(false);

fn observe_insert_lock(_: i32) -> bool {
    INSERT_LOCK_OBSERVED.store(true, Ordering::Release);
    thread::yield_now();
    true
}

#[test]
fn insert_vector_waits_for_the_write_lock_before_resolving_the_generation() {
    let tmp = TempDbDir::new("insert_generation_lock");
    let db_path = tmp.db_path();
    let writer = open_rw(&db_path).unwrap();
    let publisher = open_rw(&db_path).unwrap();
    publisher
        .execute(
            "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
            [],
        )
        .unwrap();
    seed_asset(&publisher, 1).unwrap();
    let build = IndexGenerationRepo::start_build(&publisher, None).unwrap();
    publisher.execute_batch("BEGIN IMMEDIATE;").unwrap();
    writer.busy_handler(Some(observe_insert_lock)).unwrap();

    let (done_tx, done_rx) = mpsc::channel();
    let inserter = thread::spawn(move || {
        let result = SearchRepo::insert_vector(
            &writer,
            &NewVectorEntry {
                space: Space::Visual,
                embedding: vec![0xDD; 16],
                ref_kind: RefKind::Photo,
                ref_id: Some(1),
                asset_id: 1,
                scene_id: None,
                frame_id: None,
                ts_ms: None,
                model_id: "test-embed".to_owned(),
                dim: 4,
                created_at: 2000,
                full_blob_f16: None,
            },
        );
        done_tx.send(result).unwrap();
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    while !INSERT_LOCK_OBSERVED.swap(false, Ordering::AcqRel) {
        assert!(
            Instant::now() < deadline,
            "inserter did not reach BEGIN IMMEDIATE"
        );
        thread::yield_now();
    }
    IndexGenerationRepo::publish(&publisher, build).unwrap();
    publisher.execute_batch("COMMIT;").unwrap();

    done_rx
        .recv_timeout(Duration::from_secs(30))
        .unwrap()
        .unwrap();
    inserter.join().unwrap();
    assert_eq!(
        IndexGenerationRepo::published_generation(&publisher).unwrap(),
        build
    );
    assert_eq!(
        count_generation(&publisher, build),
        1,
        "the insert must resolve the generation after the concurrent publish commits"
    );
}

#[test]
fn start_build_retires_a_dangling_build_and_abandon_clears_the_pointer() {
    let conn = open_in_memory().unwrap();

    let first = IndexGenerationRepo::start_build(&conn, None).unwrap();
    let second = IndexGenerationRepo::start_build(&conn, None).unwrap();
    assert_ne!(first, second);
    assert_eq!(
        IndexGenerationRepo::get(&conn, first)
            .unwrap()
            .unwrap()
            .state,
        GenerationState::Retired
    );

    IndexGenerationRepo::abandon(&conn, second).unwrap();
    assert_eq!(
        IndexGenerationRepo::get(&conn, second)
            .unwrap()
            .unwrap()
            .state,
        GenerationState::Retired
    );
    let building: Option<i64> = conn
        .query_row(
            "SELECT building_generation FROM index_state WHERE id = 1",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(building, None);
    assert_eq!(IndexGenerationRepo::published_generation(&conn).unwrap(), 1);
}

#[test]
fn purge_only_removes_retired_generation_rows() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset_vector(&conn, 1, 1, &[0u8; 16]).unwrap();
    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    // Same identity as the base row: the builder payload wins and no delta is replayed.
    seed_vector_for_asset(&conn, 1, build, &[2u8; 16]).unwrap();
    IndexGenerationRepo::publish(&conn, build).unwrap();

    // The published generation can never be purged.
    assert!(IndexGenerationRepo::purge(&conn, build).is_err());

    let removed = IndexGenerationRepo::purge(&conn, 1).unwrap();
    assert_eq!(removed, 1);
    let remaining: i64 = conn
        .query_row("SELECT COUNT(*) FROM vec_map", [], |row| row.get(0))
        .unwrap();
    assert_eq!(remaining, 1);
    let vec_rows: i64 = conn
        .query_row("SELECT COUNT(*) FROM vec_visual", [], |row| row.get(0))
        .unwrap();
    assert_eq!(vec_rows, 1);
    assert_eq!(
        IndexGenerationRepo::get(&conn, 1).unwrap().unwrap().state,
        GenerationState::Retired
    );
}

#[test]
fn publish_replays_delta_written_to_the_previous_generation() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1).unwrap();
    seed_asset(&conn, 2).unwrap();
    // Base generation: asset 1 is also re-embedded by the builder below.
    seed_vector_for_asset(&conn, 1, 1, &[0xAA; 16]).unwrap();

    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    // Builder re-embeds asset 1 with a different payload (same identity => no replay).
    seed_vector_for_asset(&conn, 1, build, &[0xBB; 16]).unwrap();
    // Incremental ingest lands in the published generation while the build runs.
    SearchRepo::insert_vector(
        &conn,
        &NewVectorEntry {
            space: Space::Visual,
            embedding: vec![0xCC; 16],
            ref_kind: RefKind::Photo,
            ref_id: Some(2),
            asset_id: 2,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: "test-embed".to_owned(),
            dim: 4,
            created_at: 2000,
            full_blob_f16: None,
        },
    )
    .unwrap();
    let tagged: i64 = conn
        .query_row(
            "SELECT generation FROM vec_map WHERE asset_id = 2",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(tagged, 1, "ingest must write to the published generation");

    IndexGenerationRepo::publish(&conn, build).unwrap();

    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );
    let published = IndexGenerationRepo::get(&conn, build).unwrap().unwrap();
    assert_eq!(published.vector_count, 2, "builder row + replayed delta");
    assert_eq!(
        stored_payload(&conn, build, 1),
        [0xBB; 16],
        "the builder payload wins for a re-embedded identity"
    );
    assert_eq!(
        stored_payload(&conn, build, 2),
        [0xCC; 16],
        "the delta row is copied into the new generation"
    );
    assert_eq!(
        stored_payload(&conn, 1, 2),
        [0xCC; 16],
        "the retired generation is left untouched"
    );
}

#[test]
fn publish_replays_live_source_when_builder_counterpart_is_tombstoned() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1).unwrap();
    // The builder has an older, tombstoned version of asset 1. The published source is a newer
    // live version with the same logical identity, so the tombstone must not suppress replay.
    seed_vector_for_asset(&conn, 1, 1, &[0xAA; 16]).unwrap();
    conn.execute(
        "UPDATE vec_map SET created_at = 3000 WHERE generation = 1 AND asset_id = 1",
        [],
    )
    .unwrap();
    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    seed_vector_for_asset(&conn, 1, build, &[0xBB; 16]).unwrap();
    SpaceJournalRepo::record_delete(
        &conn,
        &VectorTombstone {
            operation: SpaceJournalOperation::Delete,
            space: Space::Visual,
            model_id: "test-embed".to_owned(),
            asset_id: 1,
            ref_kind: RefKind::Photo,
            ref_id: Some(1),
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            vector_created_at_ms: 1000,
            deleted_at_ms: 2000,
        },
    )
    .unwrap();

    IndexGenerationRepo::publish(&conn, build).unwrap();

    let replayed: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = ?1 AND created_at = 3000",
            params![build],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(replayed, 1, "the live source version must be replayed");
    let replayed_payload: Vec<u8> = conn
        .query_row(
            "SELECT v.embedding
             FROM vec_map m JOIN vec_visual v ON v.rowid = m.vec_rowid
             WHERE m.generation = ?1 AND m.created_at = 3000",
            params![build],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        replayed_payload, [0xAA; 16],
        "the replayed payload must come from the live source"
    );
    assert_eq!(
        SearchRepo::load_vectors(&conn, Space::Visual, "test-embed")
            .unwrap()
            .len(),
        1,
        "the tombstoned builder version stays hidden"
    );
    assert_eq!(
        IndexGenerationRepo::get(&conn, build)
            .unwrap()
            .unwrap()
            .vector_count,
        1
    );
}

#[test]
fn publish_verifies_the_recorded_manifest() {
    let conn = open_in_memory().unwrap();
    let build = IndexGenerationRepo::start_build(&conn, Some("abc123")).unwrap();

    let err = IndexGenerationRepo::publish_with_manifest(&conn, build, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("requires the same"), "{err}");
    assert_eq!(IndexGenerationRepo::published_generation(&conn).unwrap(), 1);
    assert_eq!(
        IndexGenerationRepo::get(&conn, build)
            .unwrap()
            .unwrap()
            .state,
        GenerationState::Building
    );

    let err = IndexGenerationRepo::publish_with_manifest(&conn, build, Some("def456"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("manifest mismatch"), "{err}");
    assert_eq!(IndexGenerationRepo::published_generation(&conn).unwrap(), 1);

    IndexGenerationRepo::publish_with_manifest(&conn, build, Some("abc123")).unwrap();
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );

    // A build that recorded no manifest cannot be verified with a caller hash.
    let unverified = IndexGenerationRepo::start_build(&conn, None).unwrap();
    let err = IndexGenerationRepo::publish_with_manifest(&conn, unverified, Some("abc123"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("did not record"), "{err}");
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );
}

#[test]
fn publish_rolls_back_delta_replay_when_the_swap_fails() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1).unwrap();
    seed_asset(&conn, 2).unwrap();
    seed_vector_for_asset(&conn, 1, 1, &[0x11; 16]).unwrap();

    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    seed_vector_for_asset(&conn, 1, build, &[0x22; 16]).unwrap();
    SearchRepo::insert_vector(
        &conn,
        &NewVectorEntry {
            space: Space::Visual,
            embedding: vec![0x33; 16],
            ref_kind: RefKind::Photo,
            ref_id: Some(2),
            asset_id: 2,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: "test-embed".to_owned(),
            dim: 4,
            created_at: 2000,
            full_blob_f16: None,
        },
    )
    .unwrap();
    let built_rows = count_generation(&conn, build);
    assert_eq!(built_rows, 1);

    // Fail the state flip after the delta replay ran, to prove the savepoint covers it.
    conn.execute_batch(&format!(
        "CREATE TEMP TRIGGER uv_fail_publish
         BEFORE UPDATE OF state ON index_generations
         WHEN NEW.id = {build} AND NEW.state = 'published'
         BEGIN SELECT RAISE(ABORT, 'publish boom'); END;"
    ))
    .unwrap();
    let err = IndexGenerationRepo::publish(&conn, build)
        .unwrap_err()
        .to_string();
    assert!(err.contains("publish boom"), "{err}");

    assert_eq!(IndexGenerationRepo::published_generation(&conn).unwrap(), 1);
    assert_eq!(
        IndexGenerationRepo::get(&conn, build)
            .unwrap()
            .unwrap()
            .state,
        GenerationState::Building
    );
    assert_eq!(
        count_generation(&conn, build),
        built_rows,
        "the replayed delta was rolled back with the failed swap"
    );

    conn.execute_batch("DROP TRIGGER uv_fail_publish").unwrap();
    IndexGenerationRepo::publish(&conn, build).unwrap();
    assert_eq!(count_generation(&conn, build), 2);
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );
}

fn count_generation(conn: &Connection, generation: i64) -> i64 {
    conn.query_row(
        "SELECT COUNT(*) FROM vec_map WHERE generation = ?1",
        params![generation],
        |row| row.get(0),
    )
    .unwrap()
}

#[test]
fn published_generation_pointer_is_an_explicit_error_when_null() {
    let conn = seeded_in_memory();
    conn.execute(
        "UPDATE index_state SET published_generation = NULL WHERE id = 1",
        [],
    )
    .unwrap();
    let err = IndexGenerationRepo::published_generation_if_supported(&conn)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no published index generation"), "{err}");

    // A pointer aimed at a generation that is not published is also a blocked search, never a
    // half-indexed read.
    let building = IndexGenerationRepo::start_build(&conn, None).unwrap();
    conn.execute(
        "UPDATE index_state SET published_generation = ?1 WHERE id = 1",
        params![building],
    )
    .unwrap();
    let err = IndexGenerationRepo::published_generation_if_supported(&conn)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not published"), "{err}");
}

#[test]
fn backup_and_restore_preserve_published_generation_on_10k_assets() {
    const ASSETS: i64 = 10_000;
    let tmp = TempDbDir::new("backup_10k");
    let db_path = tmp.db_path();
    let mut conn = open_rw(&db_path).unwrap();

    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();

    let generation = IndexGenerationRepo::start_build(&conn, Some("cafebabe")).unwrap();
    {
        let tx = conn.transaction().unwrap();
        {
            let mut asset_stmt = tx
                .prepare(
                    "INSERT INTO assets
                       (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status, created_at, updated_at)
                     VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
                )
                .unwrap();
            for id in 1..=ASSETS {
                asset_stmt
                    .execute(params![id, format!("asset-{id}.jpg")])
                    .unwrap();
            }
        }
        {
            let mut vec_stmt = tx
                .prepare("INSERT INTO vec_visual (embedding) VALUES (?1)")
                .unwrap();
            let mut map_stmt = tx
                .prepare(
                    "INSERT INTO vec_map
                       (space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms,
                        model_id, dim, created_at, generation)
                     VALUES ('visual', ?1, 'photo', ?2, ?2, NULL, NULL, NULL, 'test-embed', 4, 1000, ?3)",
                )
                .unwrap();
            let embedding = [7u8; 16];
            for id in 1..=ASSETS {
                vec_stmt.execute(params![embedding]).unwrap();
                let rowid = tx.last_insert_rowid();
                map_stmt.execute(params![rowid, id, generation]).unwrap();
            }
        }
        tx.commit().unwrap();
    }
    IndexGenerationRepo::record_counts(&conn, generation, ASSETS, ASSETS).unwrap();
    IndexGenerationRepo::publish_with_manifest(&conn, generation, Some("cafebabe")).unwrap();
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        generation
    );
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
    drop(conn);

    let backup_path = tmp.dir.join("library.backup.db");
    {
        let source = open_rw(&db_path).unwrap();
        source
            .execute_batch(&format!(
                "VACUUM INTO '{}'",
                backup_path.to_string_lossy().replace('\'', "''")
            ))
            .unwrap();
    }
    let backup_report = {
        let backup = open_ro(&backup_path).unwrap();
        db_check(&backup).unwrap()
    };
    assert!(backup_report.integrity_ok && backup_report.foreign_keys_ok);
    assert_eq!(backup_report.schema_version, 10);

    let restored_path = tmp.dir.join("restored").join("library.db");
    std::fs::create_dir_all(restored_path.parent().unwrap()).unwrap();
    std::fs::copy(&backup_path, &restored_path).unwrap();
    remove_sidecars(&restored_path);

    let restored = open_rw(&restored_path).unwrap();
    let report = db_check(&restored).unwrap();
    assert!(report.integrity_ok && report.foreign_keys_ok);
    assert_eq!(report.schema_version, 10);
    assert_eq!(
        IndexGenerationRepo::published_generation(&restored).unwrap(),
        generation
    );
    let restored_generation = IndexGenerationRepo::get(&restored, generation)
        .unwrap()
        .unwrap();
    assert_eq!(restored_generation.state, GenerationState::Published);
    assert_eq!(
        restored_generation.manifest_sha256.as_deref(),
        Some("cafebabe")
    );
    assert_eq!(restored_generation.asset_count, ASSETS);
    assert_eq!(restored_generation.vector_count, ASSETS);

    let assets: i64 = restored
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .unwrap();
    let vectors: i64 = restored
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = ?1",
            params![generation],
            |row| row.get(0),
        )
        .unwrap();
    let legacy_rows: i64 = restored
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = ?1",
            params![LEGACY_GENERATION_ID],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!((assets, vectors, legacy_rows), (ASSETS, ASSETS, 0));
}

fn remove_sidecars(db_path: &Path) {
    for suffix in ["-wal", "-shm"] {
        let _ = std::fs::remove_file(PathBuf::from(format!("{}{suffix}", db_path.display())));
    }
}
