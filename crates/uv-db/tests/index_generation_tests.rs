//! UV2-104: index generation registry, atomic publish and 10k backup/restore.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use uv_db::{
    GenerationState, IndexGenerationRepo, LEGACY_GENERATION_ID, db_check, open_in_memory, open_ro,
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

/// Inserts one asset/vector pair without going through the repositories, for speed.
fn seed_asset_vector(
    conn: &Connection,
    asset_id: i64,
    generation: i64,
    embedding: &[u8],
) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO assets
           (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status, created_at, updated_at)
         VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
        params![asset_id, format!("asset-{asset_id}.jpg")],
    )?;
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

    IndexGenerationRepo::publish(&conn, build).unwrap();

    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
    );
    let old = IndexGenerationRepo::get(&conn, 1).unwrap().unwrap();
    let new = IndexGenerationRepo::get(&conn, build).unwrap().unwrap();
    assert_eq!(old.state, GenerationState::Retired);
    assert_eq!(new.state, GenerationState::Published);
    assert_eq!(new.base_generation, Some(1));
    assert_eq!(new.vector_count, 1, "recomputed from vec_map");
    assert_eq!(new.manifest_sha256.as_deref(), Some("deadbeef"));

    // Re-publishing a retired generation is rejected and changes nothing.
    assert!(IndexGenerationRepo::publish(&conn, 1).is_err());
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        build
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
    seed_asset_vector(&conn, 2, build, &[2u8; 16]).unwrap();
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
    IndexGenerationRepo::publish(&conn, generation).unwrap();
    assert_eq!(
        IndexGenerationRepo::published_generation(&conn).unwrap(),
        generation
    );
    assert_eq!(db_check(&conn).unwrap().schema_version, 9);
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
    assert_eq!(backup_report.schema_version, 9);

    let restored_path = tmp.dir.join("restored").join("library.db");
    std::fs::create_dir_all(restored_path.parent().unwrap()).unwrap();
    std::fs::copy(&backup_path, &restored_path).unwrap();
    remove_sidecars(&restored_path);

    let restored = open_rw(&restored_path).unwrap();
    let report = db_check(&restored).unwrap();
    assert!(report.integrity_ok && report.foreign_keys_ok);
    assert_eq!(report.schema_version, 9);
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
