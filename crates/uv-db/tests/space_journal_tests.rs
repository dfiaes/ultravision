//! UV2-104 P0: persistent vector tombstones, atomic deletion, and replay protection.

use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use uv_core::{RefKind, Space};
use uv_db::{
    GenerationState, IndexGenerationRepo, NewVectorEntry, SearchRepo, SpaceJournalOperation,
    SpaceJournalRepo, VectorTombstone, VectorTombstoneFilter, db_check, open_in_memory,
    run_migrations,
};

fn tombstone(asset_id: i64, created_at: i64, deleted_at: i64) -> VectorTombstone {
    VectorTombstone {
        operation: SpaceJournalOperation::Delete,
        space: Space::Visual,
        model_id: "test-embed".to_owned(),
        asset_id,
        ref_kind: RefKind::Photo,
        ref_id: Some(asset_id),
        scene_id: None,
        frame_id: None,
        ts_ms: None,
        vector_created_at_ms: created_at,
        deleted_at_ms: deleted_at,
    }
}

fn seed_asset(conn: &Connection, asset_id: i64) {
    conn.execute(
        "INSERT INTO assets
           (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status, created_at, updated_at)
         VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
        params![asset_id, format!("asset-{asset_id}.jpg")],
    )
    .unwrap();
}

fn seed_vector(
    conn: &Connection,
    asset_id: i64,
    generation: i64,
    space: Space,
    model_id: &str,
    created_at: i64,
) {
    SearchRepo::insert_vector_in_generation(
        conn,
        &NewVectorEntry {
            space,
            embedding: vec![7; 16],
            ref_kind: if space == Space::Face {
                RefKind::Face
            } else {
                RefKind::Photo
            },
            ref_id: Some(asset_id),
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: model_id.to_owned(),
            dim: 4,
            created_at,
            full_blob_f16: (space != Space::Face).then(|| vec![0; 8]),
        },
        Some(generation),
    )
    .unwrap();
}

fn count(conn: &Connection, table: &str) -> i64 {
    conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
        row.get(0)
    })
    .unwrap()
}

#[test]
fn migration_0010_is_idempotent_and_keeps_0009_checksum_locked() {
    let mut conn = open_in_memory().unwrap();
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
    assert!(SpaceJournalRepo::journal_schema_present(&conn).unwrap());

    let recorded_0009: String = conn
        .query_row(
            "SELECT checksum FROM schema_migrations WHERE version = 9",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let expected_0009 = format!(
        "{:x}",
        Sha256::digest(
            include_str!("../migrations/0009_index_generations.sql")
                .replace("\r\n", "\n")
                .as_bytes()
        )
    );
    assert_eq!(recorded_0009, expected_0009);
    assert_eq!(run_migrations(&mut conn).unwrap(), 10);

    // Old Windows builds hashed the CRLF checkout. The current build normalizes to LF but must
    // still accept a database written with the legacy checksum (1.x -> 2.0 upgrade).
    let migration_0009 = include_str!("../migrations/0009_index_generations.sql");
    let lf = migration_0009.replace("\r\n", "\n");
    let legacy_crlf = format!("{:x}", Sha256::digest(lf.replace('\n', "\r\n").as_bytes()));
    conn.execute(
        "UPDATE schema_migrations SET checksum = ?1 WHERE version = 9",
        [legacy_crlf],
    )
    .unwrap();
    assert_eq!(
        run_migrations(&mut conn).unwrap(),
        10,
        "legacy CRLF checksum must remain accepted"
    );

    // Journal evidence cannot be rewritten or erased through ordinary DML.
    SpaceJournalRepo::record_delete(&conn, &tombstone(1, 1000, 2000)).unwrap();
    let err = conn
        .execute(
            "UPDATE space_journal SET deleted_at_ms = deleted_at_ms + 1",
            [],
        )
        .unwrap_err();
    assert!(err.to_string().contains("append-only"));
    let err = conn
        .execute("DELETE FROM space_journal WHERE id = 1", [])
        .unwrap_err();
    assert!(err.to_string().contains("append-only"));
}

#[test]
fn journal_rejects_insert_or_replace_with_recursive_triggers_off() {
    let conn = open_in_memory().unwrap();
    conn.execute_batch("PRAGMA recursive_triggers = OFF;")
        .unwrap();
    let recursive_triggers: i64 = conn
        .query_row("PRAGMA recursive_triggers", [], |row| row.get(0))
        .unwrap();
    assert_eq!(recursive_triggers, 0);

    let original = tombstone(42, 1000, 2000);
    let id = SpaceJournalRepo::record_delete(&conn, &original).unwrap();
    let err = conn
        .execute(
            "INSERT OR REPLACE INTO space_journal
               (id, operation, space, model_id, asset_id, ref_kind, ref_id, scene_id, frame_id,
                ts_ms, vector_created_at_ms, deleted_at_ms)
             VALUES (?1, 'delete', 'visual', 'replacement', 99, 'photo', 99, NULL, NULL, NULL,
                     1000, 3000)",
            params![id],
        )
        .unwrap_err();
    assert!(err.to_string().contains("append-only"));
    assert_eq!(count(&conn, "space_journal"), 1);

    let preserved = SpaceJournalRepo::latest_for_identity(&conn, &original)
        .unwrap()
        .unwrap();
    assert_eq!(preserved.id, id);
    assert_eq!(preserved.model_id, original.model_id);
    assert_eq!(preserved.deleted_at_ms, original.deleted_at_ms);
}

#[test]
fn migration_0010_upgrades_an_existing_schema_9_without_touching_vectors() {
    let mut conn = open_in_memory().unwrap();
    conn.execute_batch(
        "DROP TRIGGER space_journal_no_update;
         DROP TRIGGER space_journal_no_delete;
         DROP TABLE space_journal;
         DELETE FROM schema_migrations WHERE version = 10;",
    )
    .unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1000);

    assert_eq!(run_migrations(&mut conn).unwrap(), 10);
    assert_eq!(count(&conn, "vec_map"), 1);
    assert_eq!(count(&conn, "space_journal"), 0);
    assert!(db_check(&conn).unwrap().integrity_ok);
}

#[test]
fn journal_records_and_queries_exact_identity_including_null_fields() {
    let conn = open_in_memory().unwrap();
    let deleted = tombstone(42, 1000, 2000);
    let id = SpaceJournalRepo::record_delete(&conn, &deleted).unwrap();
    assert_eq!(id, 1);
    assert_eq!(SpaceJournalRepo::latest_id(&conn).unwrap(), Some(1));

    let entry = SpaceJournalRepo::latest_for_identity(&conn, &deleted)
        .unwrap()
        .unwrap();
    assert_eq!(entry.id, id);
    assert_eq!(entry.operation, SpaceJournalOperation::Delete);
    assert_eq!(entry.space, Space::Visual);
    assert_eq!(entry.model_id, "test-embed");
    assert_eq!(entry.asset_id, 42);
    assert_eq!(entry.ref_kind, RefKind::Photo);
    assert_eq!(entry.ref_id, Some(42));
    assert_eq!(entry.scene_id, None);
    assert_eq!(entry.frame_id, None);
    assert_eq!(entry.ts_ms, None);
    assert_eq!(entry.vector_created_at_ms, 1000);
    assert_eq!(entry.deleted_at_ms, 2000);
    assert!(SpaceJournalRepo::is_deleted(&conn, &deleted).unwrap());

    let mut other_ref = deleted.clone();
    other_ref.ref_id = Some(99);
    assert!(!SpaceJournalRepo::is_deleted(&conn, &other_ref).unwrap());
    let mut other_scene = deleted.clone();
    other_scene.scene_id = Some(7);
    assert!(!SpaceJournalRepo::is_deleted(&conn, &other_scene).unwrap());

    // Deletion is version-aware: a deliberately newer vector is not the deleted version.
    let newer = tombstone(42, 2001, 2001);
    assert!(!SpaceJournalRepo::is_deleted(&conn, &newer).unwrap());

    assert_eq!(
        SpaceJournalRepo::list(&conn, &VectorTombstoneFilter::asset(42))
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        SpaceJournalRepo::list(
            &conn,
            &VectorTombstoneFilter::space_model(Space::Visual, "test-embed")
        )
        .unwrap()
        .len(),
        1
    );
    assert!(
        SpaceJournalRepo::list_since(&conn, 1, 10)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn targeted_delete_removes_every_space_and_generation_atomically() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_asset(&conn, 2);
    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1000);
    seed_vector(&conn, 1, 1, Space::Text, "test-embed", 1100);
    seed_vector(&conn, 1, 1, Space::Face, "test-face", 1200);
    seed_vector(&conn, 1, build, Space::Visual, "test-embed", 1300);
    seed_vector(&conn, 2, 1, Space::Visual, "test-embed", 1400);

    // A journal failure must roll back payload deletion too.
    conn.execute_batch(
        "CREATE TEMP TRIGGER fail_journal
         BEFORE INSERT ON space_journal
         BEGIN SELECT RAISE(ABORT, 'journal boom'); END;",
    )
    .unwrap();
    let err = SpaceJournalRepo::delete_vectors(&conn, &VectorTombstoneFilter::asset(1), 5000)
        .unwrap_err();
    assert!(err.to_string().contains("journal boom"));
    assert_eq!(count(&conn, "vec_map"), 5);
    assert_eq!(count(&conn, "space_journal"), 0);
    conn.execute_batch("DROP TRIGGER fail_journal").unwrap();

    let removed =
        SpaceJournalRepo::delete_vectors(&conn, &VectorTombstoneFilter::asset(1), 5000).unwrap();
    assert_eq!(removed, 4);
    assert_eq!(count(&conn, "vec_map"), 1);
    assert_eq!(count(&conn, "vec_visual"), 1);
    assert_eq!(count(&conn, "vec_text"), 0);
    assert_eq!(count(&conn, "vec_face"), 0);
    assert_eq!(count(&conn, "vec_full_blobs"), 1);
    assert_eq!(count(&conn, "space_journal"), 4);
    assert_eq!(
        IndexGenerationRepo::get(&conn, build)
            .unwrap()
            .unwrap()
            .state,
        GenerationState::Building
    );
    assert!(db_check(&conn).unwrap().integrity_ok);
}

#[test]
fn reinsert_after_a_same_millisecond_delete_uses_a_newer_logical_version() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1000);
    assert_eq!(
        SpaceJournalRepo::delete_vectors(&conn, &VectorTombstoneFilter::asset(1), 5000).unwrap(),
        1
    );

    let replacement = NewVectorEntry {
        space: Space::Visual,
        embedding: vec![9; 16],
        ref_kind: RefKind::Photo,
        ref_id: Some(1),
        asset_id: 1,
        scene_id: None,
        frame_id: None,
        ts_ms: None,
        model_id: "test-embed".to_owned(),
        dim: 4,
        // This is the same wall-clock timestamp used by the delete above.
        created_at: 5000,
        full_blob_f16: None,
    };
    SearchRepo::insert_vector(&conn, &replacement).unwrap();
    let created_at: i64 = conn
        .query_row(
            "SELECT created_at FROM vec_map WHERE asset_id = 1 AND generation = 1",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(created_at, 5001, "the stored logical version must advance");
    let live = SearchRepo::load_vectors(&conn, Space::Visual, "test-embed").unwrap();
    assert_eq!(
        live.len(),
        1,
        "the replacement must not be hidden by its delete"
    );
    assert_eq!(
        SearchRepo::count_live_vectors(&conn, Space::Visual, "test-embed").unwrap(),
        1
    );

    // A second write reusing the original timestamp must also advance past the stored version.
    SearchRepo::insert_vector(&conn, &replacement).unwrap();
    let versions: Vec<i64> = conn
        .prepare("SELECT created_at FROM vec_map WHERE asset_id = 1 ORDER BY created_at")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(versions, vec![5001, 5002]);
}

#[test]
fn vector_delete_and_insert_join_an_existing_transaction() {
    let mut conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_asset(&conn, 2);
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1000);
    seed_vector(&conn, 2, 1, Space::Visual, "test-embed", 1100);

    let tx = conn.transaction().unwrap();
    assert_eq!(
        SearchRepo::delete_vectors_for_asset(&tx, 1, Space::Visual).unwrap(),
        1
    );
    assert_eq!(
        SearchRepo::delete_vectors_for_space(&tx, Space::Visual, "test-embed").unwrap(),
        1
    );
    SearchRepo::insert_vector(
        &tx,
        &NewVectorEntry {
            space: Space::Visual,
            embedding: vec![0xCC; 16],
            ref_kind: RefKind::Photo,
            ref_id: Some(1),
            asset_id: 1,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: "test-embed".to_owned(),
            dim: 4,
            created_at: 1000,
            full_blob_f16: None,
        },
    )
    .unwrap();
    assert_eq!(count(&tx, "vec_map"), 1);
    assert_eq!(count(&tx, "space_journal"), 2);
    tx.commit().unwrap();

    let live = SearchRepo::load_vectors(&conn, Space::Visual, "test-embed").unwrap();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].asset_id, 1);
    assert_eq!(live[0].embedding, vec![0xCC; 16]);
}

#[test]
fn count_live_vectors_is_distinct_published_and_tombstone_aware() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_asset(&conn, 2);
    seed_asset(&conn, 3);
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1000);
    // Same asset, different logical identity: DISTINCT asset_id must still count it once.
    conn.execute(
        "UPDATE vec_map SET ref_id = 101 WHERE asset_id = 1 AND generation = 1",
        [],
    )
    .unwrap();
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1100);
    seed_vector(&conn, 2, 1, Space::Visual, "test-embed", 1200);
    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    seed_vector(&conn, 3, build, Space::Visual, "test-embed", 1300);
    // Keep the deleted row physically present to exercise tombstone filtering, not just DELETE.
    SpaceJournalRepo::record_delete(&conn, &tombstone(2, 1200, 2000)).unwrap();

    assert_eq!(
        SearchRepo::count_live_vectors(&conn, Space::Visual, "test-embed").unwrap(),
        1
    );
    assert_eq!(
        SearchRepo::count_live_vectors(&conn, Space::Text, "test-embed").unwrap(),
        0
    );
}

#[test]
fn space_model_delete_is_isolated_and_empty_scope_is_rejected() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_vector(&conn, 1, 1, Space::Visual, "model-a", 1000);
    seed_vector(&conn, 1, 1, Space::Visual, "model-b", 1100);
    seed_vector(&conn, 1, 1, Space::Text, "model-a", 1200);

    assert!(
        SpaceJournalRepo::delete_vectors(&conn, &VectorTombstoneFilter::default(), 5000).is_err()
    );
    assert_eq!(
        SearchRepo::delete_vectors_for_space(&conn, Space::Visual, "model-a").unwrap(),
        1
    );
    assert_eq!(count(&conn, "vec_map"), 2);
    assert_eq!(count(&conn, "space_journal"), 1);
}

#[test]
fn publish_delta_replay_skips_rows_with_a_later_tombstone() {
    let conn = open_in_memory().unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .unwrap();
    seed_asset(&conn, 1);
    seed_asset(&conn, 2);
    seed_vector(&conn, 1, 1, Space::Visual, "test-embed", 1000);
    seed_vector(&conn, 2, 1, Space::Visual, "test-embed", 1100);

    // Simulate a stale base row plus its durable deletion record. The row remains physically
    // present so this test exercises replay/search filtering rather than ordinary DELETE.
    SpaceJournalRepo::record_delete(&conn, &tombstone(1, 1000, 2000)).unwrap();
    assert!(
        SearchRepo::load_vectors(&conn, Space::Visual, "test-embed")
            .unwrap()
            .iter()
            .all(|row| row.asset_id != 1)
    );

    let build = IndexGenerationRepo::start_build(&conn, None).unwrap();
    IndexGenerationRepo::publish(&conn, build).unwrap();
    let replayed: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = ?1 AND asset_id = 1",
            params![build],
            |row| row.get(0),
        )
        .unwrap();
    let live_delta: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = ?1 AND asset_id = 2",
            params![build],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(replayed, 0, "tombstoned source row must not be copied back");
    assert_eq!(live_delta, 1, "unrelated delta still replays");
    assert_eq!(
        IndexGenerationRepo::get(&conn, build)
            .unwrap()
            .unwrap()
            .vector_count,
        1
    );
    assert_eq!(count(&conn, "space_journal"), 1);
}
