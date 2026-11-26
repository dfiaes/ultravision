//! F3.9: the `person_merges` undo log (migration 0006) records and undoes a merge.

use uv_db::{MergeFaceState, NewPersonMerge, PersonMergeRepo, open_in_memory, run_migrations};

fn sample_merge() -> NewPersonMerge {
    NewPersonMerge {
        target_person_id: 1,
        source_person_id: 2,
        source_name: "Carlão".to_owned(),
        faces: vec![MergeFaceState {
            face_id: 102,
            asset_id: Some(7),
            bbox: [0.3, 0.3, 0.2, 0.2],
            person_id: Some(2),
            locked: false,
        }],
        created_at: 1_700_000_000_000,
    }
}

#[test]
fn person_merges_migration_is_idempotent_and_reaches_current_version() {
    let mut conn = open_in_memory().expect("open in-memory db");
    let version: u32 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get(0),
        )
        .expect("schema version");
    assert_eq!(version, 10, "migration 0010 must be applied");
    assert_eq!(
        run_migrations(&mut conn).expect("re-run migrations"),
        10,
        "a second run must be a no-op"
    );
    let table: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'person_merges'",
            [],
            |row| row.get(0),
        )
        .expect("person_merges table");
    assert_eq!(table, 1);
}

#[test]
fn person_merge_log_round_trips_faces_and_undo_stamps_once() {
    let conn = open_in_memory().expect("open in-memory db");
    let id = PersonMergeRepo::insert(&conn, &sample_merge()).expect("insert merge");

    let record = PersonMergeRepo::get(&conn, id)
        .expect("get merge")
        .expect("merge record");
    assert_eq!(record.target_person_id, 1);
    assert_eq!(record.source_person_id, 2);
    assert_eq!(record.source_name, "Carlão");
    assert_eq!(record.faces.len(), 1);
    assert_eq!(record.faces[0].face_id, 102);
    assert!(!record.is_undone());

    // A reloaded catalog re-creates face rows with new ids: the bbox match keeps undo working.
    assert!(record.faces[0].matches(7, 999, [0.3, 0.3, 0.2, 0.2]));
    assert!(!record.faces[0].matches(8, 999, [0.3, 0.3, 0.2, 0.2]));
    assert!(!record.faces[0].matches(7, 999, [0.7, 0.7, 0.2, 0.2]));

    let recent = PersonMergeRepo::list_recent(&conn, 10).expect("list merges");
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].id, id);

    assert!(
        PersonMergeRepo::mark_undone(&conn, id, 1_700_000_000_500).expect("mark undone"),
        "the first undo must stamp the row"
    );
    assert!(
        !PersonMergeRepo::mark_undone(&conn, id, 1_700_000_000_600).expect("second mark"),
        "a second undo must not re-stamp an undone merge"
    );
    let record = PersonMergeRepo::get(&conn, id)
        .expect("get merge")
        .expect("merge record");
    assert!(record.is_undone());
    assert_eq!(record.undone_at, Some(1_700_000_000_500));
}
