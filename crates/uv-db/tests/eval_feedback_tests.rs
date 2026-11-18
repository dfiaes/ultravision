//! F6.20: human search feedback persists, updates in place and cascades with the asset.

use rusqlite::params;
use uv_db::{EvalFeedbackRepo, NewEvalFeedback};

fn setup() -> (uv_db::rusqlite::Connection, i64) {
    let conn = uv_db::open_in_memory().expect("in-memory db");
    conn.execute(
        "INSERT INTO volumes (id, label, kind, state) VALUES ('root:E:/x', 'x', 'fixed', 'online')",
        [],
    )
    .expect("volume");
    conn.execute(
        "INSERT INTO assets
           (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
            created_at, updated_at)
         VALUES ('root:E:/x', 'a.jpg', 'a.jpg', 'photo', 1, 1, 'ready', 1, 1)",
        [],
    )
    .expect("asset");
    let asset = conn.last_insert_rowid();
    (conn, asset)
}

fn feedback(asset: i64, grade: Option<u8>, verdict: &str, now: i64) -> NewEvalFeedback {
    NewEvalFeedback {
        query_norm: "praia".to_owned(),
        query_text: "praia".to_owned(),
        asset_id: asset,
        grade,
        verdict: verdict.to_owned(),
        terms_json: Some(r#"["biquini"]"#.to_owned()),
        context: Some("não era piscina".to_owned()),
        search_mode: Some("fast".to_owned()),
        model_ids_json: None,
        now_ms: now,
    }
}

#[test]
fn upsert_updates_in_place_and_preserves_created_at() {
    let (conn, asset) = setup();
    EvalFeedbackRepo::upsert(&conn, &feedback(asset, Some(2), "graded", 100)).expect("insert");
    let first = EvalFeedbackRepo::get(&conn, "praia", asset)
        .expect("get")
        .expect("row");
    assert_eq!(first.grade, Some(2));
    assert_eq!(first.verdict, "graded");
    assert_eq!(first.source, "human");
    assert_eq!(first.created_at_ms, 100);

    EvalFeedbackRepo::upsert(&conn, &feedback(asset, Some(0), "irrelevant", 200)).expect("update");
    let updated = EvalFeedbackRepo::get(&conn, "praia", asset)
        .expect("get")
        .expect("row");
    assert_eq!(updated.grade, Some(0));
    assert_eq!(updated.verdict, "irrelevant");
    assert_eq!(updated.created_at_ms, 100);
    assert_eq!(updated.updated_at_ms, 200);
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM eval_feedback", [], |row| row.get(0))
        .expect("count");
    assert_eq!(count, 1, "the pair must update in place");
    assert_eq!(
        EvalFeedbackRepo::list_for_query(&conn, "praia")
            .expect("list")
            .len(),
        1
    );
}

#[test]
fn feedback_is_scoped_by_query_and_asset() {
    let (conn, asset) = setup();
    conn.execute(
        "INSERT INTO assets
           (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
            created_at, updated_at)
         VALUES ('root:E:/x', 'b.jpg', 'b.jpg', 'photo', 1, 1, 'ready', 1, 1)",
        [],
    )
    .expect("second asset");
    let second = conn.last_insert_rowid();

    EvalFeedbackRepo::upsert(&conn, &feedback(asset, Some(0), "irrelevant", 100))
        .expect("first asset");
    let mut other = feedback(second, Some(2), "graded", 101);
    other.query_norm = "piscina".to_owned();
    other.query_text = "piscina".to_owned();
    EvalFeedbackRepo::upsert(&conn, &other).expect("second asset");

    assert_eq!(
        EvalFeedbackRepo::list_for_query(&conn, "praia")
            .expect("praia")
            .len(),
        1
    );
    assert_eq!(
        EvalFeedbackRepo::list_for_query(&conn, "piscina")
            .expect("piscina")
            .len(),
        1
    );
    assert!(
        EvalFeedbackRepo::get(&conn, "praia", second)
            .expect("get")
            .is_none(),
        "feedback for one asset must not leak to another asset"
    );
    assert!(
        EvalFeedbackRepo::get(&conn, "piscina", asset)
            .expect("get")
            .is_none(),
        "feedback for one query must not leak to another query"
    );
}

#[test]
fn delete_and_asset_cascade_remove_feedback() {
    let (conn, asset) = setup();
    EvalFeedbackRepo::upsert(&conn, &feedback(asset, Some(1), "relevant", 100)).expect("insert");
    assert!(EvalFeedbackRepo::delete(&conn, "praia", asset).expect("delete"));
    assert!(
        EvalFeedbackRepo::get(&conn, "praia", asset)
            .expect("get")
            .is_none()
    );

    EvalFeedbackRepo::upsert(&conn, &feedback(asset, Some(1), "relevant", 200)).expect("insert");
    conn.execute("DELETE FROM assets WHERE id = ?1", params![asset])
        .expect("delete asset");
    let remaining: i64 = conn
        .query_row("SELECT COUNT(*) FROM eval_feedback", [], |row| row.get(0))
        .expect("count");
    assert_eq!(remaining, 0, "asset deletion must cascade to feedback");
}
