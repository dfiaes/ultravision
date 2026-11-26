//! Gravação atômica de telemetria de busca (UV2-36c).

use uv_core::{SearchMode, UvError};
use uv_db::{
    NewSearchEvent, NewSearchImpression, SearchRepo, open_in_memory, rusqlite::Connection,
};

fn setup() -> (Connection, i64) {
    let conn = open_in_memory().expect("in-memory db");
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
    let asset_id = conn.last_insert_rowid();
    (conn, asset_id)
}

fn event(query: &str) -> NewSearchEvent {
    NewSearchEvent {
        query: query.to_owned(),
        filters_json: Some(r#"{"kind":"photo"}"#.to_owned()),
        mode: SearchMode::Fast,
        planner: "deterministic".to_owned(),
        result_count: Some(2),
        latency_ms: Some(12),
        created_at: 1_700_000_008_000,
    }
}

fn impression(asset_id: i64, rank: i32) -> NewSearchImpression {
    NewSearchImpression {
        event_id: 0,
        asset_id,
        ts_ms: Some(2500),
        rank,
        score: Some(0.95),
        channel: Some("visual".to_owned()),
        clicked: false,
        dwell_ms: None,
        feedback: None,
    }
}

fn count(conn: &Connection, table: &str) -> i64 {
    conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
        row.get(0)
    })
    .expect("count rows")
}

fn stored_impressions(conn: &Connection, event_id: i64) -> Vec<(i64, i64, i32, i64)> {
    let mut stmt = conn
        .prepare(
            "SELECT event_id, asset_id, rank, clicked
             FROM search_impressions WHERE event_id = ?1 ORDER BY rank",
        )
        .expect("prepare impressions");
    stmt.query_map([event_id], |row| {
        Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
    })
    .expect("query impressions")
    .collect::<Result<Vec<_>, _>>()
    .expect("collect impressions")
}

#[test]
fn event_and_impressions_commit_together_with_generated_event_id() {
    let (conn, asset_id) = setup();
    let mut first = impression(asset_id, 0);
    first.clicked = true;
    first.dwell_ms = Some(1500);
    first.feedback = Some("up".to_owned());
    let impressions = vec![first, impression(asset_id, 1)];

    let event_id =
        SearchRepo::log_search_event_with_impressions(&conn, &event("praia"), &impressions)
            .expect("atomic telemetry batch");

    assert!(conn.is_autocommit());
    assert_eq!(count(&conn, "search_events"), 1);
    let stored_event: (String, String, i64) = conn
        .query_row(
            "SELECT query, mode, created_at FROM search_events WHERE id = ?1",
            [event_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .expect("stored event");
    assert_eq!(
        stored_event,
        ("praia".to_owned(), "fast".to_owned(), 1_700_000_008_000)
    );
    assert_eq!(
        stored_impressions(&conn, event_id),
        vec![(event_id, asset_id, 0, 1), (event_id, asset_id, 1, 0)]
    );
}

#[test]
fn impression_failure_rolls_back_event_and_prior_impressions() {
    let (conn, asset_id) = setup();
    let impressions = vec![impression(asset_id, 0), impression(asset_id + 1_000_000, 1)];

    let result =
        SearchRepo::log_search_event_with_impressions(&conn, &event("praia"), &impressions);

    assert!(matches!(result, Err(UvError::Database(_))));
    assert_eq!(count(&conn, "search_events"), 0);
    assert_eq!(count(&conn, "search_impressions"), 0);
    assert!(conn.is_autocommit());
}

#[test]
fn batch_of_one_hundred_impressions_commits() {
    let (conn, asset_id) = setup();
    let impressions = (0..100)
        .map(|rank| impression(asset_id, rank))
        .collect::<Vec<_>>();

    let event_id =
        SearchRepo::log_search_event_with_impressions(&conn, &event("praia"), &impressions)
            .expect("100-impression batch");

    let stored = stored_impressions(&conn, event_id);
    assert_eq!(stored.len(), 100);
    for (rank, row) in stored.into_iter().enumerate() {
        assert_eq!(row, (event_id, asset_id, rank as i32, 0));
    }
    assert_eq!(count(&conn, "search_events"), 1);
    assert_eq!(count(&conn, "search_impressions"), 100);
}

#[test]
fn legacy_logging_apis_remain_compatible() {
    let (conn, asset_id) = setup();
    let event_id = SearchRepo::log_search_event(&conn, &event("praia")).expect("legacy event");
    let impression_id = SearchRepo::log_impression(
        &conn,
        &NewSearchImpression {
            event_id,
            ..impression(asset_id, 7)
        },
    )
    .expect("legacy impression");

    assert!(event_id > 0);
    assert!(impression_id > 0);
    assert_eq!(
        stored_impressions(&conn, event_id),
        vec![(event_id, asset_id, 7, 0)]
    );
}

#[test]
fn batch_rejects_preassigned_event_id_without_writing() {
    let (conn, asset_id) = setup();
    let mut imp = impression(asset_id, 0);
    imp.event_id = 42;

    let result = SearchRepo::log_search_event_with_impressions(&conn, &event("praia"), &[imp]);

    assert!(matches!(result, Err(UvError::InvalidInput(_))));
    assert_eq!(count(&conn, "search_events"), 0);
    assert_eq!(count(&conn, "search_impressions"), 0);
}

#[test]
fn batch_rejects_duplicate_or_out_of_order_rankings_without_writing() {
    let (conn, asset_id) = setup();
    let cases: &[&[i32]] = &[&[0, 0], &[1, 0], &[0, 2, 1]];
    for ranks in cases {
        let impressions = ranks
            .iter()
            .map(|&rank| impression(asset_id, rank))
            .collect::<Vec<_>>();
        let result =
            SearchRepo::log_search_event_with_impressions(&conn, &event("praia"), &impressions);
        assert!(
            matches!(result, Err(UvError::InvalidInput(_))),
            "ranks {ranks:?}"
        );
    }
    assert_eq!(count(&conn, "search_events"), 0);
    assert_eq!(count(&conn, "search_impressions"), 0);
}

#[test]
fn batch_rejects_negative_ranking_without_writing() {
    let (conn, asset_id) = setup();
    let result = SearchRepo::log_search_event_with_impressions(
        &conn,
        &event("praia"),
        &[impression(asset_id, -1)],
    );

    assert!(matches!(result, Err(UvError::InvalidInput(_))));
    assert_eq!(count(&conn, "search_events"), 0);
}

#[test]
fn batch_rejects_empty_payload_without_writing() {
    let (conn, asset_id) = setup();
    let empty_batch = SearchRepo::log_search_event_with_impressions(&conn, &event("praia"), &[]);
    assert!(matches!(empty_batch, Err(UvError::InvalidInput(_))));

    let empty_query = SearchRepo::log_search_event_with_impressions(
        &conn,
        &event("   "),
        &[impression(asset_id, 0)],
    );
    assert!(matches!(empty_query, Err(UvError::InvalidInput(_))));
    assert_eq!(count(&conn, "search_events"), 0);
    assert_eq!(count(&conn, "search_impressions"), 0);
}

#[test]
fn failed_batch_inside_outer_transaction_preserves_outer_writes() {
    let (mut conn, asset_id) = setup();
    let tx = conn.transaction().expect("outer transaction");
    let outer_event_id =
        SearchRepo::log_search_event(&tx, &event("consulta externa")).expect("outer event");
    let impressions = vec![impression(asset_id, 0), impression(asset_id + 1_000_000, 1)];

    let result = SearchRepo::log_search_event_with_impressions(&tx, &event("praia"), &impressions);

    assert!(matches!(result, Err(UvError::Database(_))));
    assert_eq!(count(&tx, "search_events"), 1);
    assert_eq!(count(&tx, "search_impressions"), 0);
    tx.commit().expect("outer commit");
    let stored_query: String = conn
        .query_row(
            "SELECT query FROM search_events WHERE id = ?1",
            [outer_event_id],
            |row| row.get(0),
        )
        .expect("outer event remains");
    assert_eq!(stored_query, "consulta externa");
}

#[test]
fn impressions_batch_for_existing_event_is_atomic() {
    let (conn, asset_id) = setup();
    let event_id = SearchRepo::log_search_event(&conn, &event("praia")).expect("event");
    let impressions = (0..50)
        .map(|rank| impression(asset_id, rank))
        .collect::<Vec<_>>();

    let written =
        SearchRepo::log_impressions_for_event(&conn, event_id, &impressions).expect("batch");
    assert_eq!(written, 50);
    assert_eq!(count(&conn, "search_impressions"), 50);
    assert_eq!(stored_impressions(&conn, event_id).len(), 50);

    let mut out_of_order = impressions.clone();
    out_of_order.push(impression(asset_id, 10));
    let failed = SearchRepo::log_impressions_for_event(&conn, event_id, &out_of_order);
    assert!(matches!(failed, Err(UvError::InvalidInput(_))));
    assert_eq!(count(&conn, "search_impressions"), 50, "no partial write");
}

#[test]
fn impressions_batch_rejects_unknown_event_and_foreign_event_ids() {
    let (conn, asset_id) = setup();
    let event_id = SearchRepo::log_search_event(&conn, &event("praia")).expect("event");

    let mut foreign = impression(asset_id, 0);
    foreign.event_id = event_id + 1;
    let mismatched = SearchRepo::log_impressions_for_event(&conn, event_id, &[foreign]);
    assert!(matches!(mismatched, Err(UvError::InvalidInput(_))));

    let missing =
        SearchRepo::log_impressions_for_event(&conn, event_id + 99, &[impression(asset_id, 0)]);
    assert!(matches!(missing, Err(UvError::Database(_))));
    assert_eq!(count(&conn, "search_impressions"), 0);
}
