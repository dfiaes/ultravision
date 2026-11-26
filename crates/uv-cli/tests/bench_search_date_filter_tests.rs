//! `bench search --filter date:YYYY..YYYY` coverage against a seeded SQLite library.
//!
//! The test mutates `assets.captured_at` directly (the fixture media carries no EXIF capture
//! date), then checks that the benchmark manifest records the CLI filter and that the same
//! converted [`uv_core::AssetFilter`] restricts retrieval to the requested years.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::params;
use uv_cli::{
    BenchFilter, BenchSearchArgs, CliSearchMode, IndexArgs, LabeledQuery, ensure_photos_fixture,
    expected_rel_path, resolve_library_paths, run_bench_search, run_index,
};
use uv_core::{AssetFilter, CancelToken, SearchMode, SearchRequest, SearchToken};
use uv_search::{SearchRuntime, SearchRuntimeOptions};

const MILLIS_PER_DAY: i64 = 86_400_000;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "uv-cli-date-filter-test-{name}-{}-{stamp}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn year_start_ms(year: i32) -> i64 {
    uv_search::days_from_civil(year, 1, 1) * MILLIS_PER_DAY
}

fn write_single_query(path: &Path) {
    let query = LabeledQuery {
        id: "q001".to_owned(),
        query: "cachorro na praia".to_owned(),
        mode: "fast".to_owned(),
        relevant_rel_paths: vec![expected_rel_path(0, 0)],
        expected_ts_ms: None,
    };
    fs::write(
        path,
        format!("{}\n", serde_json::to_string(&query).unwrap()),
    )
    .unwrap();
}

fn search_asset_ids(db_path: &Path, filters: AssetFilter) -> Vec<i64> {
    let runtime = SearchRuntime::open(
        db_path,
        SearchRuntimeOptions {
            mode: SearchMode::Fast,
            require_real: false,
            manager_config: None,
            channel_parallelism: 0,
        },
    )
    .expect("open search runtime");
    let cancel = CancelToken::new();
    let out = runtime
        .search(
            &SearchRequest {
                query: "cachorro na praia".to_owned(),
                mode: SearchMode::Fast,
                filters,
                limit: 10,
                group_into_moments: true,
            },
            SearchToken(1),
            &cancel,
            &mut |_| {},
        )
        .expect("run search");
    out.moments.into_iter().map(|moment| moment.asset).collect()
}

#[test]
fn bench_search_date_filter_restricts_retrieval_to_the_requested_years() {
    let temp = TempDirGuard::new("bench");
    let library = temp.path().join("library");
    let photos = temp.path().join("photos");

    ensure_photos_fixture(&photos, 10).unwrap();
    run_index(&IndexArgs {
        library: Some(library.clone()),
        root: Some(photos),
        limit: Some(10),
        profile: uv_cli::CliProfile::M0,
        json: false,
    })
    .expect("index fixture photos");

    let (db_path, _) = resolve_library_paths(&library);
    let ids: Vec<i64> = {
        let conn = uv_db::open_rw(&db_path).expect("open rw");
        let mut stmt = conn
            .prepare("SELECT id FROM assets ORDER BY id")
            .expect("prepare ids");
        let ids = stmt
            .query_map([], |row| row.get::<_, i64>(0))
            .expect("query ids")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect ids");
        assert_eq!(ids.len(), 10, "all fixture photos must be indexed");
        for (index, id) in ids.iter().enumerate() {
            // First half is outside the requested range, second half inside it.
            let captured_at = if index < 5 {
                year_start_ms(2019)
            } else {
                year_start_ms(2022)
            };
            conn.execute(
                "UPDATE assets SET captured_at = ?1 WHERE id = ?2",
                params![captured_at, id],
            )
            .expect("set captured_at");
        }
        ids
    };
    let (outside, inside) = ids.split_at(5);

    let queries = temp.path().join("queries.jsonl");
    write_single_query(&queries);

    let out = run_bench_search(&BenchSearchArgs {
        queries,
        repeat: 3,
        warmup: 1,
        library: Some(library),
        mode: CliSearchMode::Fast,
        require_real: false,
        allow_deterministic: true,
        query_cache: false,
        query_cache_capacity: 0,
        limit: 10,
        channel_parallelism: 0,
        first_card_ms: 50.0,
        p50_ms: 1_000.0,
        p95_ms: 5_000.0,
        filter: BenchFilter::Date {
            start_year: Some(2020),
            end_year: Some(2025),
        },
        during_ingest: None,
        during_ingest_limit: 32,
        ann: false,
        out: None,
        json: false,
    })
    .expect("bench search with a date filter");

    assert_eq!(out.manifest.filter, "date:2020..2025");
    assert_eq!(out.manifest.p50_budget_ms, 1_000.0);
    assert_eq!(out.manifest.p95_budget_ms, 5_000.0);
    assert_eq!(out.warm.count, 2);
    assert!(
        out.pass_p50_le_60ms,
        "the p50 gate must use the custom budget"
    );
    assert!(
        out.pass_p95_lt_150ms,
        "the p95 gate must use the custom budget"
    );

    let date_filter = uv_cli::commands::bench_asset_filter(&BenchFilter::Date {
        start_year: Some(2020),
        end_year: Some(2025),
    })
    .expect("convert date filter");
    let filtered_ids = search_asset_ids(&db_path, date_filter);
    assert!(
        !filtered_ids.is_empty(),
        "the in-range assets must be found"
    );
    assert!(
        filtered_ids.iter().all(|id| inside.contains(id)),
        "date filter leaked out-of-range assets: {filtered_ids:?} outside {outside:?}"
    );

    let unfiltered_ids = search_asset_ids(&db_path, AssetFilter::default());
    assert!(
        unfiltered_ids.iter().any(|id| outside.contains(id)),
        "the unfiltered search must still see out-of-range assets: {unfiltered_ids:?}"
    );
}
