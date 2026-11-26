//! Real-media `bench search --during-ingest` coverage on a temporary SQLite snapshot.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use uv_cli::{
    BenchFilter, BenchSearchArgs, CliSearchMode, IndexArgs, LabeledQuery, ensure_photos_fixture,
    expected_rel_path, run_bench_search, run_index,
};
use uv_db::open_ro;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "uv-cli-during-ingest-test-{name}-{}-{stamp}",
            std::process::id()
        ));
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

fn metadata(path: &Path) -> (u64, i64) {
    let metadata = fs::metadata(path).unwrap();
    let modified = metadata
        .modified()
        .unwrap()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    (metadata.len(), modified)
}

#[test]
fn bench_search_ingests_real_media_only_into_a_temporary_snapshot() {
    let temp = TempDirGuard::new("snapshot");
    let source_library = temp.path().join("source-library");
    let source_media = temp.path().join("source-media");
    let during_fixture = temp.path().join("during-fixture");
    let during_media = temp.path().join("during-media");
    ensure_photos_fixture(&source_media, 2).unwrap();
    ensure_photos_fixture(&during_fixture, 4).unwrap();
    fs::create_dir_all(&during_media).unwrap();
    fs::rename(&during_fixture, during_media.join("new-media")).unwrap();
    run_index(&IndexArgs {
        library: Some(source_library.clone()),
        root: Some(source_media),
        limit: None,
        profile: uv_cli::CliProfile::M0,
        json: false,
    })
    .expect("index source library");
    let (source_db, _) = uv_cli::resolve_library_paths(&source_library);
    let source_before = metadata(&source_db);

    let queries = temp.path().join("queries.jsonl");
    let labeled = [
        LabeledQuery {
            id: "q1".to_owned(),
            query: "cachorro na praia".to_owned(),
            mode: "fast".to_owned(),
            relevant_rel_paths: vec![expected_rel_path(0, 0)],
            expected_ts_ms: None,
        },
        LabeledQuery {
            id: "q2".to_owned(),
            query: "montanha coberta de neve".to_owned(),
            mode: "fast".to_owned(),
            relevant_rel_paths: vec![expected_rel_path(1, 0)],
            expected_ts_ms: None,
        },
    ];
    let jsonl = labeled
        .iter()
        .map(|query| serde_json::to_string(query).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&queries, format!("{jsonl}\n")).unwrap();

    let out_path = temp.path().join("bench-search.json");
    let out = run_bench_search(&BenchSearchArgs {
        queries,
        repeat: 30,
        warmup: 2,
        library: Some(source_library),
        mode: CliSearchMode::Fast,
        require_real: false,
        allow_deterministic: true,
        query_cache: false,
        query_cache_capacity: 0,
        limit: 10,
        channel_parallelism: 0,
        first_card_ms: 50.0,
        p50_ms: 60.0,
        p95_ms: 150.0,
        filter: BenchFilter::None,
        during_ingest: Some(during_media),
        during_ingest_limit: 4,
        ann: false,
        out: Some(out_path.clone()),
        json: false,
    })
    .expect("bench search with real concurrent ingest");

    let during = out.during_ingest.as_ref().expect("during-ingest report");
    assert!(during.real_media);
    assert!(!during.synthetic);
    assert_eq!(during.profile, "m0");
    assert!(!during.require_real);
    assert!(during.deterministic_fallback_allowed);
    assert_eq!(during.limit, 4);
    assert!(during.media_files_staged);
    assert_eq!(during.ingest.scanned, 4);
    assert!(during.ingest.added > 0);
    assert_eq!(during.search_samples, 56);
    assert_eq!(out.first_partial.count, 56);
    assert_eq!(during.sample_window_search_calls, 56);
    assert_eq!(during.sample_window, "measured_warm_search_passes");
    let measured_write = during.during_samples.assets_added > 0
        || during.during_samples.vectors_added > 0
        || during.during_samples.derivatives_added > 0
        || during.during_samples.jobs_reached_final_state > 0;
    assert!(
        measured_write,
        "expected at least one real ingest write during measured samples: {:?}",
        during.during_samples
    );
    assert_eq!(during.overlapped_with_search_samples, measured_write);
    if !measured_write {
        // With the deterministic embedder the measured window can finish before the first ingest
        // write lands; the overlap itself is proven with real models by UV2-103 and by the counter
        // unit tests. Here we only require the real ingest to have happened.
        assert!(during.ingest.added > 0);
    }
    assert!(during.source_metadata_unchanged);
    assert_eq!(
        during.source_state_verification,
        "read_only_db_and_wal_bytes_mtime_sha256"
    );
    assert!(during.temporary_files_removed);
    assert!(!Path::new(&during.snapshot_db).exists());
    assert_ne!(during.source_library_db, during.snapshot_db);
    assert_eq!(out.library_db, source_db.to_string_lossy().into_owned());
    assert_eq!(
        out.benchmark_snapshot_db.as_deref(),
        Some(during.snapshot_db.as_str())
    );
    assert_eq!(
        out.manifest.benchmark_db_scope,
        "temporary_snapshot_during_ingest"
    );
    assert_eq!(
        out.manifest.benchmark_snapshot_db.as_deref(),
        Some(during.snapshot_db.as_str())
    );
    assert_eq!(source_before, metadata(&source_db));
    assert_eq!(
        open_ro(&source_db)
            .unwrap()
            .query_row("SELECT COUNT(*) FROM assets", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        2
    );
    assert!(!out.manifest.require_real);
    assert!(out.manifest.deterministic_fallback_allowed);
    let cache = out.query_cache.expect("query cache diagnostics");
    assert_eq!(
        cache.capacity, 0,
        "during-ingest bench must exercise retrieval"
    );
    assert_eq!(cache.hits, 0);

    let decoded: uv_cli::BenchSearchOut =
        serde_json::from_str(&fs::read_to_string(out_path).unwrap()).unwrap();
    assert_eq!(decoded.queries_count, out.queries_count);
    assert_eq!(decoded.warm.count, out.warm.count);
    assert_eq!(
        decoded.during_ingest.as_ref().unwrap().source_library_db,
        during.source_library_db
    );
    assert_eq!(
        decoded.during_ingest.as_ref().unwrap().ingest.added,
        during.ingest.added
    );
}
