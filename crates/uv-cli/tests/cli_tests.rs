use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use uv_cli::{
    BenchIngestArgs, BenchSearchArgs, BenchThumbsArgs, CliSearchMode, DbCheckArgs, DuplicatesArgs,
    EvalArgs, IndexArgs, LabeledQuery, PeopleArgs, SearchArgs, SetupArgs,
    default_100_labeled_queries, ensure_photos_fixture, expected_rel_path, run_bench_ingest,
    run_bench_search, run_bench_thumbs, run_db_check, run_duplicates, run_eval, run_index,
    run_people, run_search, run_setup,
};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "uv-cli-test-{name}-{}-{}",
            std::process::id(),
            uv_db::now_unix_ms()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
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

#[test]
fn cli_subcommands_end_to_end() {
    let tmp = TempDirGuard::new("e2e");
    let lib_dir = tmp.path().join("library");
    let photos_dir = tmp.path().join("photos");

    // 1. Create 12 photos across the first 2 themes (10 + 2 -> total 12, then test --limit 10).
    let generated = ensure_photos_fixture(&photos_dir, 12).unwrap();
    assert_eq!(generated, 12);

    // 2. D2: db check
    let db_out = run_db_check(&DbCheckArgs {
        library: lib_dir.clone(),
        json: true,
    })
    .unwrap();
    assert!(db_out.integrity_ok);
    assert!(db_out.foreign_keys_ok);
    assert_eq!(db_out.schema_version, 1);
    assert_eq!(db_out.journal_mode.to_lowercase(), "wal");

    // 3. Index with --limit 10 (only first 10 files = theme 0 "cachorro na praia")
    let idx_out = run_index(&IndexArgs {
        library: lib_dir.clone(),
        root: photos_dir.clone(),
        limit: Some(10),
        profile: uv_cli::CliProfile::M0,
        json: true,
    })
    .unwrap();
    assert_eq!(idx_out.scanned, 10);
    assert_eq!(idx_out.added, 10);
    assert!(idx_out.thumbs_generated >= 10);
    assert!(idx_out.embeddings_computed >= 10);

    // Index all 12 without limit (incremental skip of unchanged 10 + add 2 new)
    let idx_all = run_index(&IndexArgs {
        library: lib_dir.clone(),
        root: photos_dir.clone(),
        limit: None,
        profile: uv_cli::CliProfile::M0,
        json: true,
    })
    .unwrap();
    assert_eq!(idx_all.scanned, 12);
    assert_eq!(idx_all.skipped_unchanged, 10);
    assert_eq!(idx_all.added, 2);

    // 4. Search fast & deep
    let search_fast = run_search(&SearchArgs {
        query: "cachorro na praia".to_owned(),
        library: lib_dir.clone(),
        mode: CliSearchMode::Fast,
        limit: 10,
        json: true,
    })
    .unwrap();
    assert!(!search_fast.moments.is_empty());
    assert!(
        search_fast.moments[0]
            .rel_path
            .contains("cachorro-na-praia"),
        "expected cachorro-na-praia top hit, got {:?}",
        search_fast.moments[0]
    );

    let search_deep = run_search(&SearchArgs {
        query: "montanha coberta de neve".to_owned(),
        library: lib_dir.clone(),
        mode: CliSearchMode::Deep,
        limit: 5,
        json: true,
    })
    .unwrap();
    assert!(!search_deep.moments.is_empty());

    // 5. Write a small 2-query JSONL matching the 2 themes and test bench search + eval
    let q_path = tmp.path().join("queries.jsonl");
    let all_100 = default_100_labeled_queries();
    assert_eq!(all_100.len(), 100);
    let q_two = [
        LabeledQuery {
            id: "q001".to_owned(),
            query: "cachorro na praia".to_owned(),
            mode: "fast".to_owned(),
            relevant_rel_paths: vec![expected_rel_path(0, 0)],
            expected_ts_ms: None,
        },
        LabeledQuery {
            id: "q002".to_owned(),
            query: "montanha coberta de neve".to_owned(),
            mode: "fast".to_owned(),
            relevant_rel_paths: vec![expected_rel_path(1, 0)],
            expected_ts_ms: None,
        },
    ];
    let jsonl = q_two
        .iter()
        .map(|q| serde_json::to_string(q).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&q_path, format!("{jsonl}\n")).unwrap();

    let bench_search_out = tmp.path().join("bench-search.json");
    let bs = run_bench_search(&BenchSearchArgs {
        queries: q_path.clone(),
        repeat: 8,
        warmup: 2,
        library: Some(lib_dir.clone()),
        mode: CliSearchMode::Fast,
        out: Some(bench_search_out.clone()),
        json: true,
    })
    .unwrap();
    assert_eq!(bs.queries_count, 2);
    assert_eq!(bs.warm.count, 12); // (8 - 2) * 2
    assert!(bs.cold_first_query_ms >= 0.0);
    assert!(bench_search_out.is_file());

    let eval_out_path = tmp.path().join("eval.json");
    let ev = run_eval(&EvalArgs {
        queries: q_path,
        library: Some(lib_dir.clone()),
        out: Some(eval_out_path.clone()),
        mode: CliSearchMode::Fast,
        json: true,
    })
    .unwrap();
    assert_eq!(ev.summary.queries_evaluated, 2);
    assert!(
        ev.summary.recall_at_10 >= 0.99,
        "recall_at_10={}, per_query={:?}",
        ev.summary.recall_at_10,
        ev.per_query
    );
    assert!(ev.summary.mrr >= 0.99);
    assert!(ev.summary.ndcg_at_10 >= 0.99);
    assert!(eval_out_path.is_file());
    assert!(eval_out_path.with_extension("md").is_file());

    // 6. Bench ingest (10 small photos) & bench thumbs (15 thumbs)
    let bi = run_bench_ingest(&BenchIngestArgs {
        root: tmp.path().join("mini-photos"),
        limit: 10,
        library: Some(tmp.path().join("mini-lib")),
        out: None,
        json: true,
    })
    .unwrap();
    assert_eq!(bi.photos_ingested, 10);
    assert!(bi.pass_le_600s);

    let bt = run_bench_thumbs(&BenchThumbsArgs {
        count: 15,
        out: None,
        json: true,
    })
    .unwrap();
    assert_eq!(bt.count, 15);
    assert_eq!(bt.cache_hits_verified, 15);
    assert!(bt.thumbs_per_min > 0.0);

    // 7. Invoke the compiled binary for `db check` and `search --json`
    let bin = env!("CARGO_BIN_EXE_uv-cli");
    let out_db = Command::new(bin)
        .args(["db", "check", "--library"])
        .arg(&lib_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out_db.status.success(), "uv-cli db check failed");
    let parsed_db: Value = serde_json::from_slice(&out_db.stdout).unwrap();
    assert_eq!(parsed_db["integrity_ok"], Value::Bool(true));
    assert_eq!(parsed_db["foreign_keys_ok"], Value::Bool(true));

    let out_search = Command::new(bin)
        .args(["search", "cachorro na praia", "--library"])
        .arg(&lib_dir)
        .args(["--mode", "fast", "--json"])
        .output()
        .unwrap();
    assert!(out_search.status.success(), "uv-cli search failed");
    let parsed_search: Value = serde_json::from_slice(&out_search.stdout).unwrap();
    assert!(
        !parsed_search["moments"].as_array().unwrap().is_empty(),
        "expected JSON moments from uv-cli binary"
    );
}

#[test]
fn cli_setup_duplicates_and_people_work_end_to_end() {
    let tmp = TempDirGuard::new("wave2");
    let lib_dir = tmp.path().join("library");
    let models_dir = tmp.path().join("models");
    let media_dir = tmp.path().join("media");
    fs::create_dir_all(&media_dir).unwrap();

    // 1. Setup initializes library DB, cache dir, and provisions verified compact models offline.
    let setup = run_setup(&SetupArgs {
        library: Some(lib_dir.clone()),
        models_dir: Some(models_dir.clone()),
        offline: true,
        latest: false,
        strict: false,
        auto_cuda: false,
        cuda: false,
        bundle_cuda: false,
        json: true,
    })
    .unwrap();
    assert_eq!(setup.integrity_ok, Some(true));
    assert_eq!(setup.foreign_keys_ok, Some(true));
    assert!(setup.verified_models >= 1);
    assert!(Path::new(&setup.manifest_path).is_file());

    // 2. Seed two identical photos (exact duplicate) and a warm portrait image, then index with Full profile.
    ensure_photos_fixture(&media_dir, 2).unwrap();
    let src_photo = media_dir.join("theme-000/000-cachorro-na-praia-00.jpg");
    let dup_photo = media_dir.join("theme-000/000-cachorro-na-praia-copia.jpg");
    fs::copy(&src_photo, &dup_photo).unwrap();

    let idx = run_index(&IndexArgs {
        library: lib_dir.clone(),
        root: media_dir.clone(),
        limit: None,
        profile: uv_cli::CliProfile::Full,
        json: true,
    })
    .unwrap();
    assert_eq!(idx.added, 3);

    // 3. Duplicates command finds the exact duplicate pair.
    let dups = run_duplicates(&DuplicatesArgs {
        library: lib_dir.clone(),
        phash_max_distance: 6,
        visual_threshold: 0.92,
        json: true,
    })
    .unwrap();
    assert!(dups.total_groups >= 1);
    assert!(dups.total_duplicate_assets >= 2);

    // 4. Seed a face + person and verify `people` subcommand + binary CLI invocation for setup/duplicates/people.
    let (db_path, _) = uv_cli::resolve_library_paths(&lib_dir);
    {
        let conn = uv_db::open_rw(&db_path).unwrap();
        let pid = uv_db::PersonFaceRepo::create_person(&conn, "Maria", 1000).unwrap();
        let aid: i64 = conn
            .query_row("SELECT id FROM assets ORDER BY id LIMIT 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        uv_db::PersonFaceRepo::insert_face(
            &conn,
            &uv_db::NewFace {
                asset_id: aid,
                scene_id: None,
                frame_id: None,
                ts_ms: None,
                x1: 0.2,
                y1: 0.2,
                x2: 0.6,
                y2: 0.6,
                det_confidence: Some(0.95),
                quality: Some(0.9),
                blur_score: Some(200.0),
                pose_yaw: None,
                pose_pitch: None,
                embedding_model: uv_core::model_ids::FACE_ARCFACE_R100.to_string(),
                person_id: Some(pid),
                cluster_id: Some(1),
                cluster_conf: Some(1.0),
                created_at: 1000,
            },
        )
        .unwrap();
    }

    let ppl = run_people(&PeopleArgs {
        library: lib_dir.clone(),
        include_hidden: false,
        cluster: false,
        json: true,
    })
    .unwrap();
    assert!(
        ppl.people
            .iter()
            .any(|p| p.name == "Maria" && p.face_count == 1)
    );

    let bin = env!("CARGO_BIN_EXE_uv-cli");
    let out_setup = Command::new(bin)
        .args(["setup", "--models-dir"])
        .arg(&models_dir)
        .args(["--offline", "--json"])
        .output()
        .unwrap();
    assert!(out_setup.status.success(), "uv-cli setup binary failed");
    let parsed_setup: Value = serde_json::from_slice(&out_setup.stdout).unwrap();
    assert!(parsed_setup["verified_models"].as_u64().unwrap() >= 1);

    let out_dups = Command::new(bin)
        .args(["duplicates", "--library"])
        .arg(&lib_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out_dups.status.success(), "uv-cli duplicates binary failed");
    let parsed_dups: Value = serde_json::from_slice(&out_dups.stdout).unwrap();
    assert!(parsed_dups["total_groups"].as_u64().unwrap() >= 1);

    let out_ppl = Command::new(bin)
        .args(["people", "--library"])
        .arg(&lib_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out_ppl.status.success(), "uv-cli people binary failed");
    let parsed_ppl: Value = serde_json::from_slice(&out_ppl.stdout).unwrap();
    assert!(parsed_ppl["total_people"].as_u64().unwrap() >= 1);
}
