use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use uv_app::service::{
    CatalogAsset, FaceSnippet, LibraryCatalog, OcrSnippet, SceneSnippet, StageProvenance,
    StageStatus, TranscriptSnippet,
};
use uv_cli::{
    BenchFilter, BenchIngestArgs, BenchSearchArgs, BenchThumbsArgs, CliSearchMode, DbBackupArgs,
    DbCheckArgs, DbResetArgs, DbRestoreArgs, DuplicatesArgs, EvalArgs, ExportJsonArgs,
    ImportJsonArgs, IndexArgs, IndexGenerationAbandonArgs, IndexGenerationListArgs,
    IndexGenerationPublishArgs, LabeledQuery, PeopleArgs, SearchArgs, SetupArgs,
    default_100_labeled_queries, ensure_photos_fixture, expected_rel_path, run_bench_ingest,
    run_bench_search, run_bench_thumbs, run_db_backup, run_db_check, run_db_reset, run_db_restore,
    run_duplicates, run_eval, run_export_json, run_import_json, run_index,
    run_index_generation_abandon, run_index_generation_list, run_index_generation_publish,
    run_people, run_search, run_setup,
};
use uv_core::{AssetKind, LibraryId};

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
    assert_eq!(db_out.schema_version, 10);
    assert_eq!(db_out.journal_mode.to_lowercase(), "wal");

    // 3. Index with --limit 10 (only first 10 files = theme 0 "cachorro na praia")
    let idx_out = run_index(&IndexArgs {
        library: Some(lib_dir.clone()),
        root: Some(photos_dir.clone()),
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
        library: Some(lib_dir.clone()),
        root: Some(photos_dir.clone()),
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
        ann: false,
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
        ann: false,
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
        during_ingest: None,
        during_ingest_limit: 32,
        ann: false,
        out: Some(bench_search_out.clone()),
        json: true,
    })
    .unwrap();
    assert_eq!(bs.queries_count, 2);
    assert_eq!(bs.warm.count, 12); // (8 - 2) * 2
    assert_eq!(bs.first_partial.count, 12);
    let hydration = bs.hydration.expect("hydration diagnostics");
    assert_eq!(hydration.searches, 12);
    assert!(hydration.total_assets_avg >= hydration.partial_assets_avg);
    assert!(
        hydration.partial_queries_avg <= hydration.total_queries_avg,
        "partial statements cannot exceed the whole search: {hydration:?}"
    );
    let timings = bs.timings.as_ref().expect("stage timings");
    assert!(timings.query_embed_ms_avg >= 0.0);
    assert!(timings.retrieval_ms_avg >= 0.0);
    assert!(timings.hydration_ms_avg >= 0.0);
    assert_eq!(
        timings.rerank_ms_avg, 0.0,
        "fast mode must not report cross-encoder time"
    );
    assert!(!bs.manifest.require_real);
    assert!(bs.manifest.deterministic_fallback_allowed);
    let cache = bs.query_cache.expect("query cache diagnostics");
    assert_eq!(cache.capacity, 0, "bench search disables cache by default");
    assert_eq!(cache.hits, 0);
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
    assert!(ev.summary.mrr_at_10 >= 0.99);
    assert!(ev.summary.mrr_at_100 >= 0.99);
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
        library: Some(lib_dir.clone()),
        root: Some(media_dir.clone()),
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

fn catalog_asset(rel_path: &str) -> CatalogAsset {
    let file_name = Path::new(rel_path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    CatalogAsset {
        path: PathBuf::from("E:\\Fotos").join(rel_path),
        rel_path: rel_path.to_owned(),
        file_name,
        kind: AssetKind::Photo,
        file_size_bytes: 2_048,
        modified_at_ms: 1_700_000_000_000,
        width: Some(3_000),
        height: Some(2_000),
        captured_at_ms: Some(1_690_000_000_000),
        gps_lat: Some(-27.5954),
        gps_lon: Some(-48.5480),
        camera_make: Some("Sony".to_owned()),
        camera_model: Some("A7IV".to_owned()),
        content_hash: "ab".repeat(16),
        phash: Some(0x1234_5678_9abc_def0_u64 as i64),
        dominant_color: Some("#1E88E5".to_owned()),
        aspect_ratio: Some(1.5),
        ..CatalogAsset::default()
    }
}

fn scalar_count(conn: &rusqlite::Connection, table: &str) -> i64 {
    conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
        row.get(0)
    })
    .unwrap()
}

#[test]
fn import_json_preserves_user_data_and_quarantines_legacy_ai() {
    let tmp = TempDirGuard::new("import-json");
    let lib_dir = tmp.path().join("legacy-library");
    fs::create_dir_all(&lib_dir).unwrap();

    // Asset 1: verified user metadata plus a Done stage with provenance for caption/tags/faces.
    let mut verified = catalog_asset("2024/praia.jpg");
    verified.id = 1;
    verified.ai_caption = Some("um cachorro na praia ao pôr do sol".to_owned());
    verified.ai_tags = vec!["praia".to_owned(), "sol".to_owned()];
    verified.tags = vec![10, 11];
    verified.rating = 4;
    verified.favorite = true;
    verified.thumb_256_path = Some("thumbs/aa/praia_256.jpg".to_owned());
    verified.thumb_1024_path = Some("thumbs/aa/praia_1024.jpg".to_owned());
    verified.stages.caption = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("vlm.florence2".to_owned()),
        mode: Some("real".to_owned()),
        ..StageProvenance::default()
    };
    verified.stages.tags = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("siglip2".to_owned()),
        ..StageProvenance::default()
    };
    verified.stages.faces = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("face.scrfd".to_owned()),
        ..StageProvenance::default()
    };
    verified.face_entries = vec![FaceSnippet {
        face_id: 501,
        person_id: Some(7),
        // `[x1, y1, largura, altura]`: the importer must store the corners (0.1, 0.2, 0.5, 0.7).
        bbox: [0.1, 0.2, 0.4, 0.5],
        confidence: 0.97,
        embedding: vec![0.25; 512],
        locked_person: true,
    }];

    // Asset 2: legacy AI artifacts without provenance (stages default to Pending).
    let mut legacy = catalog_asset("old/legado.jpg");
    legacy.id = 2;
    legacy.ai_caption = Some("legenda legada inconfiavel".to_owned());
    legacy.ai_tags = vec!["antigo".to_owned()];
    legacy.content_hash = String::new();
    legacy.face_entries = vec![FaceSnippet {
        face_id: 502,
        person_id: Some(7),
        // `[x1, y1, largura, altura]`: corners (0.5, 0.5, 0.7, 0.7).
        bbox: [0.5, 0.5, 0.2, 0.2],
        confidence: 0.8,
        embedding: Vec::new(),
        locked_person: false,
    }];

    let mut tags = HashMap::new();
    tags.insert(10, "família".to_owned());
    tags.insert(11, "viagem".to_owned());
    let mut people = HashMap::new();
    people.insert(7, "Maria".to_owned());

    let catalog = LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Importada".to_owned(),
        roots: vec![PathBuf::from("E:\\Fotos")],
        paused: true,
        next_asset_id: 3,
        next_tag_id: 100,
        next_person_id: 8,
        next_face_id: 600,
        assets: vec![verified, legacy],
        detached_assets: Vec::new(),
        tags,
        people,
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    };
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string_pretty(&catalog).unwrap(),
    )
    .unwrap();

    // 1. Dry run reports the work but never creates the destination database.
    let dry_db = tmp.path().join("dry-run").join("library.db");
    let dry = run_import_json(&ImportJsonArgs {
        json: lib_dir.clone(),
        db: dry_db.clone(),
        dry_run: true,
        json_output: true,
    })
    .unwrap();
    assert!(dry.dry_run);
    assert_eq!(dry.assets_read, 2);
    assert_eq!(dry.assets_imported, 2);
    assert_eq!(dry.stages_legacy, 3);
    assert!(!dry_db.exists(), "dry-run must not create library.db");

    // 2. First real import.
    let db_path = tmp.path().join("library.db");
    let first = run_import_json(&ImportJsonArgs {
        json: lib_dir.clone(),
        db: db_path.clone(),
        dry_run: false,
        json_output: true,
    })
    .unwrap();
    assert_eq!(first.assets_read, 2);
    assert_eq!(first.assets_imported, 2);
    assert_eq!(first.assets_skipped, 0);
    assert_eq!(first.tags_manual, 2);
    assert_eq!(first.tags_ai, 2);
    assert_eq!(first.tags_legacy_skipped, 1);
    assert_eq!(first.people, 1);
    assert_eq!(first.faces_imported, 2);
    assert_eq!(first.faces_skipped, 0);
    assert_eq!(first.face_embeddings, 1);
    assert_eq!(first.derivatives, 2);
    assert_eq!(first.stages_recorded, 14);
    assert_eq!(first.stages_legacy, 3);
    assert!(first.errors.is_empty(), "errors={:?}", first.errors);
    assert!(db_path.is_file());

    // 3. Verify the imported metadata, provenance and quarantine.
    let conn = uv_db::open_rw(&db_path).unwrap();

    let volume = uv_db::VolumeRepo::get(&conn, "vol-import")
        .unwrap()
        .expect("volume vol-import");
    assert_eq!(volume.label, "Fotos");
    assert!(
        volume
            .mount_path
            .as_deref()
            .is_some_and(|mount| mount.ends_with("Fotos"))
    );

    let verified_record = uv_db::AssetRepo::get_by_path(&conn, "vol-import", "2024/praia.jpg")
        .unwrap()
        .expect("imported verified asset");
    assert_eq!(verified_record.rating, 4);
    assert!(verified_record.favorite);
    assert_eq!(verified_record.status, uv_db::AssetStatus::Ready);
    assert_eq!(
        verified_record.content_hash.as_deref(),
        Some([0xAB_u8; 16].as_slice())
    );
    assert_eq!(verified_record.width, Some(3_000));
    assert_eq!(verified_record.height, Some(2_000));
    assert_eq!(
        verified_record.phash,
        Some(0x1234_5678_9abc_def0_u64 as i64)
    );
    assert_eq!(verified_record.dominant_color.as_deref(), Some("#1E88E5"));
    assert_eq!(verified_record.mtime_ns, 1_700_000_000_000_000_000);

    let legacy_record = uv_db::AssetRepo::get_by_path(&conn, "vol-import", "old/legado.jpg")
        .unwrap()
        .expect("imported legacy asset");

    // Caption of the verified asset is searchable through asset_fts.
    let caption: Option<String> = conn
        .query_row(
            "SELECT ai_caption FROM assets WHERE id = ?1",
            [verified_record.id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        caption.as_deref(),
        Some("um cachorro na praia ao pôr do sol")
    );
    let hits = uv_db::SearchRepo::search_asset_fts(&conn, "cachorro", 10).unwrap();
    assert!(hits.iter().any(|hit| hit.asset_id == verified_record.id));

    // Legacy caption is quarantined: absent from assets.ai_caption and from asset_fts.
    let legacy_caption: Option<String> = conn
        .query_row(
            "SELECT ai_caption FROM assets WHERE id = ?1",
            [legacy_record.id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(legacy_caption, None);
    assert!(
        uv_db::SearchRepo::search_asset_fts(&conn, "inconfiavel", 10)
            .unwrap()
            .is_empty()
    );

    // Manual tags keep source=manual; AI tags keep source=ai and the stage model id.
    let mut stmt = conn
        .prepare(
            "SELECT t.name, at.source, at.model_id
             FROM asset_tags at JOIN tags t ON t.id = at.tag_id
             WHERE at.asset_id = ?1 ORDER BY t.name",
        )
        .unwrap();
    let tag_rows: Vec<(String, String, Option<String>)> = stmt
        .query_map([verified_record.id], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        tag_rows,
        vec![
            ("família".to_owned(), "manual".to_owned(), None),
            (
                "praia".to_owned(),
                "ai".to_owned(),
                Some("siglip2".to_owned())
            ),
            (
                "sol".to_owned(),
                "ai".to_owned(),
                Some("siglip2".to_owned())
            ),
            ("viagem".to_owned(), "manual".to_owned(), None),
        ]
    );
    // Legacy AI tags are not linked at all.
    assert_eq!(
        conn.query_row(
            "SELECT COUNT(*) FROM tags WHERE name = 'antigo'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        0
    );

    // Stage provenance: Done stays real, legacy artifact is quarantined.
    let caption_stage = uv_db::StageStatusRepo::get(&conn, verified_record.id, "caption")
        .unwrap()
        .expect("caption stage");
    assert_eq!(caption_stage.status, "done");
    assert_eq!(caption_stage.model_id.as_deref(), Some("vlm.florence2"));
    let tags_stage = uv_db::StageStatusRepo::get(&conn, verified_record.id, "tags")
        .unwrap()
        .expect("tags stage");
    assert_eq!(tags_stage.status, "done");
    assert_eq!(tags_stage.model_id.as_deref(), Some("siglip2"));
    let legacy_caption_stage = uv_db::StageStatusRepo::get(&conn, legacy_record.id, "caption")
        .unwrap()
        .expect("legacy caption stage");
    assert_eq!(legacy_caption_stage.status, "legacy_unverified");
    assert_eq!(legacy_caption_stage.model_id, None);
    let legacy_faces_stage = uv_db::StageStatusRepo::get(&conn, legacy_record.id, "faces")
        .unwrap()
        .expect("legacy faces stage");
    assert_eq!(legacy_faces_stage.status, "legacy_unverified");

    // People and faces preserve identity, bbox, confidence, embedding and locked assignment.
    let people = uv_db::PersonFaceRepo::list_people(&conn).unwrap();
    assert_eq!(people.len(), 1);
    let maria = &people[0];
    assert_eq!(maria.name, "Maria");
    let verified_faces =
        uv_db::PersonFaceRepo::list_faces_for_asset(&conn, verified_record.id).unwrap();
    assert_eq!(verified_faces.len(), 1);
    assert_eq!(verified_faces[0].person_id, Some(maria.id));
    // bbox `[0.1, 0.2, 0.4, 0.5]` (x1, y1, largura, altura) -> corners `0.1, 0.2, 0.5, 0.7`.
    assert!((verified_faces[0].x1 - 0.1).abs() < 1e-6);
    assert!((verified_faces[0].y1 - 0.2).abs() < 1e-6);
    assert!((verified_faces[0].x2 - 0.5).abs() < 1e-6);
    assert!((verified_faces[0].y2 - 0.7).abs() < 1e-6);
    assert!(verified_faces[0].locked_person);
    assert!((verified_faces[0].det_confidence.expect("confidence") - 0.97).abs() < 1e-6);
    let locked: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM face_feedback
             WHERE face_id = ?1 AND person_id = ?2 AND action = 'assign'",
            rusqlite::params![verified_faces[0].id, maria.id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(locked, 1);
    let face_vectors: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map
             WHERE asset_id = ?1 AND space = 'face' AND dim = 512",
            [verified_record.id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(face_vectors, 1);
    let legacy_faces =
        uv_db::PersonFaceRepo::list_faces_for_asset(&conn, legacy_record.id).unwrap();
    assert_eq!(legacy_faces.len(), 1);
    assert_eq!(legacy_faces[0].person_id, Some(maria.id));

    // Thumbnails are imported as derivatives with a NULL timestamp.
    let derivatives = uv_db::DerivativeRepo::list_for_asset(&conn, verified_record.id).unwrap();
    assert_eq!(derivatives.len(), 2);
    assert!(
        derivatives
            .iter()
            .any(|d| d.kind == uv_db::DerivativeKind::Thumb256
                && d.rel_path.ends_with("praia_256.jpg")
                && d.ts_ms.is_none())
    );
    assert!(
        derivatives
            .iter()
            .any(|d| d.kind == uv_db::DerivativeKind::Thumb1024
                && d.rel_path.ends_with("praia_1024.jpg")
                && d.ts_ms.is_none())
    );

    let check = uv_db::db_check(&conn).unwrap();
    assert!(check.integrity_ok);
    assert!(check.foreign_keys_ok);
    assert_eq!(check.schema_version, 10);

    // 4. Second import is idempotent (no duplicated rows) and reports the skipped faces.
    let second = run_import_json(&ImportJsonArgs {
        json: lib_dir.clone(),
        db: db_path.clone(),
        dry_run: false,
        json_output: true,
    })
    .unwrap();
    assert_eq!(second.assets_read, 2);
    assert_eq!(second.assets_imported, 2);
    assert_eq!(second.assets_skipped, 0);
    assert_eq!(second.tags_manual, 2);
    assert_eq!(second.tags_ai, 2);
    assert_eq!(second.tags_legacy_skipped, 1);
    assert_eq!(second.people, 1);
    assert_eq!(second.faces_imported, 0);
    assert_eq!(second.faces_skipped, 2);
    assert_eq!(second.face_embeddings, 0);
    assert_eq!(second.derivatives, 2);
    assert_eq!(second.stages_recorded, 14);
    assert_eq!(second.stages_legacy, 3);
    assert!(second.errors.is_empty(), "errors={:?}", second.errors);

    assert_eq!(scalar_count(&conn, "assets"), 2);
    assert_eq!(scalar_count(&conn, "asset_tags"), 4);
    assert_eq!(scalar_count(&conn, "faces"), 2);
    assert_eq!(scalar_count(&conn, "people"), 1);
    assert_eq!(scalar_count(&conn, "derivatives"), 2);
    assert_eq!(scalar_count(&conn, "asset_stage_status"), 14);
    assert_eq!(scalar_count(&conn, "vec_map"), 1);
    assert_eq!(scalar_count(&conn, "face_feedback"), 1);

    // 5. The binary exposes `import-json` with the documented flags.
    let bin = env!("CARGO_BIN_EXE_uv-cli");
    let bin_db = tmp.path().join("bin-library").join("library.db");
    let output = Command::new(bin)
        .args(["import-json", "--json"])
        .arg(&lib_dir)
        .arg("--db")
        .arg(&bin_db)
        .arg("--json-output")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "uv-cli import-json failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["dry_run"], Value::Bool(false));
    assert_eq!(parsed["assets_imported"].as_u64(), Some(2));
    assert_eq!(parsed["stages_legacy"].as_u64(), Some(3));
    assert!(bin_db.is_file());
}

/// Fills `asset` with two scenes, two OCR blocks and two transcript segments (F2.14).
fn with_media_artifacts(mut asset: CatalogAsset) -> CatalogAsset {
    asset.kind = AssetKind::Video;
    asset.duration_ms = Some(6_000);
    asset.scenes = vec![
        SceneSnippet {
            start_ms: 0,
            end_ms: 3_000,
            rep_ts_ms: Some(1_500),
            visual_vec_f32: Vec::new(),
            caption: None,
        },
        SceneSnippet {
            start_ms: 3_000,
            end_ms: 6_000,
            rep_ts_ms: Some(4_500),
            visual_vec_f32: Vec::new(),
            caption: None,
        },
    ];
    asset.ocr_blocks = vec![
        OcrSnippet {
            block_id: 1,
            ts_ms: 500,
            text: "PRAIA CENTRAL".to_owned(),
            bbox: [0.1, 0.2, 0.3, 0.4],
            confidence: Some(0.87),
            lang: Some("pt".to_owned()),
        },
        OcrSnippet {
            block_id: 2,
            ts_ms: 3_500,
            text: "SAIDA".to_owned(),
            ..OcrSnippet::default()
        },
    ];
    asset.transcript_segments = vec![
        TranscriptSnippet {
            segment_id: 1,
            start_ms: 0,
            end_ms: 2_000,
            text: "bom dia".to_owned(),
            lang: Some("pt".to_owned()),
            model_id: Some("asr.parakeet".to_owned()),
        },
        TranscriptSnippet {
            segment_id: 2,
            start_ms: 3_000,
            end_ms: 5_000,
            text: "até logo".to_owned(),
            ..TranscriptSnippet::default()
        },
    ];
    asset
}

#[test]
fn import_json_round_trips_scenes_ocr_and_transcript() {
    let tmp = TempDirGuard::new("import-media");
    let lib_dir = tmp.path().join("legacy-media");
    fs::create_dir_all(&lib_dir).unwrap();

    // Asset 1: real provenance, so the rows are also searchable.
    let mut verified = with_media_artifacts(catalog_asset("2024/clipe.mp4"));
    verified.id = 1;
    verified.stages.scenes = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("ffmpeg_scdet".to_owned()),
        ..StageProvenance::default()
    };
    verified.stages.ocr = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("ocr.ppocrv6".to_owned()),
        ..StageProvenance::default()
    };
    verified.stages.asr = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("asr.parakeet".to_owned()),
        ..StageProvenance::default()
    };

    // Asset 2: legacy artifacts with no provenance, stored but quarantined from FTS/ranking.
    let mut legacy = with_media_artifacts(catalog_asset("old/clipe.mp4"));
    legacy.id = 2;
    legacy.ocr_blocks[0].text = "LEGADOTEXTO".to_owned();
    legacy.transcript_segments[0].text = "fala legada".to_owned();
    // Old JSON carries neither a per-segment model id nor a language: the importer must fall back
    // to the stage model id and leave `lang` NULL instead of inventing values (F2.20).
    legacy.transcript_segments[0].model_id = None;
    legacy.transcript_segments[0].lang = None;

    let catalog = LibraryCatalog {
        library_id: LibraryId::new("lib-media"),
        name: "Mídia importada".to_owned(),
        roots: vec![PathBuf::from("E:\\Fotos")],
        paused: true,
        next_asset_id: 3,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets: vec![verified, legacy],
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    };
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string_pretty(&catalog).unwrap(),
    )
    .unwrap();

    let db_path = tmp.path().join("library.db");
    let args = || ImportJsonArgs {
        json: lib_dir.clone(),
        db: db_path.clone(),
        dry_run: false,
        json_output: true,
    };

    let first = run_import_json(&args()).unwrap();
    assert_eq!(first.assets_imported, 2);
    assert_eq!(first.scenes_imported, 4);
    assert_eq!(first.ocr_blocks_imported, 4);
    assert_eq!(first.transcript_segments_imported, 4);
    assert_eq!(first.stages_legacy, 3);
    assert!(first.errors.is_empty(), "errors={:?}", first.errors);

    let conn = uv_db::open_rw(&db_path).unwrap();
    assert_eq!(scalar_count(&conn, "scenes"), 4);
    assert_eq!(scalar_count(&conn, "ocr_blocks"), 4);
    assert_eq!(scalar_count(&conn, "transcript_segments"), 4);
    // Only the verified (done) rows enter the FTS indexes.
    assert_eq!(scalar_count(&conn, "ocr_fts"), 2);
    assert_eq!(scalar_count(&conn, "transcript_fts"), 2);

    let verified_asset = uv_db::AssetRepo::get_by_path(&conn, "vol-import", "2024/clipe.mp4")
        .unwrap()
        .expect("verified asset");
    let legacy_asset = uv_db::AssetRepo::get_by_path(&conn, "vol-import", "old/clipe.mp4")
        .unwrap()
        .expect("legacy asset");

    let scenes = uv_db::SceneRepo::list_for_asset(&conn, verified_asset.id).unwrap();
    assert_eq!(scenes.len(), 2);
    assert_eq!(
        (scenes[0].seq, scenes[0].start_ms, scenes[0].end_ms),
        (0, 0, 3_000)
    );
    assert_eq!(scenes[0].keyframe_ts_ms, 1_500);
    assert_eq!(scenes[0].detector, "ffmpeg_scdet");
    assert_eq!(scenes[1].keyframe_ts_ms, 4_500);
    let legacy_scenes = uv_db::SceneRepo::list_for_asset(&conn, legacy_asset.id).unwrap();
    assert_eq!(legacy_scenes.len(), 2);
    // No provenance: the documented fallback detector is used.
    assert_eq!(legacy_scenes[0].detector, "ffmpeg.scene-detect");

    let ocr = uv_db::SearchRepo::list_ocr_blocks_for_asset(&conn, verified_asset.id).unwrap();
    assert_eq!(
        ocr.iter()
            .map(|block| block.text.as_str())
            .collect::<Vec<_>>(),
        vec!["PRAIA CENTRAL", "SAIDA"]
    );
    assert_eq!(ocr[0].ts_ms, 500);
    assert_eq!(ocr[0].model_id, "ocr.ppocrv6");
    // F2.20: bbox/confidence/lang come from the JSON, not from a hardcoded default.
    assert!((ocr[0].x1 - 0.1).abs() < 1e-6);
    assert!((ocr[0].y1 - 0.2).abs() < 1e-6);
    assert!((ocr[0].x2 - 0.3).abs() < 1e-6);
    assert!((ocr[0].y2 - 0.4).abs() < 1e-6);
    assert!((ocr[0].confidence.expect("confidence") - 0.87).abs() < 1e-6);
    assert_eq!(ocr[0].lang.as_deref(), Some("pt"));
    // A block without geometry keeps the documented whole-frame default.
    assert_eq!(
        (ocr[1].x1, ocr[1].y1, ocr[1].x2, ocr[1].y2),
        (0.0, 0.0, 1.0, 1.0)
    );
    assert_eq!(ocr[1].confidence, None);
    assert_eq!(ocr[1].lang, None);
    let legacy_ocr = uv_db::SearchRepo::list_ocr_blocks_for_asset(&conn, legacy_asset.id).unwrap();
    assert_eq!(legacy_ocr[0].model_id, "ocr.unknown");

    let segments =
        uv_db::SearchRepo::list_transcript_segments_for_asset(&conn, verified_asset.id).unwrap();
    assert_eq!(
        segments
            .iter()
            .map(|segment| (segment.text.as_str(), segment.start_ms, segment.end_ms))
            .collect::<Vec<_>>(),
        vec![("bom dia", 0, 2_000), ("até logo", 3_000, 5_000)]
    );
    assert_eq!(segments[0].model_id, "asr.parakeet");
    assert_eq!(segments[0].lang.as_deref(), Some("pt"));
    // No per-segment model id in the JSON: the `asr` stage id is used.
    assert_eq!(segments[1].model_id, "asr.parakeet");
    assert_eq!(segments[1].lang, None);
    let legacy_segments =
        uv_db::SearchRepo::list_transcript_segments_for_asset(&conn, legacy_asset.id).unwrap();
    assert_eq!(legacy_segments[0].model_id, "asr.unknown");

    // Legacy artifacts keep their rows but stay out of search/ranking.
    let ocr_stage = uv_db::StageStatusRepo::get(&conn, legacy_asset.id, "ocr")
        .unwrap()
        .expect("legacy ocr stage");
    assert_eq!(ocr_stage.status, "legacy_unverified");
    assert!(
        uv_db::SearchRepo::search_ocr_fts(&conn, "legadotexto", 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        uv_db::SearchRepo::search_transcript_fts(&conn, "legada", 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        !uv_db::SearchRepo::search_ocr_fts(&conn, "praia", 10)
            .unwrap()
            .is_empty()
    );

    // A second run replaces the rows instead of duplicating them.
    let second = run_import_json(&args()).unwrap();
    assert_eq!(second.scenes_imported, 4);
    assert_eq!(second.ocr_blocks_imported, 4);
    assert_eq!(second.transcript_segments_imported, 4);
    assert!(second.errors.is_empty(), "errors={:?}", second.errors);
    assert_eq!(scalar_count(&conn, "scenes"), 4);
    assert_eq!(scalar_count(&conn, "ocr_blocks"), 4);
    assert_eq!(scalar_count(&conn, "transcript_segments"), 4);
    assert_eq!(scalar_count(&conn, "ocr_fts"), 2);
    assert_eq!(scalar_count(&conn, "transcript_fts"), 2);
}

/// Builds a two-asset catalog: one verified asset with caption/AI tags/manual tag/stage and one
/// plain asset. Used by the export/backup/restore tests.
fn write_export_fixture_catalog(lib_dir: &Path) {
    fs::create_dir_all(lib_dir).unwrap();

    let mut verified = catalog_asset("2024/praia.jpg");
    verified.id = 1;
    verified.ai_caption = Some("um cachorro na praia ao pôr do sol".to_owned());
    verified.ai_tags = vec!["praia".to_owned(), "sol".to_owned()];
    verified.tags = vec![10];
    verified.stages.caption = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("vlm.florence2".to_owned()),
        ..StageProvenance::default()
    };
    verified.stages.tags = StageProvenance {
        status: StageStatus::Done,
        model_id: Some("siglip2".to_owned()),
        ..StageProvenance::default()
    };
    verified.face_entries = vec![FaceSnippet {
        face_id: 501,
        person_id: Some(7),
        bbox: [0.1, 0.2, 0.4, 0.5],
        confidence: 0.97,
        embedding: vec![0.25; 512],
        locked_person: false,
    }];

    let mut plain = catalog_asset("2023/serra.jpg");
    plain.id = 2;

    let mut tags = HashMap::new();
    tags.insert(10, "viagem".to_owned());
    let mut people = HashMap::new();
    people.insert(7, "Maria".to_owned());

    let catalog = LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Exportável".to_owned(),
        roots: vec![PathBuf::from("E:\\Fotos")],
        paused: false,
        next_asset_id: 3,
        next_tag_id: 100,
        next_person_id: 8,
        next_face_id: 600,
        assets: vec![verified, plain],
        detached_assets: Vec::new(),
        tags,
        people,
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    };
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string_pretty(&catalog).unwrap(),
    )
    .unwrap();
}

const COUNTED_TABLES: [&str; 6] = [
    "assets",
    "asset_tags",
    "faces",
    "people",
    "derivatives",
    "asset_stage_status",
];

fn assert_same_counts(left: &rusqlite::Connection, right: &rusqlite::Connection) {
    for table in COUNTED_TABLES {
        assert_eq!(
            scalar_count(left, table),
            scalar_count(right, table),
            "row count differs for {table}"
        );
    }
}

#[test]
fn export_json_round_trip_and_db_backup_restore() {
    let tmp = TempDirGuard::new("library-ops");
    let lib_dir = tmp.path().join("library");
    write_export_fixture_catalog(&lib_dir);

    let db_path = lib_dir.join("library.db");
    let imported = run_import_json(&ImportJsonArgs {
        json: lib_dir.clone(),
        db: lib_dir.clone(),
        dry_run: false,
        json_output: true,
    })
    .unwrap();
    assert_eq!(imported.assets_imported, 2);
    assert!(imported.errors.is_empty(), "errors={:?}", imported.errors);

    // 1. Export the DB back to `library.json` and inspect the readable backup.
    let export_path = tmp.path().join("export").join("library.json");
    let exported = run_export_json(&ExportJsonArgs {
        db: lib_dir.clone(),
        out: Some(export_path.clone()),
        force: false,
        json: true,
    })
    .unwrap();
    assert_eq!(exported.assets, 2);
    assert_eq!(exported.detached_assets, 0);
    assert_eq!(exported.tags_manual, 1);
    assert_eq!(exported.tags_ai, 2);
    assert_eq!(exported.people, 1);
    assert_eq!(exported.faces, 1);
    assert_eq!(exported.stages, 14);
    assert_eq!(exported.roots, 1);
    assert_eq!(exported.next_asset_id, 3);
    assert!(exported.bytes > 0);
    assert!(export_path.is_file());

    let catalog_json: Value =
        serde_json::from_str(&fs::read_to_string(&export_path).unwrap()).unwrap();
    let assets = catalog_json["assets"].as_array().unwrap();
    assert_eq!(assets.len(), 2);
    let praia = assets
        .iter()
        .find(|asset| asset["rel_path"] == "2024/praia.jpg")
        .expect("exported praia asset");
    assert_eq!(praia["ai_caption"], "um cachorro na praia ao pôr do sol");
    let ai_tags: Vec<&str> = praia["ai_tags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tag| tag.as_str().unwrap())
        .collect();
    assert!(ai_tags.contains(&"praia"), "ai_tags={ai_tags:?}");
    assert!(ai_tags.contains(&"sol"), "ai_tags={ai_tags:?}");
    assert_eq!(praia["stages"]["caption"]["status"], "Done");
    assert_eq!(praia["stages"]["tags"]["status"], "Done");
    assert!(
        !catalog_json["tags"].as_object().unwrap().is_empty(),
        "manual tags must be exported"
    );
    assert!(
        !catalog_json["people"].as_object().unwrap().is_empty(),
        "people must be exported"
    );
    assert_eq!(praia["face_entries"].as_array().unwrap().len(), 1);

    // 2. Round-trip: export -> import into a fresh DB preserves the counts.
    let round_db = tmp.path().join("roundtrip").join("library.db");
    let roundtrip = run_import_json(&ImportJsonArgs {
        json: export_path.clone(),
        db: round_db.clone(),
        dry_run: false,
        json_output: true,
    })
    .unwrap();
    assert!(roundtrip.errors.is_empty(), "errors={:?}", roundtrip.errors);
    {
        let source_conn = uv_db::open_ro(&db_path).unwrap();
        let round_conn = uv_db::open_ro(&round_db).unwrap();
        assert_same_counts(&source_conn, &round_conn);
    }

    // 3. Backup: consistent copy + integrity_check on the copy itself.
    let backup_path = tmp.path().join("backups").join("library-backup.db");
    let backup = run_db_backup(&DbBackupArgs {
        library: lib_dir.clone(),
        out: backup_path.clone(),
        force: false,
        json: true,
    })
    .unwrap();
    assert!(backup_path.is_file());
    assert!(backup.bytes > 0);
    assert!(backup.integrity_ok);
    assert!(backup.foreign_keys_ok);
    assert_eq!(backup.schema_version, 10);

    let backup_check = run_db_check(&DbCheckArgs {
        library: backup_path.clone(),
        json: true,
    })
    .unwrap();
    assert!(backup_check.integrity_ok);
    assert!(backup_check.foreign_keys_ok);
    assert_eq!(backup_check.schema_version, backup.schema_version);

    // 4. Restore into a fresh library directory keeps the same counts.
    let restore_dir = tmp.path().join("restored");
    let restored = run_db_restore(&DbRestoreArgs {
        library: restore_dir.clone(),
        backup: backup_path.clone(),
        force: false,
        json: true,
    })
    .unwrap();
    assert!(restore_dir.join("library.db").is_file());
    assert!(restored.integrity_ok);
    assert!(restored.foreign_keys_ok);
    assert_eq!(restored.schema_version, backup.schema_version);
    {
        let source_conn = uv_db::open_ro(&db_path).unwrap();
        let restored_conn = uv_db::open_ro(&restore_dir.join("library.db")).unwrap();
        assert_same_counts(&source_conn, &restored_conn);
    }

    // 5. Without --force nothing is overwritten.
    let backup_before = fs::read(&backup_path).unwrap();
    let backup_err = run_db_backup(&DbBackupArgs {
        library: lib_dir.clone(),
        out: backup_path.clone(),
        force: false,
        json: true,
    })
    .unwrap_err();
    assert!(backup_err.to_string().contains("--force"));
    assert_eq!(fs::read(&backup_path).unwrap(), backup_before);

    let export_err = run_export_json(&ExportJsonArgs {
        db: lib_dir.clone(),
        out: Some(export_path.clone()),
        force: false,
        json: true,
    })
    .unwrap_err();
    assert!(export_err.to_string().contains("--force"));

    let restore_err = run_db_restore(&DbRestoreArgs {
        library: restore_dir.clone(),
        backup: backup_path.clone(),
        force: false,
        json: true,
    })
    .unwrap_err();
    assert!(restore_err.to_string().contains("--force"));

    // 6. A corrupt backup is rejected and the installed library stays untouched.
    let corrupt_backup = tmp.path().join("corrupt-backup.db");
    fs::write(&corrupt_backup, b"this is not a sqlite database").unwrap();
    let corrupt_err = run_db_restore(&DbRestoreArgs {
        library: restore_dir.clone(),
        backup: corrupt_backup,
        force: true,
        json: true,
    })
    .unwrap_err();
    assert!(
        corrupt_err.to_string().to_lowercase().contains("database"),
        "unexpected error: {corrupt_err}"
    );
    {
        let source_conn = uv_db::open_ro(&db_path).unwrap();
        let restored_conn = uv_db::open_ro(&restore_dir.join("library.db")).unwrap();
        assert_same_counts(&source_conn, &restored_conn);
    }

    // 7. A restored library can be exported again (the restore is a real database).
    let reexport = run_export_json(&ExportJsonArgs {
        db: restore_dir.clone(),
        out: Some(tmp.path().join("reexport").join("library.json")),
        force: false,
        json: true,
    })
    .unwrap();
    assert_eq!(reexport.assets, 2);
    assert_eq!(reexport.stages, 14);
}

#[test]
fn db_reset_clears_catalog_export_and_cache() {
    let tmp = TempDirGuard::new("reset");
    let library = tmp.path().join("library");
    fs::create_dir_all(library.join("cache")).unwrap();
    fs::write(library.join("cache").join("x.webp"), b"x").unwrap();
    fs::write(library.join("library.json"), "{}").unwrap();
    uv_db::open_rw(&library.join("library.db")).unwrap();

    let out = run_db_reset(&DbResetArgs {
        library: library.clone(),
        force: true,
        keep_cache: false,
        json: true,
    })
    .unwrap();
    assert!(out.integrity_ok && out.foreign_keys_ok);
    assert!(out.cache_removed);
    assert!(!library.join("library.json").is_file());
    assert!(!library.join("cache").is_dir());

    let conn = uv_db::open_ro(&library.join("library.db")).unwrap();
    let assets: i64 = conn
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .unwrap();
    assert_eq!(assets, 0, "reset must leave an empty catalog");

    let refused = run_db_reset(&DbResetArgs {
        library,
        force: false,
        keep_cache: false,
        json: true,
    });
    assert!(refused.is_err(), "reset without --force must be refused");
}

#[test]
fn index_generation_list_publish_and_abandon() {
    let tmp = TempDirGuard::new("generations");
    let library = tmp.path().join("library");
    fs::create_dir_all(&library).unwrap();
    let db_path = library.join("library.db");

    let conn = uv_db::open_rw(&db_path).unwrap();
    let published = uv_db::IndexGenerationRepo::published_generation(&conn).unwrap();
    assert_eq!(published, 1);
    let build = uv_db::IndexGenerationRepo::start_build(&conn, Some("manifest-1")).unwrap();
    drop(conn);

    let listed = run_index_generation_list(&IndexGenerationListArgs {
        library: library.clone(),
        json: true,
    })
    .unwrap();
    assert_eq!(listed.published_generation, 1);
    assert_eq!(listed.building_generation, Some(build));
    assert_eq!(listed.generations.len(), 2);
    assert_eq!(listed.generations[1].state, "building");

    // A mismatch fails before touching the published pointer.
    let err = run_index_generation_publish(&IndexGenerationPublishArgs {
        id: build,
        library: library.clone(),
        manifest_sha256: Some("wrong".to_owned()),
        json: true,
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("manifest mismatch"), "{err}");
    assert_eq!(
        run_index_generation_list(&IndexGenerationListArgs {
            library: library.clone(),
            json: true,
        })
        .unwrap()
        .published_generation,
        1
    );

    let published_out = run_index_generation_publish(&IndexGenerationPublishArgs {
        id: build,
        library: library.clone(),
        manifest_sha256: Some("manifest-1".to_owned()),
        json: true,
    })
    .unwrap();
    assert_eq!(published_out.action, "publish");
    assert_eq!(published_out.generation.state, "published");
    assert_eq!(published_out.published_generation, build);
    assert_eq!(published_out.building_generation, None);

    let conn = uv_db::open_rw(&db_path).unwrap();
    let to_abandon = uv_db::IndexGenerationRepo::start_build(&conn, None).unwrap();
    drop(conn);
    let abandoned = run_index_generation_abandon(&IndexGenerationAbandonArgs {
        id: to_abandon,
        library: library.clone(),
        json: true,
    })
    .unwrap();
    assert_eq!(abandoned.action, "abandon");
    assert_eq!(abandoned.generation.state, "retired");
    assert_eq!(abandoned.published_generation, build);
    assert_eq!(abandoned.building_generation, None);
}
