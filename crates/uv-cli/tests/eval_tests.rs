//! F3.1: real, frozen evaluation set (`eval build` / `freeze` / `run`).

use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::params;
use serde_json::{Value, json};
use uv_cli::{
    CliProfile, CliSearchMode, EvalAblateArgs, EvalBuildArgs, EvalCalibrateArgs,
    EvalFeedbackExportArgs, EvalFeedbackStatsArgs, EvalFreezeArgs, EvalProfile, EvalRunArgs,
    EvalSplit, IndexArgs, ensure_photos_fixture, run_eval_ablate, run_eval_build,
    run_eval_calibrate, run_eval_feedback_export, run_eval_feedback_stats, run_eval_freeze,
    run_eval_set, run_index,
};
use uv_db::{EvalFeedbackRepo, NewEvalFeedback};
use uv_search::normalize_ptbr;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "uv-cli-eval-{name}-{}-{}",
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

const CAPTIONS: [&str; 5] = [
    "a dog running on the beach at sunset",
    "snow covered mountain under a blue sky",
    "a cat sleeping on the sofa",
    "a red sports car on the street",
    "sunset over the ocean with waves",
];

const TAGS: [&[&str]; 5] = [
    &["praia", "cachorro"],
    &["montanha", "neve"],
    &["gato", "sofa"],
    &["carro", "rua"],
    &["oceano", "por do sol"],
];

/// Indexes 5 photos (5 distinct themes) and adds real captions/tags to the library DB.
fn make_library(tmp: &Path) -> PathBuf {
    let photos = tmp.join("photos");
    ensure_photos_fixture(&photos, 5).unwrap();
    let library = tmp.join("library");
    let indexed = run_index(&IndexArgs {
        library: Some(library.clone()),
        root: Some(photos),
        limit: None,
        profile: CliProfile::M0,
        json: true,
    })
    .unwrap();
    assert_eq!(indexed.added, 5);

    let (db_path, _) = uv_cli::resolve_library_paths(&library);
    let conn = uv_db::open_rw(&db_path).unwrap();
    let now = uv_db::now_unix_ms();
    let mut stmt = conn
        .prepare("SELECT id, rel_path FROM assets ORDER BY id")
        .unwrap();
    let rows: Vec<(i64, String)> = stmt
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    drop(stmt);

    for (asset_id, rel_path) in rows {
        let theme: usize = rel_path
            .split('/')
            .next()
            .and_then(|dir| dir.strip_prefix("theme-"))
            .and_then(|digits| digits.parse().ok())
            .unwrap();
        conn.execute(
            "UPDATE assets SET ai_caption = ?1 WHERE id = ?2",
            params![CAPTIONS[theme], asset_id],
        )
        .unwrap();
        for tag in TAGS[theme] {
            conn.execute(
                "INSERT OR IGNORE INTO tags (name, kind, created_at) VALUES (?1, 'auto', ?2)",
                params![tag, now],
            )
            .unwrap();
            let tag_id: i64 = conn
                .query_row("SELECT id FROM tags WHERE name = ?1", params![tag], |row| {
                    row.get(0)
                })
                .unwrap();
            conn.execute(
                "INSERT OR REPLACE INTO asset_tags (asset_id, tag_id, source, model_id, created_at)
                 VALUES (?1, ?2, 'auto', 'test.tagger@1', ?3)",
                params![asset_id, tag_id, now],
            )
            .unwrap();
        }
    }
    library
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn draft_queries(set: &Path) -> Vec<Value> {
    read_jsonl(&set.join("queries.draft.jsonl"))
}

fn write_reviewed_queries(set: &Path) {
    let lines: Vec<String> = draft_queries(set)
        .iter()
        .map(|draft| {
            json!({
                "id": draft["id"],
                "query": draft["query"],
                "lang": draft["lang"],
                "split": draft["split"],
                "negative": draft["negative"],
            })
            .to_string()
        })
        .collect();
    fs::write(set.join("queries.jsonl"), format!("{}\n", lines.join("\n"))).unwrap();
}

fn build_set(tmp: &Path, library: &Path, name: &str) -> PathBuf {
    let set = tmp.join(name);
    run_eval_build(&EvalBuildArgs {
        library: library.to_path_buf(),
        root: Some(tmp.join("photos")),
        out: set.clone(),
        count: 3,
        queries: 3,
        seed: 42,
        force: false,
        json: true,
    })
    .unwrap();
    set
}

#[test]
fn eval_build_is_deterministic_and_uses_neutral_names() {
    let tmp = TempDirGuard::new("build");
    let library = make_library(tmp.path());

    let out = run_eval_build(&EvalBuildArgs {
        library: library.clone(),
        root: Some(tmp.path().join("photos")),
        out: tmp.path().join("set-a"),
        count: 3,
        queries: 3,
        seed: 42,
        force: false,
        json: true,
    })
    .unwrap();
    assert_eq!(out.media, 3);
    assert_eq!(out.negative_queries, 2);
    assert_eq!(out.queries, 5);

    let set = tmp.path().join("set-a");
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(set.join("manifest.json")).unwrap()).unwrap();
    let entries = manifest["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 3);
    let mut neutrals = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let neutral = entry["neutral"].as_str().unwrap();
        assert_eq!(neutral, format!("m{:04}.jpg", index + 1));
        assert!(set.join("media").join(neutral).is_file());
        assert_eq!(entry["sha256"].as_str().unwrap().len(), 64);
        assert!(entry["rel_path"].as_str().unwrap().contains('/'));
        neutrals.push(neutral.to_owned());
    }
    assert_eq!(
        neutrals
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3
    );

    let drafts = draft_queries(&set);
    assert_eq!(drafts.len(), 5);
    let positives: Vec<&Value> = drafts
        .iter()
        .filter(|draft| !draft["negative"].as_bool().unwrap())
        .collect();
    assert_eq!(positives.len(), 3);
    for draft in &positives {
        assert_eq!(draft["source"], "ai_prelabel");
        let relevance = draft["relevance"].as_object().unwrap();
        assert!(!relevance.is_empty(), "pré-rótulo deve ter evidência real");
        for media in relevance.keys() {
            assert!(neutrals.contains(media));
        }
        assert!(!draft["suggested_from"].as_array().unwrap().is_empty());
        // Neutral file names never leak query terms.
        let query = draft["query"].as_str().unwrap().to_lowercase();
        for term in query.split(|c: char| !c.is_alphanumeric()) {
            if term.len() >= 3 {
                assert!(
                    neutrals.iter().all(|neutral| !neutral.contains(term)),
                    "nome neutro vazou o termo {term}"
                );
            }
        }
    }
    let negatives: Vec<&Value> = drafts
        .iter()
        .filter(|draft| draft["negative"].as_bool().unwrap())
        .collect();
    assert_eq!(negatives.len(), 2);
    assert_eq!(negatives[0]["query"], "zebra em Marte");
    for draft in negatives {
        assert!(draft["relevance"].as_object().unwrap().is_empty());
    }

    // `labels.jsonl` starts empty; AI prelabels live in `labels.draft.jsonl`.
    assert_eq!(fs::metadata(set.join("labels.jsonl")).unwrap().len(), 0);
    assert!(!read_jsonl(&set.join("labels.draft.jsonl")).is_empty());
    let readme = fs::read_to_string(set.join("README.md")).unwrap();
    assert!(readme.contains("freeze"));
    assert!(readme.contains("F3.12"));
    assert!(readme.contains("baseline"));

    // Same seed => same media and same suggestions.
    let set_b = build_set(tmp.path(), &library, "set-b");
    let manifest_b: Value =
        serde_json::from_str(&fs::read_to_string(set_b.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["entries"], manifest_b["entries"]);
    assert_eq!(draft_queries(&set), draft_queries(&set_b));

    // A different seed is still deterministic but may pick another sample; the build
    // must at least keep the neutral naming contract.
    let set_c = tmp.path().join("set-c");
    let out_c = run_eval_build(&EvalBuildArgs {
        library,
        root: Some(tmp.path().join("photos")),
        out: set_c.clone(),
        count: 3,
        queries: 3,
        seed: 7,
        force: false,
        json: true,
    })
    .unwrap();
    assert_eq!(out_c.media, 3);
    assert_eq!(draft_queries(&set_c).len(), 5);
}

#[test]
fn eval_build_collapses_exact_duplicates_to_the_canonical() {
    let tmp = TempDirGuard::new("build-duplicates");
    let library = make_library(tmp.path());
    let photos = tmp.path().join("photos");

    // Copy one indexed photo under a new path and re-index: F6.12 marks the copy as an exact
    // duplicate of the ready canonical, so the eval set must keep only the canonical.
    let (db_path, _) = uv_cli::resolve_library_paths(&library);
    let conn = uv_db::open_rw(&db_path).unwrap();
    let (rel_path, status): (String, String) = conn
        .query_row(
            "SELECT rel_path, status FROM assets ORDER BY id LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        status, "ready",
        "the canonical must be ready for the fast path"
    );
    drop(conn);
    let duplicate_rel = "theme-000/duplicate.jpg";
    let duplicate_abs = photos.join(duplicate_rel);
    fs::create_dir_all(duplicate_abs.parent().unwrap()).unwrap();
    fs::copy(photos.join(&rel_path), &duplicate_abs).unwrap();
    run_index(&IndexArgs {
        library: Some(library.clone()),
        root: Some(photos.clone()),
        limit: None,
        profile: CliProfile::M0,
        json: true,
    })
    .unwrap();

    let conn = uv_db::open_rw(&db_path).unwrap();
    let duplicates: i64 = conn
        .query_row("SELECT COUNT(*) FROM asset_duplicates", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(
        duplicates, 1,
        "the copied file must be linked as a duplicate"
    );
    drop(conn);

    let out = run_eval_build(&EvalBuildArgs {
        library,
        root: Some(photos),
        out: tmp.path().join("set-duplicates"),
        count: 5,
        queries: 3,
        seed: 42,
        force: false,
        json: true,
    })
    .unwrap();
    assert_eq!(out.duplicates_collapsed, 1);
    assert_eq!(out.media, 5);

    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(tmp.path().join("set-duplicates").join("manifest.json")).unwrap(),
    )
    .unwrap();
    let entries = manifest["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 5);
    assert!(
        entries
            .iter()
            .all(|entry| entry["rel_path"].as_str() != Some(duplicate_rel)),
        "the duplicate copy must not be sampled"
    );
}

#[test]
fn eval_freeze_and_run_need_real_labels_and_record_a_baseline() {
    let tmp = TempDirGuard::new("run");
    let library = make_library(tmp.path());
    let set = build_set(tmp.path(), &library, "set");

    // Reviewing the queries is not enough: without labels `eval run` must fail clearly.
    write_reviewed_queries(&set);
    let err = run_eval_set(&EvalRunArgs {
        set: set.clone(),
        split: EvalSplit::Dev,
        mode: CliSearchMode::Fast,
        profile: EvalProfile::M0,
        require_real: false,
        allow_deterministic: true,
        json: true,
    })
    .unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("labels.jsonl"),
        "mensagem inesperada: {message}"
    );

    // Promote the AI prelabels (human review F3.12 still pending) and freeze.
    let frozen = run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: false,
        accept_prelabels: true,
        json: true,
    })
    .unwrap();
    assert_eq!(frozen.set_sha256.len(), 64);
    assert_eq!(frozen.media_count, 3);
    assert_eq!(frozen.query_count, 5);
    assert!(frozen.label_count > 0);
    assert!(set.join("frozen.json").is_file());
    assert!(set.join("queries.jsonl").is_file());
    assert!(!read_jsonl(&set.join("labels.jsonl")).is_empty());

    // Idempotent refreeze keeps the same content hash.
    let again = run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: false,
        accept_prelabels: true,
        json: true,
    })
    .unwrap();
    assert!(again.already_frozen);
    assert_eq!(again.set_sha256, frozen.set_sha256);

    // Baseline on the dev split.
    let baseline = run_eval_set(&EvalRunArgs {
        set: set.clone(),
        split: EvalSplit::Dev,
        mode: CliSearchMode::Fast,
        profile: EvalProfile::M0,
        require_real: false,
        allow_deterministic: true,
        json: true,
    })
    .unwrap();
    assert!(baseline.frozen);
    assert_eq!(baseline.profile, "m0");
    assert_eq!(
        baseline.set_sha256.as_deref(),
        Some(frozen.set_sha256.as_str())
    );
    assert!(baseline.summary.positive_queries >= 1);
    assert_eq!(baseline.summary.negative_queries, 1);
    assert_eq!(baseline.summary.metrics_version, 2);
    for stage in [
        "channel_union",
        "fused",
        "rerank_input",
        "post_rerank",
        "aggregated",
        "final",
    ] {
        assert!(
            baseline.summary.stage_recall_at_100.contains_key(stage),
            "missing stage {stage}"
        );
    }
    for metric in [
        baseline.summary.recall_at_10,
        baseline.summary.recall_normalized_at_10,
        baseline.summary.success_at_10,
        baseline.summary.mrr_at_10,
        baseline.summary.mrr_at_100,
        baseline.summary.ndcg_at_10,
        baseline.summary.judged_at_10,
        baseline.summary.candidate_recall_at_100,
    ] {
        assert!(metric.is_finite() && (0.0..=1.0).contains(&metric));
    }
    assert!(!baseline.per_query.is_empty());
    assert!(baseline.per_query.iter().any(|result| !result.negative));
    assert!(
        baseline
            .per_query
            .iter()
            .filter(|result| !result.negative)
            .all(|result| result.relevant >= 1)
    );
    assert!(
        baseline
            .per_query
            .iter()
            .flat_map(|result| result.returned_top10.iter())
            .all(|media| media.starts_with('m')),
        "o ranking deve usar apenas nomes neutros"
    );
    assert!(baseline.summary.judged_media > 0);
    assert!(baseline.model_ids.contains_key("embed_text"));
    let baseline_path = set.join("baseline-dev.json");
    assert!(baseline_path.is_file());
    let recorded: Value =
        serde_json::from_str(&fs::read_to_string(&baseline_path).unwrap()).unwrap();
    assert_eq!(recorded["split"], "dev");
    assert_eq!(recorded["profile"], "m0");
    assert_eq!(recorded["set_sha256"], frozen.set_sha256);
    assert!(recorded["summary"]["queries_evaluated"].as_u64().unwrap() >= 1);
    assert_eq!(recorded["summary"]["metrics_version"], 2);
    assert!(
        recorded["summary"]["risk_coverage"]
            .as_array()
            .is_some_and(|points| !points.is_empty())
    );
    assert!(
        recorded["summary"]["negative_false_positive_rate"]
            .as_f64()
            .is_some()
    );
    assert!(
        recorded["summary"]["stage_recall_at_100"]["final"]
            .as_f64()
            .is_some()
    );
    for field in [
        "recall_at_10",
        "recall_normalized_at_10",
        "success_at_10",
        "mrr_at_10",
        "mrr_at_100",
        "ndcg_at_10",
        "judged_at_10",
        "candidate_recall_at_100",
    ] {
        assert!(
            recorded["summary"][field].as_f64().is_some(),
            "missing metric {field}"
        );
    }

    // Any change after the freeze is detected, and refreeze needs --force.
    let media = set.join("media").join("m0001.jpg");
    let mut bytes = fs::read(&media).unwrap();
    bytes.push(0);
    fs::write(&media, bytes).unwrap();

    let err = run_eval_set(&EvalRunArgs {
        set: set.clone(),
        split: EvalSplit::Dev,
        mode: CliSearchMode::Fast,
        profile: EvalProfile::M0,
        require_real: false,
        allow_deterministic: true,
        json: true,
    })
    .unwrap_err();
    assert!(err.to_string().contains("modificado"), "{err}");

    let err = run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: false,
        accept_prelabels: true,
        json: true,
    })
    .unwrap_err();
    assert!(err.to_string().contains("mudou"), "{err}");

    let forced = run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: true,
        accept_prelabels: true,
        json: true,
    })
    .unwrap();
    assert_ne!(forced.set_sha256, frozen.set_sha256);
}

#[test]
fn eval_ablate_reuses_one_frozen_index_and_groups_explicit_query_classes() {
    let tmp = TempDirGuard::new("ablate");
    let library = make_library(tmp.path());
    let set = build_set(tmp.path(), &library, "set");

    let classified: Vec<String> = draft_queries(&set)
        .iter()
        .map(|draft| {
            json!({
                "id": draft["id"],
                "query": draft["query"],
                "lang": draft["lang"],
                "split": draft["split"],
                "negative": draft["negative"],
                "class": "scene",
            })
            .to_string()
        })
        .collect();
    fs::write(
        set.join("queries.jsonl"),
        format!("{}\n", classified.join("\n")),
    )
    .unwrap();
    write_human_labels(&set);
    run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: false,
        accept_prelabels: false,
        json: true,
    })
    .unwrap();

    let baseline = run_eval_set(&EvalRunArgs {
        set: set.clone(),
        split: EvalSplit::Dev,
        mode: CliSearchMode::Deep,
        profile: EvalProfile::M0,
        require_real: false,
        allow_deterministic: true,
        json: true,
    })
    .unwrap();
    assert_eq!(baseline.mode, "deep");

    let out = tmp.path().join("ablation.json");
    let report = run_eval_ablate(&EvalAblateArgs {
        set: set.clone(),
        library: set.join(".eval/dev"),
        out: out.clone(),
        split: EvalSplit::Dev,
        profile: EvalProfile::M0,
        require_real: false,
        allow_deterministic: true,
        json: true,
    })
    .unwrap();

    assert_eq!(report.runs.len(), 8);
    let ids: Vec<_> = report
        .runs
        .iter()
        .map(|run| run.config.id.as_str())
        .collect();
    assert_eq!(
        ids,
        vec![
            "lexical_fast",
            "visual_fast",
            "hybrid_exact_fast",
            "default_fast",
            "default_no_personalization_fast",
            "default_no_aggregation_fast",
            "hybrid_exact_deep",
            "default_deep",
        ]
    );
    assert!(report.index_unchanged);
    assert_eq!(report.index_before, report.index_after);
    assert_eq!(
        report.source_db_sha256_before,
        report.source_db_sha256_after
    );
    assert!(report.class_annotation_complete);
    assert_eq!(
        report.class_counts.get("scene"),
        Some(&report.query_classes.len())
    );
    assert!(
        report
            .runs
            .iter()
            .all(|run| run.by_class.contains_key("scene"))
    );
    assert!(report.acceptance_complete);
    assert!(out.is_file());
    assert!(out.with_extension("md").is_file());
    let parity = report.parity.expect("Deep baseline parity");
    assert!(parity.top10_exact_match, "{parity:?}");
}

/// Hand-written labels for the tiny fixture set: one relevant media per positive query, explicit
/// zeros for every other media (so Recall is not inflated).
fn write_human_labels(set: &Path) {
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(set.join("manifest.json")).unwrap()).unwrap();
    let media: Vec<String> = manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["neutral"].as_str().unwrap().to_owned())
        .collect();
    let positives: Vec<Value> = draft_queries(set)
        .into_iter()
        .filter(|draft| !draft["negative"].as_bool().unwrap())
        .collect();

    let mut lines = Vec::new();
    for (position, draft) in positives.iter().enumerate() {
        let query_id = draft["id"].as_str().unwrap();
        let relevant = &media[position % media.len()];
        for neutral in &media {
            let grade = if neutral == relevant { 3 } else { 0 };
            lines.push(
                json!({
                    "query_id": query_id,
                    "media": neutral,
                    "grade": grade,
                    "source": "human",
                })
                .to_string(),
            );
        }
    }
    fs::write(set.join("labels.jsonl"), format!("{}\n", lines.join("\n"))).unwrap();
}

fn mark_labels_as_prelabels(set: &Path) {
    let path = set.join("labels.jsonl");
    let lines: Vec<String> = fs::read_to_string(&path)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut value: Value = serde_json::from_str(line).unwrap();
            value["source"] = Value::String("ai_prelabel".to_owned());
            value.to_string()
        })
        .collect();
    fs::write(&path, format!("{}\n", lines.join("\n"))).unwrap();
}

fn calibrate_args(set: &Path, out: PathBuf) -> EvalCalibrateArgs {
    EvalCalibrateArgs {
        set: set.to_path_buf(),
        out,
        split: EvalSplit::Dev,
        mode: CliSearchMode::Fast,
        profile: EvalProfile::M0,
        // Keep the integration test small; the full default grid is exercised by unit tests.
        weight_values: vec![1.0],
        diversity_phash: vec![0],
        mmr_lambdas: vec![1.0],
        allow_prelabels: false,
        require_real: false,
        allow_deterministic: true,
        json: true,
    }
}

/// F6.14: the harness refuses unfrozen/unlabeled sets, marks AI prelabels honestly and produces a
/// deterministic sweep report from hand-written labels.
#[test]
fn eval_calibrate_needs_frozen_human_labels_and_is_deterministic() {
    let tmp = TempDirGuard::new("calibrate");
    let library = make_library(tmp.path());
    let set = build_set(tmp.path(), &library, "set");
    write_reviewed_queries(&set);

    // No labels at all: calibrate must not invent metrics.
    let err =
        run_eval_calibrate(&calibrate_args(&set, tmp.path().join("no-labels.json"))).unwrap_err();
    assert!(err.to_string().contains("labels.jsonl"), "{err}");

    // Hand-written labels, but no `frozen.json`: still refused.
    write_human_labels(&set);
    let err =
        run_eval_calibrate(&calibrate_args(&set, tmp.path().join("no-frozen.json"))).unwrap_err();
    assert!(err.to_string().contains("frozen.json"), "{err}");

    run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: false,
        accept_prelabels: false,
        json: true,
    })
    .unwrap();

    let report =
        run_eval_calibrate(&calibrate_args(&set, tmp.path().join("calibration.json"))).unwrap();
    assert!(report.frozen);
    assert_eq!(report.profile, "m0");
    assert_eq!(report.label_source, "human");
    assert!(report.human_reviewed);
    assert_eq!(report.prelabel_count, 0);
    assert!(report.queries_evaluated >= 1);
    assert!(report.best_id.is_some());
    assert!(Path::new(&report.report_path).is_file());
    assert!(Path::new(&report.table_path).is_file());

    // Deterministic generation order: baseline, then one-at-a-time weights, then diversity.
    let ids: Vec<&str> = report.runs.iter().map(|run| run.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "baseline",
            "w.fts=1",
            "w.caption=1",
            "w.ocr=1",
            "w.speech=1",
            "w.face=1",
            "diversity=off",
        ]
    );
    assert_eq!(report.runs[0].id, report.baseline_id);
    let best = report
        .runs
        .iter()
        .find(|run| Some(&run.id) == report.best_id.as_ref())
        .expect("best run must be in the report");
    assert!(best.summary.ndcg_at_10.is_finite());

    let recorded: Value =
        serde_json::from_str(&fs::read_to_string(&report.report_path).unwrap()).unwrap();
    assert_eq!(recorded["label_source"], "human");
    assert_eq!(recorded["profile"], "m0");
    assert_eq!(recorded["human_reviewed"], true);
    assert_eq!(
        recorded["runs"].as_array().unwrap().len(),
        report.runs.len()
    );
    let table = fs::read_to_string(&report.table_path).unwrap();
    assert!(table.contains("baseline"));
    assert!(table.contains("nDCG@10"));

    // AI prelabels are refused without the explicit flag, and marked `prelabels` with it.
    mark_labels_as_prelabels(&set);
    run_eval_freeze(&EvalFreezeArgs {
        set: set.clone(),
        force: true,
        accept_prelabels: false,
        json: true,
    })
    .unwrap();
    let err = run_eval_calibrate(&calibrate_args(
        &set,
        tmp.path().join("prelabels-refused.json"),
    ))
    .unwrap_err();
    assert!(err.to_string().contains("pré-IA"), "{err}");
    assert!(err.to_string().contains("allow-prelabels"), "{err}");

    let mut prelabel_args = calibrate_args(&set, tmp.path().join("prelabels.json"));
    prelabel_args.allow_prelabels = true;
    prelabel_args.weight_values.clear();
    prelabel_args.diversity_phash.clear();
    prelabel_args.mmr_lambdas.clear();
    let prelabel_report = run_eval_calibrate(&prelabel_args).unwrap();
    assert_eq!(prelabel_report.label_source, "prelabels");
    assert!(!prelabel_report.human_reviewed);
    assert!(prelabel_report.prelabel_count > 0);
    assert!(prelabel_report.runs.iter().all(|run| run.id == "baseline"));
}

#[test]
fn feedback_stats_and_export_merge_human_labels() {
    let tmp = TempDirGuard::new("feedback-export");
    let library = make_library(tmp.path());
    let set = build_set(tmp.path(), &library, "set-feedback");
    write_reviewed_queries(&set);

    let drafts = draft_queries(&set);
    let draft = drafts
        .iter()
        .find(|draft| {
            !draft["negative"].as_bool().unwrap()
                && !draft["relevance"].as_object().unwrap().is_empty()
        })
        .expect("a positive draft with AI evidence");
    let query_id = draft["id"].as_str().unwrap().to_owned();
    let query_text = draft["query"].as_str().unwrap().to_owned();
    let neutral = draft["relevance"]
        .as_object()
        .unwrap()
        .keys()
        .next()
        .unwrap()
        .clone();

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(set.join("manifest.json")).unwrap()).unwrap();
    let rel_path = manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["neutral"].as_str() == Some(neutral.as_str()))
        .unwrap()["rel_path"]
        .as_str()
        .unwrap()
        .to_owned();
    let (db_path, _) = uv_cli::resolve_library_paths(&library);
    let conn = uv_db::open_rw(&db_path).unwrap();
    let asset_id: i64 = conn
        .query_row(
            "SELECT id FROM assets WHERE rel_path = ?1",
            params![rel_path],
            |row| row.get(0),
        )
        .unwrap();
    EvalFeedbackRepo::upsert(
        &conn,
        &NewEvalFeedback {
            query_norm: normalize_ptbr(&query_text),
            query_text: query_text.clone(),
            asset_id,
            grade: Some(2),
            verdict: "graded".to_owned(),
            terms_json: None,
            context: Some("teste".to_owned()),
            search_mode: Some("fast".to_owned()),
            model_ids_json: None,
            now_ms: uv_db::now_unix_ms(),
        },
    )
    .unwrap();
    drop(conn);

    let stats = run_eval_feedback_stats(&EvalFeedbackStatsArgs {
        library: library.clone(),
        json: true,
    })
    .unwrap();
    assert_eq!(stats.total, 1);
    assert_eq!(stats.graded, 1);
    assert_eq!(stats.with_context, 1);

    let out = run_eval_feedback_export(&EvalFeedbackExportArgs {
        library: library.clone(),
        set: set.clone(),
        split: None,
        new_queries: false,
        json: true,
    })
    .unwrap();
    assert_eq!(out.total_feedback, 1);
    assert_eq!(out.new, 1);
    assert!(out.written >= 1);
    let labels = read_jsonl(&set.join("labels.jsonl"));
    let label = labels
        .iter()
        .find(|label| {
            label["query_id"].as_str() == Some(query_id.as_str())
                && label["media"].as_str() == Some(neutral.as_str())
        })
        .expect("exported human label");
    assert_eq!(label["grade"].as_u64(), Some(2));
    assert_eq!(label["source"], "human");

    let again = run_eval_feedback_export(&EvalFeedbackExportArgs {
        library: library.clone(),
        set: set.clone(),
        split: None,
        new_queries: false,
        json: true,
    })
    .unwrap();
    assert_eq!(again.unchanged, 1);
    assert_eq!(again.new, 0);
    assert_eq!(read_jsonl(&set.join("labels.jsonl")).len(), labels.len());

    let conn = uv_db::open_rw(&db_path).expect("open db");
    EvalFeedbackRepo::upsert(
        &conn,
        &NewEvalFeedback {
            query_norm: normalize_ptbr("consulta nova"),
            query_text: "consulta nova".to_owned(),
            asset_id,
            grade: Some(1),
            verdict: "relevant".to_owned(),
            terms_json: None,
            context: None,
            search_mode: Some("fast".to_owned()),
            model_ids_json: None,
            now_ms: uv_db::now_unix_ms(),
        },
    )
    .expect("new query feedback");
    drop(conn);
    let with_new = run_eval_feedback_export(&EvalFeedbackExportArgs {
        library: library.clone(),
        set: set.clone(),
        split: None,
        new_queries: true,
        json: true,
    })
    .unwrap();
    assert_eq!(with_new.new_queries, 1);
    let new_query = read_jsonl(&set.join("queries.jsonl"))
        .into_iter()
        .find(|query| query["query"] == "consulta nova")
        .expect("new query written");
    let new_query_id = new_query["id"].as_str().unwrap();
    assert!(
        read_jsonl(&set.join("labels.jsonl"))
            .iter()
            .any(|label| label["query_id"] == new_query_id
                && label["media"].as_str() == Some(neutral.as_str())
                && label["source"] == "human"),
        "the new query must get a human label"
    );

    fs::write(set.join("frozen.json"), "{}").unwrap();
    let err = run_eval_feedback_export(&EvalFeedbackExportArgs {
        library,
        set: set.clone(),
        split: None,
        new_queries: false,
        json: true,
    })
    .unwrap_err();
    assert!(err.to_string().contains("congelado"), "{err}");
}

/// G0: `--require-real` must fail with `ModelUnavailable` when the weights are absent, before any
/// query runs. The models directory is intentionally empty, so this test is hermetic.
#[test]
fn require_real_with_an_empty_models_dir_returns_model_unavailable() {
    use std::sync::Arc;

    use uv_core::{SearchMode, UvError};
    use uv_index::SqliteVecIndex;
    use uv_ml::{ModelLoadPolicy, ModelManagerConfig, ModelManifest, OrtModelManager};
    use uv_search::SearchRuntime;

    let tmp = TempDirGuard::new("require-real");
    let db_path = tmp.path().join("library.db");
    SqliteVecIndex::open(&db_path).expect("empty library db");
    let models_dir = tmp.path().join("empty-models");
    fs::create_dir_all(&models_dir).unwrap();
    let manifest = ModelManifest::parse_str(uv_ml::embedded_default_manifest_json())
        .expect("embedded manifest");
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig {
        load_policy: ModelLoadPolicy::StrictManifest,
        models_dir: Some(models_dir),
        manifest: Some(manifest),
        ..ModelManagerConfig::default()
    }));

    let err = SearchRuntime::from_manager(&db_path, manager, SearchMode::Fast, true)
        .expect_err("require_real must fail without weights on disk");
    assert!(matches!(err, UvError::ModelUnavailable(_)), "{err}");
}
