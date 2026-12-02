//! UV2-04: `uv-cli eval audit` proves model provenance and per-stage coverage.
//!
//! The fixtures are built directly in a migrated `library.db` (no `models/` dependency), and
//! the baseline is a minimal `EvalBaseline` written by the test itself.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};
use uv_cli::{
    EvalAuditArgs, EvalBaseline, EvalRoleProvenance, EvalSetSummary, EvalSplit,
    render_eval_audit_table, run_eval_audit,
};

const NOW: i64 = 1_700_000_000_000;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "uv-cli-audit-{name}-{}-{}",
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

fn embedding(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Two assets (photo + video) with stage status, tags, OCR, transcript, faces and vectors.
fn make_db(path: &Path) {
    let conn: Connection = uv_db::open_rw(path).unwrap();
    conn.execute(
        "INSERT INTO volumes (id, label, kind, state) VALUES ('vol-1', 'Volume', 'fixed', 'online')",
        [],
    )
    .unwrap();

    let insert_asset = |id: i64, rel_path: &str, kind: &str, caption: Option<&str>| {
        conn.execute(
            "INSERT INTO assets (
               id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns,
               created_at, updated_at, ai_caption
             ) VALUES (?1, 'vol-1', ?2, ?2, ?3, 1024, ?4, ?4, ?4, ?5)",
            params![id, rel_path, kind, NOW, caption],
        )
        .unwrap();
    };
    insert_asset(1, "a/foto.jpg", "photo", Some("um cachorro na praia"));
    // Empty captions do not count as coverage.
    insert_asset(2, "b/clipe.mp4", "video", Some("   "));

    for (asset_id, stage, status) in [
        (1, "caption", "done"),
        (2, "caption", "failed"),
        (1, "tags", "done"),
        (2, "tags", "done"),
    ] {
        conn.execute(
            "INSERT INTO asset_stage_status (asset_id, stage, status, updated_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![asset_id, stage, status, NOW],
        )
        .unwrap();
    }

    conn.execute(
        "INSERT INTO tags (id, name, kind, created_at) VALUES (1, 'praia', 'auto', ?1)",
        params![NOW],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO asset_tags (asset_id, tag_id, source, created_at)
         VALUES (1, 1, 'auto', ?1)",
        params![NOW],
    )
    .unwrap();

    // Several rows per asset must still count as a single covered asset.
    for (ts_ms, text) in [(0, "PLACA"), (1_000, "SAIDA")] {
        conn.execute(
            "INSERT INTO ocr_blocks (asset_id, ts_ms, x1, y1, x2, y2, text, model_id, created_at)
             VALUES (1, ?1, 0.0, 0.0, 1.0, 1.0, ?2, 'ocr.test@1', ?3)",
            params![ts_ms, text, NOW],
        )
        .unwrap();
    }
    for (start_ms, end_ms, text) in [(0, 1_000, "bom dia"), (2_000, 3_000, "ate logo")] {
        conn.execute(
            "INSERT INTO transcript_segments
               (asset_id, start_ms, end_ms, text, model_id, created_at)
             VALUES (2, ?1, ?2, ?3, 'asr.test@1', ?4)",
            params![start_ms, end_ms, text, NOW],
        )
        .unwrap();
    }
    for (x1, x2) in [(0.1, 0.2), (0.5, 0.6)] {
        conn.execute(
            "INSERT INTO faces (asset_id, x1, y1, x2, y2, embedding_model, created_at)
             VALUES (1, ?1, 0.1, ?2, 0.2, 'face.test@1', ?3)",
            params![x1, x2, NOW],
        )
        .unwrap();
    }

    // vec_visual: 2 rows mapped to assets 1 and 2 (4 x f32).
    for asset_id in [1, 2] {
        conn.execute(
            "INSERT INTO vec_visual (embedding) VALUES (?1)",
            params![embedding(&[0.1, 0.2, 0.3, 0.4])],
        )
        .unwrap();
        let vec_rowid = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO vec_map
               (space, vec_rowid, ref_kind, ref_id, asset_id, model_id, dim, created_at)
             VALUES ('visual', ?1, 'photo', ?2, ?2, 'siglip2.test@1', 4, ?3)",
            params![vec_rowid, asset_id, NOW],
        )
        .unwrap();
    }
    // vec_text: 1 row (4 x f32); audio and face stay empty on purpose.
    conn.execute(
        "INSERT INTO vec_text (embedding) VALUES (?1)",
        params![embedding(&[0.5, 0.6, 0.7, 0.8])],
    )
    .unwrap();
    let text_rowid = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO vec_map
           (space, vec_rowid, ref_kind, ref_id, asset_id, model_id, dim, created_at)
         VALUES ('text', ?1, 'photo', 1, 1, 'siglip2-text.test@1', 4, ?2)",
        params![text_rowid, NOW],
    )
    .unwrap();
}

fn role(model_id: &str, mode: &str, compact: bool, dim: Option<u32>) -> EvalRoleProvenance {
    EvalRoleProvenance {
        model_id: model_id.to_owned(),
        provider: if mode == "deterministic" {
            "deterministic".to_owned()
        } else {
            "cuda".to_owned()
        },
        dtype: "f16".to_owned(),
        mode: mode.to_owned(),
        compact,
        dim,
    }
}

/// The provenance a strict, real `eval run` records for the fixture.
fn onnx_provenance() -> BTreeMap<String, EvalRoleProvenance> {
    BTreeMap::from([
        (
            "embed_text".to_owned(),
            role("siglip2.text@1", "onnx", false, None),
        ),
        (
            "embed_vision".to_owned(),
            role("siglip2.vision@1", "onnx", false, None),
        ),
        (
            "index.text".to_owned(),
            role("siglip2.text@1", "onnx", false, Some(4)),
        ),
        (
            "index.visual".to_owned(),
            role("siglip2.vision@1", "onnx", false, Some(4)),
        ),
    ])
}

fn write_baseline(
    set: &Path,
    library_db: &Path,
    split: &str,
    provenance: BTreeMap<String, EvalRoleProvenance>,
) -> PathBuf {
    write_baseline_with_profile(set, library_db, split, provenance, "full")
}

fn write_baseline_with_profile(
    set: &Path,
    library_db: &Path,
    split: &str,
    provenance: BTreeMap<String, EvalRoleProvenance>,
    profile: &str,
) -> PathBuf {
    let baseline = EvalBaseline {
        version: 1,
        set: set.display().to_string(),
        split: split.to_owned(),
        frozen: true,
        set_sha256: None,
        created_at_ms: NOW,
        library_db: library_db.display().to_string(),
        mode: "fast".to_owned(),
        profile: profile.to_owned(),
        label_audit: Default::default(),
        model_ids: BTreeMap::new(),
        provenance,
        summary: EvalSetSummary {
            metrics_version: 2,
            ..EvalSetSummary::default()
        },
        per_query: Vec::new(),
        temporal: None,
        temporal_label_audit: None,
    };
    let path = set.join(format!("baseline-{split}.json"));
    fs::write(&path, serde_json::to_string_pretty(&baseline).unwrap()).unwrap();
    path
}

fn audit_args(
    set: &Path,
    library: Option<PathBuf>,
    require_real: bool,
    allow_deterministic: bool,
) -> EvalAuditArgs {
    EvalAuditArgs {
        set: set.to_path_buf(),
        split: EvalSplit::Test,
        library,
        require_real,
        allow_deterministic,
        fail_on_deterministic: true,
        fail_on_ai_labels: true,
        json: true,
    }
}

/// Fixture with a real baseline; returns the set dir, the db and the recorded provenance.
fn fixture(tmp: &Path, name: &str) -> (PathBuf, PathBuf, BTreeMap<String, EvalRoleProvenance>) {
    let set = tmp.join(name);
    fs::create_dir_all(&set).unwrap();
    let db = tmp.join(format!("{name}-library.db"));
    make_db(&db);
    let provenance = onnx_provenance();
    write_baseline(&set, &db, "test", provenance.clone());
    (set, db, provenance)
}

#[test]
fn audit_reports_coverage_stages_vectors_and_passes_the_real_baseline() {
    let tmp = TempDirGuard::new("coverage");
    let (set, _db, provenance) = fixture(tmp.path(), "set");

    let report = run_eval_audit(&audit_args(&set, None, true, false)).unwrap();

    assert_eq!(report.split, "test");
    assert_eq!(report.assets_total, 2);
    assert_eq!(report.assets_by_kind.get("photo"), Some(&1));
    assert_eq!(report.assets_by_kind.get("video"), Some(&1));

    // Distinct coverage: multiple OCR/transcript/face rows still count one asset each.
    assert_eq!(report.coverage.caption.assets, 1);
    assert_eq!(report.coverage.caption.percent, 50.0);
    assert_eq!(report.coverage.tags.assets, 1);
    assert_eq!(report.coverage.tags.percent, 50.0);
    assert_eq!(report.coverage.ocr.assets, 1);
    assert_eq!(report.coverage.transcript.assets, 1);
    assert_eq!(report.coverage.faces.assets, 1);

    let caption_done = report
        .stages
        .iter()
        .find(|stage| stage.stage == "caption" && stage.status == "done")
        .expect("caption/done stage");
    assert_eq!(caption_done.assets, 1);
    assert_eq!(caption_done.percent, 50.0);
    let caption_failed = report
        .stages
        .iter()
        .find(|stage| stage.stage == "caption" && stage.status == "failed")
        .expect("caption/failed stage");
    assert_eq!(caption_failed.assets, 1);
    let tags_done = report
        .stages
        .iter()
        .find(|stage| stage.stage == "tags" && stage.status == "done")
        .expect("tags/done stage");
    assert_eq!(tags_done.assets, 2);
    assert_eq!(tags_done.percent, 100.0);
    // `(stage, status)` rows: caption/done, caption/failed, tags/done.
    assert_eq!(report.stages.len(), 3);

    let visual = report
        .vectors
        .iter()
        .find(|vector| vector.space == "visual")
        .expect("visual space");
    assert_eq!(visual.rows, 2);
    assert_eq!(visual.model_ids, vec!["siglip2.test@1".to_owned()]);
    assert_eq!(visual.dims, vec![4]);
    assert_eq!(visual.dtype, "f32");
    let text = report
        .vectors
        .iter()
        .find(|vector| vector.space == "text")
        .expect("text space");
    assert_eq!(text.rows, 1);
    assert_eq!(text.dtype, "f32");
    for space in ["audio", "face"] {
        let vector = report
            .vectors
            .iter()
            .find(|vector| vector.space == space)
            .expect("space always reported");
        assert_eq!(vector.rows, 0);
        assert!(vector.model_ids.is_empty());
        assert_eq!(vector.dtype, "none");
    }

    assert_eq!(report.provenance, provenance);
    assert_eq!(report.provenance_modes.onnx, 4);
    assert_eq!(report.provenance_modes.deterministic, 0);
    assert_eq!(report.provenance_modes.compact, 0);
    assert!(report.strict.ok);
    assert!(report.strict.require_real);
    assert!(report.strict.fail_on_deterministic);
    assert!(
        report.strict.warnings.is_empty(),
        "a baseline with index.text must not warn: {:?}",
        report.strict.warnings
    );

    let table = render_eval_audit_table(&report);
    for expected in [
        "eval audit [test]",
        "caption",
        "50.0%",
        "visual",
        "f32",
        "onnx=4",
    ] {
        assert!(table.contains(expected), "missing {expected} in:\n{table}");
    }
    assert!(!table.contains("warnings:"), "{table}");
}

#[test]
fn audit_rejects_a_deterministic_role_unless_allowed_explicitly() {
    let tmp = TempDirGuard::new("deterministic");
    let (set, db, _) = fixture(tmp.path(), "set");
    let mut provenance = onnx_provenance();
    provenance.insert(
        "embed_text".to_owned(),
        role("deterministic.text@1", "deterministic", false, None),
    );
    write_baseline(&set, &db, "test", provenance);

    // Strict by default: `fail_on_deterministic` is on even without `--require-real`.
    let error = run_eval_audit(&audit_args(&set, None, false, false)).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("embed_text"), "{message}");
    assert!(message.contains("deterministic"), "{message}");

    // `--require-real` also rejects it, naming the role.
    let error = run_eval_audit(&audit_args(&set, None, true, false)).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("embed_text"), "{message}");
    assert!(message.contains("ONNX real"), "{message}");

    // The explicit escape hatch reports the fallback instead of hiding it.
    let report = run_eval_audit(&audit_args(&set, None, false, true)).unwrap();
    assert_eq!(report.provenance_modes.deterministic, 1);
    assert_eq!(report.provenance_modes.onnx, 3);
    assert!(!report.strict.require_real);
    assert!(!report.strict.fail_on_deterministic);
    assert!(report.strict.ok);
}

#[test]
fn audit_rejects_a_compact_role_even_when_mode_says_onnx() {
    let tmp = TempDirGuard::new("compact");
    let (set, db, _) = fixture(tmp.path(), "set");
    let mut provenance = onnx_provenance();
    provenance.insert(
        "embed_vision".to_owned(),
        role("compact.vision", "onnx", true, None),
    );
    write_baseline(&set, &db, "test", provenance);

    let error = run_eval_audit(&audit_args(&set, None, false, false)).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("embed_vision"), "{message}");
    assert!(message.contains("compact=true"), "{message}");

    let report = run_eval_audit(&audit_args(&set, None, false, true)).unwrap();
    assert_eq!(report.provenance_modes.compact, 1);
}

#[test]
fn audit_require_real_needs_the_visual_index() {
    let tmp = TempDirGuard::new("indexes");
    let (set, db, _) = fixture(tmp.path(), "set");
    let mut provenance = onnx_provenance();
    provenance.remove("index.visual");
    write_baseline(&set, &db, "test", provenance);

    let error = run_eval_audit(&audit_args(&set, None, true, false)).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("index.visual"), "{message}");
    assert!(message.contains("ausente"), "{message}");
}

/// `IngestProfile::M0Default` does not run `embed_text` on photos, so a real M0 eval legitimately
/// has no `index.text`. That is a G1/UV2-15 coverage warning, never a G0 failure.
#[test]
fn audit_without_a_text_index_passes_with_a_coverage_warning() {
    let tmp = TempDirGuard::new("text-warning");
    let (set, db, _) = fixture(tmp.path(), "set");
    let mut provenance = onnx_provenance();
    provenance.remove("index.text");
    write_baseline(&set, &db, "test", provenance);

    let report = run_eval_audit(&audit_args(&set, None, true, false)).unwrap();
    assert!(report.strict.ok);
    assert!(report.strict.problems.is_empty());
    assert_eq!(report.strict.warnings.len(), 1);
    let warning = &report.strict.warnings[0];
    assert!(warning.contains("index.text ausente"), "{warning}");
    assert!(warning.contains("M0"), "{warning}");
    assert!(warning.contains("G1/UV2-15"), "{warning}");

    // The JSON report always carries the warning and omits `problems` when empty.
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["strict"]["ok"], true);
    assert_eq!(json["strict"]["warnings"].as_array().unwrap().len(), 1);
    assert!(json["strict"].get("problems").is_none(), "{json}");

    // Human output shows the warning explicitly.
    let table = render_eval_audit_table(&report);
    assert!(table.contains("warnings:"), "{table}");
    assert!(table.contains("index.text ausente"), "{table}");
}

/// `--allow-deterministic` reports a real M0 baseline honestly: no text index warning only when
/// the space was actually indexed.
#[test]
fn audit_text_index_present_suppresses_the_warning() {
    let tmp = TempDirGuard::new("text-present");
    let (set, _db, _) = fixture(tmp.path(), "set");

    let report = run_eval_audit(&audit_args(&set, None, false, true)).unwrap();
    assert!(report.strict.warnings.is_empty());
}

/// A baseline measured with the reduced M0 profile must warn (never fail): its caption/OCR/faces
/// coverage does not describe production.
#[test]
fn audit_warns_when_the_baseline_was_measured_with_m0() {
    let tmp = TempDirGuard::new("m0-profile");
    let (set, db, provenance) = fixture(tmp.path(), "set");
    write_baseline_with_profile(&set, &db, "test", provenance, "m0");

    let report = run_eval_audit(&audit_args(&set, None, true, false)).unwrap();
    assert!(report.strict.ok);
    assert!(report.strict.problems.is_empty());
    let warning = report
        .strict
        .warnings
        .iter()
        .find(|warning| warning.contains("perfil") || warning.contains("M0"))
        .expect("M0 profile warning");
    assert!(warning.contains("baseline medido com M0"), "{warning}");
    assert!(warning.contains("--profile full"), "{warning}");

    let table = render_eval_audit_table(&report);
    assert!(table.contains("baseline medido com M0"), "{table}");
}

/// Baselines written before `--profile` carry `unknown` and must not produce the M0 warning.
#[test]
fn audit_accepts_an_old_baseline_without_the_profile_field() {
    let tmp = TempDirGuard::new("legacy-profile");
    let (set, _db, _) = fixture(tmp.path(), "set");
    let path = set.join("baseline-test.json");
    let mut baseline: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    baseline.as_object_mut().unwrap().remove("profile");
    baseline["summary"]
        .as_object_mut()
        .unwrap()
        .remove("metrics_version");
    fs::write(&path, serde_json::to_string_pretty(&baseline).unwrap()).unwrap();

    let report = run_eval_audit(&audit_args(&set, None, true, false)).unwrap();
    assert!(
        !report
            .strict
            .warnings
            .iter()
            .any(|warning| warning.contains("M0")),
        "old baselines must not be mistaken for M0: {:?}",
        report.strict.warnings
    );
    assert!(
        report
            .strict
            .warnings
            .iter()
            .any(|warning| warning.contains("métricas v2")),
        "old baselines must be flagged as legacy metrics: {:?}",
        report.strict.warnings
    );
}

/// UV2-97: AI-only qrels must not close a gate. The explicit escape hatch is opt-in.
#[test]
fn audit_rejects_ai_only_qrels_unless_explicitly_allowed() {
    let tmp = TempDirGuard::new("ai-labels");
    let (set, db, provenance) = fixture(tmp.path(), "set");
    write_baseline(&set, &db, "test", provenance);
    fs::write(
        set.join("labels.jsonl"),
        "{\"query_id\":\"q001\",\"media\":\"m0001.jpg\",\"grade\":1,\"source\":\"ai_prelabel\"}\n",
    )
    .unwrap();

    let mut args = audit_args(&set, None, true, false);
    args.fail_on_ai_labels = true;
    let error = run_eval_audit(&args).unwrap_err().to_string();
    assert!(error.contains("qrels sem revisão humana"), "{error}");

    args.fail_on_ai_labels = false;
    let report = run_eval_audit(&args).unwrap();
    assert_eq!(report.labels.source, "prelabels");
    assert!(!report.labels.human_reviewed);
    assert_eq!(report.labels.ai_prelabel, 1);
}

/// UV2-97: human labels are accepted and the audit reports their coverage.
#[test]
fn audit_accepts_human_reviewed_qrels() {
    let tmp = TempDirGuard::new("human-labels");
    let (set, db, provenance) = fixture(tmp.path(), "set");
    write_baseline(&set, &db, "test", provenance);
    fs::write(
        set.join("labels.jsonl"),
        "{\"query_id\":\"q001\",\"media\":\"m0001.jpg\",\"grade\":1,\"source\":\"human\",\"reviewed_by\":\"reviewer\"}\n",
    )
    .unwrap();

    let report = run_eval_audit(&audit_args(&set, None, true, false)).unwrap();
    assert_eq!(report.labels.source, "human");
    assert!(report.labels.human_reviewed);
    assert_eq!(report.labels.reviewed, 1);
    assert!(
        report
            .strict
            .warnings
            .iter()
            .any(|warning| warning.contains("adjudicação")),
        "missing adjudication must be reported: {:?}",
        report.strict.warnings
    );
}

#[test]
fn audit_without_a_baseline_tells_the_user_to_run_eval_first() {
    let tmp = TempDirGuard::new("missing-baseline");
    let set = tmp.path().join("set");
    fs::create_dir_all(&set).unwrap();

    let error = run_eval_audit(&audit_args(&set, None, false, true)).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("baseline-test.json"), "{message}");
    assert!(
        message.contains("rode `uv-cli eval run"),
        "message must point to `eval run`: {message}"
    );
}

#[test]
fn audit_library_flag_overrides_the_recorded_database() {
    let tmp = TempDirGuard::new("library-override");
    let (set, db, _) = fixture(tmp.path(), "set");
    // The baseline points at a stale path; `--library` must win.
    write_baseline(
        &set,
        &tmp.path().join("stale").join("library.db"),
        "test",
        onnx_provenance(),
    );

    let error = run_eval_audit(&audit_args(&set, None, false, true)).unwrap_err();
    assert!(error.to_string().contains("library.db"), "{error}");

    let report = run_eval_audit(&audit_args(&set, Some(db), false, true)).unwrap();
    assert_eq!(report.assets_total, 2);
}

#[test]
fn temporal_provenance_is_required_only_in_strict_mode() {
    let tmp = TempDirGuard::new("temporal-provenance");
    let (set, _, _) = fixture(tmp.path(), "set");
    let path = set.join("baseline-test.json");
    let mut baseline: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    baseline["temporal"] = serde_json::json!({"summary": {"success_at_5": null, "interval_queries": 1, "interval_successes": 0, "anchor_queries": 0, "anchor_matches": 0, "anchor_without_match": 0, "mean_anchor_error_ms": null}, "by_class": {}});
    let write =
        |value: &serde_json::Value| fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    let mut args = audit_args(&set, None, true, false);
    write(&baseline);
    assert!(
        run_eval_audit(&args)
            .unwrap_err()
            .to_string()
            .contains("sem metadados de proveniência")
    );
    args.fail_on_ai_labels = false;
    assert!(run_eval_audit(&args).unwrap().temporal_labels.is_none());
    baseline["temporal_label_audit"] = serde_json::json!({"total": 1, "human": 0, "ai_prelabel": 1, "other": 0, "reviewed": 1, "adjudicated": 0, "with_guideline": 0, "source": "prelabels", "human_reviewed": false});
    write(&baseline);
    assert_eq!(
        run_eval_audit(&args)
            .unwrap()
            .temporal_labels
            .unwrap()
            .ai_prelabel,
        1
    );
    args.fail_on_ai_labels = true;
    assert!(
        run_eval_audit(&args)
            .unwrap_err()
            .to_string()
            .contains("qrels temporais")
    );
    baseline["temporal_label_audit"] = serde_json::json!({"total": 1, "human": 1, "ai_prelabel": 0, "other": 0, "reviewed": 1, "adjudicated": 0, "with_guideline": 1, "source": "human", "human_reviewed": true});
    write(&baseline);
    assert!(
        run_eval_audit(&args)
            .unwrap()
            .temporal_labels
            .unwrap()
            .human_reviewed
    );
}
