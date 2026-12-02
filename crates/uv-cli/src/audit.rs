//! `uv-cli eval audit` (UV2-04): proves from the baseline and the eval `library.db`
//! which models actually ran and what the real per-stage coverage is.
//!
//! The audit never guesses: model provenance comes from `baseline-<split>.json`
//! (UV2-01), while coverage and vectors are read from the throwaway library the
//! baseline points at. The strict flags (`--require-real`, `--fail-on-deterministic`)
//! turn a fallback/compact runtime into a hard failure, and `--allow-deterministic`
//! is the only explicit escape hatch.
//!
//! Caption/tag coverage thresholds belong to G1: this command reports them, it does
//! not fail on them.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use uv_core::UvError;
use uv_db::open_ro;

use crate::cli::EvalAuditArgs;
use crate::eval_set::{
    EvalBaseline, EvalLabelAudit, EvalRoleProvenance, audit_labels, index_dtype, load_labels,
};
use crate::fixtures::resolve_library_paths;

/// Vector spaces reported by the audit.
const SPACES: [&str; 4] = ["visual", "text", "audio", "face"];

/// Roles that `--require-real` demands as real ONNX sessions.
const REQUIRED_SESSION_ROLES: [&str; 2] = ["embed_text", "embed_vision"];

/// Index spaces that `--require-real` demands as present in the baseline.
///
/// `index.text` is intentionally **not** required: `IngestProfile::M0Default` does not run
/// `embed_text` on photos, so a real M0 eval legitimately has no `vec_text`. Text coverage is
/// reported as a warning for G1/UV2-15 instead of blocking G0 as a false determinism failure.
const REQUIRED_INDEX_SPACES: [&str; 1] = ["index.visual"];

/// Warning shown when a real M0 eval has no text index (text coverage is G1/UV2-15).
const MISSING_TEXT_INDEX_WARNING: &str =
    "index.text ausente: perfil M0 não roda embed_text; cobertura textual é G1/UV2-15";

/// Warning shown when the baseline was measured with the reduced M0 ingest profile.
const M0_PROFILE_WARNING: &str =
    "baseline medido com M0; caption/OCR/faces podem estar ausentes; rode eval run --profile full";

/// Warning shown when the baseline predates the explicit metric definitions (UV2-95).
const LEGACY_METRICS_WARNING: &str = "baseline sem métricas v2 (Recall@10 convencional, MRR@10/100, judged@10); recalcule com eval run";

/// Full report of `uv-cli eval audit`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalAuditReport {
    pub set: String,
    pub split: String,
    pub baseline_path: String,
    pub library_db: String,
    pub assets_total: usize,
    pub assets_by_kind: BTreeMap<String, usize>,
    pub stages: Vec<EvalAuditStage>,
    pub coverage: EvalAuditCoverage,
    pub vectors: Vec<EvalAuditVectors>,
    pub provenance: BTreeMap<String, EvalRoleProvenance>,
    pub provenance_modes: EvalAuditProvenanceModes,
    /// Qrels provenance and review coverage (UV2-97).
    #[serde(default)]
    pub labels: EvalLabelAudit,
    /// Temporal qrels provenance recorded by the baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_labels: Option<EvalLabelAudit>,
    pub strict: EvalAuditStrict,
}

/// One `(stage, status)` row of `asset_stage_status`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalAuditStage {
    pub stage: String,
    pub status: String,
    /// Assets in this stage/status.
    pub assets: usize,
    /// `assets / assets_total`, in percent (not rounded).
    pub percent: f64,
}

/// Coverage of the optional per-asset artifacts, over `assets_total`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalAuditCoverage {
    pub caption: EvalAuditCoverageRow,
    pub tags: EvalAuditCoverageRow,
    pub ocr: EvalAuditCoverageRow,
    pub transcript: EvalAuditCoverageRow,
    pub faces: EvalAuditCoverageRow,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalAuditCoverageRow {
    pub assets: usize,
    pub percent: f64,
}

/// Rows, models and dtype of one `vec_<space>` table.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalAuditVectors {
    pub space: String,
    pub rows: usize,
    pub model_ids: Vec<String>,
    pub dims: Vec<u32>,
    /// `f32`/`f16`/`i8` inferred from the dominant row, `unknown` for mixed/unreadable
    /// layouts and `none` when the space has no rows.
    pub dtype: String,
}

/// Counting of the baseline provenance entries by committed mode.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalAuditProvenanceModes {
    pub onnx: usize,
    pub deterministic: usize,
    pub compact: usize,
    pub other: usize,
}

/// Effective strictness of this audit plus the reasons it failed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalAuditStrict {
    pub require_real: bool,
    pub fail_on_deterministic: bool,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
    /// Non-fatal findings (e.g. missing text index coverage, which belongs to G1/UV2-15).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Audits the frozen split's baseline and the library database it points at.
///
/// Fails with [`UvError::InvalidInput`] when the baseline is missing/invalid or when
/// a strictness rule is violated; the message names every offending role or index.
pub fn run_eval_audit(args: &EvalAuditArgs) -> Result<EvalAuditReport, UvError> {
    let set = &args.set;
    let split = args.split.as_str();
    let baseline_path = set.join(format!("baseline-{split}.json"));
    if !baseline_path.is_file() {
        return Err(invalid(format!(
            "baseline `{}` não existe: rode `uv-cli eval run --set {} --split {split}` antes do audit",
            baseline_path.display(),
            set.display()
        )));
    }
    let baseline: EvalBaseline = serde_json::from_str(&fs::read_to_string(&baseline_path)?)
        .map_err(|error| invalid(format!("`{}` inválido: {error}", baseline_path.display())))?;
    if baseline.split != split {
        return Err(invalid(format!(
            "`{}` registra o split `{}`, mas o audit pediu `{split}`",
            baseline_path.display(),
            baseline.split
        )));
    }

    let db_path = match &args.library {
        Some(path) => resolve_library_paths(path).0,
        None => resolve_library_paths(Path::new(&baseline.library_db)).0,
    };
    if !db_path.is_file() {
        return Err(invalid(format!(
            "library.db do baseline não existe: {} (rode `uv-cli eval run` de novo ou aponte --library)",
            db_path.display()
        )));
    }
    let conn = open_ro(&db_path)?;

    let assets_total = query_count(&conn, "SELECT COUNT(*) FROM assets")?;
    let assets_by_kind = query_assets_by_kind(&conn)?;
    let stages = query_stages(&conn, assets_total)?;
    let coverage = query_coverage(&conn, assets_total)?;
    let vectors = query_vectors(&conn)?;
    let provenance_modes = count_provenance_modes(&baseline);
    let labels_path = set.join("labels.jsonl");
    let label_audit = if labels_path.is_file() {
        audit_labels(&load_labels(&labels_path)?)
    } else {
        EvalLabelAudit::default()
    };
    let (require_real, fail_on_deterministic, problems, warnings) =
        evaluate_strictness(args, &baseline, &label_audit);

    let report = EvalAuditReport {
        set: set.display().to_string(),
        split: split.to_owned(),
        baseline_path: baseline_path.display().to_string(),
        library_db: db_path.display().to_string(),
        assets_total,
        assets_by_kind,
        stages,
        coverage,
        vectors,
        provenance: baseline.provenance,
        provenance_modes,
        labels: label_audit,
        temporal_labels: baseline.temporal_label_audit,
        strict: EvalAuditStrict {
            require_real,
            fail_on_deterministic,
            ok: problems.is_empty(),
            problems,
            warnings,
        },
    };
    if !report.strict.ok {
        return Err(invalid(format!(
            "eval audit falhou: {}",
            report.strict.problems.join("; ")
        )));
    }
    Ok(report)
}

fn invalid(message: impl Into<String>) -> UvError {
    UvError::InvalidInput(message.into())
}

/// Effective strictness: strict is the default, `--allow-deterministic` is the escape hatch.
fn evaluate_strictness(
    args: &EvalAuditArgs,
    baseline: &EvalBaseline,
    label_audit: &EvalLabelAudit,
) -> (bool, bool, Vec<String>, Vec<String>) {
    let require_real = args.require_real || !args.allow_deterministic;
    let fail_on_deterministic = args.fail_on_deterministic && !args.allow_deterministic;
    let mut problems = Vec::new();
    let mut warnings = Vec::new();

    if require_real {
        for key in REQUIRED_SESSION_ROLES {
            match baseline.provenance.get(key) {
                None => problems.push(format!(
                    "papel `{key}` ausente na proveniência do baseline: rode `uv-cli eval run --set {} --split {} --require-real`",
                    args.set.display(),
                    baseline.split
                )),
                Some(entry) if entry.mode != "onnx" || entry.compact => problems.push(format!(
                    "papel `{key}` não é ONNX real (mode={}, compact={}): rode `uv-cli eval run --require-real`",
                    entry.mode, entry.compact
                )),
                Some(_) => {}
            }
        }
        for key in REQUIRED_INDEX_SPACES {
            if !baseline.provenance.contains_key(key) {
                problems.push(format!(
                    "índice `{key}` ausente: a biblioteca do eval não tem vetores nesse espaço (rode `uv-cli eval run` de novo)"
                ));
            }
        }
    }

    // Missing text vectors are an M0 profile limitation (and G1/UV2-15 scope), not a fallback:
    // report them without failing G0.
    if !baseline.provenance.contains_key("index.text") {
        warnings.push(MISSING_TEXT_INDEX_WARNING.to_owned());
    }

    // A baseline measured with M0 does not describe production: warn, never fail.
    if baseline.profile == "m0" {
        warnings.push(M0_PROFILE_WARNING.to_owned());
    }

    // Baselines written before UV2-95 have ambiguous metrics (truncated recall, MRR@100 as "MRR").
    if baseline.summary.metrics_version < 2 {
        warnings.push(LEGACY_METRICS_WARNING.to_owned());
    }

    // UV2-97: a gate baseline needs human-reviewed qrels; AI prelabels are auxiliary.
    if args.fail_on_ai_labels && label_audit.total > 0 && !label_audit.human_reviewed {
        problems.push(format!(
            "qrels sem revisão humana completa (source={}, human={}, ai_prelabel={}, other={}); revise no app e rode eval freeze",
            label_audit.source, label_audit.human, label_audit.ai_prelabel, label_audit.other
        ));
    }
    if baseline.temporal.is_some() {
        match &baseline.temporal_label_audit {
            None => {
                let message = "baseline temporal sem metadados de proveniência dos momentos; rode eval run novamente".to_owned();
                if args.fail_on_ai_labels {
                    problems.push(message);
                } else {
                    warnings.push(message);
                }
            }
            Some(audit)
                if audit.total == 0 || !audit.human_reviewed || audit.reviewed != audit.total =>
            {
                let message = format!(
                    "qrels temporais sem proveniência humana e revisão completas (source={}, human={}, ai_prelabel={}, other={}, reviewed={}, total={})",
                    audit.source,
                    audit.human,
                    audit.ai_prelabel,
                    audit.other,
                    audit.reviewed,
                    audit.total
                );
                if args.fail_on_ai_labels {
                    problems.push(message);
                } else {
                    warnings.push(message);
                }
            }
            Some(_) => {}
        }
    }
    if label_audit.total > 0 && label_audit.reviewed < label_audit.total {
        warnings.push(format!(
            "{} de {} rótulos sem `reviewed_by`; registre a revisão humana no labels.jsonl",
            label_audit.total - label_audit.reviewed,
            label_audit.total
        ));
    }
    if label_audit.total > 0 && label_audit.adjudicated == 0 {
        warnings.push(
            "nenhuma adjudicação registrada em labels.jsonl; divergências precisam de `adjudicated_by`"
                .to_owned(),
        );
    }
    if label_audit.total > 0 && label_audit.with_guideline == 0 {
        warnings.push(
            "nenhum rótulo declara `guideline`; registre a versão das diretrizes de julgamento"
                .to_owned(),
        );
    }

    if fail_on_deterministic {
        for (key, entry) in &baseline.provenance {
            if entry.mode != "onnx" || entry.compact {
                problems.push(format!(
                    "`{key}` rodou em modo `{}` (compact={}): `--fail-on-deterministic` exige ONNX real; `--allow-deterministic` é só para CI",
                    entry.mode, entry.compact
                ));
            }
        }
    }

    (require_real, fail_on_deterministic, problems, warnings)
}

fn count_provenance_modes(baseline: &EvalBaseline) -> EvalAuditProvenanceModes {
    let mut modes = EvalAuditProvenanceModes::default();
    for entry in baseline.provenance.values() {
        if entry.mode == "deterministic" {
            modes.deterministic += 1;
        } else if entry.mode == "compact" || entry.compact {
            modes.compact += 1;
        } else if entry.mode == "onnx" {
            modes.onnx += 1;
        } else {
            modes.other += 1;
        }
    }
    modes
}

fn query_count(conn: &Connection, sql: &str) -> Result<usize, UvError> {
    let count: i64 = conn
        .query_row(sql, [], |row| row.get(0))
        .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
    Ok(count.max(0) as usize)
}

fn query_assets_by_kind(conn: &Connection) -> Result<BTreeMap<String, usize>, UvError> {
    let mut stmt = conn
        .prepare("SELECT kind, COUNT(*) FROM assets GROUP BY kind ORDER BY kind")
        .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
    let rows = stmt
        .query_map([], |row| {
            let kind: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            Ok((kind, count.max(0) as usize))
        })
        .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
    let mut by_kind = BTreeMap::new();
    for row in rows {
        let (kind, count) =
            row.map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
        by_kind.insert(kind, count);
    }
    Ok(by_kind)
}

fn query_stages(conn: &Connection, assets_total: usize) -> Result<Vec<EvalAuditStage>, UvError> {
    let mut stmt = conn
        .prepare(
            "SELECT stage, status, COUNT(*)
             FROM asset_stage_status
             GROUP BY stage, status
             ORDER BY stage ASC, status ASC",
        )
        .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
    let rows = stmt
        .query_map([], |row| {
            let stage: String = row.get(0)?;
            let status: String = row.get(1)?;
            let assets: i64 = row.get(2)?;
            Ok(EvalAuditStage {
                stage,
                status,
                assets: assets.max(0) as usize,
                percent: 0.0,
            })
        })
        .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
    let mut stages = Vec::new();
    for row in rows {
        let mut stage = row.map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
        stage.percent = percent_of(stage.assets, assets_total);
        stages.push(stage);
    }
    Ok(stages)
}

fn query_coverage(conn: &Connection, assets_total: usize) -> Result<EvalAuditCoverage, UvError> {
    let counts: (i64, i64, i64, i64, i64) = conn
        .query_row(
            "SELECT
               (SELECT COUNT(*) FROM assets
                 WHERE ai_caption IS NOT NULL AND TRIM(ai_caption) <> ''),
               (SELECT COUNT(DISTINCT asset_id) FROM asset_tags),
               (SELECT COUNT(DISTINCT asset_id) FROM ocr_blocks),
               (SELECT COUNT(DISTINCT asset_id) FROM transcript_segments),
               (SELECT COUNT(DISTINCT asset_id) FROM faces)",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
    let row = |value: i64| EvalAuditCoverageRow {
        assets: value.max(0) as usize,
        percent: percent_of(value.max(0) as usize, assets_total),
    };
    Ok(EvalAuditCoverage {
        caption: row(counts.0),
        tags: row(counts.1),
        ocr: row(counts.2),
        transcript: row(counts.3),
        faces: row(counts.4),
    })
}

fn query_vectors(conn: &Connection) -> Result<Vec<EvalAuditVectors>, UvError> {
    let mut vectors = Vec::with_capacity(SPACES.len());
    for space in SPACES {
        let rows = query_count(conn, &format!("SELECT COUNT(*) FROM vec_{space}"))?;
        let mut model_ids = BTreeSet::new();
        let mut dims = BTreeSet::new();
        let mut dominant: Option<(u32, i64)> = None;

        let mut stmt = conn
            .prepare(&format!(
                "SELECT m.model_id, m.dim, LENGTH(v.embedding), COUNT(*)
                 FROM vec_map m
                 JOIN vec_{space} v ON v.rowid = m.vec_rowid
                 WHERE m.space = ?1
                 GROUP BY m.model_id, m.dim, LENGTH(v.embedding)
                 ORDER BY COUNT(*) DESC, m.model_id ASC, m.dim ASC"
            ))
            .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
        let groups = stmt
            .query_map([space], |row| {
                let model_id: String = row.get(0)?;
                let dim: i64 = row.get(1)?;
                let bytes: i64 = row.get(2)?;
                Ok((model_id, dim, bytes))
            })
            .map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
        for group in groups {
            let (model_id, dim, bytes) =
                group.map_err(|error| UvError::Database(format!("eval audit: {error}")))?;
            if !model_id.is_empty() {
                model_ids.insert(model_id);
            }
            let Ok(dim) = u32::try_from(dim) else {
                continue;
            };
            dims.insert(dim);
            if dominant.is_none() {
                dominant = Some((dim, bytes));
            }
        }

        let dtype = if rows == 0 {
            "none".to_owned()
        } else {
            match dominant {
                Some((dim, bytes)) => index_dtype(Some(dim), bytes),
                None => "unknown".to_owned(),
            }
        };
        vectors.push(EvalAuditVectors {
            space: space.to_owned(),
            rows,
            model_ids: model_ids.into_iter().collect(),
            dims: dims.into_iter().collect(),
            dtype,
        });
    }
    Ok(vectors)
}

fn percent_of(count: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (count as f64) * 100.0 / (total as f64)
    }
}

/// Renders the audit as a human-readable table (PT-BR).
pub fn render_eval_audit_table(report: &EvalAuditReport) -> String {
    let mut out = String::new();
    let kinds = if report.assets_by_kind.is_empty() {
        "-".to_owned()
    } else {
        report
            .assets_by_kind
            .iter()
            .map(|(kind, count)| format!("{kind}={count}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(out, "eval audit [{}]  set={}", report.split, report.set);
    let _ = writeln!(out, "  baseline: {}", report.baseline_path);
    let _ = writeln!(out, "  library:  {}", report.library_db);
    let _ = writeln!(out, "  assets:   {} ({kinds})", report.assets_total);

    let _ = writeln!(out, "\nestágios (asset_stage_status)");
    let _ = writeln!(
        out,
        "  {:<16} {:<16} {:>6} {:>9}",
        "stage", "status", "assets", "% assets"
    );
    if report.stages.is_empty() {
        let _ = writeln!(out, "  (nenhum estágio registrado)");
    }
    for stage in &report.stages {
        let _ = writeln!(
            out,
            "  {:<16} {:<16} {:>6} {:>8.1}%",
            stage.stage, stage.status, stage.assets, stage.percent
        );
    }

    let _ = writeln!(out, "\ncobertura");
    let _ = writeln!(out, "  {:<12} {:>6} {:>9}", "sinal", "assets", "% assets");
    let coverage = [
        ("caption", &report.coverage.caption),
        ("tags", &report.coverage.tags),
        ("ocr", &report.coverage.ocr),
        ("transcript", &report.coverage.transcript),
        ("faces", &report.coverage.faces),
    ];
    for (signal, row) in coverage {
        let _ = writeln!(
            out,
            "  {:<12} {:>6} {:>8.1}%",
            signal, row.assets, row.percent
        );
    }

    let _ = writeln!(out, "\nrótulos");
    let labels = &report.labels;
    let _ = writeln!(
        out,
        "  total={} human={} ai_prelabel={} other={} reviewed={} adjudicated={} guideline={}",
        labels.total,
        labels.human,
        labels.ai_prelabel,
        labels.other,
        labels.reviewed,
        labels.adjudicated,
        labels.with_guideline
    );
    let _ = writeln!(
        out,
        "  source={} human_reviewed={}",
        labels.source, labels.human_reviewed
    );

    if let Some(temporal) = &report.temporal_labels {
        let _ = writeln!(
            out,
            "\nqrels temporais (baseline): total={} human={} ai_prelabel={} other={} reviewed={} source={} human_reviewed={}",
            temporal.total,
            temporal.human,
            temporal.ai_prelabel,
            temporal.other,
            temporal.reviewed,
            temporal.source,
            temporal.human_reviewed
        );
    }

    let _ = writeln!(out, "\nvetores");
    let _ = writeln!(
        out,
        "  {:<8} {:>6}  {:<28} {:<10} dtype",
        "espaço", "linhas", "model_id", "dims"
    );
    for vector in &report.vectors {
        let models = if vector.model_ids.is_empty() {
            "-".to_owned()
        } else {
            vector.model_ids.join(",")
        };
        let dims = if vector.dims.is_empty() {
            "-".to_owned()
        } else {
            vector
                .dims
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        let _ = writeln!(
            out,
            "  {:<8} {:>6}  {:<28} {:<10} {}",
            vector.space, vector.rows, models, dims, vector.dtype
        );
    }

    let _ = writeln!(out, "\nproveniência (baseline)");
    let _ = writeln!(
        out,
        "  {:<14} {:<40} {:<12} {:<8} {:<14} {:<8} dim",
        "papel", "model_id", "provider", "dtype", "mode", "compact"
    );
    if report.provenance.is_empty() {
        let _ = writeln!(out, "  (baseline sem proveniência: gere com UV2-01)");
    }
    for (key, entry) in &report.provenance {
        let dim = entry
            .dim
            .map(|dim| dim.to_string())
            .unwrap_or_else(|| "-".to_owned());
        let _ = writeln!(
            out,
            "  {:<14} {:<40} {:<12} {:<8} {:<14} {:<8} {}",
            key, entry.model_id, entry.provider, entry.dtype, entry.mode, entry.compact, dim
        );
    }
    let modes = &report.provenance_modes;
    let _ = writeln!(
        out,
        "  modes: onnx={} deterministic={} compact={} other={}",
        modes.onnx, modes.deterministic, modes.compact, modes.other
    );

    let _ = writeln!(
        out,
        "\nstrict: require_real={} fail_on_deterministic={} -> {}",
        report.strict.require_real,
        report.strict.fail_on_deterministic,
        if report.strict.ok { "OK" } else { "FAIL" }
    );
    for problem in &report.strict.problems {
        let _ = writeln!(out, "  - {problem}");
    }
    if !report.strict.warnings.is_empty() {
        let _ = writeln!(out, "warnings:");
        for warning in &report.strict.warnings {
            let _ = writeln!(out, "  - {warning}");
        }
    }
    out
}
