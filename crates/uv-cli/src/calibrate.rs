//! F6.14: RRF weight and diversity calibration harness over a frozen evaluation set.
//!
//! The harness only measures. It never invents labels, never promotes `labels.draft.jsonl` on its
//! own and never presents AI prelabels as human review: a set without `frozen.json` is refused, and
//! a set whose `labels.jsonl` still contains `source = "ai_prelabel"` needs an explicit
//! `--allow-prelabels` (the report is then marked `prelabels`).
//!
//! A real calibration therefore waits for the user's frozen, human-reviewed set built with
//! `uv-cli eval build/freeze` and the app's “Revisão de avaliação” (F3.12).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uv_core::{CancelToken, SearchMode, UvError};
use uv_index::{RrfConfig, SearchDiversityConfig};

use crate::cli::{CliSearchMode, EvalCalibrateArgs};
use crate::commands::load_asset_rel_map_canonical;
use crate::eval_set::{
    EvalQuery, EvalRoleProvenance, EvalSetQueryResult, EvalSetSummary, collect_model_ids,
    collect_provenance, collect_ranked_queries, ingest_profile_for_eval, load_labels,
    load_manifest, load_queries, prepare_eval_library, score_ranked_queries, validate_set,
    verify_frozen_if_present,
};
use crate::report::write_json_pretty;

const CALIBRATION_VERSION: u32 = 1;

/// Channels swept one at a time by the default grid. `audio` stays at its default.
const CALIBRATION_CHANNELS: [&str; 7] =
    ["visual", "text", "fts", "caption", "ocr", "speech", "face"];

/// One candidate configuration and the metrics it produced.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationRun {
    /// Stable, deterministic identifier (`baseline`, `w.visual=0.6`, `d.phash<=4,lambda=0.9`, ...).
    pub id: String,
    /// Human-readable description of what changed relative to the defaults.
    pub label: String,
    pub rrf: RrfConfig,
    pub diversity: SearchDiversityConfig,
    pub summary: EvalSetSummary,
    /// Per-query results are kept for the baseline and the best run; other runs omit them to keep
    /// the report readable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_query: Vec<EvalSetQueryResult>,
}

/// `eval calibrate` report: provenance, the full sweep and the deterministic winner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub version: u32,
    pub set: String,
    pub split: String,
    pub mode: String,
    /// Ingest profile used to rebuild the eval library (`full`/`m0`; empty in old reports).
    #[serde(default)]
    pub profile: String,
    pub frozen: bool,
    pub set_sha256: Option<String>,
    /// `human` when no label is an AI prelabel; `prelabels` when `--allow-prelabels` was used.
    pub label_source: String,
    pub human_reviewed: bool,
    pub prelabel_count: usize,
    pub created_at_ms: i64,
    pub library_db: String,
    pub model_ids: BTreeMap<String, String>,
    /// Model/provider/dtype/mode actually committed for every search role and index space.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provenance: BTreeMap<String, EvalRoleProvenance>,
    pub queries_evaluated: usize,
    pub positive_queries: usize,
    pub negative_queries: usize,
    pub baseline_id: String,
    pub best_id: Option<String>,
    pub runs: Vec<CalibrationRun>,
    pub notes: Vec<String>,
    pub report_path: String,
    pub table_path: String,
}

/// One point of the sweep, before any query is executed.
#[derive(Clone, Debug, PartialEq)]
struct CalibrationGridEntry {
    id: String,
    label: String,
    rrf: RrfConfig,
    diversity: SearchDiversityConfig,
}

/// Runs the sweep and writes `<out>` (JSON) plus a sibling Markdown table.
pub fn run_eval_calibrate(args: &EvalCalibrateArgs) -> Result<CalibrationReport, UvError> {
    let set = &args.set;
    let manifest = load_manifest(set)?;
    let queries = load_queries(&set.join("queries.jsonl"))?;
    if !set.join("labels.jsonl").is_file() && set.join("labels.draft.jsonl").is_file() {
        return Err(invalid(
            "labels.jsonl ausente: labels.draft.jsonl contém apenas pré-rótulos de IA; \
             revise no app (F3.12) e rode eval freeze (ou, conscientemente, \
             eval freeze --accept-prelabels e eval calibrate --allow-prelabels)",
        ));
    }
    let labels = load_labels(&set.join("labels.jsonl"))?;
    if labels.is_empty() {
        return Err(invalid(
            "labels.jsonl está vazio: eval calibrate não inventa métricas; rotule as consultas \
             (0–3) no app (F3.12) e rode eval freeze (ou, conscientemente, \
             eval freeze --accept-prelabels e eval calibrate --allow-prelabels)",
        ));
    }
    validate_set(&manifest, &queries, &labels)?;

    let prelabel_count = labels
        .iter()
        .filter(|label| label.source == "ai_prelabel")
        .count();
    if prelabel_count > 0 && !args.allow_prelabels {
        return Err(invalid(format!(
            "{} rótulo(s) de pré-IA (source=\"ai_prelabel\") em labels.jsonl: \
             revise no app (F3.12) ou use --allow-prelabels; o relatório será marcado como \
             prelabels, não revisão humana",
            prelabel_count
        )));
    }
    let human_reviewed = prelabel_count == 0;
    let label_source = if human_reviewed { "human" } else { "prelabels" };

    if !set.join("frozen.json").is_file() {
        return Err(invalid(format!(
            "frozen.json ausente em {}: eval calibrate só mede conjuntos congelados \
             (rode eval freeze)",
            set.display()
        )));
    }
    let (frozen, set_sha256) = verify_frozen_if_present(set)?;
    if !frozen {
        return Err(invalid(
            "conjunto não congelado: rode eval freeze antes de calibrar",
        ));
    }

    let split = args.split.as_str();
    let split_queries: Vec<&EvalQuery> = queries
        .iter()
        .filter(|query| query.split == split)
        .collect();
    if split_queries.is_empty() {
        return Err(invalid(format!("nenhuma consulta no split '{split}'")));
    }
    if !split_queries.iter().any(|query| !query.negative) {
        return Err(invalid(format!(
            "split '{split}' não tem consulta positiva: nada para medir"
        )));
    }

    let grid = build_calibration_grid(
        &args.weight_values,
        &args.diversity_phash,
        &args.mmr_lambdas,
    )?;

    // Strict by default (G0); `--allow-deterministic` is the only explicit escape hatch.
    let require_real = args.require_real || !args.allow_deterministic;
    let prepared = prepare_eval_library(
        set,
        &format!("calibrate-{split}"),
        require_real,
        ingest_profile_for_eval(args.profile),
    )?;
    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    // UV2-02: sweep on the same runtime used by `eval run`; a missing model fails here.
    let mut runtime = prepared.open_runtime(mode, require_real)?;
    let rel_map = load_asset_rel_map_canonical(runtime.index())?;
    let cancel = CancelToken::new();

    let mut runs = Vec::with_capacity(grid.len());
    for entry in &grid {
        runtime.orchestrator_mut().set_rrf_config(entry.rrf.clone());
        runtime
            .orchestrator_mut()
            .set_diversity_config(entry.diversity);
        let ranked_queries = collect_ranked_queries(
            runtime.orchestrator(),
            &split_queries,
            &rel_map,
            mode,
            &cancel,
        )?;
        let (summary, per_query) = score_ranked_queries(&ranked_queries, &labels);
        runs.push(CalibrationRun {
            id: entry.id.clone(),
            label: entry.label.clone(),
            rrf: entry.rrf.clone(),
            diversity: entry.diversity,
            summary,
            per_query,
        });
    }

    let baseline_id = "baseline".to_owned();
    let best_id = runs
        .iter()
        .min_by(|left, right| {
            right
                .summary
                .ndcg_at_10
                .total_cmp(&left.summary.ndcg_at_10)
                .then_with(|| right.summary.mrr_at_10.total_cmp(&left.summary.mrr_at_10))
                .then_with(|| {
                    right
                        .summary
                        .recall_at_10
                        .total_cmp(&left.summary.recall_at_10)
                })
                .then_with(|| left.id.cmp(&right.id))
        })
        .map(|run| run.id.clone());

    // Keep per-query detail only where it is useful; the summary carries every run.
    for run in &mut runs {
        if run.id != baseline_id && Some(&run.id) != best_id.as_ref() {
            run.per_query.clear();
        }
    }

    let baseline_summary = runs
        .iter()
        .find(|run| run.id == baseline_id)
        .map(|run| &run.summary);
    let queries_evaluated = baseline_summary
        .map(|summary| summary.queries_evaluated)
        .unwrap_or(split_queries.len());
    let positive_queries = baseline_summary
        .map(|summary| summary.positive_queries)
        .unwrap_or(0);
    let negative_queries = baseline_summary
        .map(|summary| summary.negative_queries)
        .unwrap_or(0);

    let table_path = table_path_for(&args.out);
    let mut notes = vec![
        "Métricas calculadas apenas sobre os rótulos fornecidos; o harness não inventa rótulos."
            .to_owned(),
        "Calibração real exige conjunto congelado e revisão humana (F3.12); confirme o melhor \
         candidato no split test antes de mudar defaults."
            .to_owned(),
        "`eval run` continua sendo a linha de base de release; este sweep só ranqueia candidatos."
            .to_owned(),
    ];
    if !human_reviewed {
        notes.push(format!(
            "ATENÇÃO: {prelabel_count} rótulo(s) são pré-rótulos de IA \
             (source=\"ai_prelabel\"); relatório marcado como prelabels, não revisão humana."
        ));
    }

    let report = CalibrationReport {
        version: CALIBRATION_VERSION,
        set: set.display().to_string(),
        split: split.to_owned(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        profile: args.profile.as_str().to_owned(),
        frozen,
        set_sha256,
        label_source: label_source.to_owned(),
        human_reviewed,
        prelabel_count,
        created_at_ms: uv_db::now_unix_ms(),
        library_db: prepared.db_path.display().to_string(),
        model_ids: collect_model_ids(runtime.index(), args.mode),
        provenance: collect_provenance(&runtime),
        queries_evaluated,
        positive_queries,
        negative_queries,
        baseline_id,
        best_id,
        runs,
        notes,
        report_path: args.out.display().to_string(),
        table_path: table_path.display().to_string(),
    };
    write_json_pretty(&args.out, &report)?;
    fs::write(&table_path, render_calibration_table(&report))?;
    Ok(report)
}

/// Renders the sweep as a Markdown table (also written next to the JSON report).
pub fn render_calibration_table(report: &CalibrationReport) -> String {
    let mut out = String::new();
    out.push_str("# Calibração F6.14 — RRF e diversidade\n\n");
    out.push_str(&format!("- conjunto: `{}`\n", report.set));
    out.push_str(&format!(
        "- split: `{}` · modo: `{}` · perfil: `{}` · congelado: `{}`\n",
        report.split, report.mode, report.profile, report.frozen
    ));
    out.push_str(&format!(
        "- rótulos: `{}` ({} consultas: {} positivas, {} negativas)\n",
        report.label_source,
        report.queries_evaluated,
        report.positive_queries,
        report.negative_queries
    ));
    if let Some(sha256) = &report.set_sha256 {
        out.push_str(&format!("- sha256: `{sha256}`\n"));
    }
    out.push('\n');
    if !report.human_reviewed {
        out.push_str(
            "> **ATENÇÃO:** relatório sobre pré-rótulos de IA; não é calibração humana.\n\n",
        );
    }
    out.push_str(
        "| config | visual | text | fts | caption | ocr | speech | face | pHash<= | MMR λ | Recall@10 | Rnorm@10 | MRR@10 | nDCG@10 | cand@100 | p50 ms |\n",
    );
    out.push_str(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for run in &report.runs {
        let marker = if run.id == report.baseline_id {
            " (baseline)"
        } else if report.best_id.as_deref() == Some(run.id.as_str()) {
            " (best)"
        } else {
            ""
        };
        out.push_str(&format!(
            "| `{}{}` | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {} | {:.2} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.2} |\n",
            run.id,
            marker,
            run.rrf.visual_weight,
            run.rrf.text_weight,
            run.rrf.fts_weight,
            run.rrf.caption_weight,
            run.rrf.ocr_weight,
            run.rrf.speech_weight,
            run.rrf.face_weight,
            if run.diversity.enabled {
                run.diversity.phash_max_distance.to_string()
            } else {
                "off".to_owned()
            },
            run.diversity.mmr_lambda,
            run.summary.recall_at_10,
            run.summary.recall_normalized_at_10,
            run.summary.mrr_at_10,
            run.summary.ndcg_at_10,
            run.summary.candidate_recall_at_100,
            run.summary.latency.p50_ms,
        ));
    }
    out.push('\n');
    if let Some(best_id) = &report.best_id
        && let Some(best) = report.runs.iter().find(|run| &run.id == best_id)
    {
        out.push_str(&format!(
            "Melhor candidato: `{}` (nDCG@10={:.4}, MRR@10={:.4}, Recall@10={:.4}).\n",
            best.id, best.summary.ndcg_at_10, best.summary.mrr_at_10, best.summary.recall_at_10
        ));
    }
    out.push_str(
        "\nPesos/limiares são candidatos, não defaults calibrados: confirme no split `test` antes \
         de alterar o código.\n",
    );
    out
}

fn build_calibration_grid(
    weight_values: &[f32],
    diversity_phash: &[u32],
    mmr_lambdas: &[f32],
) -> Result<Vec<CalibrationGridEntry>, UvError> {
    for value in weight_values {
        if !value.is_finite() || *value <= 0.0 {
            return Err(invalid(format!(
                "peso inválido ({value}): use um número finito > 0"
            )));
        }
    }
    for lambda in mmr_lambdas {
        if !lambda.is_finite() || !(0.0..=1.0).contains(lambda) {
            return Err(invalid(format!(
                "lambda inválido ({lambda}): use um valor em 0.0..=1.0"
            )));
        }
    }
    for threshold in diversity_phash {
        if *threshold > 64 {
            return Err(invalid(format!(
                "limiar de pHash inválido ({threshold}): use 0..=64"
            )));
        }
    }

    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |id: String, label: String, rrf: RrfConfig, diversity: SearchDiversityConfig| {
        let key = format!("{rrf:?}|{diversity:?}");
        if seen.insert(key) {
            out.push(CalibrationGridEntry {
                id,
                label,
                rrf,
                diversity,
            });
        }
    };

    push(
        "baseline".to_owned(),
        "defaults".to_owned(),
        RrfConfig::default(),
        SearchDiversityConfig::default(),
    );

    for channel in CALIBRATION_CHANNELS {
        for &value in weight_values {
            let mut rrf = RrfConfig::default();
            set_channel_weight(&mut rrf, channel, value);
            push(
                format!("w.{channel}={value}"),
                format!("{channel} weight={value}"),
                rrf,
                SearchDiversityConfig::default(),
            );
        }
    }

    for &threshold in diversity_phash {
        if threshold == 0 {
            push(
                "diversity=off".to_owned(),
                "diversity off".to_owned(),
                RrfConfig::default(),
                SearchDiversityConfig {
                    enabled: false,
                    phash_max_distance: 0,
                    mmr_lambda: 1.0,
                },
            );
            continue;
        }
        for &lambda in mmr_lambdas {
            push(
                format!("d.phash<={threshold},lambda={lambda}"),
                format!("pHash<={threshold}, MMR lambda={lambda}"),
                RrfConfig::default(),
                SearchDiversityConfig {
                    enabled: true,
                    phash_max_distance: threshold,
                    mmr_lambda: lambda,
                },
            );
        }
    }

    Ok(out)
}

fn table_path_for(out: &Path) -> PathBuf {
    let mut table = out.with_extension("md");
    if table == out {
        // `--out report.md` must not make the Markdown table overwrite the JSON report.
        table = out.with_extension("table.md");
    }
    table
}

fn set_channel_weight(config: &mut RrfConfig, channel: &str, value: f32) {
    match channel {
        "visual" => config.visual_weight = value,
        "text" => config.text_weight = value,
        "fts" => config.fts_weight = value,
        "caption" => config.caption_weight = value,
        "ocr" => config.ocr_weight = value,
        "speech" => config.speech_weight = value,
        "face" => config.face_weight = value,
        _ => {}
    }
}

fn invalid(message: impl Into<String>) -> UvError {
    UvError::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_is_deterministic_unique_and_deduplicated() {
        let first = build_calibration_grid(&[0.6, 1.0, 1.4], &[0, 4, 6], &[0.9, 1.0]).unwrap();
        let second = build_calibration_grid(&[0.6, 1.0, 1.4], &[0, 4, 6], &[0.9, 1.0]).unwrap();
        assert_eq!(first, second);
        assert_eq!(first[0].id, "baseline");

        let ids: HashSet<&str> = first.iter().map(|entry| entry.id.as_str()).collect();
        assert_eq!(ids.len(), first.len(), "ids do grid devem ser únicos");

        // The default visual weight is 1.0 and the default diversity is pHash<=4/lambda=0.9,
        // so those grid points collapse into the baseline instead of running twice.
        assert!(!ids.contains("w.visual=1"));
        assert!(!ids.contains("d.phash<=4,lambda=0.9"));
        assert!(ids.contains("w.visual=0.6"));
        assert!(ids.contains("d.phash<=6,lambda=0.9"));
        assert!(ids.contains("diversity=off"));
    }

    #[test]
    fn grid_rejects_invalid_values() {
        let baseline_only = build_calibration_grid(&[], &[], &[]).unwrap();
        assert_eq!(baseline_only.len(), 1);
        assert_eq!(baseline_only[0].id, "baseline");
        assert!(build_calibration_grid(&[0.0], &[0], &[1.0]).is_err());
        assert!(build_calibration_grid(&[1.0], &[0], &[1.5]).is_err());
        assert!(build_calibration_grid(&[1.0], &[65], &[1.0]).is_err());
    }

    #[test]
    fn table_path_never_overwrites_the_json_report() {
        assert_eq!(
            table_path_for(Path::new("calibration.json")),
            PathBuf::from("calibration.md")
        );
        assert_eq!(
            table_path_for(Path::new("calibration")),
            PathBuf::from("calibration.md")
        );
        assert_eq!(
            table_path_for(Path::new("report.md")),
            PathBuf::from("report.table.md")
        );
    }

    #[test]
    fn cli_defaults_parse_into_the_documented_grid() {
        use clap::Parser;

        let cli = crate::cli::Cli::parse_from([
            "uv-cli",
            "eval",
            "calibrate",
            "--set",
            "set",
            "--out",
            "out.json",
        ]);
        match cli.command {
            crate::cli::Command::Eval {
                action: Some(crate::cli::EvalCommand::Calibrate(args)),
                ..
            } => {
                assert_eq!(args.weight_values, vec![0.6, 1.0, 1.4]);
                assert_eq!(args.diversity_phash, vec![0, 4, 6]);
                assert_eq!(args.mmr_lambdas, vec![0.9, 1.0]);
                assert_eq!(args.split, crate::cli::EvalSplit::Dev);
                assert!(!args.allow_prelabels);
                assert!(!args.require_real);
                assert!(!args.allow_deterministic);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn eval_flags_default_to_strict_and_are_mutually_exclusive() {
        use clap::Parser;

        let default =
            crate::cli::Cli::try_parse_from(["uv-cli", "eval", "run", "--set", "set"]).unwrap();
        match default.command {
            crate::cli::Command::Eval {
                action: Some(crate::cli::EvalCommand::Run(args)),
                ..
            } => {
                assert!(!args.require_real, "strict is the default, not an opt-in");
                assert!(!args.allow_deterministic);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let explicit = crate::cli::Cli::try_parse_from([
            "uv-cli",
            "eval",
            "run",
            "--set",
            "set",
            "--require-real",
        ]);
        assert!(
            explicit.is_ok(),
            "--require-real must parse for the G0 command"
        );

        let conflict = crate::cli::Cli::try_parse_from([
            "uv-cli",
            "eval",
            "run",
            "--set",
            "set",
            "--require-real",
            "--allow-deterministic",
        ]);
        assert!(
            conflict.is_err(),
            "--require-real and --allow-deterministic must conflict"
        );
    }
}
