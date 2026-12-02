//! Real, frozen evaluation sets (F3.1): `build`, `freeze` and `run`.
//!
//! The set is derived exclusively from the user's library: media is copied under
//! neutral names (`m0001.jpg`), query suggestions come from captions/tags that
//! already exist in the database (never invented), and AI prelabels are marked
//! `source = "ai_prelabel"` for the human review queue in the app (F3.12).
//!
//! `freeze` hashes `media/**` plus `queries.jsonl`/`labels.jsonl`; `run` ingests a
//! throwaway copy of the set and records a baseline without touching the original
//! library.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rusqlite::OptionalExtension;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uv_core::{
    AssetFilter, AssetId, CancelToken, SearchMode, SearchRequest, SearchToken, UvError, model_ids,
};
use uv_index::SqliteVecIndex;
use uv_ingest::IngestProfile;
use uv_ml::{ExecutionProviderKind, ModelLoadPolicy, ModelManagerConfig, OrtModelManager};
use uv_search::{SearchOrchestrator, SearchRuntime, SearchTrace, provenance_key_for_role};

use crate::cli::{
    CliSearchMode, EvalBuildArgs, EvalExplainArgs, EvalFreezeArgs, EvalProfile, EvalRunArgs,
};
use crate::commands::{ingest_directory_into_library_with_manager, load_asset_rel_map_canonical};
use crate::fixtures::resolve_library_paths;
use crate::import_json::load_catalog;
use crate::metrics::LatencySummary;
use crate::report::write_json_pretty;

const EVAL_SET_VERSION: u32 = 1;
const SPLIT_TEST_MODULO: u64 = 5;

/// `manifest.json`: provenance and metadata of every media file in the set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalManifest {
    pub version: u32,
    pub created_at_ms: i64,
    pub seed: u64,
    pub source_library: String,
    pub count: usize,
    pub entries: Vec<EvalManifestEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalManifestEntry {
    /// Neutral file name inside `media/` (never contains query terms).
    pub neutral: String,
    /// Original path relative to the source volume (provenance only).
    pub rel_path: String,
    pub kind: String,
    pub captured_at: Option<i64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<i64>,
    pub sha256: String,
}

/// One line of `queries.draft.jsonl`: suggestion plus AI prelabels for review.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalQueryDraft {
    pub id: String,
    pub query: String,
    pub lang: String,
    pub split: String,
    #[serde(default)]
    pub negative: bool,
    /// Paraphrase/near-duplicate group; all queries in a group must share one split (UV2-98).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group_id: String,
    /// `ai_prelabel` (real caption/tag evidence) or `negative_slot`.
    #[serde(default)]
    pub source: String,
    /// Neutral media -> grade (0..=3) prefilled only from real caption/tag evidence.
    #[serde(default)]
    pub relevance: BTreeMap<String, u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggested_from: Vec<String>,
}

/// One line of `queries.jsonl`: the reviewed query list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalQuery {
    pub id: String,
    pub query: String,
    #[serde(default = "default_lang")]
    pub lang: String,
    #[serde(default = "default_split")]
    pub split: String,
    #[serde(default)]
    pub negative: bool,
    /// `absence`, `negation`, `hard_negative` or empty (unclassified) for negative queries.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub negative_kind: String,
    /// Paraphrase/near-duplicate group; all queries in a group must share one split (UV2-98).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group_id: String,
}

/// One line of `labels.jsonl`: graded relevance (0..=3) of a media for a query.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalLabel {
    pub query_id: String,
    pub media: String,
    pub grade: u8,
    #[serde(default)]
    pub source: String,
    /// Who produced the label (`human`, `ai_prelabel`, ...).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub annotator: String,
    /// Human who reviewed the label; empty means unreviewed.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reviewed_by: String,
    /// Human who adjudicated a disagreement; empty when there was none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub adjudicated_by: String,
    /// Guideline/version used for the judgment.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub guideline: String,
}

/// One temporal judgment from the optional `moments.jsonl` sidecar.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct EvalMoment {
    pub query_id: String,
    pub media: String,
    pub grade: u8,
    pub start_ms: i64,
    pub end_ms: i64,
    #[serde(default)]
    pub anchor_ms: Option<i64>,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub annotator: String,
    #[serde(default)]
    pub reviewed_by: String,
    #[serde(default)]
    pub adjudicated_by: String,
    #[serde(default)]
    pub guideline: String,
}

/// Audit of the qrels used by a split (UV2-97).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalLabelAudit {
    pub total: usize,
    pub human: usize,
    pub ai_prelabel: usize,
    pub other: usize,
    /// Labels with a human reviewer (or source `human`).
    pub reviewed: usize,
    pub adjudicated: usize,
    /// Labels that declare the guideline used.
    pub with_guideline: usize,
    /// `human`, `prelabels`, `mixed` or `empty`.
    pub source: String,
    /// True only when every label is human-reviewed.
    pub human_reviewed: bool,
}

/// Audits only temporal judgments belonging to the evaluated split.
fn audit_temporal_labels(labels: &[EvalMoment], queries: &[&EvalQuery]) -> Option<EvalLabelAudit> {
    let selected: Vec<EvalLabel> = labels
        .iter()
        .filter(|label| queries.iter().any(|query| query.id == label.query_id))
        .map(|label| EvalLabel {
            query_id: label.query_id.clone(),
            media: label.media.clone(),
            grade: label.grade,
            source: label.source.clone(),
            annotator: label.annotator.clone(),
            reviewed_by: label.reviewed_by.clone(),
            adjudicated_by: label.adjudicated_by.clone(),
            guideline: label.guideline.clone(),
        })
        .collect();
    (!selected.is_empty()).then(|| audit_labels(&selected))
}

/// Classifies the qrels without inventing provenance.
pub fn audit_labels(labels: &[EvalLabel]) -> EvalLabelAudit {
    let total = labels.len();
    let human = labels
        .iter()
        .filter(|label| label.source == "human")
        .count();
    let ai_prelabel = labels
        .iter()
        .filter(|label| label.source == "ai_prelabel")
        .count();
    let other = total.saturating_sub(human + ai_prelabel);
    let reviewed = labels
        .iter()
        .filter(|label| label.source == "human" || !label.reviewed_by.is_empty())
        .count();
    let adjudicated = labels
        .iter()
        .filter(|label| !label.adjudicated_by.is_empty())
        .count();
    let with_guideline = labels
        .iter()
        .filter(|label| !label.guideline.is_empty())
        .count();
    let source = if total == 0 {
        "empty"
    } else if ai_prelabel == 0 && other == 0 {
        "human"
    } else if human == 0 && other == 0 {
        "prelabels"
    } else {
        "mixed"
    };
    EvalLabelAudit {
        total,
        human,
        ai_prelabel,
        other,
        reviewed,
        adjudicated,
        with_guideline,
        source: source.to_owned(),
        human_reviewed: total > 0 && ai_prelabel == 0 && other == 0,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenFile {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// `frozen.json`: content hash of the whole set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenSet {
    pub version: u32,
    pub frozen_at_ms: i64,
    pub set_sha256: String,
    pub manifest_sha256: String,
    pub media_count: usize,
    pub query_count: usize,
    pub label_count: usize,
    /// Qrels provenance frozen with the set (UV2-97); empty in old frozen files.
    #[serde(default)]
    pub label_audit: EvalLabelAudit,
    pub files: Vec<FrozenFile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalBuildOut {
    pub set: String,
    pub manifest: String,
    pub media: usize,
    pub queries: usize,
    pub negative_queries: usize,
    pub draft_queries: String,
    pub labels: String,
    pub labels_draft: String,
    pub readme: String,
    pub skipped_missing: usize,
    /// Exact duplicates replaced by their canonical before sampling (F6.22.1).
    #[serde(default)]
    pub duplicates_collapsed: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalFreezeOut {
    pub set: String,
    pub frozen_path: String,
    pub set_sha256: String,
    pub media_count: usize,
    pub query_count: usize,
    pub label_count: usize,
    pub label_audit: EvalLabelAudit,
    pub dev_queries: usize,
    pub test_queries: usize,
    pub already_frozen: bool,
}

/// One point of the risk–coverage curve for abstention (UV2-99).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalRiskCoveragePoint {
    /// Minimum top score required to answer.
    pub threshold: f64,
    /// Fraction of all queries that are answered at this threshold.
    pub coverage: f64,
    /// False-positive rate among answered negative queries.
    pub negative_fpr: f64,
    /// Success@10 among answered positive queries.
    pub positive_success: f64,
    pub answered: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalSetSummary {
    /// `2` marks the explicit metric definitions introduced by UV2-95. Older baselines default to 0.
    #[serde(default)]
    pub metrics_version: u32,
    pub queries_evaluated: usize,
    pub positive_queries: usize,
    pub negative_queries: usize,
    /// Negative queries that returned at least one moment in the top 10.
    pub negative_with_hits: usize,
    /// Conventional Recall@10: relevant hits in the top-10 / all judged relevant media.
    pub recall_at_10: f64,
    /// Old metric: relevant hits in the top-10 / `min(total_relevant, 10)`.
    #[serde(default)]
    pub recall_normalized_at_10: f64,
    /// 1.0 when at least one relevant media appears in the top-10, else 0.0.
    #[serde(default)]
    pub success_at_10: f64,
    /// Reciprocal rank of the first relevant media within the top-10.
    #[serde(default)]
    pub mrr_at_10: f64,
    /// Reciprocal rank of the first relevant media within the top-100.
    #[serde(default)]
    pub mrr_at_100: f64,
    pub ndcg_at_10: f64,
    /// Fraction of the top-10 results that have a qrel label (including grade 0).
    #[serde(default)]
    pub judged_at_10: f64,
    /// Fraction of negative queries that returned any top-10 result (before abstention).
    #[serde(default)]
    pub negative_false_positive_rate: f64,
    /// Count of negative queries by `negative_kind`.
    #[serde(default)]
    pub negative_kinds: BTreeMap<String, usize>,
    /// Risk–coverage curve over the observed top scores (UV2-99).
    #[serde(default)]
    pub risk_coverage: Vec<EvalRiskCoveragePoint>,
    /// Candidate recall at 100 for each retrieval stage (`channel_union`, `fused`, `rerank_input`,
    /// `post_rerank`, `aggregated`, `final`).
    #[serde(default)]
    pub stage_recall_at_100: BTreeMap<String, f64>,
    /// Retrieval coverage over the final ranked list (interim until UV2-96).
    ///
    /// Older baselines have no such field; `0.0` is never mistaken for a perfect score.
    #[serde(default)]
    pub candidate_recall_at_100: f64,
    pub judged_media: usize,
    pub latency: LatencySummary,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalSetQueryResult {
    pub id: String,
    pub query: String,
    pub lang: String,
    pub split: String,
    pub negative: bool,
    #[serde(default)]
    pub negative_kind: String,
    /// Score of the first returned moment (0 when no result).
    #[serde(default)]
    pub top_score: f64,
    pub recall_at_10: f64,
    #[serde(default)]
    pub recall_normalized_at_10: f64,
    #[serde(default)]
    pub success_at_10: f64,
    #[serde(default)]
    pub mrr_at_10: f64,
    #[serde(default)]
    pub mrr_at_100: f64,
    pub ndcg_at_10: f64,
    #[serde(default)]
    pub judged_at_10: f64,
    /// Candidate recall at 100 for each retrieval stage.
    #[serde(default)]
    pub stage_recall_at_100: BTreeMap<String, f64>,
    /// Retrieval coverage of this query's top-100 candidates (`0.0` for negatives).
    #[serde(default)]
    pub candidate_recall_at_100: f64,
    pub took_ms: f64,
    pub judged: usize,
    pub relevant: usize,
    pub returned_top10: Vec<String>,
}

/// One search role as the manager actually committed it.
///
/// `mode` is derived from the committed session, never from the requested preference:
/// `deterministic` (offline fallback), `compact` (UltraVision placeholder ONNX) or `onnx`
/// (real weights). Index entries use `provider = "index"` and describe the vectors stored in
/// `vec_map` instead of an ONNX session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalRoleProvenance {
    pub model_id: String,
    pub provider: String,
    pub dtype: String,
    /// `onnx`, `deterministic` or `compact`.
    pub mode: String,
    pub compact: bool,
    /// Logical vector dimension; only present for `index.*` entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dim: Option<u32>,
}

/// `baseline-<split>.json`: the recorded line of results for one split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalBaseline {
    pub version: u32,
    pub set: String,
    pub split: String,
    pub frozen: bool,
    pub set_sha256: Option<String>,
    pub created_at_ms: i64,
    pub library_db: String,
    pub mode: String,
    /// Ingest profile used to rebuild the eval library: `full`, `m0` or `unknown` (old baselines).
    #[serde(default = "default_eval_profile")]
    pub profile: String,
    /// Qrels provenance used by this baseline (UV2-97).
    #[serde(default)]
    pub label_audit: EvalLabelAudit,
    /// Compatibility map kept from v1; [`EvalBaseline::provenance`] carries the real evidence.
    pub model_ids: BTreeMap<String, String>,
    /// Model/provider/dtype/mode actually committed for every search role and index space.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provenance: BTreeMap<String, EvalRoleProvenance>,
    pub summary: EvalSetSummary,
    pub per_query: Vec<EvalSetQueryResult>,
    /// Temporal metrics are present only when the split has temporal judgments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal: Option<EvalTemporalReport>,
    /// Provenance of temporal judgments used for this split; absent in legacy baselines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_label_audit: Option<EvalLabelAudit>,
}

/// Temporal results for the evaluated split and each annotated class.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalTemporalReport {
    pub summary: EvalTemporalSummary,
    pub by_class: BTreeMap<String, EvalTemporalSummary>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalTemporalSummary {
    pub success_at_5: Option<f64>,
    pub interval_queries: usize,
    pub interval_successes: usize,
    pub anchor_queries: usize,
    pub anchor_matches: usize,
    pub anchor_without_match: usize,
    pub mean_anchor_error_ms: Option<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct EvalRankedMoment {
    media: Option<String>,
    start_ms: Option<i64>,
    end_ms: Option<i64>,
}

/// Canonical stage names for candidate recall instrumentation (UV2-96).
const STAGE_NAMES: [&str; 6] = [
    "channel_union",
    "fused",
    "rerank_input",
    "post_rerank",
    "aggregated",
    "final",
];

/// Stage-aware trace mapped to neutral media names for evaluation.
#[derive(Clone, Debug, Default)]
pub(crate) struct EvalTrace {
    pub channel_union: Vec<String>,
    pub fused: Vec<String>,
    pub rerank_input: Vec<String>,
    pub post_rerank: Vec<String>,
    pub aggregated: Vec<String>,
    pub final_results: Vec<String>,
}

impl EvalTrace {
    fn stage_lists(&self) -> [(&'static str, &[String]); 6] {
        [
            ("channel_union", &self.channel_union),
            ("fused", &self.fused),
            ("rerank_input", &self.rerank_input),
            ("post_rerank", &self.post_rerank),
            ("aggregated", &self.aggregated),
            ("final", &self.final_results),
        ]
    }
}

/// One query executed against a prepared evaluation library, with its ranked neutral media names.
#[derive(Clone, Debug)]
pub(crate) struct EvalRankedQuery {
    pub query: EvalQuery,
    pub ranked: Vec<String>,
    pub moments: Vec<EvalRankedMoment>,
    pub trace: EvalTrace,
    pub top_score: f64,
    pub took_ms: f64,
}

fn default_lang() -> String {
    "und".to_owned()
}

fn default_split() -> String {
    "dev".to_owned()
}

/// Profile recorded by baselines written before `--profile` existed.
fn default_eval_profile() -> String {
    "unknown".to_owned()
}

fn invalid(msg: impl Into<String>) -> UvError {
    UvError::InvalidInput(msg.into())
}

/// A media candidate read from the library database (or legacy JSON catalog).
#[derive(Clone, Debug)]
struct SourceAsset {
    id: i64,
    rel_path: String,
    abs_path: PathBuf,
    kind: String,
    captured_at: Option<i64>,
    width: Option<u32>,
    height: Option<u32>,
    duration_ms: Option<i64>,
    caption: Option<String>,
    tags: Vec<String>,
    /// Root canonical when this row is an exact duplicate (F6.22.1).
    canonical_id: Option<i64>,
}

#[derive(Clone, Debug)]
struct QueryCandidate {
    text: String,
    norm: String,
    source: &'static str,
    media: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug)]
struct SplitQuota {
    kind_rank: u8,
    year: i32,
    size: usize,
    quota: usize,
}

/// Builds a neutral, deterministic evaluation set from a library.
pub fn run_eval_build(args: &EvalBuildArgs) -> Result<EvalBuildOut, UvError> {
    let (source, skipped_missing) = load_library_source(&args.library, args.root.as_deref())?;
    let (source, duplicates_collapsed) = collapse_exact_duplicates(source);
    if duplicates_collapsed > 0 {
        eprintln!(
            "[uv-cli eval build] aviso: {duplicates_collapsed} duplicata(s) exata(s) substituída(s) pela canônica antes da amostragem"
        );
    }
    if source.is_empty() {
        return Err(invalid(format!(
            "nenhuma mídia pronta encontrada em {}",
            args.library.display()
        )));
    }
    let count = args.count.max(1);
    let selected = select_stratified(&source, count, args.seed);
    if selected.is_empty() {
        return Err(invalid("seleção determinística não retornou mídia"));
    }
    if skipped_missing > 0 {
        eprintln!(
            "[uv-cli eval build] aviso: {skipped_missing} mídia(s) do banco não foram encontradas no disco e ficaram fora do conjunto"
        );
    }
    if selected.len() < count {
        eprintln!(
            "[uv-cli eval build] aviso: pedido de {count} mídias, biblioteca só tem {} disponível(is)",
            selected.len()
        );
    }

    let manifest_path = args.out.join("manifest.json");
    if manifest_path.exists() && !args.force {
        return Err(invalid(format!(
            "conjunto já existe em {} (use --force para sobrescrever)",
            args.out.display()
        )));
    }
    let media_dir = args.out.join("media");
    if media_dir.exists() {
        fs::remove_dir_all(&media_dir)?;
    }
    fs::create_dir_all(&media_dir)?;
    // A rebuilt set must not inherit a stale freeze, review or baseline.
    for stale in ["queries.jsonl", "frozen.json"] {
        let _ = fs::remove_file(args.out.join(stale));
    }
    let run_dir = args.out.join(".eval");
    if run_dir.exists() {
        let _ = fs::remove_dir_all(&run_dir);
    }
    if let Ok(entries) = fs::read_dir(&args.out) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("baseline-") && name.ends_with(".json") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    let mut entries = Vec::with_capacity(selected.len());
    let mut neutral_by_id: HashMap<i64, String> = HashMap::new();
    for (index, asset) in selected.iter().enumerate() {
        let ext = Path::new(&asset.rel_path)
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase)
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "bin".to_owned());
        let neutral = format!("m{:04}.{ext}", index + 1);
        let destination = media_dir.join(&neutral);
        fs::copy(&asset.abs_path, &destination)?;
        let sha256 = sha256_file(&destination)?;
        neutral_by_id.insert(asset.id, neutral.clone());
        entries.push(EvalManifestEntry {
            neutral,
            rel_path: asset.rel_path.clone(),
            kind: asset.kind.clone(),
            captured_at: asset.captured_at,
            width: asset.width,
            height: asset.height,
            duration_ms: asset.duration_ms,
            sha256,
        });
    }

    let selected_with_neutral: Vec<(&SourceAsset, String)> = selected
        .iter()
        .filter_map(|asset| {
            neutral_by_id
                .get(&asset.id)
                .map(|neutral| (asset, neutral.clone()))
        })
        .collect();
    let drafts = suggest_queries(&selected_with_neutral, args.queries, args.seed);

    let manifest = EvalManifest {
        version: EVAL_SET_VERSION,
        created_at_ms: uv_db::now_unix_ms(),
        seed: args.seed,
        source_library: args.library.display().to_string(),
        count: entries.len(),
        entries,
    };
    write_json_pretty(&manifest_path, &manifest)?;

    let draft_queries = args.out.join("queries.draft.jsonl");
    write_jsonl(&draft_queries, &drafts)?;

    let labels_draft: Vec<EvalLabel> = drafts
        .iter()
        .filter(|draft| !draft.negative)
        .flat_map(|draft| {
            draft.relevance.iter().map(move |(media, grade)| EvalLabel {
                query_id: draft.id.clone(),
                media: media.clone(),
                grade: *grade,
                source: "ai_prelabel".to_owned(),
                ..EvalLabel::default()
            })
        })
        .collect();
    let labels_draft_path = args.out.join("labels.draft.jsonl");
    write_jsonl(&labels_draft_path, &labels_draft)?;

    let labels_path = args.out.join("labels.jsonl");
    fs::write(&labels_path, b"")?;

    let readme_path = args.out.join("README.md");
    fs::write(
        &readme_path,
        render_set_readme(&manifest, drafts.len(), &drafts),
    )?;

    Ok(EvalBuildOut {
        set: args.out.display().to_string(),
        manifest: manifest_path.display().to_string(),
        media: manifest.entries.len(),
        queries: drafts.len(),
        negative_queries: drafts.iter().filter(|draft| draft.negative).count(),
        draft_queries: draft_queries.display().to_string(),
        labels: labels_path.display().to_string(),
        labels_draft: labels_draft_path.display().to_string(),
        readme: readme_path.display().to_string(),
        skipped_missing,
        duplicates_collapsed,
        seed: args.seed,
    })
}

/// Freezes a set: validates the reviewed labels and hashes the whole content.
pub fn run_eval_freeze(args: &EvalFreezeArgs) -> Result<EvalFreezeOut, UvError> {
    let set = &args.set;
    let manifest = load_manifest(set)?;
    if args.accept_prelabels {
        promote_prelabels(set)?;
    }
    let queries = load_queries(&set.join("queries.jsonl"))?;
    let labels = load_labels(&set.join("labels.jsonl"))?;
    validate_set(&manifest, &queries, &labels)?;
    load_temporal_labels(&set.join("moments.jsonl"), &manifest, &queries)?;
    let label_audit = audit_labels(&labels);
    if !label_audit.human_reviewed {
        eprintln!(
            "[uv-cli eval freeze] aviso: qrels sem revisão humana completa ({}); o freeze registra a origem, mas não serve para gate G1/G2",
            label_audit.source
        );
    }
    if !labels.iter().any(|label| label.grade == 0) {
        eprintln!(
            "[uv-cli eval freeze] aviso: nenhuma relevância 0 em labels.jsonl; marque mídias não relevantes para não inflar o Recall"
        );
    }

    let files = compute_set_files(set)?;
    let set_sha256 = hash_file_list(&files);
    let frozen_path = set.join("frozen.json");
    let mut already_frozen = false;
    let frozen_at_ms = if frozen_path.is_file() {
        let previous = load_frozen(set)?;
        if previous.set_sha256 == set_sha256 {
            already_frozen = true;
            previous.frozen_at_ms
        } else if !args.force {
            return Err(invalid(format!(
                "conjunto mudou desde o freeze ({} -> {}); use --force para refreezar",
                previous.set_sha256, set_sha256
            )));
        } else {
            uv_db::now_unix_ms()
        }
    } else {
        uv_db::now_unix_ms()
    };

    let frozen = FrozenSet {
        version: EVAL_SET_VERSION,
        frozen_at_ms,
        set_sha256: set_sha256.clone(),
        manifest_sha256: sha256_file(&set.join("manifest.json"))?,
        media_count: manifest.entries.len(),
        query_count: queries.len(),
        label_count: labels.len(),
        label_audit: label_audit.clone(),
        files,
    };
    write_json_pretty(&frozen_path, &frozen)?;

    Ok(EvalFreezeOut {
        set: set.display().to_string(),
        frozen_path: frozen_path.display().to_string(),
        set_sha256,
        media_count: frozen.media_count,
        query_count: frozen.query_count,
        label_count: frozen.label_count,
        label_audit,
        dev_queries: queries.iter().filter(|query| query.split == "dev").count(),
        test_queries: queries.iter().filter(|query| query.split == "test").count(),
        already_frozen,
    })
}

/// Runs one split of a frozen set and writes `baseline-<split>.json`.
pub fn run_eval_set(args: &EvalRunArgs) -> Result<EvalBaseline, UvError> {
    let set = &args.set;
    let manifest = load_manifest(set)?;
    let queries = load_queries(&set.join("queries.jsonl"))?;
    let labels = load_labels(&set.join("labels.jsonl"))?;
    let label_audit = audit_labels(&labels);
    if !label_audit.human_reviewed {
        eprintln!(
            "[uv-cli eval run] aviso: qrels sem revisão humana completa ({}); baseline não serve para gate G1/G2",
            label_audit.source
        );
    }
    if labels.is_empty() {
        return Err(invalid(
            "labels.jsonl está vazio: eval run não inventa métricas; rotule as consultas (0–3) e rode eval freeze",
        ));
    }
    validate_set(&manifest, &queries, &labels)?;
    let temporal_labels = load_temporal_labels(&set.join("moments.jsonl"), &manifest, &queries)?;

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

    let (frozen, set_sha256) = verify_frozen_if_present(set)?;
    // Strict by default (G0); `--allow-deterministic` is the only explicit escape hatch.
    let require_real = args.require_real || !args.allow_deterministic;
    // Throwaway library, rebuilt on every run so the baseline never reuses stale vectors.
    let prepared = prepare_eval_library(
        set,
        split,
        require_real,
        ingest_profile_for_eval(args.profile),
    )?;
    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    // UV2-02: query with the same models that indexed the set, and fail before searching
    // when a required role is missing instead of silently using the deterministic fallback.
    let runtime = prepared.open_runtime(mode, require_real)?;
    let rel_map = load_asset_rel_map_canonical(runtime.index())?;

    // Roles used only during ingestion (vision) can be idle-evicted while the query loop runs, and
    // the reranker only commits after the first Deep query. Snapshot twice and merge so the
    // baseline records every role that actually ran (UV2-01/UV2-03).
    let mut provenance = collect_provenance(&runtime);
    let cancel = CancelToken::new();
    let ranked_queries = collect_ranked_queries(
        runtime.orchestrator(),
        &split_queries,
        &rel_map,
        mode,
        &cancel,
    )?;
    let (summary, per_query) = score_ranked_queries(&ranked_queries, &labels);
    let temporal_label_audit = audit_temporal_labels(&temporal_labels, &split_queries);
    let temporal = if temporal_label_audit.is_some() {
        let classes = crate::ablate::load_query_classes(&set.join("queries.jsonl"))?;
        Some(score_temporal(&ranked_queries, &temporal_labels, &classes))
    } else {
        None
    };
    merge_provenance(&mut provenance, collect_provenance(&runtime));

    let baseline = EvalBaseline {
        version: EVAL_SET_VERSION,
        set: set.display().to_string(),
        split: split.to_owned(),
        frozen,
        set_sha256,
        created_at_ms: uv_db::now_unix_ms(),
        library_db: prepared.db_path.display().to_string(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        profile: args.profile.as_str().to_owned(),
        label_audit: label_audit.clone(),
        model_ids: collect_model_ids(runtime.index(), args.mode),
        provenance,
        summary,
        per_query,
        temporal,
        temporal_label_audit,
    };
    write_json_pretty(&set.join(format!("baseline-{split}.json")), &baseline)?;
    Ok(baseline)
}

/// One query explained by `eval explain` (UV2-96).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalExplainQueryOut {
    pub id: String,
    pub query: String,
    pub negative: bool,
    pub relevant: usize,
    pub judged: usize,
    pub judged_at_10: f64,
    pub candidate_recall_at_100: f64,
    pub stage_recall_at_100: BTreeMap<String, f64>,
    pub final_top10: Vec<String>,
}

/// Output of `eval explain`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalExplainOut {
    pub set: String,
    pub split: String,
    pub mode: String,
    pub profile: String,
    pub queries: Vec<EvalExplainQueryOut>,
}

/// Runs a sample of queries and reports candidate recall at each retrieval stage.
pub fn run_eval_explain(args: &EvalExplainArgs) -> Result<EvalExplainOut, UvError> {
    let set = &args.set;
    let manifest = load_manifest(set)?;
    let queries = load_queries(&set.join("queries.jsonl"))?;
    let labels = load_labels(&set.join("labels.jsonl"))?;
    if labels.is_empty() {
        return Err(invalid(
            "labels.jsonl está vazio: eval explain não inventa métricas; rotule as consultas (0–3)",
        ));
    }
    validate_set(&manifest, &queries, &labels)?;

    let split = args.split.as_str();
    let split_queries: Vec<&EvalQuery> = queries
        .iter()
        .filter(|query| query.split == split)
        .collect();
    if split_queries.is_empty() {
        return Err(invalid(format!("nenhuma consulta no split '{split}'")));
    }

    let require_real = args.require_real || !args.allow_deterministic;
    let prepared = prepare_eval_library(
        set,
        &format!("explain-{split}"),
        require_real,
        ingest_profile_for_eval(args.profile),
    )?;
    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let runtime = prepared.open_runtime(mode, require_real)?;
    let rel_map = load_asset_rel_map_canonical(runtime.index())?;
    let cancel = CancelToken::new();
    let ranked_queries = collect_ranked_queries(
        runtime.orchestrator(),
        &split_queries,
        &rel_map,
        mode,
        &cancel,
    )?;
    let (_, per_query) = score_ranked_queries(&ranked_queries, &labels);

    let queries = per_query
        .into_iter()
        .take(args.limit.max(1))
        .map(|result| EvalExplainQueryOut {
            id: result.id,
            query: result.query,
            negative: result.negative,
            relevant: result.relevant,
            judged: result.judged,
            judged_at_10: result.judged_at_10,
            candidate_recall_at_100: result.candidate_recall_at_100,
            stage_recall_at_100: result.stage_recall_at_100,
            final_top10: result.returned_top10,
        })
        .collect();

    Ok(EvalExplainOut {
        set: set.display().to_string(),
        split: split.to_owned(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        profile: args.profile.as_str().to_owned(),
        queries,
    })
}

/// Throwaway eval library plus the strict manager shared by ingestion and querying.
///
/// UV2-02: indexing the set with one manager and searching with another was the root cause of
/// the invalid Recall@10 baseline, so both phases must reuse this exact [`OrtModelManager`].
pub(crate) struct PreparedEvalLibrary {
    pub db_path: PathBuf,
    pub manager: Arc<OrtModelManager>,
}

impl PreparedEvalLibrary {
    /// Opens the shared runtime over the freshly ingested library.
    ///
    /// `require_real` mirrors the ingestion policy: strict evaluation verifies the required
    /// roles on construction and fails before searching when any of them has no real session.
    pub(crate) fn open_runtime(
        &self,
        mode: SearchMode,
        require_real: bool,
    ) -> Result<SearchRuntime, UvError> {
        SearchRuntime::from_manager(&self.db_path, Arc::clone(&self.manager), mode, require_real)
    }
}

/// Builds the throwaway library used by `eval run` and `eval calibrate`.
///
/// `run_tag` names the directory under `.eval/`; it is deliberately outside the frozen file list
/// (`media/**`, `queries.jsonl`, `labels.jsonl`), so preparing a run never invalidates the freeze.
///
/// The library is ingested with `StrictManifest` when `require_real` is set: if the SigLIP 2
/// text/vision weights are missing, ingestion fails here instead of producing vectors in the
/// deterministic space. The same manager is reused by the query runtime.
///
/// `profile` is the pipeline profile under test: `IngestProfile::Full` matches production, while
/// `IngestProfile::M0Default` is the reduced smoke profile.
pub(crate) fn prepare_eval_library(
    set: &Path,
    run_tag: &str,
    require_real: bool,
    profile: IngestProfile,
) -> Result<PreparedEvalLibrary, UvError> {
    let media_dir = set.join("media");
    if !media_dir.is_dir() {
        return Err(invalid(format!(
            "media/ ausente em {}: rode eval build",
            set.display()
        )));
    }
    let run_root = set.join(".eval").join(run_tag);
    if run_root.exists() {
        fs::remove_dir_all(&run_root)?;
    }
    fs::create_dir_all(&run_root)?;
    let db_path = run_root.join("library.db");
    let cache_dir = run_root.join("cache");
    let load_policy = if require_real {
        ModelLoadPolicy::StrictManifest
    } else {
        ModelLoadPolicy::DeterministicFallback
    };
    let manager = Arc::new(OrtModelManager::from_default_models(ModelManagerConfig {
        load_policy,
        ..ModelManagerConfig::default()
    }));
    ingest_directory_into_library_with_manager(
        &db_path,
        &cache_dir,
        &media_dir,
        profile,
        Arc::clone(&manager),
    )?;
    Ok(PreparedEvalLibrary { db_path, manager })
}

/// Maps the CLI eval profile to the ingest pipeline profile.
pub(crate) fn ingest_profile_for_eval(profile: EvalProfile) -> IngestProfile {
    match profile {
        EvalProfile::M0 => IngestProfile::M0Default,
        EvalProfile::Full => IngestProfile::Full,
    }
}

/// Executes every query against `orchestrator` and returns the ranked neutral media names.
///
/// Shared by `eval run` and `eval calibrate` so both measure the exact same search path.
pub(crate) fn collect_ranked_queries(
    orchestrator: &SearchOrchestrator,
    queries: &[&EvalQuery],
    rel_map: &HashMap<AssetId, String>,
    mode: SearchMode,
    cancel: &CancelToken,
) -> Result<Vec<EvalRankedQuery>, UvError> {
    collect_ranked_queries_with_options(orchestrator, queries, rel_map, mode, true, false, cancel)
}

/// UV2-107 variant with explicit moment aggregation and optional effective-mode enforcement.
pub(crate) fn collect_ranked_queries_with_options(
    orchestrator: &SearchOrchestrator,
    queries: &[&EvalQuery],
    rel_map: &HashMap<AssetId, String>,
    mode: SearchMode,
    group_into_moments: bool,
    enforce_mode: bool,
    cancel: &CancelToken,
) -> Result<Vec<EvalRankedQuery>, UvError> {
    let mut ranked_queries = Vec::with_capacity(queries.len());
    for (position, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let out = orchestrator.search(
            &SearchRequest {
                query: query.query.clone(),
                mode,
                filters: AssetFilter::default(),
                // Top-100 candidates measure retrieval; recall/nDCG still truncate to top-10.
                limit: 100,
                group_into_moments,
            },
            SearchToken((position + 1) as u64),
            cancel,
            &mut |_| {},
        )?;
        if enforce_mode && out.effective_mode != mode {
            return Err(invalid(format!(
                "consulta {} pediu modo {:?}, mas o planner forçou {:?}; a ablação não mistura modos",
                query.id, mode, out.effective_mode
            )));
        }
        let took_ms = started.elapsed().as_secs_f64() * 1000.0;

        let mut ranked = Vec::new();
        let mut seen = HashSet::new();
        for moment in &out.moments {
            if let Some(rel_path) = rel_map.get(&moment.asset)
                && seen.insert(rel_path.clone())
            {
                ranked.push(rel_path.clone());
            }
        }
        ranked_queries.push(EvalRankedQuery {
            query: (*query).clone(),
            ranked,
            moments: out
                .moments
                .iter()
                .take(5)
                .map(|moment| EvalRankedMoment {
                    media: rel_map.get(&moment.asset).cloned(),
                    start_ms: moment.start_ms,
                    end_ms: moment.end_ms,
                })
                .collect(),
            trace: map_trace(out.trace, rel_map),
            top_score: out
                .moments
                .first()
                .map(|moment| f64::from(moment.score))
                .unwrap_or(0.0),
            took_ms,
        });
    }
    Ok(ranked_queries)
}

fn map_trace(trace: SearchTrace, rel_map: &HashMap<AssetId, String>) -> EvalTrace {
    fn map_ids(ids: Vec<AssetId>, rel_map: &HashMap<AssetId, String>) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut mapped = Vec::new();
        for id in ids {
            if let Some(path) = rel_map.get(&id)
                && seen.insert(path.clone())
            {
                mapped.push(path.clone());
            }
        }
        mapped
    }

    EvalTrace {
        channel_union: map_ids(trace.channel_union, rel_map),
        fused: map_ids(trace.fused, rel_map),
        rerank_input: map_ids(trace.rerank_input, rel_map),
        post_rerank: map_ids(trace.post_rerank, rel_map),
        aggregated: map_ids(trace.aggregated, rel_map),
        final_results: map_ids(trace.final_results, rel_map),
    }
}

fn stage_recall_for_query(
    trace: &EvalTrace,
    grades: &HashMap<String, u8>,
) -> BTreeMap<String, f64> {
    trace
        .stage_lists()
        .into_iter()
        .map(|(stage, ranked)| (stage.to_owned(), candidate_recall_at_k(ranked, grades, 100)))
        .collect()
}

fn risk_coverage_curve(inputs: &[(bool, f64, f64)]) -> Vec<EvalRiskCoveragePoint> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let mut thresholds: Vec<f64> = inputs
        .iter()
        .map(|(_, score, _)| *score)
        .filter(|score| *score > 0.0)
        .collect();
    thresholds.sort_by(f64::total_cmp);
    thresholds.dedup_by(|left, right| (*left - *right).abs() < 1e-12);
    if !thresholds.first().is_some_and(|value| *value <= 0.0) {
        thresholds.insert(0, 0.0);
    }

    thresholds
        .into_iter()
        .map(|threshold| {
            let answered: Vec<&(bool, f64, f64)> = inputs
                .iter()
                .filter(|(_, score, _)| *score > 0.0 && *score >= threshold)
                .collect();
            let negatives: Vec<&&(bool, f64, f64)> = answered
                .iter()
                .filter(|(negative, _, _)| *negative)
                .collect();
            let positives: Vec<&&(bool, f64, f64)> = answered
                .iter()
                .filter(|(negative, _, _)| !*negative)
                .collect();
            let negative_fpr = if negatives.is_empty() {
                0.0
            } else {
                negatives.iter().map(|(_, _, hit)| *hit).sum::<f64>() / negatives.len() as f64
            };
            let positive_success = if positives.is_empty() {
                0.0
            } else {
                positives.iter().map(|(_, _, hit)| *hit).sum::<f64>() / positives.len() as f64
            };
            EvalRiskCoveragePoint {
                threshold,
                coverage: answered.len() as f64 / inputs.len() as f64,
                negative_fpr,
                positive_success,
                answered: answered.len(),
            }
        })
        .collect()
}

/// Scores ranked queries with the explicit metrics used by `eval run` (UV2-95).
fn temporal_iou_hit(result: &EvalRankedMoment, gold: &EvalMoment) -> bool {
    let (Some(start), Some(end)) = (result.start_ms, result.end_ms) else {
        return false;
    };
    if start < 0 || start >= end || result.media.as_deref() != Some(gold.media.as_str()) {
        return false;
    }
    let intersection =
        (i128::from(end.min(gold.end_ms)) - i128::from(start.max(gold.start_ms))).max(0);
    let union = i128::from(end.max(gold.end_ms)) - i128::from(start.min(gold.start_ms));
    intersection * 2 >= union
}

fn score_temporal(
    ranked: &[EvalRankedQuery],
    labels: &[EvalMoment],
    classes: &BTreeMap<String, String>,
) -> EvalTemporalReport {
    fn summarize(rows: &[(&EvalRankedQuery, Vec<&EvalMoment>)]) -> EvalTemporalSummary {
        let mut summary = EvalTemporalSummary::default();
        let mut anchor_error_sum = 0_u128;
        for (query, gold) in rows {
            let intervals: Vec<_> = gold
                .iter()
                .filter(|label| label.grade > 0 && label.anchor_ms.is_none())
                .collect();
            if !intervals.is_empty() {
                summary.interval_queries += 1;
                if query.moments.iter().take(5).any(|result| {
                    intervals
                        .iter()
                        .any(|label| temporal_iou_hit(result, label))
                }) {
                    summary.interval_successes += 1;
                }
            }
            let anchors: Vec<_> = gold
                .iter()
                .filter(|label| label.grade > 0 && label.anchor_ms.is_some())
                .collect();
            if !anchors.is_empty() {
                summary.anchor_queries += 1;
                let error = query.moments.iter().take(5).find_map(|result| {
                    let start = result.start_ms.filter(|start| *start >= 0)?;
                    anchors
                        .iter()
                        .filter(|label| result.media.as_deref() == Some(label.media.as_str()))
                        .filter_map(|label| {
                            label.anchor_ms.map(|anchor| {
                                (i128::from(start) - i128::from(anchor)).unsigned_abs()
                            })
                        })
                        .min()
                });
                if let Some(error) = error {
                    summary.anchor_matches += 1;
                    anchor_error_sum = anchor_error_sum.saturating_add(error);
                } else {
                    summary.anchor_without_match += 1;
                }
            }
        }
        if summary.interval_queries > 0 {
            summary.success_at_5 =
                Some(summary.interval_successes as f64 / summary.interval_queries as f64);
        }
        if summary.anchor_matches > 0 {
            summary.mean_anchor_error_ms =
                Some(anchor_error_sum as f64 / summary.anchor_matches as f64);
        }
        summary
    }
    let rows: Vec<_> = ranked
        .iter()
        .map(|query| {
            (
                query,
                labels
                    .iter()
                    .filter(|label| label.query_id == query.query.id)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let mut grouped: BTreeMap<String, Vec<(&EvalRankedQuery, Vec<&EvalMoment>)>> = BTreeMap::new();
    for row in &rows {
        if !row.1.is_empty() {
            let class = classes
                .get(&row.0.query.id)
                .cloned()
                .unwrap_or_else(|| "unclassified".to_owned());
            grouped
                .entry(class)
                .or_default()
                .push((row.0, row.1.clone()));
        }
    }
    EvalTemporalReport {
        summary: summarize(&rows),
        by_class: grouped
            .into_iter()
            .map(|(class, rows)| (class, summarize(&rows)))
            .collect(),
    }
}

pub(crate) fn score_ranked_queries(
    ranked_queries: &[EvalRankedQuery],
    labels: &[EvalLabel],
) -> (EvalSetSummary, Vec<EvalSetQueryResult>) {
    let mut grades_by_query: HashMap<&str, HashMap<String, u8>> = HashMap::new();
    for label in labels {
        grades_by_query
            .entry(label.query_id.as_str())
            .or_default()
            .insert(label.media.clone(), label.grade);
    }

    let mut per_query = Vec::with_capacity(ranked_queries.len());
    let mut latencies = Vec::with_capacity(ranked_queries.len());
    let mut sum_recall = 0.0;
    let mut sum_recall_normalized = 0.0;
    let mut sum_success = 0.0;
    let mut sum_mrr_at_10 = 0.0;
    let mut sum_mrr_at_100 = 0.0;
    let mut sum_ndcg = 0.0;
    let mut sum_judged_at_10 = 0.0;
    let mut sum_candidate_recall = 0.0;
    let mut sum_stage_recall: BTreeMap<String, f64> = STAGE_NAMES
        .iter()
        .map(|stage| ((*stage).to_owned(), 0.0))
        .collect();
    let mut negative_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut risk_inputs: Vec<(bool, f64, f64)> = Vec::new();
    let mut positive_queries = 0usize;
    let mut negative_queries = 0usize;
    let mut negative_with_hits = 0usize;
    let mut judged_media = 0usize;

    for ranked_query in ranked_queries {
        let query = &ranked_query.query;
        let grades = grades_by_query
            .get(query.id.as_str())
            .cloned()
            .unwrap_or_default();
        latencies.push(ranked_query.took_ms);

        let judged = grades.len();
        judged_media += judged;
        if query.negative {
            negative_queries += 1;
            let top10 = &ranked_query.ranked[..ranked_query.ranked.len().min(10)];
            let hit = !top10.is_empty();
            if hit {
                negative_with_hits += 1;
            }
            let kind = if query.negative_kind.is_empty() {
                "unclassified"
            } else {
                query.negative_kind.as_str()
            };
            *negative_kinds.entry(kind.to_owned()).or_default() += 1;
            risk_inputs.push((true, ranked_query.top_score, if hit { 1.0 } else { 0.0 }));
            per_query.push(EvalSetQueryResult {
                id: query.id.clone(),
                query: query.query.clone(),
                lang: query.lang.clone(),
                split: query.split.clone(),
                negative: true,
                negative_kind: query.negative_kind.clone(),
                top_score: ranked_query.top_score,
                recall_at_10: 0.0,
                recall_normalized_at_10: 0.0,
                success_at_10: 0.0,
                mrr_at_10: 0.0,
                mrr_at_100: 0.0,
                ndcg_at_10: 0.0,
                judged_at_10: 0.0,
                stage_recall_at_100: STAGE_NAMES
                    .iter()
                    .map(|stage| ((*stage).to_owned(), 0.0))
                    .collect(),
                candidate_recall_at_100: 0.0,
                took_ms: ranked_query.took_ms,
                judged,
                relevant: 0,
                returned_top10: top10.to_vec(),
            });
            continue;
        }

        let relevant = grades.values().filter(|grade| **grade >= 1).count();
        let metrics = score_graded_ranking(&ranked_query.ranked, &grades);
        let stage_recall_at_100 = stage_recall_for_query(&ranked_query.trace, &grades);
        let candidate_recall_at_100 = candidate_recall_at_k(&ranked_query.ranked, &grades, 100);
        positive_queries += 1;
        sum_recall += metrics.recall_at_10;
        sum_recall_normalized += metrics.recall_normalized_at_10;
        sum_success += metrics.success_at_10;
        sum_mrr_at_10 += metrics.mrr_at_10;
        sum_mrr_at_100 += metrics.mrr_at_100;
        sum_ndcg += metrics.ndcg_at_10;
        sum_judged_at_10 += metrics.judged_at_10;
        sum_candidate_recall += candidate_recall_at_100;
        for (stage, value) in &stage_recall_at_100 {
            *sum_stage_recall.entry(stage.clone()).or_insert(0.0) += value;
        }
        risk_inputs.push((false, ranked_query.top_score, metrics.success_at_10));
        per_query.push(EvalSetQueryResult {
            id: query.id.clone(),
            query: query.query.clone(),
            lang: query.lang.clone(),
            split: query.split.clone(),
            negative: false,
            negative_kind: query.negative_kind.clone(),
            top_score: ranked_query.top_score,
            recall_at_10: metrics.recall_at_10,
            recall_normalized_at_10: metrics.recall_normalized_at_10,
            success_at_10: metrics.success_at_10,
            mrr_at_10: metrics.mrr_at_10,
            mrr_at_100: metrics.mrr_at_100,
            ndcg_at_10: metrics.ndcg_at_10,
            judged_at_10: metrics.judged_at_10,
            stage_recall_at_100,
            candidate_recall_at_100,
            took_ms: ranked_query.took_ms,
            judged,
            relevant,
            returned_top10: ranked_query.ranked.iter().take(10).cloned().collect(),
        });
    }

    let denominator = positive_queries.max(1) as f64;
    let summary = EvalSetSummary {
        metrics_version: 2,
        queries_evaluated: ranked_queries.len(),
        positive_queries,
        negative_queries,
        negative_with_hits,
        recall_at_10: sum_recall / denominator,
        recall_normalized_at_10: sum_recall_normalized / denominator,
        success_at_10: sum_success / denominator,
        mrr_at_10: sum_mrr_at_10 / denominator,
        mrr_at_100: sum_mrr_at_100 / denominator,
        ndcg_at_10: sum_ndcg / denominator,
        judged_at_10: sum_judged_at_10 / denominator,
        negative_false_positive_rate: if negative_queries > 0 {
            negative_with_hits as f64 / negative_queries as f64
        } else {
            0.0
        },
        negative_kinds,
        risk_coverage: risk_coverage_curve(&risk_inputs),
        stage_recall_at_100: sum_stage_recall
            .into_iter()
            .map(|(stage, value)| (stage, value / denominator))
            .collect(),
        candidate_recall_at_100: sum_candidate_recall / denominator,
        judged_media,
        latency: LatencySummary::from_samples(&latencies),
    };
    (summary, per_query)
}

/// Explicit graded ranking metrics for one query.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GradedRankingMetrics {
    pub recall_at_10: f64,
    pub recall_normalized_at_10: f64,
    pub success_at_10: f64,
    pub mrr_at_10: f64,
    pub mrr_at_100: f64,
    pub ndcg_at_10: f64,
    pub judged_at_10: f64,
    pub hits_at_10: usize,
    pub relevant_total: usize,
    pub judged_top10: usize,
}

/// Graded relevance metrics with explicit denominators and rank cutoffs (UV2-95).
///
/// `recall_at_10` is the conventional metric: `hits@10 / total judged relevant`.
/// `recall_normalized_at_10` preserves the old `hits@10 / min(total_relevant, 10)` metric under a
/// name that cannot be confused with it. `judged_at_10` counts grade-0 labels as judged.
pub fn score_graded_ranking(
    ranked: &[String],
    grades: &HashMap<String, u8>,
) -> GradedRankingMetrics {
    let relevant: HashSet<&str> = grades
        .iter()
        .filter(|(_, grade)| **grade >= 1)
        .map(|(media, _)| media.as_str())
        .collect();
    if relevant.is_empty() {
        return GradedRankingMetrics::default();
    }

    let mut deduped: Vec<&str> = Vec::new();
    let mut seen = HashSet::new();
    for media in ranked {
        if seen.insert(media.as_str()) {
            deduped.push(media.as_str());
        }
    }

    let top10_len = deduped.len().min(10);
    let top10 = &deduped[..top10_len];
    let hits_at_10 = top10
        .iter()
        .filter(|media| relevant.contains(**media))
        .count();
    let recall_at_10 = hits_at_10 as f64 / relevant.len() as f64;
    let recall_normalized_at_10 = hits_at_10 as f64 / relevant.len().min(10) as f64;
    let success_at_10 = if hits_at_10 > 0 { 1.0 } else { 0.0 };
    let mrr_at_10 = reciprocal_rank(&deduped, &relevant, 10);
    let mrr_at_100 = reciprocal_rank(&deduped, &relevant, 100);
    let judged_top10 = top10
        .iter()
        .filter(|media| grades.contains_key(**media))
        .count();
    let judged_at_10 = if top10_len > 0 {
        judged_top10 as f64 / top10_len as f64
    } else {
        0.0
    };

    let mut dcg = 0.0;
    for (index, media) in top10.iter().enumerate() {
        let grade = grades.get(*media).copied().unwrap_or(0);
        if grade >= 1 {
            dcg += gain(grade) / ((index as f64) + 2.0).log2();
        }
    }
    let mut ideal_grades: Vec<u8> = relevant
        .iter()
        .map(|media| grades.get(*media).copied().unwrap_or(1))
        .collect();
    ideal_grades.sort_unstable_by(|left, right| right.cmp(left));
    let mut idcg = 0.0;
    for (index, grade) in ideal_grades.iter().take(10).enumerate() {
        idcg += gain(*grade) / ((index as f64) + 2.0).log2();
    }
    let ndcg_at_10 = if idcg > 0.0 { dcg / idcg } else { 0.0 };

    GradedRankingMetrics {
        recall_at_10,
        recall_normalized_at_10,
        success_at_10,
        mrr_at_10,
        mrr_at_100,
        ndcg_at_10,
        judged_at_10,
        hits_at_10,
        relevant_total: relevant.len(),
        judged_top10,
    }
}

fn reciprocal_rank(ranked: &[&str], relevant: &HashSet<&str>, k: usize) -> f64 {
    for (index, media) in ranked.iter().take(k).enumerate() {
        if relevant.contains(media) {
            return 1.0 / ((index + 1) as f64);
        }
    }
    0.0
}

/// Conventional candidate recall at `k` over the **final ranked list**.
///
/// Denominator is the total number of judged relevant media, not `min(total, k)`. This is an
/// interim metric: the list comes from `out.moments`, after fusion, rerank and MMR. UV2-96 replaces
/// it with stage-aware candidate recall (union, pre-fusion, rerank, post-MMR). Queries without
/// relevant media (negatives) return `0.0` and are excluded from the summary mean.
pub fn candidate_recall_at_k(ranked: &[String], grades: &HashMap<String, u8>, k: usize) -> f64 {
    let relevant: HashSet<&str> = grades
        .iter()
        .filter(|(_, grade)| **grade >= 1)
        .map(|(media, _)| media.as_str())
        .collect();
    if relevant.is_empty() || k == 0 {
        return 0.0;
    }

    let mut seen = HashSet::new();
    let mut candidates = 0usize;
    let mut hits = 0usize;
    for media in ranked {
        if candidates >= k {
            break;
        }
        if !seen.insert(media.as_str()) {
            continue;
        }
        candidates += 1;
        if relevant.contains(media.as_str()) {
            hits += 1;
        }
    }
    hits as f64 / relevant.len() as f64
}

fn gain(grade: u8) -> f64 {
    (2_f64.powi(i32::from(grade)) - 1.0).max(0.0)
}

/// Replaces every exact duplicate with its canonical representative (F6.22.1).
///
/// The eval set measures content, not copies: if the canonical exists in the source, the duplicate
/// is dropped before sampling so the frozen set has one neutral file per exact group. A duplicate
/// whose canonical is missing stays, because dropping it would remove the only available media.
fn collapse_exact_duplicates(assets: Vec<SourceAsset>) -> (Vec<SourceAsset>, usize) {
    let ids: HashSet<i64> = assets.iter().map(|asset| asset.id).collect();
    let mut seen = HashSet::new();
    let mut kept = Vec::with_capacity(assets.len());
    let mut collapsed = 0usize;
    for asset in assets {
        if let Some(canonical) = asset.canonical_id
            && canonical != asset.id
            && ids.contains(&canonical)
        {
            collapsed += 1;
            continue;
        }
        if seen.insert(asset.id) {
            kept.push(asset);
        }
    }
    (kept, collapsed)
}

fn load_library_source(
    library: &Path,
    explicit_root: Option<&Path>,
) -> Result<(Vec<SourceAsset>, usize), UvError> {
    let (db_path, _) = resolve_library_paths(library);
    if db_path.is_file() {
        return load_db_source(&db_path, library, explicit_root);
    }
    let catalog_path = if library.is_dir() {
        library.join("library.json")
    } else {
        library.to_path_buf()
    };
    if catalog_path.is_file() {
        return load_json_source(&catalog_path, library);
    }
    Err(invalid(format!(
        "biblioteca não encontrada: {} (esperado library.db ou library.json)",
        library.display()
    )))
}

/// Roots that may contain the indexed media: explicit `--root`, catalog meta roots,
/// `root:<path>` volume ids, drive mount points, and the library directory itself.
fn library_roots(
    conn: &rusqlite::Connection,
    library: &Path,
    explicit: Option<&Path>,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut push = |root: PathBuf| {
        if !root.as_os_str().is_empty() && !roots.contains(&root) {
            roots.push(root);
        }
    };
    if let Some(root) = explicit {
        push(root.to_path_buf());
    }
    let meta = conn
        .query_row(
            "SELECT value FROM settings WHERE key = 'uv.catalog.meta'",
            [],
            |row| row.get::<_, String>(0),
        )
        .ok();
    if let Some(raw) = meta
        && let Ok(meta) = serde_json::from_str::<CatalogMetaRoots>(&raw)
    {
        for root in meta.roots {
            push(root);
        }
    }
    let volumes = conn
        .prepare("SELECT id, mount_path FROM volumes")
        .and_then(|mut stmt| {
            stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()
        })
        .unwrap_or_default();
    for (id, mount_path) in volumes {
        if let Some(root) = id.strip_prefix("root:") {
            push(PathBuf::from(root));
        }
        if let Some(mount_path) = mount_path {
            push(PathBuf::from(mount_path));
        }
    }
    push(library.to_path_buf());
    roots
}

#[derive(Debug, Default, Deserialize)]
struct CatalogMetaRoots {
    #[serde(default)]
    roots: Vec<PathBuf>,
}

fn load_db_source(
    db_path: &Path,
    library: &Path,
    explicit_root: Option<&Path>,
) -> Result<(Vec<SourceAsset>, usize), UvError> {
    let conn = uv_db::open_rw(db_path)?;
    let roots = library_roots(&conn, library, explicit_root);
    let mut tags_by_asset: HashMap<i64, Vec<String>> = HashMap::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT at.asset_id, t.name
                 FROM asset_tags at
                 JOIN tags t ON t.id = at.tag_id
                 ORDER BY at.asset_id, t.name",
            )
            .map_err(|error| UvError::Database(error.to_string()))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|error| UvError::Database(error.to_string()))?;
        for row in rows {
            let (asset_id, name) = row.map_err(|error| UvError::Database(error.to_string()))?;
            tags_by_asset.entry(asset_id).or_default().push(name);
        }
    }

    // F6.22.1: exact duplicates are represented by their canonical in the eval set.
    let mut canonical_by_id: HashMap<i64, i64> = HashMap::new();
    {
        let mut stmt = conn
            .prepare("SELECT asset_id, canonical_id FROM asset_duplicates")
            .map_err(|error| UvError::Database(error.to_string()))?;
        let rows = stmt
            .query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)))
            .map_err(|error| UvError::Database(error.to_string()))?;
        for row in rows {
            let (asset_id, canonical_id) =
                row.map_err(|error| UvError::Database(error.to_string()))?;
            canonical_by_id.insert(asset_id, canonical_id);
        }
    }

    let mut stmt = conn
        .prepare(
            "SELECT a.id, a.rel_path, a.kind, a.captured_at, a.width, a.height,
                    a.duration_ms, a.ai_caption, a.volume_id, COALESCE(v.mount_path, '')
             FROM assets a
             JOIN volumes v ON v.id = a.volume_id
             WHERE a.status = 'ready'
             ORDER BY a.id",
        )
        .map_err(|error| UvError::Database(error.to_string()))?;
    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<i64>>(3)?,
                row.get::<_, Option<i64>>(4)?,
                row.get::<_, Option<i64>>(5)?,
                row.get::<_, Option<i64>>(6)?,
                row.get::<_, Option<String>>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
            ))
        })
        .map_err(|error| UvError::Database(error.to_string()))?;

    let mut assets = Vec::new();
    let mut skipped_missing = 0usize;
    for row in rows {
        let (
            id,
            rel_path,
            kind,
            captured_at,
            width,
            height,
            duration_ms,
            caption,
            volume_id,
            mount_path,
        ) = row.map_err(|error| UvError::Database(error.to_string()))?;
        let abs_path = media_candidates(&roots, &volume_id, &mount_path, &rel_path)
            .into_iter()
            .find(|candidate| candidate.is_file());
        let Some(abs_path) = abs_path else {
            skipped_missing += 1;
            continue;
        };
        assets.push(SourceAsset {
            id,
            rel_path,
            abs_path,
            kind,
            captured_at,
            width: width.and_then(|value| u32::try_from(value).ok()),
            height: height.and_then(|value| u32::try_from(value).ok()),
            duration_ms,
            caption,
            tags: tags_by_asset.remove(&id).unwrap_or_default(),
            canonical_id: canonical_by_id.get(&id).copied(),
        });
    }
    Ok((assets, skipped_missing))
}

fn media_candidates(
    roots: &[PathBuf],
    volume_id: &str,
    mount_path: &str,
    rel_path: &str,
) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = roots.iter().map(|root| root.join(rel_path)).collect();
    if let Some(root) = volume_id.strip_prefix("root:") {
        candidates.push(PathBuf::from(root).join(rel_path));
    }
    if !mount_path.is_empty() {
        candidates.push(PathBuf::from(mount_path).join(rel_path));
    }
    candidates
}

fn load_json_source(
    catalog_path: &Path,
    library: &Path,
) -> Result<(Vec<SourceAsset>, usize), UvError> {
    let catalog = load_catalog(catalog_path)?;
    let base = if library.is_dir() {
        library.to_path_buf()
    } else {
        catalog_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    let mut assets = Vec::new();
    let mut skipped_missing = 0usize;
    for asset in &catalog.assets {
        let abs_path = if asset.path.is_file() {
            asset.path.clone()
        } else {
            let fallback = base.join(&asset.rel_path);
            if fallback.is_file() {
                fallback
            } else {
                skipped_missing += 1;
                continue;
            }
        };
        let mut tags = asset.ai_tags.clone();
        for tag_id in &asset.tags {
            if let Some(name) = catalog.tags.get(tag_id)
                && !tags.contains(name)
            {
                tags.push(name.clone());
            }
        }
        assets.push(SourceAsset {
            id: asset.id,
            rel_path: asset.rel_path.clone(),
            abs_path,
            kind: format!("{:?}", asset.kind).to_ascii_lowercase(),
            captured_at: asset.captured_at_ms,
            width: asset.width,
            height: asset.height,
            duration_ms: asset.duration_ms,
            caption: asset.ai_caption.clone(),
            tags,
            canonical_id: None,
        });
    }
    Ok((assets, skipped_missing))
}

/// Deterministic stratified sample: quota per `(kind, year)`, ranked by hash(id, seed).
fn select_stratified(assets: &[SourceAsset], count: usize, seed: u64) -> Vec<SourceAsset> {
    let mut groups: BTreeMap<(u8, i32), Vec<(u64, &SourceAsset)>> = BTreeMap::new();
    for asset in assets {
        let key = (kind_rank(&asset.kind), year_from_ms(asset.captured_at));
        groups
            .entry(key)
            .or_default()
            .push((stable_score(seed, asset.id, &asset.rel_path), asset));
    }
    let total = assets.len();
    let take = count.min(total);
    if take == total {
        let mut all: Vec<(u8, i32, u64, &SourceAsset)> = groups
            .into_iter()
            .flat_map(|((kind_rank, year), items)| {
                items
                    .into_iter()
                    .map(move |(score, asset)| (kind_rank, year, score, asset))
            })
            .collect();
        all.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then(left.1.cmp(&right.1))
                .then(left.2.cmp(&right.2))
                .then(left.3.rel_path.cmp(&right.3.rel_path))
        });
        return all
            .into_iter()
            .map(|(_, _, _, asset)| asset.clone())
            .collect();
    }

    let mut quotas: Vec<SplitQuota> = groups
        .iter()
        .map(|((kind_rank, year), items)| {
            let exact = take as f64 * items.len() as f64 / total as f64;
            SplitQuota {
                kind_rank: *kind_rank,
                year: *year,
                size: items.len(),
                quota: exact.floor() as usize,
            }
        })
        .collect();
    let assigned: usize = quotas.iter().map(|quota| quota.quota).sum();
    let mut remainder: Vec<(f64, u8, i32)> = groups
        .iter()
        .map(|((kind_rank, year), items)| {
            let exact = take as f64 * items.len() as f64 / total as f64;
            (exact - exact.floor(), *kind_rank, *year)
        })
        .collect();
    remainder.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then(left.1.cmp(&right.1))
            .then(left.2.cmp(&right.2))
    });
    for (_, kind_rank, year) in remainder.into_iter().take(take.saturating_sub(assigned)) {
        if let Some(quota) = quotas
            .iter_mut()
            .find(|quota| quota.kind_rank == kind_rank && quota.year == year)
            && quota.quota < quota.size
        {
            quota.quota += 1;
        }
    }

    let mut selected = Vec::with_capacity(take);
    for quota in &quotas {
        let key = (quota.kind_rank, quota.year);
        let Some(items) = groups.get_mut(&key) else {
            continue;
        };
        items.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then(left.1.rel_path.cmp(&right.1.rel_path))
        });
        for (_, asset) in items.iter().take(quota.quota) {
            selected.push((*asset).clone());
        }
    }
    selected
}

fn kind_rank(kind: &str) -> u8 {
    match kind {
        "photo" => 0,
        "video" => 1,
        "audio" => 2,
        _ => 3,
    }
}

fn year_from_ms(timestamp_ms: Option<i64>) -> i32 {
    let Some(ms) = timestamp_ms else {
        return 0;
    };
    civil_year(ms.div_euclid(86_400_000))
}

/// Civil year from days since the Unix epoch (Howard Hinnant's algorithm).
fn civil_year(days: i64) -> i32 {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    year as i32
}

fn stable_score(seed: u64, id: i64, rel_path: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(&id.to_le_bytes());
    hasher.update(rel_path.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(bytes)
}

fn stable_hash_text(seed: u64, text: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(bytes)
}

/// Derives up to `limit` real query suggestions from captions/tags of the selected media.
fn suggest_queries(
    assets: &[(&SourceAsset, String)],
    limit: usize,
    seed: u64,
) -> Vec<EvalQueryDraft> {
    let mut candidates: BTreeMap<String, QueryCandidate> = BTreeMap::new();
    for (asset, neutral) in assets {
        for tag in &asset.tags {
            let norm = normalize(tag);
            if !is_usable_phrase(&norm) {
                continue;
            }
            let candidate = candidates
                .entry(norm.clone())
                .or_insert_with(|| QueryCandidate {
                    text: tag.trim().to_owned(),
                    norm,
                    source: "tag",
                    media: BTreeSet::new(),
                });
            if candidate.source == "caption" {
                candidate.source = "tag";
                candidate.text = tag.trim().to_owned();
            }
            candidate.media.insert(neutral.clone());
        }
        if let Some(caption) = &asset.caption {
            for (text, norm) in caption_phrases(caption) {
                let candidate = candidates
                    .entry(norm.clone())
                    .or_insert_with(|| QueryCandidate {
                        text,
                        norm,
                        source: "caption",
                        media: BTreeSet::new(),
                    });
                candidate.media.insert(neutral.clone());
            }
        }
    }

    let mut ranked: Vec<QueryCandidate> = candidates
        .into_values()
        .filter(|candidate| !candidate.media.is_empty())
        .collect();
    ranked.sort_by(|left, right| {
        right
            .media
            .len()
            .cmp(&left.media.len())
            .then(source_rank(left.source).cmp(&source_rank(right.source)))
            .then(word_count(&right.norm).cmp(&word_count(&left.norm)))
            .then(left.norm.cmp(&right.norm))
    });

    let mut drafts = Vec::new();
    for candidate in ranked {
        if drafts.len() >= limit {
            break;
        }
        let relevance = grade_candidate(assets, &candidate);
        if relevance.is_empty() {
            continue;
        }
        let id = format!("q{:03}", drafts.len() + 1);
        let suggested_from = relevance.keys().take(10).cloned().collect();
        let split = if stable_hash_text(seed, &candidate.norm).is_multiple_of(SPLIT_TEST_MODULO) {
            "test"
        } else {
            "dev"
        };
        drafts.push(EvalQueryDraft {
            id,
            query: candidate.text.clone(),
            lang: detect_lang(&candidate.text).to_owned(),
            split: split.to_owned(),
            negative: false,
            group_id: candidate.norm.clone(),
            source: "ai_prelabel".to_owned(),
            relevance,
            suggested_from,
        });
    }

    balance_splits(&mut drafts);
    for (next_id, (query, lang, split)) in (drafts.len() + 1..).zip([
        ("zebra em Marte", "pt-BR", "dev"),
        ("zebra on Mars", "en", "test"),
    ]) {
        drafts.push(EvalQueryDraft {
            id: format!("q{next_id:03}"),
            query: query.to_owned(),
            lang: lang.to_owned(),
            split: split.to_owned(),
            negative: true,
            group_id: String::new(),
            source: "negative_slot".to_owned(),
            relevance: BTreeMap::new(),
            suggested_from: Vec::new(),
        });
    }
    drafts
}
fn source_rank(source: &str) -> u8 {
    if source == "tag" { 0 } else { 1 }
}

fn word_count(norm: &str) -> usize {
    norm.split(' ').filter(|word| !word.is_empty()).count()
}

fn grade_candidate(
    assets: &[(&SourceAsset, String)],
    candidate: &QueryCandidate,
) -> BTreeMap<String, u8> {
    let mut relevance = BTreeMap::new();
    for (asset, neutral) in assets {
        if asset
            .tags
            .iter()
            .any(|tag| normalize(tag) == candidate.norm)
        {
            relevance.insert(neutral.clone(), 3);
            continue;
        }
        if let Some(caption) = &asset.caption
            && contains_phrase(&normalize(caption), &candidate.norm)
        {
            relevance.insert(neutral.clone(), 2);
        }
    }
    relevance
}

fn contains_phrase(haystack: &str, needle: &str) -> bool {
    let haystack: Vec<&str> = haystack
        .split(' ')
        .filter(|word| !word.is_empty())
        .collect();
    let needle: Vec<&str> = needle.split(' ').filter(|word| !word.is_empty()).collect();
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

fn balance_splits(drafts: &mut [EvalQueryDraft]) {
    if drafts.len() < 2 {
        return;
    }
    if !drafts.iter().any(|draft| draft.split == "test")
        && let Some(last) = drafts.last_mut()
    {
        last.split = "test".to_owned();
    }
    if !drafts.iter().any(|draft| draft.split == "dev")
        && let Some(first) = drafts.first_mut()
    {
        first.split = "dev".to_owned();
    }
}

/// Caption n-grams (2..=3 words) that start and end with a content word.
fn caption_phrases(caption: &str) -> Vec<(String, String)> {
    let tokens: Vec<&str> = caption
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect();
    let mut out = Vec::new();
    for size in 2..=3 {
        if tokens.len() < size {
            continue;
        }
        for window in tokens.windows(size) {
            let norm: Vec<String> = window.iter().map(|token| normalize(token)).collect();
            if norm.iter().any(|token| token.is_empty()) {
                continue;
            }
            let joined = norm.join(" ");
            if !is_usable_phrase(&joined) {
                continue;
            }
            if is_stopword(&norm[0]) || is_stopword(&norm[norm.len() - 1]) {
                continue;
            }
            out.push((window.join(" "), joined));
        }
    }
    out
}

fn is_usable_phrase(norm: &str) -> bool {
    let tokens: Vec<&str> = norm.split(' ').filter(|token| !token.is_empty()).collect();
    if tokens.is_empty() {
        return false;
    }
    if tokens.iter().all(|token| is_stopword(token)) {
        return false;
    }
    if tokens
        .iter()
        .all(|token| token.chars().all(|ch| ch.is_ascii_digit()))
    {
        return false;
    }
    tokens.iter().all(|token| token.chars().count() >= 2)
}

fn normalize(text: &str) -> String {
    uv_ml::tokenize_normalized(text).join(" ")
}

fn detect_lang(text: &str) -> &'static str {
    if text
        .to_lowercase()
        .chars()
        .any(|character| "áàâãéêíóôõúç".contains(character))
    {
        return "pt-BR";
    }
    let tokens = uv_ml::tokenize_normalized(text);
    let pt_hits = tokens.iter().filter(|token| is_pt_stopword(token)).count();
    let en_hits = tokens.iter().filter(|token| is_en_stopword(token)).count();
    if pt_hits > en_hits {
        "pt-BR"
    } else if en_hits > pt_hits {
        "en"
    } else {
        "und"
    }
}

fn is_stopword(token: &str) -> bool {
    is_pt_stopword(token) || is_en_stopword(token)
}

fn is_pt_stopword(token: &str) -> bool {
    matches!(
        token,
        "a" | "o"
            | "as"
            | "os"
            | "e"
            | "de"
            | "da"
            | "do"
            | "das"
            | "dos"
            | "em"
            | "na"
            | "no"
            | "nas"
            | "nos"
            | "um"
            | "uma"
            | "uns"
            | "umas"
            | "com"
            | "para"
            | "pra"
            | "por"
            | "que"
            | "se"
            | "ao"
            | "aos"
            | "sobre"
            | "entre"
            | "sem"
            | "foto"
            | "imagem"
    )
}

fn is_en_stopword(token: &str) -> bool {
    matches!(
        token,
        "a" | "an"
            | "the"
            | "of"
            | "on"
            | "in"
            | "at"
            | "to"
            | "and"
            | "or"
            | "with"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "by"
            | "for"
            | "from"
            | "as"
            | "it"
            | "its"
            | "his"
            | "her"
            | "their"
            | "this"
            | "that"
            | "these"
            | "those"
            | "image"
            | "photo"
            | "picture"
    )
}

fn normalize_query_key(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .map(|character| {
            if character.is_alphanumeric() {
                character
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// UV2-98: a query (or paraphrase group) may not appear in more than one split.
fn check_split_isolation(queries: &[EvalQuery]) -> Result<(), UvError> {
    let mut by_text: HashMap<String, (&str, &str)> = HashMap::new();
    let mut by_group: HashMap<&str, (&str, &str)> = HashMap::new();
    for query in queries {
        let key = normalize_query_key(&query.query);
        if let Some((previous_split, previous_id)) =
            by_text.insert(key, (query.split.as_str(), query.id.as_str()))
            && previous_split != query.split
        {
            return Err(invalid(format!(
                "vazamento de split: consulta {} repete o texto de {} em outro split",
                query.id, previous_id
            )));
        }
        if !query.group_id.is_empty()
            && let Some((previous_split, previous_id)) =
                by_group.insert(&query.group_id, (query.split.as_str(), query.id.as_str()))
            && previous_split != query.split
        {
            return Err(invalid(format!(
                "vazamento de grupo: consulta {} e {} compartilham group_id {:?} em splits diferentes",
                query.id, previous_id, query.group_id
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_set(
    manifest: &EvalManifest,
    queries: &[EvalQuery],
    labels: &[EvalLabel],
) -> Result<(), UvError> {
    if queries.is_empty() {
        return Err(invalid(
            "queries.jsonl está vazio: revise queries.draft.jsonl e salve as consultas aprovadas",
        ));
    }
    let media: HashSet<&str> = manifest
        .entries
        .iter()
        .map(|entry| entry.neutral.as_str())
        .collect();
    if media.len() != manifest.entries.len() {
        return Err(invalid("manifest.json tem nomes neutros duplicados"));
    }
    let query_by_id: HashMap<&str, &EvalQuery> = queries
        .iter()
        .map(|query| (query.id.as_str(), query))
        .collect();
    if query_by_id.len() != queries.len() {
        return Err(invalid("queries.jsonl tem ids duplicados"));
    }
    for query in queries {
        if query.split != "dev" && query.split != "validation" && query.split != "test" {
            return Err(invalid(format!(
                "consulta {} tem split inválido ({:?}): use dev, validation ou test",
                query.id, query.split
            )));
        }
        if !query.negative_kind.is_empty()
            && !matches!(
                query.negative_kind.as_str(),
                "absence" | "negation" | "hard_negative"
            )
        {
            return Err(invalid(format!(
                "consulta {} tem negative_kind inválido ({:?}): use absence, negation ou hard_negative",
                query.id, query.negative_kind
            )));
        }
    }
    check_split_isolation(queries)?;

    let mut grades: HashMap<&str, Vec<u8>> = HashMap::new();
    let mut seen_labels: HashSet<(&str, &str)> = HashSet::new();
    for label in labels {
        let Some(query) = query_by_id.get(label.query_id.as_str()) else {
            return Err(invalid(format!(
                "labels.jsonl referencia consulta desconhecida: {}",
                label.query_id
            )));
        };
        if !media.contains(label.media.as_str()) {
            return Err(invalid(format!(
                "labels.jsonl referencia mídia fora do manifest: {}",
                label.media
            )));
        }
        if !seen_labels.insert((label.query_id.as_str(), label.media.as_str())) {
            return Err(invalid(format!(
                "labels.jsonl repete {} para a consulta {}",
                label.media, label.query_id
            )));
        }
        if label.grade > 3 {
            return Err(invalid(format!(
                "relevância inválida ({}) para {} em {}: use 0..=3",
                label.grade, label.media, label.query_id
            )));
        }
        if query.negative && label.grade > 0 {
            return Err(invalid(format!(
                "consulta negativa {} não pode ter mídia relevante ({})",
                query.id, label.media
            )));
        }
        grades
            .entry(label.query_id.as_str())
            .or_default()
            .push(label.grade);
    }

    let mut missing = Vec::new();
    for query in queries {
        if query.negative {
            continue;
        }
        let has_relevant = grades
            .get(query.id.as_str())
            .is_some_and(|values| values.iter().any(|grade| *grade >= 1));
        if !has_relevant {
            missing.push(query.id.as_str());
        }
    }
    if !missing.is_empty() {
        return Err(invalid(format!(
            "consultas sem mídia relevante rotulada: {}; eval run/freeze não inventa métricas",
            missing.join(", ")
        )));
    }
    Ok(())
}

fn promote_prelabels(set: &Path) -> Result<(), UvError> {
    let queries_path = set.join("queries.jsonl");
    let labels_path = set.join("labels.jsonl");
    let queries_missing = !queries_path.is_file() || fs::metadata(&queries_path)?.len() == 0;
    let labels_missing = !labels_path.is_file() || fs::metadata(&labels_path)?.len() == 0;
    if !queries_missing && !labels_missing {
        return Ok(());
    }
    let drafts: Vec<EvalQueryDraft> = read_jsonl(&set.join("queries.draft.jsonl"))?;
    if drafts.is_empty() {
        return Err(invalid(
            "queries.draft.jsonl está vazio: rode eval build antes de --accept-prelabels",
        ));
    }
    if queries_missing {
        let queries: Vec<EvalQuery> = drafts
            .iter()
            .map(|draft| EvalQuery {
                id: draft.id.clone(),
                query: draft.query.clone(),
                lang: draft.lang.clone(),
                split: draft.split.clone(),
                negative: draft.negative,
                negative_kind: String::new(),
                group_id: draft.group_id.clone(),
            })
            .collect();
        write_jsonl(&queries_path, &queries)?;
    }
    if labels_missing {
        let labels: Vec<EvalLabel> = drafts
            .iter()
            .filter(|draft| !draft.negative)
            .flat_map(|draft| {
                draft.relevance.iter().map(move |(media, grade)| EvalLabel {
                    query_id: draft.id.clone(),
                    media: media.clone(),
                    grade: *grade,
                    source: "ai_prelabel".to_owned(),
                    ..EvalLabel::default()
                })
            })
            .collect();
        if labels.is_empty() {
            return Err(invalid(
                "pré-rótulos vazios: sem caption/tag real para rotular; revise no app (F3.12)",
            ));
        }
        write_jsonl(&labels_path, &labels)?;
    }
    eprintln!(
        "[uv-cli eval freeze] aviso: pré-rótulos de IA promovidos; revisão humana (F3.12) pendente"
    );
    Ok(())
}

fn compute_set_files(set: &Path) -> Result<Vec<FrozenFile>, UvError> {
    let media_dir = set.join("media");
    let media = collect_files(&media_dir)?;
    if media.is_empty() {
        return Err(invalid(format!(
            "media/ vazio em {}: rode eval build",
            set.display()
        )));
    }
    let mut files = Vec::with_capacity(media.len() + 2);
    for path in media {
        files.push(frozen_file(set, &path)?);
    }
    for name in ["queries.jsonl", "labels.jsonl"] {
        let path = set.join(name);
        if !path.is_file() {
            return Err(invalid(format!("{name} ausente em {}", set.display())));
        }
        files.push(frozen_file(set, &path)?);
    }
    let moments = set.join("moments.jsonl");
    if moments.try_exists()? {
        files.push(frozen_file(set, &moments)?);
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(files)
}

fn frozen_file(set: &Path, path: &Path) -> Result<FrozenFile, UvError> {
    Ok(FrozenFile {
        path: rel_slash(path, set),
        sha256: sha256_file(path)?,
        bytes: fs::metadata(path)?.len(),
    })
}

fn hash_file_list(files: &[FrozenFile]) -> String {
    let mut hasher = Sha256::new();
    for file in files {
        hasher.update(file.path.as_bytes());
        hasher.update(b"\0");
        hasher.update(file.sha256.as_bytes());
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

pub(crate) fn verify_frozen_if_present(set: &Path) -> Result<(bool, Option<String>), UvError> {
    let frozen_path = set.join("frozen.json");
    if !frozen_path.is_file() {
        eprintln!(
            "[uv-cli eval run] aviso: conjunto sem frozen.json; rode eval freeze para congelar"
        );
        return Ok((false, None));
    }
    let frozen = load_frozen(set)?;
    let current = hash_file_list(&compute_set_files(set)?);
    if current != frozen.set_sha256 {
        return Err(invalid(format!(
            "conjunto modificado após o freeze ({} != {}); refaça eval freeze --force",
            current, frozen.set_sha256
        )));
    }
    Ok((true, Some(frozen.set_sha256)))
}

pub(crate) fn load_manifest(set: &Path) -> Result<EvalManifest, UvError> {
    let path = set.join("manifest.json");
    if !path.is_file() {
        return Err(invalid(format!(
            "manifest.json ausente em {}: rode eval build",
            set.display()
        )));
    }
    let raw = fs::read_to_string(&path)?;
    serde_json::from_str(&raw).map_err(|error| invalid(format!("manifest.json inválido: {error}")))
}

pub(crate) fn load_queries(path: &Path) -> Result<Vec<EvalQuery>, UvError> {
    if !path.is_file() {
        return Err(invalid(format!(
            "queries.jsonl ausente em {}: revise queries.draft.jsonl e salve as consultas aprovadas",
            path.parent().unwrap_or_else(|| Path::new(".")).display()
        )));
    }
    read_jsonl(path)
}

pub(crate) fn load_labels(path: &Path) -> Result<Vec<EvalLabel>, UvError> {
    if !path.is_file() {
        return Err(invalid(
            "labels.jsonl ausente: rotule as consultas (0–3) antes de rodar",
        ));
    }
    read_jsonl(path)
}

/// Loads and validates optional temporal judgments against the already loaded set.
/// Missing sidecars return an empty vector; errors identify the file and row.
pub(crate) fn load_temporal_labels(
    path: &Path,
    manifest: &EvalManifest,
    queries: &[EvalQuery],
) -> Result<Vec<EvalMoment>, UvError> {
    if !path.try_exists()? {
        return Ok(Vec::new());
    }
    let moments: Vec<EvalMoment> = read_jsonl(path)?;
    let media: HashSet<&str> = manifest
        .entries
        .iter()
        .map(|entry| entry.neutral.as_str())
        .collect();
    let query_by_id: HashMap<&str, &EvalQuery> = queries
        .iter()
        .map(|query| (query.id.as_str(), query))
        .collect();
    let mut seen = HashSet::new();
    for (index, moment) in moments.iter().enumerate() {
        let fail = |reason: String| {
            invalid(format!(
                "{}: registro {}: {reason}",
                path.display(),
                index + 1
            ))
        };
        let query = query_by_id
            .get(moment.query_id.as_str())
            .ok_or_else(|| fail(format!("consulta desconhecida: {}", moment.query_id)))?;
        if !media.contains(moment.media.as_str()) {
            return Err(fail(format!("mídia fora do manifest: {}", moment.media)));
        }
        if !seen.insert((
            moment.query_id.as_str(),
            moment.media.as_str(),
            moment.start_ms,
            moment.end_ms,
        )) {
            return Err(fail("intervalo duplicado para consulta e mídia".to_owned()));
        }
        if moment.grade > 3 {
            return Err(fail(format!("relevância inválida: {}", moment.grade)));
        }
        if query.negative && moment.grade > 0 {
            return Err(fail(
                "consulta negativa não pode ter relevância positiva".to_owned(),
            ));
        }
        if moment.start_ms < 0 || moment.start_ms >= moment.end_ms {
            return Err(fail("intervalo inválido".to_owned()));
        }
        if moment
            .anchor_ms
            .is_some_and(|anchor| anchor < moment.start_ms || anchor >= moment.end_ms)
        {
            return Err(fail("anchor_ms fora do intervalo".to_owned()));
        }
    }
    Ok(moments)
}

fn load_frozen(set: &Path) -> Result<FrozenSet, UvError> {
    let raw = fs::read_to_string(set.join("frozen.json"))?;
    serde_json::from_str(&raw).map_err(|error| invalid(format!("frozen.json inválido: {error}")))
}

/// Provenance of the search roles and index spaces that produced this evaluation run.
///
/// Role entries come from the manager's committed sessions, so a deterministic fallback or a
/// compact placeholder can never be reported as a real ONNX model. `index.*` entries come from
/// `vec_map`, which records the model id and dimension that actually indexed each space.
pub(crate) fn collect_provenance(runtime: &SearchRuntime) -> BTreeMap<String, EvalRoleProvenance> {
    let mut provenance = BTreeMap::new();
    for info in runtime.provenance() {
        let Some(key) = provenance_key_for_role(info.role) else {
            continue;
        };
        let mode = if info.provider == ExecutionProviderKind::DeterministicOffline {
            "deterministic"
        } else if info.compact {
            "compact"
        } else {
            "onnx"
        };
        let entry = EvalRoleProvenance {
            model_id: info.model_id,
            provider: info.provider.as_str().to_owned(),
            dtype: info.dtype,
            mode: mode.to_owned(),
            compact: info.compact,
            dim: None,
        };
        match provenance.entry(key.to_owned()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(entry);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                // Real weights always win over a compact placeholder for the same role.
                if slot.get().compact && !entry.compact {
                    slot.insert(entry);
                }
            }
        }
    }
    provenance.extend(collect_index_provenance(runtime.index()));
    provenance
}

/// Merges a later provenance snapshot into an earlier one.
///
/// The manager evicts idle sessions, so a role used only during ingestion (for example
/// `embed_vision`) can be unloaded before a long query loop ends and disappear from the final
/// snapshot. A real ONNX entry always wins over a deterministic or compact one; an existing entry
/// is kept when both snapshots describe the same quality of session.
pub(crate) fn merge_provenance(
    into: &mut BTreeMap<String, EvalRoleProvenance>,
    later: BTreeMap<String, EvalRoleProvenance>,
) {
    fn is_real(entry: &EvalRoleProvenance) -> bool {
        entry.mode == "onnx" && !entry.compact
    }
    for (key, entry) in later {
        match into.entry(key) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(entry);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                if !is_real(slot.get()) && is_real(&entry) {
                    slot.insert(entry);
                }
            }
        }
    }
}

/// Reads the model/dim/dtype actually stored in `vec_map` for each index space.
fn collect_index_provenance(index: &SqliteVecIndex) -> BTreeMap<String, EvalRoleProvenance> {
    const SPACES: [&str; 4] = ["visual", "text", "audio", "face"];
    let mut out = BTreeMap::new();
    for space in SPACES {
        let row = index.with_conn(|conn| {
            let sql = format!(
                "SELECT m.model_id, m.dim, LENGTH(v.embedding)
                 FROM vec_map m
                 JOIN vec_{space} v ON v.rowid = m.vec_rowid
                 WHERE m.space = ?1 AND m.model_id <> ''
                 GROUP BY m.model_id, m.dim, LENGTH(v.embedding)
                 ORDER BY COUNT(*) DESC, m.model_id ASC
                 LIMIT 1"
            );
            conn.query_row(&sql, [space], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .optional()
            .map_err(|error| UvError::Database(error.to_string()))
        });
        let Ok(Some((model_id, dim, bytes))) = row else {
            continue;
        };
        let dim = u32::try_from(dim).ok();
        out.insert(
            format!("index.{space}"),
            EvalRoleProvenance {
                model_id,
                provider: "index".to_owned(),
                dtype: index_dtype(dim, bytes),
                mode: "onnx".to_owned(),
                compact: false,
                dim,
            },
        );
    }
    out
}

/// Infers the stored vector dtype from the `vec_<space>.embedding` byte length.
pub(crate) fn index_dtype(dim: Option<u32>, bytes: i64) -> String {
    let Some(dim) = dim.map(i64::from) else {
        return "unknown".to_owned();
    };
    if bytes == dim {
        "i8"
    } else if bytes == dim.saturating_mul(2) {
        "f16"
    } else if bytes == dim.saturating_mul(4) {
        "f32"
    } else {
        "unknown"
    }
    .to_owned()
}

pub(crate) fn collect_model_ids(
    index: &SqliteVecIndex,
    mode: CliSearchMode,
) -> BTreeMap<String, String> {
    let mut models = BTreeMap::new();
    models.insert(
        "embed_text".to_owned(),
        model_ids::EMBED_GEMMA2_TEXT.to_string(),
    );
    models.insert(
        "embed_vision".to_owned(),
        model_ids::EMBED_GEMMA2_VISION.to_string(),
    );
    if matches!(mode, CliSearchMode::Deep) {
        models.insert("rerank".to_owned(), model_ids::RERANK_BGE_V2_M3.to_string());
    }
    let recorded = index.with_conn(|conn| {
        let mut stmt = conn
            .prepare(
                "SELECT stage, model_id
                 FROM asset_stage_status
                 WHERE status = 'done' AND model_id IS NOT NULL AND model_id <> ''
                 GROUP BY stage
                 ORDER BY stage",
            )
            .map_err(|error| UvError::Database(error.to_string()))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|error| UvError::Database(error.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|error| UvError::Database(error.to_string()))?);
        }
        Ok(out)
    });
    if let Ok(recorded) = recorded {
        for (stage, model_id) in recorded {
            models.insert(format!("stage.{stage}"), model_id);
        }
    }
    models
}

fn collect_files(root: &Path) -> Result<Vec<PathBuf>, UvError> {
    let mut out = Vec::new();
    if !root.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<fs::DirEntry> = fs::read_dir(&dir)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
            } else if file_type.is_file() {
                out.push(entry.path());
            }
        }
    }
    out.sort();
    Ok(out)
}

fn rel_slash(path: &Path, base: &Path) -> String {
    path.strip_prefix(base)
        .unwrap_or(path)
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, UvError> {
    let mut hasher = Sha256::new();
    let mut file = File::open(path)?;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>, UvError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed).map_err(|error| {
            invalid(format!(
                "JSONL inválido na linha {} de {}: {error}",
                index + 1,
                path.display()
            ))
        })?;
        out.push(item);
    }
    Ok(out)
}

fn write_jsonl<T: Serialize>(path: &Path, items: &[T]) -> Result<(), UvError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for item in items {
        serde_json::to_writer(&mut writer, item)
            .map_err(|error| invalid(format!("erro ao serializar JSONL: {error}")))?;
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}

fn render_set_readme(
    manifest: &EvalManifest,
    query_count: usize,
    drafts: &[EvalQueryDraft],
) -> String {
    let dev = drafts.iter().filter(|draft| draft.split == "dev").count();
    let test = drafts.iter().filter(|draft| draft.split == "test").count();
    let negatives = drafts.iter().filter(|draft| draft.negative).count();
    format!(
        r#"# Conjunto de avaliação UltraVision (F3.1)

Gerado por `uv-cli eval build` a partir de `{source}` com seed `{seed}`.

- mídia: **{media}** arquivos em `media/` com nomes neutros (`m0001.<ext>`);
  `manifest.json` guarda o `rel_path` original, dimensões, duração e SHA-256;
- consultas sugeridas: **{queries}** ({negatives} negativas) em `queries.draft.jsonl`,
  derivadas de captions/tags reais (nunca inventadas), split dev={dev} / test={test};
- relevância graduada: **0–3** por mídia; `labels.draft.jsonl` traz o pré-rótulo de IA
  (`source: "ai_prelabel"`) e `labels.jsonl` começa vazio.

## Fluxo

1. **build** — `uv-cli eval build --library <biblioteca> --out <conjunto> --count 200 --queries 50 --seed 42`
   copia a mídia, sorteia de forma determinística (hash do id + seed, estratificado por
   tipo e ano) e escreve `manifest.json`, `queries.draft.jsonl`, `labels.draft.jsonl`,
   `labels.jsonl` vazio e este README. Nada de mídia sintética entra no conjunto real.
2. **revisão (F3.12)** — no app, revisar as consultas e a relevância 0–3 de cada mídia.
   Ajustar termos (adultos, gírias PT-BR, inglês) e consultas negativas. Salvar a lista
   aprovada em `queries.jsonl` e os rótulos finais em `labels.jsonl`
   (`{{"query_id","media","grade","source"}}`). Sem revisão, é possível promover os
   pré-rótulos com `eval freeze --accept-prelabels` (os rótulos ficam com
   `source: "ai_prelabel"`).
3. **freeze** — `uv-cli eval freeze --set <conjunto>` exige `queries.jsonl`/`labels.jsonl`
   completos, calcula SHA-256 de `media/**` + arquivos de rótulo e grava `frozen.json`.
   Refreeze com hash diferente é recusado (use `--force` de forma consciente).
4. **run** — `uv-cli eval run --set <conjunto> --split dev|test [--json]` monta um banco
   temporário em `.eval/<split>/` (a biblioteca original não é tocada), roda o
   `SearchOrchestrator` para cada consulta e grava `baseline-<split>.json` com
   Recall@10, MRR, nDCG@10 (relevância graduada), latência e `model_ids`.
5. **baseline** — o JSON registrado é a referência de F3.1: nada entra sem ganho medido
   nele. Consultas negativas não entram na média (não têm mídia relevante); elas contam
   em `negative_queries`/`negative_with_hits`.

## Regras

- nomes neutros não contêm termos das consultas; o índice de busca só vê `media/**`;
- `manifest.json` existe para proveniência e **não** deve ser indexado;
- `labels.jsonl` com relevância 0 explícita é recomendado: sem ela o Recall é inflado
  (o `eval freeze` avisa quando não há nenhuma);
- `eval run` nunca inventa métricas: sem rótulos ele falha com mensagem clara.
"#,
        source = manifest.source_library,
        seed = manifest.seed,
        media = manifest.entries.len(),
        queries = query_count,
        negatives = negatives,
        dev = dev,
        test = test,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use uv_core::{ModelId, ModelRole, RefKind, Space, VectorIndex, VectorItem};
    use uv_ml::EmbeddingGemma2Embedder;

    #[test]
    fn temporal_sidecar_validation_and_fingerprint() {
        let dir = std::env::temp_dir().join(format!(
            "uv-temporal-{}-{}",
            std::process::id(),
            uv_db::now_unix_ms()
        ));
        fs::create_dir_all(dir.join("media")).unwrap();
        fs::write(dir.join("media/m.mp4"), b"media").unwrap();
        fs::write(dir.join("queries.jsonl"), b"queries").unwrap();
        fs::write(dir.join("labels.jsonl"), b"labels").unwrap();
        let manifest: EvalManifest = serde_json::from_value(serde_json::json!({
            "version": 1, "created_at_ms": 0, "seed": 0, "source_library": "", "count": 1,
            "entries": [{"neutral":"m.mp4", "rel_path":"original", "kind":"video", "captured_at":null, "width":null, "height":null, "duration_ms":null, "sha256":""}]
        })).unwrap();
        let queries: Vec<EvalQuery> = serde_json::from_value(serde_json::json!([
            {"id":"q", "query":"query"}, {"id":"n", "query":"negative", "negative":true}
        ]))
        .unwrap();
        let path = dir.join("moments.jsonl");
        assert!(
            load_temporal_labels(&path, &manifest, &queries)
                .unwrap()
                .is_empty()
        );
        let legacy_files = compute_set_files(&dir).unwrap();
        assert_eq!(legacy_files.len(), 3);
        let legacy_hash = hash_file_list(&legacy_files);
        let valid = r#"{"query_id":"q","media":"m.mp4","grade":3,"start_ms":0,"end_ms":10,"anchor_ms":9}
{"query_id":"q","media":"m.mp4","grade":1,"start_ms":10,"end_ms":20}"#;
        fs::write(&path, valid).unwrap();
        let loaded = load_temporal_labels(&path, &manifest, &queries).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].anchor_ms, Some(9));
        assert_eq!(loaded[0].source, "");
        let with_moments = hash_file_list(&compute_set_files(&dir).unwrap());
        assert_ne!(legacy_hash, with_moments);
        fs::write(&path, format!("{valid}\n")).unwrap();
        assert_ne!(
            with_moments,
            hash_file_list(&compute_set_files(&dir).unwrap())
        );
        for invalid in [
            r#"{"query_id":"q","media":"m.mp4","grade":1,"start_ms":10,"end_ms":10}"#,
            r#"{"query_id":"q","media":"m.mp4","grade":1,"start_ms":10,"end_ms":1}"#,
            r#"{"query_id":"q","media":"m.mp4","grade":1,"start_ms":-1,"end_ms":1}"#,
            r#"{"query_id":"q","media":"m.mp4","grade":1,"start_ms":0.5,"end_ms":1}"#,
            r#"{"query_id":"q","media":"m.mp4","grade":1,"start_ms":0,"end_ms":1,"anchor_ms":1}"#,
            r#"{"query_id":"q","grade":1,"start_ms":0,"end_ms":1}"#,
            r#"{"query_id":"unknown","media":"m.mp4","grade":1,"start_ms":0,"end_ms":1}"#,
            r#"{"query_id":"q","media":"unknown","grade":1,"start_ms":0,"end_ms":1}"#,
            r#"{"query_id":"q","media":"m.mp4","grade":4,"start_ms":0,"end_ms":1}"#,
            r#"{"query_id":"n","media":"m.mp4","grade":1,"start_ms":0,"end_ms":1}"#,
            "invalid json",
        ] {
            fs::write(&path, invalid).unwrap();
            assert!(
                load_temporal_labels(&path, &manifest, &queries).is_err(),
                "accepted {invalid}"
            );
        }
        let duplicate = valid.lines().next().unwrap();
        fs::write(&path, format!("{duplicate}\n{duplicate}")).unwrap();
        assert!(load_temporal_labels(&path, &manifest, &queries).is_err());
        fs::remove_file(&path).unwrap();
        assert_eq!(
            legacy_hash,
            hash_file_list(&compute_set_files(&dir).unwrap())
        );
        assert_eq!(fs::read(dir.join("labels.jsonl")).unwrap(), b"labels");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn temporal_provenance_is_scoped_to_split_and_preserves_unknowns() {
        let queries: Vec<EvalQuery> = serde_json::from_value(serde_json::json!([
            {"id":"test", "query":"test", "split":"test"},
            {"id":"train", "query":"train", "split":"train"}
        ]))
        .unwrap();
        let moments: Vec<EvalMoment> = serde_json::from_value(serde_json::json!([
            {"query_id":"test", "media":"m", "grade":1, "start_ms":0, "end_ms":1, "source":"human"},
            {"query_id":"train", "media":"m", "grade":1, "start_ms":0, "end_ms":1, "source":"ai_prelabel", "reviewed_by":"reviewer"},
            {"query_id":"train", "media":"m", "grade":1, "start_ms":1, "end_ms":2}
        ])).unwrap();
        let test = audit_temporal_labels(&moments, &[&queries[0]]).unwrap();
        assert_eq!(test.total, 1);
        assert!(test.human_reviewed);
        let train = audit_temporal_labels(&moments, &[&queries[1]]).unwrap();
        assert_eq!((train.ai_prelabel, train.other), (1, 1));
        assert!(!train.human_reviewed);
        assert!(audit_temporal_labels(&moments, &[]).is_none());
    }

    #[test]
    fn temporal_scoring_preserves_positions_and_denominators() {
        fn query(id: &str, moments: Vec<EvalRankedMoment>) -> EvalRankedQuery {
            EvalRankedQuery {
                query: serde_json::from_value(serde_json::json!({"id": id, "query": id})).unwrap(),
                ranked: vec![],
                moments,
                trace: EvalTrace::default(),
                top_score: 0.0,
                took_ms: 0.0,
            }
        }
        fn result(media: &str, start: Option<i64>, end: Option<i64>) -> EvalRankedMoment {
            EvalRankedMoment {
                media: Some(media.to_owned()),
                start_ms: start,
                end_ms: end,
            }
        }
        fn gold(id: &str, media: &str, start: i64, end: i64, anchor: Option<i64>) -> EvalMoment {
            EvalMoment {
                query_id: id.to_owned(),
                media: media.to_owned(),
                grade: 1,
                start_ms: start,
                end_ms: end,
                anchor_ms: anchor,
                source: String::new(),
                annotator: String::new(),
                reviewed_by: String::new(),
                adjudicated_by: String::new(),
                guideline: String::new(),
            }
        }
        let labels = vec![
            gold("hit", "v", 0, 20, None),
            gold("wrong", "v", 0, 20, None),
            gold("cut", "v", 0, 20, None),
            gold("anchor", "v", 0, 100, Some(20)),
            gold("anchor", "v", 0, 100, Some(50)),
            gold("miss", "v", 0, 100, Some(20)),
        ];
        let queries = vec![
            query(
                "hit",
                vec![
                    result("v", Some(60000), Some(60010)),
                    result("v", Some(0), Some(10)),
                ],
            ),
            query(
                "wrong",
                vec![
                    result("other", Some(0), Some(20)),
                    result("v", Some(60000), Some(60020)),
                ],
            ),
            query(
                "cut",
                vec![
                    result("v", None, None),
                    result("v", Some(0), None),
                    result("v", Some(1), Some(1)),
                    result("v", Some(-1), Some(20)),
                    result("other", Some(0), Some(20)),
                    result("v", Some(0), Some(20)),
                ],
            ),
            query(
                "anchor",
                vec![
                    result("other", Some(1), Some(2)),
                    result("v", Some(45), None),
                    result("v", Some(20), Some(30)),
                ],
            ),
            query(
                "miss",
                vec![result("v", None, None), result("v", Some(-1), Some(10))],
            ),
            query("unjudged", vec![result("v", Some(0), Some(20))]),
        ];
        let report = score_temporal(
            &queries,
            &labels,
            &BTreeMap::from([("hit".to_owned(), "action".to_owned())]),
        );
        assert_eq!(report.summary.interval_queries, 3);
        assert_eq!(report.summary.interval_successes, 1);
        assert_eq!(report.summary.success_at_5, Some(1.0 / 3.0));
        assert_eq!(report.summary.anchor_queries, 2);
        assert_eq!(report.summary.anchor_matches, 1);
        assert_eq!(report.summary.anchor_without_match, 1);
        assert_eq!(report.summary.mean_anchor_error_ms, Some(5.0));
        assert_eq!(report.by_class["action"].success_at_5, Some(1.0));
        assert_eq!(report.by_class["unclassified"].interval_queries, 2);
        let legacy = serde_json::to_value(baseline_for_test(BTreeMap::new())).unwrap();
        assert!(legacy.get("temporal").is_none());
    }

    fn baseline_for_test(provenance: BTreeMap<String, EvalRoleProvenance>) -> EvalBaseline {
        EvalBaseline {
            version: EVAL_SET_VERSION,
            set: "eval-set".to_owned(),
            split: "dev".to_owned(),
            frozen: true,
            set_sha256: Some("deadbeef".to_owned()),
            created_at_ms: 1,
            library_db: "library.db".to_owned(),
            mode: "fast".to_owned(),
            profile: "full".to_owned(),
            label_audit: EvalLabelAudit::default(),
            model_ids: BTreeMap::from([(
                "embed_text".to_owned(),
                model_ids::EMBED_GEMMA2_TEXT.to_string(),
            )]),
            provenance,
            temporal: None,
            temporal_label_audit: None,
            summary: EvalSetSummary::default(),
            per_query: Vec::new(),
        }
    }

    #[test]
    fn legacy_baseline_without_provenance_deserializes_to_an_empty_map() {
        let legacy = baseline_for_test(BTreeMap::new());
        let json = serde_json::to_string(&legacy).expect("serialize legacy baseline");
        assert!(
            !json.contains("provenance"),
            "an empty map must stay out of the JSON (v1 shape)"
        );

        let parsed: EvalBaseline = serde_json::from_str(&json).expect("deserialize v1 baseline");
        assert_eq!(parsed, legacy);
        assert!(parsed.provenance.is_empty());
    }

    #[test]
    fn baseline_with_provenance_round_trips() {
        let provenance = BTreeMap::from([(
            "embed_vision".to_owned(),
            EvalRoleProvenance {
                model_id: "siglip2-base-224.vision@1.0@fp16".to_owned(),
                provider: "cuda".to_owned(),
                dtype: "fp16".to_owned(),
                mode: "onnx".to_owned(),
                compact: false,
                dim: None,
            },
        )]);
        let baseline = baseline_for_test(provenance.clone());
        let json = serde_json::to_string(&baseline).expect("serialize baseline");
        assert!(json.contains("\"embed_vision\""));
        let parsed: EvalBaseline = serde_json::from_str(&json).expect("deserialize baseline");
        assert_eq!(parsed, baseline);
        assert_eq!(parsed.provenance, provenance);
    }

    #[test]
    fn collect_provenance_reports_search_roles_and_index_spaces() {
        let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));
        let index = Arc::new(SqliteVecIndex::in_memory().expect("in-memory index"));
        index
            .with_conn(|conn| {
                conn.execute_batch(
                    "INSERT INTO volumes (id, label, kind) VALUES ('root:test', 'test', 'fixed');
                     INSERT INTO assets
                       (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns,
                        created_at, updated_at)
                     VALUES (1, 'root:test', 'a.jpg', 'a.jpg', 'photo', 1, 0, 0, 0);",
                )
                .map_err(|error| UvError::Database(error.to_string()))
            })
            .expect("seed asset");
        index
            .upsert(&[VectorItem {
                space: Space::Visual,
                model: ModelId("test.visual@1.0@i8"),
                dim: 8,
                data: vec![0_u8; 8],
                ref_kind: RefKind::Photo,
                ref_id: Some(1),
                asset: 1,
                scene: None,
                frame: None,
                ts_ms: None,
            }])
            .expect("store visual vector");

        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let runtime =
            SearchRuntime::from_parts(Arc::clone(&index), embedder, None, Arc::clone(&manager));
        let _text = manager
            .acquire_at(ModelRole::EmbedText, Instant::now())
            .expect("deterministic text slot");
        let _vision = manager
            .acquire_at(ModelRole::EmbedVision, Instant::now())
            .expect("deterministic vision slot");

        let provenance = collect_provenance(&runtime);
        let text = provenance.get("embed_text").expect("embed_text entry");
        assert_eq!(text.provider, "deterministic-offline");
        assert_eq!(text.mode, "deterministic");
        assert_eq!(text.dtype, "deterministic");
        assert!(!text.compact);
        assert!(text.dim.is_none());

        let visual = provenance.get("index.visual").expect("index.visual entry");
        assert_eq!(visual.model_id, "test.visual@1.0@i8");
        assert_eq!(visual.provider, "index");
        assert_eq!(visual.dtype, "i8");
        assert_eq!(visual.mode, "onnx");
        assert!(!visual.compact);
        assert_eq!(visual.dim, Some(8));
        assert!(
            !provenance.contains_key("index.text"),
            "spaces without vectors must not be invented"
        );
    }

    #[test]
    fn merge_provenance_keeps_real_roles_from_both_snapshots() {
        fn real(model: &str) -> EvalRoleProvenance {
            EvalRoleProvenance {
                model_id: model.to_owned(),
                provider: "cuda".to_owned(),
                dtype: "int8".to_owned(),
                mode: "onnx".to_owned(),
                compact: false,
                dim: None,
            }
        }
        let fallback = EvalRoleProvenance {
            model_id: "siglip2-base-224.text@1.1@int8".to_owned(),
            provider: "deterministic-offline".to_owned(),
            dtype: "deterministic".to_owned(),
            mode: "deterministic".to_owned(),
            compact: false,
            dim: None,
        };
        let mut base = BTreeMap::from([
            ("embed_text".to_owned(), fallback),
            (
                "embed_vision".to_owned(),
                real("siglip2-base-224.vision@1.1@int8"),
            ),
        ]);
        let later = BTreeMap::from([
            (
                "embed_text".to_owned(),
                real("siglip2-base-224.text@1.1@int8"),
            ),
            (
                "rerank".to_owned(),
                real("rerank.bge-reranker-v2-m3@1.0@q8"),
            ),
        ]);

        merge_provenance(&mut base, later);
        assert_eq!(base["embed_vision"].mode, "onnx");
        assert_eq!(
            base["embed_text"].mode, "onnx",
            "real evidence must replace a deterministic snapshot"
        );
        assert_eq!(base["rerank"].model_id, "rerank.bge-reranker-v2-m3@1.0@q8");
    }

    #[test]
    fn graded_metrics_reward_higher_grades() {
        let grades: HashMap<String, u8> = [
            ("a.jpg".to_owned(), 3),
            ("b.jpg".to_owned(), 1),
            ("c.jpg".to_owned(), 0),
        ]
        .into_iter()
        .collect();
        let ranked = vec!["c.jpg".to_owned(), "a.jpg".to_owned(), "b.jpg".to_owned()];
        let metrics = score_graded_ranking(&ranked, &grades);
        assert!((metrics.recall_at_10 - 1.0).abs() < 1e-9);
        assert!((metrics.recall_normalized_at_10 - 1.0).abs() < 1e-9);
        assert!((metrics.mrr_at_10 - 0.5).abs() < 1e-9);
        assert!((metrics.mrr_at_100 - 0.5).abs() < 1e-9);
        assert!((metrics.success_at_10 - 1.0).abs() < 1e-9);
        assert!((metrics.judged_at_10 - 1.0).abs() < 1e-9);
        assert!(metrics.ndcg_at_10 > 0.0 && metrics.ndcg_at_10 <= 1.0);
        let empty = score_graded_ranking(&[], &grades);
        assert_eq!(empty.recall_at_10, 0.0);
        assert_eq!(empty.mrr_at_10, 0.0);
        assert_eq!(empty.relevant_total, 2);
    }

    #[test]
    fn conventional_recall_uses_all_judged_relevant_media() {
        let mut grades: HashMap<String, u8> = (0..12)
            .map(|index| (format!("rel-{index}.jpg"), 1))
            .collect();
        grades.insert("also-relevant.jpg".to_owned(), 2);
        // Only two relevant items fit in the top-10.
        let ranked: Vec<String> = (0..8)
            .map(|index| format!("x-{index}.jpg"))
            .chain((0..2).map(|index| format!("rel-{index}.jpg")))
            .collect();
        let metrics = score_graded_ranking(&ranked, &grades);
        assert!((metrics.recall_at_10 - 2.0 / 13.0).abs() < 1e-9);
        assert!((metrics.recall_normalized_at_10 - 2.0 / 10.0).abs() < 1e-9);
        assert!((metrics.success_at_10 - 1.0).abs() < 1e-9);
        assert_eq!(metrics.hits_at_10, 2);
        assert_eq!(metrics.relevant_total, 13);
    }

    #[test]
    fn mrr_at_10_and_mrr_at_100_are_distinct() {
        let grades: HashMap<String, u8> = [("tail.jpg".to_owned(), 1)].into_iter().collect();
        let ranked: Vec<String> = (0..11)
            .map(|index| format!("x-{index}.jpg"))
            .chain(std::iter::once("tail.jpg".to_owned()))
            .collect();
        let metrics = score_graded_ranking(&ranked, &grades);
        assert_eq!(metrics.mrr_at_10, 0.0);
        assert!((metrics.mrr_at_100 - 1.0 / 12.0).abs() < 1e-9);
        assert_eq!(metrics.success_at_10, 0.0);
    }

    #[test]
    fn judged_at_10_counts_grade_zero_labels_as_judged() {
        let grades: HashMap<String, u8> = [
            ("relevant.jpg".to_owned(), 2),
            ("judged-zero.jpg".to_owned(), 0),
        ]
        .into_iter()
        .collect();
        let ranked = vec![
            "relevant.jpg".to_owned(),
            "judged-zero.jpg".to_owned(),
            "unjudged.jpg".to_owned(),
        ];
        let metrics = score_graded_ranking(&ranked, &grades);
        assert!((metrics.judged_at_10 - 2.0 / 3.0).abs() < 1e-9);
        assert_eq!(metrics.judged_top10, 2);
    }

    #[test]
    fn split_isolation_rejects_duplicate_queries_and_groups() {
        let query = |id: &str, text: &str, split: &str, group: &str| EvalQuery {
            id: id.to_owned(),
            query: text.to_owned(),
            lang: "pt-BR".to_owned(),
            split: split.to_owned(),
            negative: false,
            negative_kind: String::new(),
            group_id: group.to_owned(),
        };

        let same_text = vec![
            query("q1", "praia azul", "dev", ""),
            query("q2", "Praia  Azul!", "test", ""),
        ];
        assert!(check_split_isolation(&same_text).is_err());

        let same_group = vec![
            query("q1", "cachorro", "dev", "g-praia"),
            query("q2", "cão na praia", "validation", "g-praia"),
        ];
        assert!(check_split_isolation(&same_group).is_err());

        let same_split = vec![
            query("q1", "praia azul", "dev", "g-praia"),
            query("q2", "mar azul", "dev", "g-praia"),
        ];
        assert!(check_split_isolation(&same_split).is_ok());
    }

    #[test]
    fn risk_coverage_curve_trades_coverage_for_negative_fpr() {
        let inputs = vec![
            (false, 0.90, 1.0),
            (false, 0.20, 0.0),
            (true, 0.80, 1.0),
            (true, 0.10, 0.0),
        ];
        let curve = risk_coverage_curve(&inputs);
        assert_eq!(curve.first().map(|point| point.threshold), Some(0.0));
        assert!((curve[0].coverage - 1.0).abs() < 1e-9);
        assert!((curve[0].negative_fpr - 0.5).abs() < 1e-9);
        let point = curve
            .iter()
            .find(|point| (point.threshold - 0.80).abs() < 1e-9)
            .expect("threshold 0.8");
        assert!((point.coverage - 0.5).abs() < 1e-9);
        assert!((point.negative_fpr - 1.0).abs() < 1e-9);
        assert!((point.positive_success - 1.0).abs() < 1e-9);
        let strict = curve
            .iter()
            .find(|point| (point.threshold - 0.90).abs() < 1e-9)
            .expect("threshold 0.9");
        assert!((strict.coverage - 0.25).abs() < 1e-9);
        assert_eq!(strict.negative_fpr, 0.0);
    }

    #[test]
    fn stage_recall_tracks_each_retrieval_boundary() {
        let query = EvalQuery {
            id: "q-stage".to_owned(),
            query: "praia".to_owned(),
            lang: "pt-BR".to_owned(),
            split: "test".to_owned(),
            negative: false,
            negative_kind: String::new(),
            group_id: String::new(),
        };
        let labels = vec![
            EvalLabel {
                query_id: query.id.clone(),
                media: "a.jpg".to_owned(),
                grade: 3,
                source: "human".to_owned(),
                ..EvalLabel::default()
            },
            EvalLabel {
                query_id: query.id.clone(),
                media: "b.jpg".to_owned(),
                grade: 1,
                source: "human".to_owned(),
                ..EvalLabel::default()
            },
        ];
        let ranked = EvalRankedQuery {
            query,
            ranked: vec!["a.jpg".to_owned(), "x.jpg".to_owned()],
            moments: Vec::new(),
            trace: EvalTrace {
                channel_union: vec!["a.jpg".to_owned(), "b.jpg".to_owned(), "x.jpg".to_owned()],
                fused: vec!["a.jpg".to_owned(), "x.jpg".to_owned()],
                rerank_input: vec!["a.jpg".to_owned()],
                post_rerank: vec!["a.jpg".to_owned(), "x.jpg".to_owned()],
                aggregated: vec!["a.jpg".to_owned(), "b.jpg".to_owned(), "x.jpg".to_owned()],
                final_results: vec!["a.jpg".to_owned(), "x.jpg".to_owned()],
            },
            top_score: 1.0,
            took_ms: 1.0,
        };

        let (summary, per_query) = score_ranked_queries(&[ranked], &labels);
        let stages = &per_query[0].stage_recall_at_100;
        assert!((stages["channel_union"] - 1.0).abs() < 1e-9);
        assert!((stages["fused"] - 0.5).abs() < 1e-9);
        assert!((stages["rerank_input"] - 0.5).abs() < 1e-9);
        assert!((stages["post_rerank"] - 0.5).abs() < 1e-9);
        assert!((stages["aggregated"] - 1.0).abs() < 1e-9);
        assert!((stages["final"] - 0.5).abs() < 1e-9);
        assert!((summary.stage_recall_at_100["final"] - 0.5).abs() < 1e-9);
        assert!((summary.candidate_recall_at_100 - 0.5).abs() < 1e-9);
    }

    #[test]
    fn candidate_recall_at_k_measures_retrieval_coverage() {
        let grades: HashMap<String, u8> = [
            ("a.jpg".to_owned(), 3),
            ("b.jpg".to_owned(), 1),
            ("c.jpg".to_owned(), 0),
        ]
        .into_iter()
        .collect();

        // Two relevant media, both inside the top 100: the ranker saw every answer.
        let both = vec!["a.jpg".to_owned(), "b.jpg".to_owned()];
        assert!((candidate_recall_at_k(&both, &grades, 100) - 1.0).abs() < 1e-9);

        // Only one of the two relevant media was retrieved.
        let one = vec!["a.jpg".to_owned(), "x.jpg".to_owned()];
        assert!((candidate_recall_at_k(&one, &grades, 100) - 0.5).abs() < 1e-9);

        // A negative query has no relevant media and contributes nothing.
        let no_relevant: HashMap<String, u8> = [("c.jpg".to_owned(), 0)].into_iter().collect();
        assert_eq!(candidate_recall_at_k(&one, &no_relevant, 100), 0.0);

        // `k` bounds the candidate list, not the denominator: one of two is 0.5 at k=1.
        assert!((candidate_recall_at_k(&one, &grades, 1) - 0.5).abs() < 1e-9);
        assert_eq!(
            candidate_recall_at_k(&["x.jpg".to_owned()], &grades, 1),
            0.0
        );

        // Duplicates must not consume candidate slots nor count twice.
        let duplicated = vec!["a.jpg".to_owned(), "a.jpg".to_owned(), "b.jpg".to_owned()];
        assert!((candidate_recall_at_k(&duplicated, &grades, 2) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn legacy_baseline_without_profile_or_candidate_recall_deserializes_with_defaults() {
        let legacy = serde_json::json!({
            "version": 1,
            "set": "eval-set",
            "split": "dev",
            "frozen": false,
            "set_sha256": null,
            "created_at_ms": 1,
            "library_db": "library.db",
            "mode": "fast",
            "model_ids": {},
            "summary": {
                "queries_evaluated": 1,
                "positive_queries": 1,
                "negative_queries": 0,
                "negative_with_hits": 0,
                "recall_at_10": 0.5,
                "mrr": 0.5,
                "ndcg_at_10": 0.5,
                "judged_media": 2,
                "latency": {
                    "count": 1,
                    "min_ms": 1.0,
                    "p50_ms": 1.0,
                    "p95_ms": 1.0,
                    "p99_ms": 1.0,
                    "max_ms": 1.0,
                    "mean_ms": 1.0
                }
            },
            "per_query": [{
                "id": "q001",
                "query": "praia",
                "lang": "pt-BR",
                "split": "dev",
                "negative": false,
                "recall_at_10": 0.5,
                "mrr": 0.5,
                "ndcg_at_10": 0.5,
                "took_ms": 1.0,
                "judged": 2,
                "relevant": 2,
                "returned_top10": ["m0001.jpg"]
            }]
        });

        let parsed: EvalBaseline =
            serde_json::from_value(legacy).expect("legacy baseline without the new fields");
        assert_eq!(parsed.profile, "unknown");
        assert_eq!(parsed.summary.metrics_version, 0);
        assert_eq!(parsed.summary.candidate_recall_at_100, 0.0);
        assert_eq!(parsed.summary.mrr_at_100, 0.0);
        assert_eq!(parsed.per_query[0].candidate_recall_at_100, 0.0);
        assert_eq!(parsed.per_query[0].mrr_at_100, 0.0);
    }

    #[test]
    fn stratified_selection_is_deterministic_and_respects_count() {
        let assets: Vec<SourceAsset> = (0..10)
            .map(|index| SourceAsset {
                id: index,
                rel_path: format!("p{index}.jpg"),
                abs_path: PathBuf::from(format!("p{index}.jpg")),
                kind: if index % 3 == 0 { "video" } else { "photo" }.to_owned(),
                captured_at: Some((1_600_000_000_000_i64) + index * 86_400_000),
                width: Some(10),
                height: Some(10),
                duration_ms: None,
                caption: None,
                tags: Vec::new(),
                canonical_id: None,
            })
            .collect();
        let first = select_stratified(&assets, 4, 42);
        let second = select_stratified(&assets, 4, 42);
        let other = select_stratified(&assets, 4, 7);
        assert_eq!(first.len(), 4);
        let paths = |items: &[SourceAsset]| {
            items
                .iter()
                .map(|asset| asset.rel_path.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(paths(&first), paths(&second));
        assert_ne!(paths(&first), paths(&other));
        assert!(first.iter().any(|asset| asset.kind == "video"));
    }

    #[test]
    fn exact_duplicates_collapse_to_the_canonical() {
        let make = |id: i64, rel: &str, canonical_id: Option<i64>| SourceAsset {
            id,
            rel_path: rel.to_owned(),
            abs_path: PathBuf::from(rel),
            kind: "photo".to_owned(),
            captured_at: None,
            width: Some(10),
            height: Some(10),
            duration_ms: None,
            caption: None,
            tags: Vec::new(),
            canonical_id,
        };
        let assets = vec![
            make(1, "canonical.jpg", None),
            make(2, "copy.jpg", Some(1)),
            make(3, "orphan-copy.jpg", Some(99)),
        ];
        let (kept, collapsed) = collapse_exact_duplicates(assets);
        assert_eq!(collapsed, 1);
        assert_eq!(kept.len(), 2);
        assert!(kept.iter().any(|asset| asset.rel_path == "canonical.jpg"));
        assert!(kept.iter().any(|asset| asset.rel_path == "orphan-copy.jpg"));
        assert!(!kept.iter().any(|asset| asset.rel_path == "copy.jpg"));
    }

    #[test]
    fn caption_phrases_keep_real_contiguous_words() {
        let phrases = caption_phrases("a dog running on the beach");
        let texts: Vec<&str> = phrases.iter().map(|(text, _)| text.as_str()).collect();
        assert!(texts.contains(&"dog running"));
        assert!(!texts.contains(&"running on the"));
        assert!(!texts.contains(&"a dog"));
        assert!(contains_phrase("dog running beach", "dog running"));
        assert!(!contains_phrase("dog running beach", "running dog"));
    }

    #[test]
    fn language_detection_keeps_ptbr_and_english() {
        assert_eq!(detect_lang("pôr do sol na praia"), "pt-BR");
        assert_eq!(detect_lang("dog on the beach"), "en");
        assert_eq!(detect_lang("praia"), "und");
    }
}
