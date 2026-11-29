//! UV2-107: reproducible stage ablations over one already-frozen index.
//!
//! Unlike `eval run`, this command never ingests media. It takes a consistent SQLite backup of an
//! explicit library, opens one Deep-capable runtime over that snapshot and executes every variant
//! against the same index. The source database is opened read-only and its file hash is checked
//! before and after the run.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use rusqlite::{Connection, backup::Backup, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uv_core::{SearchMode, UvError};
use uv_db::{IndexGenerationRepo, SqliteResultExt, open_ro};
use uv_index::{RrfConfig, SearchDiversityConfig, SqliteVecIndex};
use uv_ml::{
    ModelLoadPolicy, ModelManagerConfig, ModelManifest, OrtModelManager, default_models_dir,
    embedded_default_manifest_json,
};
use uv_search::{SearchChannels, SearchPipelineConfig, SearchRuntime};

use crate::cli::EvalAblateArgs;
use crate::commands::load_asset_rel_map_canonical;
use crate::eval_set::{
    EvalBaseline, EvalLabelAudit, EvalManifest, EvalQuery, EvalRankedQuery, EvalRoleProvenance,
    EvalSetQueryResult, EvalSetSummary, audit_labels, collect_provenance,
    collect_ranked_queries_with_options, load_labels, load_manifest, load_queries,
    merge_provenance, score_ranked_queries, sha256_file, validate_set, verify_frozen_if_present,
};
use crate::fixtures::resolve_library_paths;
use crate::report::write_json_pretty;

const ABLATION_VERSION: u32 = 1;
const CANDIDATE_LIMIT: usize = 100;
const RERANK_TOP: usize = 50;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationGitInfo {
    pub commit: String,
    pub dirty: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationIndexFingerprint {
    pub schema_version: u32,
    pub published_generation: i64,
    pub vector_count: usize,
    pub counts_by_space_model_dim: BTreeMap<String, usize>,
    pub content_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationVariantConfig {
    pub id: String,
    pub label: String,
    pub mode: SearchMode,
    pub channels: SearchChannels,
    pub personalization: bool,
    pub aggregation: bool,
    pub diversity: SearchDiversityConfig,
    pub rrf: RrfConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationGridConfig {
    pub candidate_limit: usize,
    pub rerank_top: usize,
    pub diversity: SearchDiversityConfig,
    pub rrf: RrfConfig,
    pub variants: Vec<AblationVariantConfig>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationRun {
    pub config: AblationVariantConfig,
    pub rerank_invoked: bool,
    pub provenance: BTreeMap<String, EvalRoleProvenance>,
    pub summary: EvalSetSummary,
    pub by_class: BTreeMap<String, EvalSetSummary>,
    pub per_query: Vec<EvalSetQueryResult>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationBaselineRef {
    pub path: String,
    pub sha256: String,
    pub mode: String,
    pub profile: String,
    pub set_sha256: Option<String>,
    pub library_db: String,
    pub top10_by_query: BTreeMap<String, Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationParity {
    pub baseline_run_id: String,
    pub top10_exact_match: bool,
    pub matching_queries: usize,
    pub total_queries: usize,
    pub mismatched_query_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationModelFile {
    pub model_id: String,
    pub path: String,
    pub bytes: u64,
    pub declared_sha256: String,
    pub actual_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationModelSpec {
    pub model_id: String,
    pub role: String,
    pub dtype: Option<String>,
    pub preprocessing: Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationModelEvidence {
    pub manifest_path: String,
    pub manifest_sha256: String,
    pub specs: Vec<AblationModelSpec>,
    pub files: Vec<AblationModelFile>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationReport {
    pub version: u32,
    pub run_id: String,
    pub created_at_ms: i64,
    pub git: AblationGitInfo,
    pub set: String,
    pub set_sha256: String,
    pub split: String,
    pub profile: String,
    pub profile_source: String,
    pub source_library_db: String,
    pub source_db_bytes: u64,
    pub source_db_sha256_before: String,
    pub source_db_sha256_after: String,
    pub source_schema_version: u32,
    pub snapshot_db: String,
    pub snapshot_db_sha256: String,
    pub baseline: Option<AblationBaselineRef>,
    pub index_before: AblationIndexFingerprint,
    pub index_after: AblationIndexFingerprint,
    pub index_unchanged: bool,
    pub models: AblationModelEvidence,
    pub label_audit: EvalLabelAudit,
    pub query_classes: BTreeMap<String, String>,
    pub class_counts: BTreeMap<String, usize>,
    pub class_annotation_complete: bool,
    pub config: AblationGridConfig,
    pub runs: Vec<AblationRun>,
    pub parity: Option<AblationParity>,
    pub acceptance_complete: bool,
    pub limitations: Vec<String>,
}

struct SnapshotGuard(PathBuf);

impl Drop for SnapshotGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct LibrarySnapshot {
    path: PathBuf,
    sha256: String,
    _guard: SnapshotGuard,
}

/// Runs all UV2-107 variants over one consistent snapshot of an existing index.
pub fn run_eval_ablate(args: &EvalAblateArgs) -> Result<AblationReport, UvError> {
    let set = &args.set;
    let manifest = load_manifest(set)?;
    let queries = load_queries(&set.join("queries.jsonl"))?;
    let labels = load_labels(&set.join("labels.jsonl"))?;
    let label_audit = audit_labels(&labels);
    if labels.is_empty() {
        return Err(invalid(
            "labels.jsonl está vazio: eval ablate não inventa métricas",
        ));
    }
    if !label_audit.human_reviewed {
        return Err(invalid(
            "eval ablate exige qrels humanos revisados; pré-rótulos de IA não fecham G0-B",
        ));
    }
    validate_set(&manifest, &queries, &labels)?;

    let (frozen, set_sha256) = verify_frozen_if_present(set)?;
    if !frozen {
        return Err(invalid(
            "conjunto não congelado: rode eval freeze antes de ablar",
        ));
    }
    let set_sha256 = set_sha256.ok_or_else(|| invalid("frozen.json sem set_sha256"))?;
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

    let class_rows = load_query_classes(&set.join("queries.jsonl"))?;
    let mut query_classes = BTreeMap::new();
    let mut class_counts = BTreeMap::new();
    for query in &split_queries {
        let class = class_rows
            .get(&query.id)
            .cloned()
            .unwrap_or_else(|| "unclassified".to_owned());
        *class_counts.entry(class.clone()).or_insert(0) += 1;
        query_classes.insert(query.id.clone(), class);
    }
    let class_annotation_complete = class_counts.keys().all(|class| class != "unclassified");

    let (source_db, _) = resolve_library_paths(&args.library);
    if !source_db.is_file() {
        return Err(invalid(format!(
            "library database not found: {}",
            source_db.display()
        )));
    }
    let source_db_bytes = fs::metadata(&source_db)?.len();
    let source_db_sha256_before = sha256_file(&source_db)?;
    let source_schema_version = schema_version(&source_db)?;
    let snapshot = snapshot_database(&source_db)?;

    let baseline = load_baseline_ref(set, split)?;
    if let Some(reference) = &baseline {
        if reference.set_sha256.as_deref() != Some(set_sha256.as_str()) {
            return Err(invalid(
                "baseline de referência pertence a outro conjunto congelado (set_sha256 divergente)",
            ));
        }
        if reference.profile != args.profile.as_str() {
            return Err(invalid(format!(
                "baseline de referência usa perfil '{}', mas eval ablate recebeu '{}'",
                reference.profile,
                args.profile.as_str()
            )));
        }
    }
    let profile_source = if baseline.is_some() {
        "reference_baseline"
    } else {
        "operator_declared"
    };

    let require_real = args.require_real || !args.allow_deterministic;
    let manager = Arc::new(OrtModelManager::from_default_models(ModelManagerConfig {
        load_policy: if require_real {
            ModelLoadPolicy::StrictManifest
        } else {
            ModelLoadPolicy::DeterministicFallback
        },
        ..ModelManagerConfig::default()
    }));
    // Deep-capable runtime: Fast requests still use the same index/embedder, and mode enforcement
    // prevents a planner hint from silently turning a Fast ablation into Deep.
    let mut runtime =
        SearchRuntime::from_manager(&snapshot.path, manager, SearchMode::Deep, require_real)?;
    let rel_map = load_asset_rel_map_canonical(runtime.index())?;
    verify_library_matches_set(&rel_map, &manifest)?;

    let grid = build_grid();
    let index_before = index_fingerprint(runtime.index())?;
    let cancel = uv_core::CancelToken::new();
    let mut runs = Vec::with_capacity(grid.variants.len());
    for variant in &grid.variants {
        runtime
            .orchestrator_mut()
            .set_pipeline_config(SearchPipelineConfig {
                channels: variant.channels,
                personalization: variant.personalization,
            });
        let mut provenance = collect_provenance(&runtime);
        let ranked_queries = collect_ranked_queries_with_options(
            runtime.orchestrator(),
            &split_queries,
            &rel_map,
            variant.mode,
            variant.aggregation,
            true,
            &cancel,
        )?;
        let rerank_invoked = ranked_queries
            .iter()
            .any(|query| !query.trace.rerank_input.is_empty());
        merge_provenance(&mut provenance, collect_provenance(&runtime));
        let (summary, per_query) = score_ranked_queries(&ranked_queries, &labels);
        let by_class = score_by_class(&ranked_queries, &labels, &query_classes);
        runs.push(AblationRun {
            config: variant.clone(),
            rerank_invoked,
            provenance,
            summary,
            by_class,
            per_query,
        });
    }
    runtime.orchestrator_mut().flush_telemetry();

    let index_after = index_fingerprint(runtime.index())?;
    let index_unchanged = index_before == index_after;
    if !index_unchanged {
        return Err(invalid(
            "o fingerprint do índice mudou durante as ablações; o run não é reproduzível",
        ));
    }
    let source_db_sha256_after = sha256_file(&source_db)?;
    if source_db_sha256_after != source_db_sha256_before {
        return Err(invalid(
            "o library.db de origem mudou durante eval ablate; ele deveria permanecer intacto",
        ));
    }

    let parity = baseline
        .as_ref()
        .and_then(|reference| baseline_parity(reference, &runs));
    let models = capture_model_evidence(require_real)?;
    let mut limitations = Vec::new();
    if !class_annotation_complete {
        limitations.push(
            "as consultas não têm classe anotada; by_class contém apenas unclassified e o critério de tabela por classe segue pendente"
                .to_owned(),
        );
    }
    if baseline.is_none() {
        limitations.push(
            "não há baseline-<split>.json para a checagem de paridade top-10; o fingerprint do índice ainda prova que todas as variantes usaram o mesmo snapshot"
                .to_owned(),
        );
    }
    if parity
        .as_ref()
        .is_some_and(|value| !value.top10_exact_match)
    {
        limitations.push(
            "default_deep não reproduziu o top-10 do baseline de referência; investigar antes de fechar UV2-107"
                .to_owned(),
        );
    }

    let created_at_ms = uv_db::now_unix_ms();
    let git = capture_git_info();
    let run_id = format!("uv2-107-{split}-{created_at_ms}");
    let acceptance_complete = class_annotation_complete && index_unchanged;
    let report = AblationReport {
        version: ABLATION_VERSION,
        run_id,
        created_at_ms,
        git,
        set: set.display().to_string(),
        set_sha256,
        split: split.to_owned(),
        profile: args.profile.as_str().to_owned(),
        profile_source: profile_source.to_owned(),
        source_library_db: source_db.display().to_string(),
        source_db_bytes,
        source_db_sha256_before,
        source_db_sha256_after,
        source_schema_version,
        snapshot_db: snapshot.path.display().to_string(),
        snapshot_db_sha256: snapshot.sha256,
        baseline,
        index_before,
        index_after,
        index_unchanged,
        models,
        label_audit,
        query_classes,
        class_counts,
        class_annotation_complete,
        config: grid,
        runs,
        parity,
        acceptance_complete,
        limitations,
    };
    write_json_pretty(&args.out, &report)?;
    let table_path = args.out.with_extension("md");
    fs::write(&table_path, render_ablation_table(&report))?;
    Ok(report)
}

fn invalid(message: impl Into<String>) -> UvError {
    UvError::InvalidInput(message.into())
}

fn build_grid() -> AblationGridConfig {
    let rrf = RrfConfig::default();
    let diversity = SearchDiversityConfig::default();
    let all = SearchChannels::all();
    let hybrid = SearchChannels::hybrid_exact();
    let variants = vec![
        variant(
            "lexical_fast",
            "Lexical exato · Fast",
            SearchMode::Fast,
            SearchChannels::lexical(),
            true,
            true,
            &rrf,
            diversity,
        ),
        variant(
            "visual_fast",
            "Visual exato · Fast",
            SearchMode::Fast,
            SearchChannels::visual(),
            true,
            true,
            &rrf,
            diversity,
        ),
        variant(
            "hybrid_exact_fast",
            "Lexical + visual exatos · Fast",
            SearchMode::Fast,
            hybrid,
            true,
            true,
            &rrf,
            diversity,
        ),
        variant(
            "default_fast",
            "Pipeline padrão · Fast",
            SearchMode::Fast,
            all,
            true,
            true,
            &rrf,
            diversity,
        ),
        variant(
            "default_no_personalization_fast",
            "Pipeline padrão sem personalização · Fast",
            SearchMode::Fast,
            all,
            false,
            true,
            &rrf,
            diversity,
        ),
        variant(
            "default_no_aggregation_fast",
            "Pipeline padrão sem agregação temporal · Fast",
            SearchMode::Fast,
            all,
            true,
            false,
            &rrf,
            diversity,
        ),
        variant(
            "hybrid_exact_deep",
            "Lexical + visual exatos · Deep",
            SearchMode::Deep,
            hybrid,
            true,
            true,
            &rrf,
            diversity,
        ),
        variant(
            "default_deep",
            "Pipeline padrão · Deep",
            SearchMode::Deep,
            all,
            true,
            true,
            &rrf,
            diversity,
        ),
    ];
    AblationGridConfig {
        candidate_limit: CANDIDATE_LIMIT,
        rerank_top: RERANK_TOP,
        diversity,
        rrf,
        variants,
    }
}

#[allow(clippy::too_many_arguments)]
fn variant(
    id: &str,
    label: &str,
    mode: SearchMode,
    channels: SearchChannels,
    personalization: bool,
    aggregation: bool,
    rrf: &RrfConfig,
    diversity: SearchDiversityConfig,
) -> AblationVariantConfig {
    AblationVariantConfig {
        id: id.to_owned(),
        label: label.to_owned(),
        mode,
        channels,
        personalization,
        aggregation,
        diversity,
        rrf: rrf.clone(),
    }
}

pub(crate) fn load_query_classes(path: &Path) -> Result<BTreeMap<String, String>, UvError> {
    let content = fs::read_to_string(path)?;
    let mut classes = BTreeMap::new();
    for (index, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)
            .map_err(|error| invalid(format!("queries.jsonl:{index}: {error}")))?;
        let id = value
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("queries.jsonl:{index}: id ausente")))?
            .to_owned();
        let class = value
            .get("class")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("unclassified")
            .to_owned();
        if classes.insert(id.clone(), class.clone()).is_some() {
            return Err(invalid(format!("classe duplicada para a consulta {id}")));
        }
    }
    Ok(classes)
}

fn score_by_class(
    ranked_queries: &[EvalRankedQuery],
    labels: &[crate::eval_set::EvalLabel],
    query_classes: &BTreeMap<String, String>,
) -> BTreeMap<String, EvalSetSummary> {
    let mut grouped: BTreeMap<String, Vec<EvalRankedQuery>> = BTreeMap::new();
    for query in ranked_queries {
        let class = query_classes
            .get(&query.query.id)
            .cloned()
            .unwrap_or_else(|| "unclassified".to_owned());
        grouped.entry(class).or_default().push(query.clone());
    }
    grouped
        .into_iter()
        .map(|(class, queries)| (class, score_ranked_queries(&queries, labels).0))
        .collect()
}

fn verify_library_matches_set(
    rel_map: &std::collections::HashMap<uv_core::AssetId, String>,
    manifest: &EvalManifest,
) -> Result<(), UvError> {
    let expected: BTreeSet<String> = manifest
        .entries
        .iter()
        .map(|entry| entry.neutral.clone())
        .collect();
    let actual: BTreeSet<String> = rel_map.values().cloned().collect();
    if expected != actual {
        let missing: Vec<_> = expected.difference(&actual).take(10).collect();
        let extra: Vec<_> = actual.difference(&expected).take(10).collect();
        return Err(invalid(format!(
            "library não corresponde ao conjunto congelado: ausentes={missing:?}, extras={extra:?}"
        )));
    }
    Ok(())
}

fn snapshot_database(source: &Path) -> Result<LibrarySnapshot, UvError> {
    let root = std::env::temp_dir().join(format!(
        "uv2-107-{}-{}",
        std::process::id(),
        uv_db::now_unix_ms()
    ));
    fs::create_dir_all(&root)?;
    let path = root.join("library.db");
    let source_conn = open_ro(source)?;
    let mut destination =
        Connection::open(&path).map_err(|error| UvError::Database(error.to_string()))?;
    Backup::new(&source_conn, &mut destination)
        .and_then(|backup| {
            backup.run_to_completion(100, std::time::Duration::from_millis(10), None)
        })
        .map_err(|error| UvError::Database(format!("SQLite snapshot failed: {error}")))?;
    drop(destination);
    drop(source_conn);
    let sha256 = sha256_file(&path)?;
    Ok(LibrarySnapshot {
        path,
        sha256,
        _guard: SnapshotGuard(root),
    })
}

fn schema_version(path: &Path) -> Result<u32, UvError> {
    open_ro(path)?
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get::<_, u32>(0),
        )
        .map_db()
}

fn load_baseline_ref(set: &Path, split: &str) -> Result<Option<AblationBaselineRef>, UvError> {
    let path = set.join(format!("baseline-{split}.json"));
    if !path.is_file() {
        return Ok(None);
    }
    let sha256 = sha256_file(&path)?;
    let baseline: EvalBaseline = serde_json::from_str(&fs::read_to_string(&path)?)
        .map_err(|error| invalid(format!("baseline inválido em {}: {error}", path.display())))?;
    let top10_by_query = baseline
        .per_query
        .iter()
        .map(|query| (query.id.clone(), query.returned_top10.clone()))
        .collect();
    Ok(Some(AblationBaselineRef {
        path: path.display().to_string(),
        sha256,
        mode: baseline.mode,
        profile: baseline.profile,
        set_sha256: baseline.set_sha256,
        library_db: baseline.library_db,
        top10_by_query,
    }))
}

fn baseline_parity(baseline: &AblationBaselineRef, runs: &[AblationRun]) -> Option<AblationParity> {
    if baseline.mode != "deep" {
        return None;
    }
    let run = runs.iter().find(|run| run.config.id == "default_deep")?;
    let actual: BTreeMap<&str, &[String]> = run
        .per_query
        .iter()
        .map(|query| (query.id.as_str(), query.returned_top10.as_slice()))
        .collect();
    let mut matching_queries = 0;
    let mut mismatched_query_ids = Vec::new();
    for (id, expected) in &baseline.top10_by_query {
        let matches = actual
            .get(id.as_str())
            .is_some_and(|top10| *top10 == expected.as_slice());
        if matches {
            matching_queries += 1;
        } else {
            mismatched_query_ids.push(id.clone());
        }
    }
    Some(AblationParity {
        baseline_run_id: "default_deep".to_owned(),
        top10_exact_match: mismatched_query_ids.is_empty(),
        matching_queries,
        total_queries: baseline.top10_by_query.len(),
        mismatched_query_ids,
    })
}

fn capture_git_info() -> AblationGitInfo {
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| !output.stdout.is_empty());
    AblationGitInfo { commit, dirty }
}

fn capture_model_evidence(require_real: bool) -> Result<AblationModelEvidence, UvError> {
    let models_dir = default_models_dir();
    let manifest_path = models_dir.join("manifest.json");
    let (manifest, manifest_path, manifest_bytes) = if manifest_path.is_file() {
        (
            ModelManifest::load(&manifest_path).map_err(UvError::from)?,
            manifest_path,
            fs::read(models_dir.join("manifest.json"))?,
        )
    } else {
        (
            ModelManifest::parse_str(embedded_default_manifest_json()).map_err(UvError::from)?,
            PathBuf::from("<embedded>/models/manifest.json"),
            embedded_default_manifest_json().as_bytes().to_vec(),
        )
    };
    let mut hasher = Sha256::new();
    hasher.update(&manifest_bytes);
    let manifest_sha256 = hex(hasher.finalize());

    let mut specs = Vec::new();
    let mut files = Vec::new();
    for model in manifest
        .models
        .iter()
        .filter(|model| model.role == "embed" || model.role == "rerank")
    {
        specs.push(AblationModelSpec {
            model_id: model.id.clone(),
            role: model.role.clone(),
            dtype: model.dtype.clone(),
            preprocessing: json!({
                "max_tokens": model.max_tokens,
                "prefixes": model.prefixes,
                "input": model.input,
                "calibration": model.calibration,
            }),
        });
        for file in &model.files {
            let path = models_dir.join(&file.path);
            let actual_sha256 = if require_real && path.is_file() {
                let actual = sha256_file(&path)?;
                if actual != file.sha256 {
                    return Err(invalid(format!(
                        "checksum real divergente para {}: esperado {}, obtido {}",
                        path.display(),
                        file.sha256,
                        actual
                    )));
                }
                Some(actual)
            } else {
                if require_real {
                    return Err(invalid(format!(
                        "arquivo de modelo ausente para run manifest: {}",
                        path.display()
                    )));
                }
                None
            };
            files.push(AblationModelFile {
                model_id: model.id.clone(),
                path: file.path.clone(),
                bytes: file.bytes,
                declared_sha256: file.sha256.clone(),
                actual_sha256,
            });
        }
    }
    Ok(AblationModelEvidence {
        manifest_path: manifest_path.display().to_string(),
        manifest_sha256,
        specs,
        files,
    })
}

fn index_fingerprint(index: &SqliteVecIndex) -> Result<AblationIndexFingerprint, UvError> {
    index.with_conn(|conn| {
        let generation = IndexGenerationRepo::published_generation(conn)?;
        let schema_version: u32 = conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_db()?;
        let mut hasher = Sha256::new();
        hash_i64(&mut hasher, generation);
        hash_i64(&mut hasher, i64::from(schema_version));
        let mut vector_count = 0usize;

        for (space, table) in [
            ("visual", "vec_visual"),
            ("audio", "vec_audio"),
            ("text", "vec_text"),
            ("face", "vec_face"),
        ] {
            let sql = format!(
                "SELECT m.vec_rowid, m.ref_kind, m.ref_id, m.asset_id, m.scene_id, m.frame_id,
                        m.ts_ms, m.model_id, m.dim, m.created_at, v.embedding, f.embedding_f16
                 FROM vec_map m
                 JOIN {table} v ON v.rowid = m.vec_rowid
                 LEFT JOIN vec_full_blobs f ON f.space = m.space AND f.vec_rowid = m.vec_rowid
                 WHERE m.space = ?1 AND m.generation = ?2
                 ORDER BY m.vec_rowid"
            );
            let mut statement = conn.prepare(&sql).map_db()?;
            let mut rows = statement.query(params![space, generation]).map_db()?;
            while let Some(row) = rows.next().map_db()? {
                vector_count += 1;
                hash_str(&mut hasher, space);
                hash_i64(&mut hasher, row.get::<_, i64>(0).map_db()?);
                hash_str(&mut hasher, &row.get::<_, String>(1).map_db()?);
                hash_opt_i64(&mut hasher, row.get::<_, Option<i64>>(2).map_db()?);
                hash_i64(&mut hasher, row.get::<_, i64>(3).map_db()?);
                hash_opt_i64(&mut hasher, row.get::<_, Option<i64>>(4).map_db()?);
                hash_opt_i64(&mut hasher, row.get::<_, Option<i64>>(5).map_db()?);
                hash_opt_i64(&mut hasher, row.get::<_, Option<i64>>(6).map_db()?);
                hash_str(&mut hasher, &row.get::<_, String>(7).map_db()?);
                hash_i64(&mut hasher, row.get::<_, i64>(8).map_db()?);
                hash_i64(&mut hasher, row.get::<_, i64>(9).map_db()?);
                hash_bytes(&mut hasher, &row.get::<_, Vec<u8>>(10).map_db()?);
                if let Some(full) = row.get::<_, Option<Vec<u8>>>(11).map_db()? {
                    hasher.update([1]);
                    hash_bytes(&mut hasher, &full);
                } else {
                    hasher.update([0]);
                }
            }
        }

        let mut statement = conn
            .prepare(
                "SELECT space || '|' || model_id || '|' || dim, COUNT(*)
                 FROM vec_map WHERE generation = ?1 GROUP BY space, model_id, dim",
            )
            .map_db()?;
        let mut rows = statement.query(params![generation]).map_db()?;
        let mut counts_by_space_model_dim = BTreeMap::new();
        while let Some(row) = rows.next().map_db()? {
            counts_by_space_model_dim.insert(
                row.get::<_, String>(0).map_db()?,
                row.get::<_, i64>(1).map_db()? as usize,
            );
        }
        Ok(AblationIndexFingerprint {
            schema_version,
            published_generation: generation,
            vector_count,
            counts_by_space_model_dim,
            content_sha256: hex(hasher.finalize()),
        })
    })
}

fn hash_i64(hasher: &mut Sha256, value: i64) {
    hasher.update(value.to_le_bytes());
}

fn hash_opt_i64(hasher: &mut Sha256, value: Option<i64>) {
    match value {
        Some(value) => {
            hasher.update([1]);
            hash_i64(hasher, value);
        }
        None => hasher.update([0]),
    }
}

fn hash_str(hasher: &mut Sha256, value: &str) {
    hash_bytes(hasher, value.as_bytes());
}

fn hash_bytes(hasher: &mut Sha256, value: &[u8]) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Human/Markdown view of the same JSON report.
pub fn render_ablation_table(report: &AblationReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(out, "# UV2-107 — Ablações por estágio");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- Run: `{}` · split `{}` · perfil `{}` · conjunto `{}`",
        report.run_id, report.split, report.profile, report.set_sha256
    );
    let _ = writeln!(
        out,
        "- Índice: geração {} · {} vetores · fingerprint `{}` · inalterado={}",
        report.index_before.published_generation,
        report.index_before.vector_count,
        report.index_before.content_sha256,
        report.index_unchanged
    );
    let _ = writeln!(
        out,
        "- Git: `{}` · dirty={:?} · classes anotadas={}",
        report.git.commit, report.git.dirty, report.class_annotation_complete
    );
    if let Some(parity) = &report.parity {
        let _ = writeln!(
            out,
            "- Paridade `default_deep` × baseline: top-10 {}/{} · exata={}",
            parity.matching_queries, parity.total_queries, parity.top10_exact_match
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Variante | Modo | R@10 | nDCG@10 | MRR@10 | Success@10 | judged@10 | cand@100 | p50 ms | p95 ms |"
    );
    let _ = writeln!(out, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for run in &report.runs {
        let summary = &run.summary;
        let _ = writeln!(
            out,
            "| `{}` | {:?} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.2} | {:.2} |",
            run.config.id,
            run.config.mode,
            summary.recall_at_10,
            summary.ndcg_at_10,
            summary.mrr_at_10,
            summary.success_at_10,
            summary.judged_at_10,
            summary.candidate_recall_at_100,
            summary.latency.p50_ms,
            summary.latency.p95_ms
        );
    }

    let classes: BTreeSet<&str> = report
        .runs
        .iter()
        .flat_map(|run| run.by_class.keys().map(String::as_str))
        .collect();
    for class in classes {
        let _ = writeln!(out);
        let _ = writeln!(out, "## Classe `{class}`");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Variante | Consultas | Positivas | R@10 | nDCG@10 | MRR@10 | judged@10 | cand@100 |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|");
        for run in &report.runs {
            if let Some(summary) = run.by_class.get(class) {
                let _ = writeln!(
                    out,
                    "| `{}` | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |",
                    run.config.id,
                    summary.queries_evaluated,
                    summary.positive_queries,
                    summary.recall_at_10,
                    summary.ndcg_at_10,
                    summary.mrr_at_10,
                    summary.judged_at_10,
                    summary.candidate_recall_at_100
                );
            }
        }
    }

    if !report.limitations.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "## Limitações");
        for limitation in &report.limitations {
            let _ = writeln!(out, "- {limitation}");
        }
    }
    out
}
