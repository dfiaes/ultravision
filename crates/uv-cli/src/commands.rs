use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uv_core::{
    AssetFilter, AssetId, AssetKind, CancelToken, Evidence, ModelId, RgbaImage, SearchMode,
    SearchRequest, SearchToken, Space, ThumbRequest, ThumbVariant, UvError, model_ids,
};
use uv_db::{
    AssetDuplicateRepo, DbWriterActor, IndexGenerationRepo, PersonFaceRepo, PersonSummary,
    SqliteResultExt, WriterConfig, db_check, open_rw,
};
use uv_index::{
    AnnBuildReport, AnnBuildStatus, AnnQueryStats, DuplicateGroup, DuplicateMatchKind,
    DuplicateOptions, SqliteVecIndex, decode_f16_bytes, find_duplicates,
};
use uv_ingest::{
    FaceClusterOptions, IngestConfig, IngestOrchestrator, IngestProfile, IngestStats,
    MoveJournalEntry, MoveJournalMode, MoveJournalStatus, append_move_journal_entry, cluster_faces,
    same_volume, scan_directory,
};
use uv_media::{DefaultThumbnailer, content_addressed_rel_path, content_hash};
use uv_ml::{
    ModelManagerConfig, OrtModelManager, ProvisionOptions, SystemOcrEngine,
    check_system_ocr_available, detect_nvidia_cuda_hardware, ensure_cuda_runtime_provisioned,
    ensure_directml_runtime_provisioned, ensure_models_provisioned, inspect_cuda_runtime,
};
use uv_search::{QueryCacheStats, SearchOrchestrator, SearchRuntime, SearchRuntimeOptions};

use crate::ablate::{render_ablation_table, run_eval_ablate};
use crate::asr::{run_asr_transcribe, run_asr_vad};
use crate::audit::{render_eval_audit_table, run_eval_audit};
use crate::bench_scale::run_bench_scale;
use crate::bench_search_during_ingest::{
    DuringIngestReport, DuringIngestSnapshot, DuringIngestWorker,
};
use crate::calibrate::{render_calibration_table, run_eval_calibrate};
use crate::cli::{
    AnnBuildArgs, AnnCheckArgs, AnnCommand, AsrCommand, BenchAppArgs, BenchCommand, BenchFilter,
    BenchIngestArgs, BenchSearchArgs, BenchSuiteArgs, BenchThumbsArgs, Cli, CliProfile,
    CliSearchMode, Command, DbCheckArgs, DbCommand, DuplicatesArgs, EvalArgs, EvalCommand,
    EvalFeedbackCommand, IndexAction, IndexArgs, IndexGenerationArgs, IndexGenerationCommand,
    PeopleArgs, SearchArgs, SetupArgs, SpaceApplyArgs, SpaceCommand, SpaceReportArgs,
    SpaceUndoArgs,
};
use crate::eval_set::{run_eval_build, run_eval_explain, run_eval_freeze, run_eval_set};
use crate::feedback::{run_eval_feedback_export, run_eval_feedback_stats};
use crate::fixtures::{
    ensure_photos_fixture, ensure_queries_and_golden, load_labeled_queries, resolve_library_paths,
};
use crate::import_json::{ImportJsonOut, run_import_json};
use crate::library_ops::{
    IndexGenerationActionOut, run_db_backup, run_db_reset, run_db_restore, run_export_json,
    run_index_generation_abandon, run_index_generation_list, run_index_generation_publish,
};
use crate::metrics::{EvalSummary, LatencySummary, QueryEvalResult, score_query_ranking};
use crate::reindex::{IndexReindexOut, run_index_reindex};
use crate::report::{
    BuildEnvInfo, M0BenchmarkSuiteReport, render_eval_markdown, render_suite_markdown,
    write_json_pretty,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbCheckOut {
    pub library_db: String,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub schema_version: u32,
    pub journal_mode: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexOut {
    pub library_db: String,
    pub root: String,
    pub scanned: usize,
    pub added: usize,
    pub skipped_unchanged: usize,
    pub moved_or_renamed: usize,
    pub modified: usize,
    pub missing_marked: usize,
    pub restored: usize,
    pub jobs_executed: usize,
    pub jobs_skipped: usize,
    pub jobs_failed: usize,
    pub thumbs_generated: usize,
    pub embeddings_computed: usize,
    pub elapsed_ms: u128,
    pub throughput_img_s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchMomentOut {
    pub asset_id: AssetId,
    pub rel_path: String,
    pub kind: AssetKind,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub score: f32,
    pub thumbnail: Option<String>,
    pub evidence: Vec<Evidence>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchOut {
    pub query: String,
    pub mode: String,
    pub took_ms: u64,
    pub visual_hits: usize,
    pub audio_hits: usize,
    pub text_hits: usize,
    pub fts_hits: usize,
    pub face_hits: usize,
    pub reranked: usize,
    pub moments: Vec<SearchMomentOut>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchIngestOut {
    pub env: BuildEnvInfo,
    pub root: String,
    pub library_db: String,
    pub photos_ingested: usize,
    pub thumbs_generated: usize,
    pub embeddings_computed: usize,
    pub jobs_executed: usize,
    pub elapsed_ms: u128,
    pub elapsed_secs: f64,
    pub throughput_img_s: f64,
    pub pass_le_600s: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchSearchManifest {
    pub queries_sha256: String,
    pub db_bytes: u64,
    pub db_modified_unix_ms: i64,
    pub filter: String,
    /// Warm p50 budget that `pass_p50_le_60ms` is evaluated against (default 60 ms).
    #[serde(default = "default_p50_budget_ms")]
    pub p50_budget_ms: f64,
    /// Warm p95 budget that `pass_p95_lt_150ms` is evaluated against (default 150 ms).
    #[serde(default = "default_p95_budget_ms")]
    pub p95_budget_ms: f64,
    #[serde(default)]
    pub require_real: bool,
    #[serde(default)]
    pub deterministic_fallback_allowed: bool,
    #[serde(default)]
    pub benchmark_snapshot_db: Option<String>,
    #[serde(default)]
    pub benchmark_db_scope: String,
    pub index_rows: BTreeMap<String, usize>,
}

fn default_p50_budget_ms() -> f64 {
    60.0
}

fn default_p95_budget_ms() -> f64 {
    150.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HydrationReport {
    pub searches: usize,
    pub partial_assets_avg: f64,
    pub total_assets_avg: f64,
    pub partial_assets_max: usize,
    pub total_assets_max: usize,
    /// Mean SQL statements executed before the first partial (UV2-39).
    #[serde(default)]
    pub partial_queries_avg: f64,
    /// Mean SQL statements executed by hydration across the whole search (UV2-39).
    #[serde(default)]
    pub total_queries_avg: f64,
    pub rows_loaded: usize,
}

impl HydrationReport {
    fn from_samples(
        partial: &[usize],
        total: &[usize],
        partial_queries: &[usize],
        total_queries: &[usize],
    ) -> Self {
        let searches = partial.len();
        let average = |values: &[usize]| {
            if values.is_empty() {
                0.0
            } else {
                values.iter().sum::<usize>() as f64 / values.len() as f64
            }
        };
        Self {
            searches,
            partial_assets_avg: average(partial),
            total_assets_avg: average(total),
            partial_assets_max: partial.iter().copied().max().unwrap_or(0),
            total_assets_max: total.iter().copied().max().unwrap_or(0),
            partial_queries_avg: average(partial_queries),
            total_queries_avg: average(total_queries),
            rows_loaded: total.iter().sum(),
        }
    }
}

/// Mean per-stage search timings across the measured warm searches (UV2-38).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchTimingsReport {
    pub query_embed_ms_avg: f64,
    pub retrieval_ms_avg: f64,
    pub hydration_ms_avg: f64,
    pub rerank_ms_avg: f64,
    #[serde(default)]
    pub aggregation_ms_avg: f64,
}

impl SearchTimingsReport {
    fn from_samples(
        embed: &[u64],
        retrieval: &[u64],
        hydration: &[u64],
        rerank: &[u64],
        aggregation: &[u64],
    ) -> Self {
        let average = |values: &[u64]| {
            if values.is_empty() {
                0.0
            } else {
                values.iter().sum::<u64>() as f64 / values.len() as f64
            }
        };
        Self {
            query_embed_ms_avg: average(embed),
            retrieval_ms_avg: average(retrieval),
            hydration_ms_avg: average(hydration),
            rerank_ms_avg: average(rerank),
            aggregation_ms_avg: average(aggregation),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchSearchOut {
    pub env: BuildEnvInfo,
    pub queries_path: String,
    pub library_db: String,
    #[serde(default)]
    pub benchmark_snapshot_db: Option<String>,
    pub mode: String,
    pub queries_count: usize,
    pub repeat: usize,
    pub warmup: usize,
    #[serde(default)]
    pub limit: usize,
    pub cold_first_query_ms: f64,
    pub cold_pass: LatencySummary,
    pub warm: LatencySummary,
    /// `warm.p50_ms <= manifest.p50_budget_ms` (the field name predates configurable budgets).
    pub pass_p50_le_60ms: bool,
    /// `warm.p95_ms < manifest.p95_budget_ms` (the field name predates configurable budgets).
    pub pass_p95_lt_150ms: bool,
    #[serde(default)]
    pub first_partial: LatencySummary,
    #[serde(default)]
    pub pass_first_partial_p95_le_budget: bool,
    #[serde(default)]
    pub hydration: Option<HydrationReport>,
    /// Mean per-stage timings of the measured warm searches (UV2-38).
    #[serde(default)]
    pub timings: Option<SearchTimingsReport>,
    #[serde(default)]
    pub during_ingest: Option<DuringIngestReport>,
    #[serde(default)]
    pub query_cache: Option<QueryCacheStats>,
    #[serde(default)]
    pub ann: Option<AnnQueryStatsOut>,
    pub manifest: BenchSearchManifest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchThumbsOut {
    pub env: BuildEnvInfo,
    pub count: usize,
    pub cache_hits_verified: usize,
    pub elapsed_ms: f64,
    pub thumbs_per_sec: f64,
    pub thumbs_per_min: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchAppOut {
    pub env: BuildEnvInfo,
    pub library: String,
    pub synthetic: bool,
    pub assets: usize,
    pub open_ms: f64,
    pub search_p50_ms: f64,
    pub search_p95_ms: f64,
    pub search_p99_ms: f64,
    pub queries: usize,
    pub tag_coverage: f64,
    pub distinct_tags: usize,
    pub process_rss_mb: f64,
    pub grid_item_count: usize,
    pub grid_frame_p50_ms: f64,
    pub grid_frame_p99_ms: f64,
    pub grid_ram_mb: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalOut {
    pub env: BuildEnvInfo,
    pub queries_path: String,
    pub library_db: String,
    pub mode: String,
    pub summary: EvalSummary,
    pub per_query: Vec<QueryEvalResult>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupOut {
    pub library_db: Option<String>,
    pub cache_dir: Option<String>,
    pub integrity_ok: Option<bool>,
    pub foreign_keys_ok: Option<bool>,
    pub models_dir: String,
    pub manifest_path: String,
    pub verified_models: usize,
    pub downloaded_count: usize,
    pub generated_count: usize,
    pub already_verified_count: usize,
    pub ffmpeg_available: bool,
    pub ffprobe_available: bool,
    pub system_ocr_available: bool,
    pub system_ocr_engine: String,
    pub nvidia_gpu_detected: bool,
    pub nvidia_gpu_detail: String,
    pub cuda_runtime_ready: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicatesOut {
    pub library_db: String,
    pub total_groups: usize,
    pub total_duplicate_assets: usize,
    pub groups: Vec<DuplicateGroup>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeopleOut {
    pub library_db: String,
    pub total_people: usize,
    pub people: Vec<PersonSummary>,
}

/// Report of `uv-cli ann build`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnBuildOut {
    pub library_db: String,
    pub space: String,
    pub model: String,
    pub status: String,
    pub published: bool,
    pub generation: Option<i64>,
    pub dim: usize,
    pub vectors: usize,
    pub skipped: usize,
    pub ann_dir: Option<String>,
}

/// Per-space ANN publication performed by `index reindex --vectors-only --ann`.
///
/// `spaces` lists every `(space, model)` attempted with its build status; `failures` keeps the
/// builds that did not publish so the caller can print the whole report before returning an error.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexAnnReport {
    pub published_generation: i64,
    pub spaces: Vec<AnnBuildOut>,
    pub failures: Vec<String>,
}

/// `index reindex --json --ann` output: the unchanged reindex report plus the ANN refresh.
#[derive(Debug, Serialize)]
struct ReindexWithAnnOut<'a> {
    #[serde(flatten)]
    reindex: &'a IndexReindexOut,
    ann: &'a ReindexAnnReport,
}

/// Observable ANN counters copied from [`AnnQueryStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnQueryStatsOut {
    pub queries: u64,
    pub served: u64,
    pub fallbacks: u64,
    pub no_library_root: u64,
    pub no_generation: u64,
    pub no_published_index: u64,
    pub generation_mismatch: u64,
    pub corpus_mismatch: u64,
    pub dim_mismatch: u64,
    pub backend_error: u64,
    pub insufficient: u64,
}

impl From<AnnQueryStats> for AnnQueryStatsOut {
    fn from(stats: AnnQueryStats) -> Self {
        Self {
            queries: stats.queries,
            served: stats.served,
            fallbacks: stats.fallbacks(),
            no_library_root: stats.no_library_root,
            no_generation: stats.no_generation,
            no_published_index: stats.no_published_index,
            generation_mismatch: stats.generation_mismatch,
            corpus_mismatch: stats.corpus_mismatch,
            dim_mismatch: stats.dim_mismatch,
            backend_error: stats.backend_error,
            insufficient: stats.insufficient,
        }
    }
}

/// Report of `uv-cli ann check`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnnCheckOut {
    pub library_db: String,
    pub space: String,
    pub model: String,
    pub sqlite_generation: i64,
    pub ann_generation: i64,
    pub dim: usize,
    pub k: usize,
    /// Queries actually executed (at most the requested `--queries`).
    pub queries: usize,
    pub requested_queries: usize,
    pub seed: u64,
    pub recall: f64,
    /// Per-query quality: the ANN k-th distance is no worse than the exact k-th distance (plus
    /// `tie_eps`). Robust to corpora with near-duplicate vectors, where the exact top-k set is
    /// ambiguous and strict intersection under-reports quality.
    #[serde(default)]
    pub threshold_recall: f64,
    #[serde(default)]
    pub tie_eps: f32,
    pub required_recall: f64,
    pub matched: usize,
    pub compared: usize,
    pub stats: AnnQueryStatsOut,
    pub passed: bool,
    pub failure: Option<String>,
}

pub fn run_cli(cli: Cli) -> Result<(), UvError> {
    match cli.command {
        Command::Asr { action } => match action {
            AsrCommand::Transcribe(args) => {
                let out = run_asr_transcribe(&args)
                    .map_err(|err| UvError::Inference(format!("ASR adapter failed: {err}")))?;
                println!(
                    "{}",
                    serde_json::to_string(&out)
                        .map_err(|err| UvError::Inference(err.to_string()))?
                );
            }
            AsrCommand::Vad(args) => {
                let out = run_asr_vad(&args)
                    .map_err(|err| UvError::Inference(format!("VAD adapter failed: {err}")))?;
                println!(
                    "{}",
                    serde_json::to_string(&out)
                        .map_err(|err| UvError::Inference(err.to_string()))?
                );
            }
        },
        Command::Db { action } => match action {
            DbCommand::Check(args) => {
                let out = run_db_check(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "db check {}: integrity={} foreign_keys={} schema_v={} journal={}",
                        out.library_db,
                        out.integrity_ok,
                        out.foreign_keys_ok,
                        out.schema_version,
                        out.journal_mode
                    );
                }
                if !out.integrity_ok || !out.foreign_keys_ok {
                    return Err(UvError::Database("database check failed".to_owned()));
                }
            }
            DbCommand::Backup(args) => {
                let out = run_db_backup(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "db backup {} ({} bytes) from {}: integrity={} foreign_keys={} schema_v={} journal={}",
                        out.backup_path,
                        out.bytes,
                        out.source_db,
                        out.integrity_ok,
                        out.foreign_keys_ok,
                        out.schema_version,
                        out.journal_mode
                    );
                }
            }
            DbCommand::Restore(args) => {
                let out = run_db_restore(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "db restore {} ({} bytes) from {}: integrity={} foreign_keys={} schema_v={} journal={}",
                        out.library_db,
                        out.bytes,
                        out.backup_path,
                        out.integrity_ok,
                        out.foreign_keys_ok,
                        out.schema_version,
                        out.journal_mode
                    );
                }
            }
            DbCommand::Reset(args) => {
                let out = run_db_reset(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "db reset {}: removed {} file(s), cache_removed={}, integrity={} foreign_keys={} schema_v={}",
                        out.library_db,
                        out.removed_files.len(),
                        out.cache_removed,
                        out.integrity_ok,
                        out.foreign_keys_ok,
                        out.schema_version
                    );
                }
            }
        },
        Command::Index { action, args } => {
            if let Some(action) = action {
                match action {
                    IndexAction::Generation(generation) => {
                        run_index_generation_cli(generation)?;
                    }
                    IndexAction::Reindex(reindex_args) => {
                        let out = run_index_reindex(&reindex_args.reindex)?;
                        let ann_report = if reindex_args.ann {
                            Some(run_ann_after_reindex(&reindex_args.reindex.library, &out)?)
                        } else {
                            None
                        };
                        if reindex_args.reindex.json {
                            match &ann_report {
                                Some(report) => print_json_pretty(&ReindexWithAnnOut {
                                    reindex: &out,
                                    ann: report,
                                })?,
                                None => print_json_pretty(&out)?,
                            }
                        } else {
                            println!(
                                "index reindex vectors-only: generation {} -> {} (resumed={}, vectors={}, embeddings={}, elapsed={}ms)",
                                out.previous_generation,
                                out.published_generation,
                                out.resumed,
                                out.target_vector_count,
                                out.stats.embeddings_computed,
                                out.elapsed_ms
                            );
                            if let Some(report) = &ann_report {
                                for space in &report.spaces {
                                    println!(
                                        "  ann {} model {}: status={} generation={} dim={} vectors={} skipped={}",
                                        space.space,
                                        space.model,
                                        space.status,
                                        option_id(space.generation),
                                        space.dim,
                                        space.vectors,
                                        space.skipped
                                    );
                                }
                                for failure in &report.failures {
                                    eprintln!("  ann rebuild failed: {failure}");
                                }
                                println!(
                                    "  ann: {} space(s) published for generation {}",
                                    report.spaces.iter().filter(|space| space.published).count(),
                                    report.published_generation
                                );
                            }
                        }
                        if let Some(report) = &ann_report
                            && !report.failures.is_empty()
                        {
                            return Err(UvError::Other(format!(
                                "ANN rebuild after publishing SQLite generation {} failed; \
                                 published spaces: [{}]; failures: {}",
                                report.published_generation,
                                report
                                    .spaces
                                    .iter()
                                    .filter(|space| space.published)
                                    .map(|space| format!("{}:{}", space.space, space.model))
                                    .collect::<Vec<_>>()
                                    .join(", "),
                                report.failures.join("; ")
                            )));
                        }
                    }
                }
            } else {
                let out = run_index(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "indexed {} files ({} added, {} unchanged, {} thumbs, {} embeddings) in {} ms ({:.1} img/s)",
                        out.scanned,
                        out.added,
                        out.skipped_unchanged,
                        out.thumbs_generated,
                        out.embeddings_computed,
                        out.elapsed_ms,
                        out.throughput_img_s
                    );
                }
            }
        }
        Command::Ann { action } => match action {
            AnnCommand::Build(args) => {
                let out = run_ann_build(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "ann build {} (model {}): status={} generation={} dim={} vectors={} skipped={} dir={}",
                        out.space,
                        out.model,
                        out.status,
                        option_id(out.generation),
                        out.dim,
                        out.vectors,
                        out.skipped,
                        out.ann_dir.as_deref().unwrap_or("-")
                    );
                }
                if !out.published {
                    return Err(UvError::Other(format!(
                        "ann build {} for model {} returned status {}: no ANN generation is \
                         searchable; confirm the library has published vectors for this \
                         space/model and publish the SQLite index generation first",
                        out.space, out.model, out.status
                    )));
                }
            }
            AnnCommand::Check(args) => {
                let out = run_ann_check(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "ann check {} (model {}): recall@{}={:.4} strict / {:.4} k-th-distance ({}/{} matches, {} queries) | \
                         sqlite_generation={} ann_generation={} | served={} fallbacks={} \
                         [recall>={:.2}: {}]",
                        out.space,
                        out.model,
                        out.k,
                        out.recall,
                        out.threshold_recall,
                        out.matched,
                        out.compared,
                        out.queries,
                        out.sqlite_generation,
                        out.ann_generation,
                        out.stats.served,
                        out.stats.fallbacks,
                        out.required_recall,
                        if out.passed { "PASS" } else { "FAIL" }
                    );
                }
                if !out.passed {
                    return Err(UvError::Other(format!(
                        "ann check {} failed: {}",
                        out.space,
                        out.failure.as_deref().unwrap_or("unknown reason")
                    )));
                }
            }
        },
        Command::Search(args) => {
            let out = run_search(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out)
                        .map_err(|e| UvError::InvalidInput(e.to_string()))?
                );
            } else {
                println!(
                    "search {:?} [{}] returned {} moments in {} ms (visual={}, fts={}, face={})",
                    out.query,
                    out.mode,
                    out.moments.len(),
                    out.took_ms,
                    out.visual_hits,
                    out.fts_hits,
                    out.face_hits
                );
                for (rank, m) in out.moments.iter().enumerate() {
                    println!(
                        "  #{:<2} score={:.4} asset={} ({:?}) {:?}..{:?} evidence={:?}",
                        rank + 1,
                        m.score,
                        m.rel_path,
                        m.kind,
                        m.start_ms,
                        m.end_ms,
                        m.evidence
                    );
                }
            }
        }
        Command::Bench { action } => match action {
            BenchCommand::Ingest(args) => {
                let out = run_bench_ingest(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench ingest: {} photos in {:.2} s ({:.1} img/s) [target <=600s: {}]",
                        out.photos_ingested,
                        out.elapsed_secs,
                        out.throughput_img_s,
                        if out.pass_le_600s { "PASS" } else { "FAIL" }
                    );
                }
            }
            BenchCommand::Search(args) => {
                let out = run_bench_search(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench search ({} queries x {} reps, {} warmup discarded): cold_first={:.2}ms | warm p50={:.2}ms p95={:.2}ms p99={:.2}ms [p50<={}ms: {}, p95<{}ms: {}]",
                        out.queries_count,
                        out.repeat,
                        out.warmup,
                        out.cold_first_query_ms,
                        out.warm.p50_ms,
                        out.warm.p95_ms,
                        out.warm.p99_ms,
                        out.manifest.p50_budget_ms,
                        if out.pass_p50_le_60ms { "PASS" } else { "FAIL" },
                        out.manifest.p95_budget_ms,
                        if out.pass_p95_lt_150ms {
                            "PASS"
                        } else {
                            "FAIL"
                        }
                    );
                    println!(
                        "  first partial: p50={:.2}ms p95={:.2}ms p99={:.2}ms [p95<={:.0}ms: {}]",
                        out.first_partial.p50_ms,
                        out.first_partial.p95_ms,
                        out.first_partial.p99_ms,
                        args.first_card_ms,
                        if out.pass_first_partial_p95_le_budget {
                            "PASS"
                        } else {
                            "FAIL"
                        }
                    );
                    if let Some(timings) = &out.timings {
                        println!(
                            "  timings: embed={:.1}ms retrieval={:.1}ms hydrate={:.1}ms rerank={:.1}ms aggregate={:.1}ms",
                            timings.query_embed_ms_avg,
                            timings.retrieval_ms_avg,
                            timings.hydration_ms_avg,
                            timings.rerank_ms_avg,
                            timings.aggregation_ms_avg
                        );
                    }
                    if let Some(hydration) = &out.hydration {
                        println!(
                            "  hydration: partial avg={:.1} max={} q={:.1} | total avg={:.1} max={} q={:.1} | rows={} over {} searches",
                            hydration.partial_assets_avg,
                            hydration.partial_assets_max,
                            hydration.partial_queries_avg,
                            hydration.total_assets_avg,
                            hydration.total_assets_max,
                            hydration.total_queries_avg,
                            hydration.rows_loaded,
                            hydration.searches
                        );
                    }
                    if let Some(cache) = &out.query_cache {
                        println!(
                            "  query cache: hits={} misses={} insertions={} evictions={} invalidations={} capacity={}",
                            cache.hits,
                            cache.misses,
                            cache.insertions,
                            cache.evictions,
                            cache.invalidations,
                            cache.capacity
                        );
                    }
                    if let Some(ann) = &out.ann {
                        println!(
                            "  ann: queries={} served={} fallbacks={}",
                            ann.queries, ann.served, ann.fallbacks
                        );
                    }
                    if let Some(during) = &out.during_ingest {
                        println!(
                            "  during ingest real M0: added={} jobs_done={} sample_writes={} overlapped={} source_unchanged={} snapshot_cleanup={}",
                            during.ingest.added,
                            during.ingest.jobs_executed,
                            during.during_samples.job_finished_write_events
                                + during.during_samples.assets_ready_events,
                            during.overlapped_with_search_samples,
                            during.source_metadata_unchanged,
                            during.temporary_files_removed
                        );
                    }
                }
            }
            BenchCommand::Thumbs(args) => {
                let out = run_bench_thumbs(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench thumbs ({} thumbs): {:.1} ms ({:.0} thumbs/min, {:.1} thumbs/s)",
                        out.count, out.elapsed_ms, out.thumbs_per_min, out.thumbs_per_sec
                    );
                }
            }
            BenchCommand::Suite(args) => {
                let out = run_bench_suite(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "suite written to {} & {} | D2={} D3={:.2}s D4_p50={:.2}ms D4_p95={:.2}ms Recall@10={:.4}",
                        args.out.display(),
                        args.out.with_extension("md").display(),
                        out.db_check.integrity_ok && out.db_check.foreign_keys_ok,
                        out.bench_ingest.elapsed_secs,
                        out.bench_search.warm.p50_ms,
                        out.bench_search.warm.p95_ms,
                        out.eval.summary.recall_at_10
                    );
                }
            }
            BenchCommand::App(args) => {
                let out = run_bench_app(&args)?;
                if let Some(path) = &args.out {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(
                        path,
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?,
                    )?;
                }
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench app ({} assets, synthetic={}): open={:.1}ms | search p50={:.1}ms p95={:.1}ms p99={:.1}ms | tags={:.1}% ({} distintas) | rss={:.1}MB | grid p50={:.2}ms p99={:.2}ms ram={:.1}MB",
                        out.assets,
                        out.synthetic,
                        out.open_ms,
                        out.search_p50_ms,
                        out.search_p95_ms,
                        out.search_p99_ms,
                        out.tag_coverage * 100.0,
                        out.distinct_tags,
                        out.process_rss_mb,
                        out.grid_frame_p50_ms,
                        out.grid_frame_p99_ms,
                        out.grid_ram_mb
                    );
                }
            }
            BenchCommand::Scale(args) => {
                let out = run_bench_scale(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    let warm_all = out.warm.get("all").ok_or_else(|| {
                        UvError::Database("missing unfiltered warm scenario".to_owned())
                    })?;
                    println!(
                        "bench scale synthetic engineering: {} assets / {} vectors / {}d | warm all p50={:.2}ms p95={:.2}ms p99={:.2}ms | cold first={:.2}ms | RAM/vector={} B | VRAM/vector=0 B (no CUDA model) | concurrent={} | semantic_quality=not_measured | JSON={}",
                        out.manifest.asset_count,
                        out.manifest.total_vectors,
                        out.config.dim,
                        warm_all.latency.p50_ms,
                        warm_all.latency.p95_ms,
                        warm_all.latency.p99_ms,
                        out.cold
                            .get("all")
                            .map_or(0.0, |cold| cold.first_query_ms_including_open),
                        out.memory.ram_bytes_per_vector,
                        out.concurrent_ingest.as_ref().map_or_else(
                            || "disabled".to_owned(),
                            |report| format!("{} vectors", report.assets)
                        ),
                        args.out.display()
                    );
                }
            }
        },
        Command::Eval { action, args } => match action {
            Some(EvalCommand::Build(build_args)) => {
                let out = run_eval_build(&build_args)?;
                if build_args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "eval build: {} mídias, {} consultas ({} negativas) em {} [seed={}]",
                        out.media, out.queries, out.negative_queries, out.set, out.seed
                    );
                    if out.duplicates_collapsed > 0 {
                        println!(
                            "  {} duplicata(s) exata(s) substituída(s) pela canônica",
                            out.duplicates_collapsed
                        );
                    }
                    println!(
                        "  revise {} e {} (F3.12) e rode `uv-cli eval freeze --set {}`",
                        out.draft_queries, out.labels, out.set
                    );
                }
            }
            Some(EvalCommand::Freeze(freeze_args)) => {
                let out = run_eval_freeze(&freeze_args)?;
                if freeze_args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "eval freeze: {} ({} mídias, {} consultas: {} dev / {} test, {} rótulos)",
                        out.set_sha256,
                        out.media_count,
                        out.query_count,
                        out.dev_queries,
                        out.test_queries,
                        out.label_count
                    );
                    println!(
                        "  {} {}",
                        if out.already_frozen {
                            "já congelado (conteúdo idêntico):"
                        } else {
                            "congelado em"
                        },
                        out.frozen_path
                    );
                }
            }
            Some(EvalCommand::Run(run_args)) => {
                let out = run_eval_set(&run_args)?;
                if run_args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "eval run [{}] perfil={} ({} consultas: {} positivas, {} negativas) Recall@10={:.4} norm@10={:.4} Success@10={:.4} MRR@10={:.4} MRR@100={:.4} nDCG@10={:.4} judged@10={:.4} neg_fpr={:.3} cand@100={:.4} (p50={:.2}ms p95={:.2}ms) frozen={}",
                        out.split,
                        out.profile,
                        out.summary.queries_evaluated,
                        out.summary.positive_queries,
                        out.summary.negative_queries,
                        out.summary.recall_at_10,
                        out.summary.recall_normalized_at_10,
                        out.summary.success_at_10,
                        out.summary.mrr_at_10,
                        out.summary.mrr_at_100,
                        out.summary.ndcg_at_10,
                        out.summary.judged_at_10,
                        out.summary.negative_false_positive_rate,
                        out.summary.candidate_recall_at_100,
                        out.summary.latency.p50_ms,
                        out.summary.latency.p95_ms,
                        out.frozen
                    );
                    println!(
                        "  stage recall@100: union={:.3} fused={:.3} rerank_input={:.3} post_rerank={:.3} aggregated={:.3} final={:.3}",
                        out.summary
                            .stage_recall_at_100
                            .get("channel_union")
                            .copied()
                            .unwrap_or(0.0),
                        out.summary
                            .stage_recall_at_100
                            .get("fused")
                            .copied()
                            .unwrap_or(0.0),
                        out.summary
                            .stage_recall_at_100
                            .get("rerank_input")
                            .copied()
                            .unwrap_or(0.0),
                        out.summary
                            .stage_recall_at_100
                            .get("post_rerank")
                            .copied()
                            .unwrap_or(0.0),
                        out.summary
                            .stage_recall_at_100
                            .get("aggregated")
                            .copied()
                            .unwrap_or(0.0),
                        out.summary
                            .stage_recall_at_100
                            .get("final")
                            .copied()
                            .unwrap_or(0.0)
                    );
                    for result in &out.per_query {
                        println!(
                            "  {:<5} {:<4} R@10={:.3} Rnorm@10={:.3} S@10={:.0} MRR@10={:.3} MRR@100={:.3} nDCG@10={:.3} j@10={:.3} cand@100={:.3} rel={} julgadas={} {:.2}ms  {:?}",
                            result.id,
                            if result.negative { "neg" } else { "pos" },
                            result.recall_at_10,
                            result.recall_normalized_at_10,
                            result.success_at_10,
                            result.mrr_at_10,
                            result.mrr_at_100,
                            result.ndcg_at_10,
                            result.judged_at_10,
                            result.candidate_recall_at_100,
                            result.relevant,
                            result.judged,
                            result.took_ms,
                            result.query
                        );
                    }
                }
            }
            Some(EvalCommand::Ablate(ablate_args)) => {
                let out = run_eval_ablate(&ablate_args)?;
                if ablate_args.json {
                    print_json_pretty(&out)?;
                } else {
                    print!("{}", render_ablation_table(&out));
                    println!(
                        "\nJSON: {}\nTabela: {}",
                        ablate_args.out.display(),
                        ablate_args.out.with_extension("md").display()
                    );
                }
            }
            Some(EvalCommand::Explain(explain_args)) => {
                let out = run_eval_explain(&explain_args)?;
                if explain_args.json {
                    print_json_pretty(&out)?;
                } else {
                    println!(
                        "eval explain [{}] perfil={} modo={} ({} consultas)",
                        out.split,
                        out.profile,
                        out.mode,
                        out.queries.len()
                    );
                    for query in &out.queries {
                        println!(
                            "  {} {:?} neg={} rel={} judged={} j@10={:.3} cand@100={:.3}",
                            query.id,
                            query.query,
                            query.negative,
                            query.relevant,
                            query.judged,
                            query.judged_at_10,
                            query.candidate_recall_at_100
                        );
                        println!(
                            "    stage_recall@100: union={:.3} fused={:.3} rerank_input={:.3} post_rerank={:.3} aggregated={:.3} final={:.3}",
                            query
                                .stage_recall_at_100
                                .get("channel_union")
                                .copied()
                                .unwrap_or(0.0),
                            query
                                .stage_recall_at_100
                                .get("fused")
                                .copied()
                                .unwrap_or(0.0),
                            query
                                .stage_recall_at_100
                                .get("rerank_input")
                                .copied()
                                .unwrap_or(0.0),
                            query
                                .stage_recall_at_100
                                .get("post_rerank")
                                .copied()
                                .unwrap_or(0.0),
                            query
                                .stage_recall_at_100
                                .get("aggregated")
                                .copied()
                                .unwrap_or(0.0),
                            query
                                .stage_recall_at_100
                                .get("final")
                                .copied()
                                .unwrap_or(0.0)
                        );
                        println!("    final_top10: {:?}", query.final_top10);
                    }
                }
            }
            Some(EvalCommand::Calibrate(calibrate_args)) => {
                let out = run_eval_calibrate(&calibrate_args)?;
                if calibrate_args.json {
                    print_json_pretty(&out)?;
                } else {
                    print!("{}", render_calibration_table(&out));
                    println!("\nJSON: {}\nTabela: {}", out.report_path, out.table_path);
                }
            }
            Some(EvalCommand::Audit(audit_args)) => {
                let out = run_eval_audit(&audit_args)?;
                if audit_args.json {
                    print_json_pretty(&out)?;
                } else {
                    print!("{}", render_eval_audit_table(&out));
                }
            }
            Some(EvalCommand::Feedback(feedback_args)) => match feedback_args.action {
                EvalFeedbackCommand::Stats(stats_args) => {
                    let out = run_eval_feedback_stats(&stats_args)?;
                    if stats_args.json {
                        print_json_pretty(&out)?;
                    } else {
                        println!(
                            "eval feedback stats: {} julgamento(s), {} consulta(s), {} mídia(s) [relevantes={}, irrelevantes={}, com nota={}, termos={}, contexto={}] em {}",
                            out.total,
                            out.queries,
                            out.assets,
                            out.relevant,
                            out.irrelevant,
                            out.graded,
                            out.with_terms,
                            out.with_context,
                            out.library_db
                        );
                    }
                }
                EvalFeedbackCommand::Export(export_args) => {
                    let out = run_eval_feedback_export(&export_args)?;
                    if export_args.json {
                        print_json_pretty(&out)?;
                    } else {
                        println!(
                            "eval feedback export: {} rótulo(s) em {} [novos={}, atualizados={}, inalterados={}; consultas novas={}; sem consulta={}, sem mídia={}]",
                            out.written,
                            out.labels,
                            out.new,
                            out.updated,
                            out.unchanged,
                            out.new_queries,
                            out.skipped_no_query,
                            out.skipped_no_media
                        );
                    }
                }
            },
            None => {
                let out = run_eval(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "eval ({} queries): Recall@10={:.4} norm@10={:.4} Success@10={:.4} MRR@10={:.4} MRR@100={:.4} nDCG@10={:.4} (p50={:.2}ms p95={:.2}ms)",
                        out.summary.queries_evaluated,
                        out.summary.recall_at_10,
                        out.summary.recall_normalized_at_10,
                        out.summary.success_at_10,
                        out.summary.mrr_at_10,
                        out.summary.mrr_at_100,
                        out.summary.ndcg_at_10,
                        out.summary.latency.p50_ms,
                        out.summary.latency.p95_ms
                    );
                }
            }
        },
        Command::Setup(args) => {
            let out = run_setup(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!(
                    "setup complete: models={} verified={} (downloaded={}, generated={}, cached={}), ffmpeg={}, ffprobe={}, system_ocr={}",
                    out.models_dir,
                    out.verified_models,
                    out.downloaded_count,
                    out.generated_count,
                    out.already_verified_count,
                    out.ffmpeg_available,
                    out.ffprobe_available,
                    out.system_ocr_available
                );
            }
        }
        Command::Duplicates(args) => {
            let out = run_duplicates(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!(
                    "duplicates ({} groups, {} assets) in {}",
                    out.total_groups, out.total_duplicate_assets, out.library_db
                );
                for g in &out.groups {
                    println!(
                        "  [{}] kind={:?} sim={:.3} keep={} members={}",
                        g.group_id,
                        g.match_kind,
                        g.similarity,
                        g.recommended_keep_id,
                        g.assets
                            .iter()
                            .map(|a| a.rel_path.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
            }
        }
        Command::Space { action } => match action {
            SpaceCommand::Report(args) => {
                let out = run_space_report(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    print_space_report_summary(&out);
                }
            }
            SpaceCommand::Apply(args) => {
                let out = run_space_apply(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    print_space_apply_summary(&out);
                }
            }
            SpaceCommand::Undo(args) => {
                let out = run_space_undo(&args)?;
                if args.json {
                    print_json_pretty(&out)?;
                } else {
                    print_space_undo_summary(&out);
                }
            }
        },
        Command::People(args) => {
            let out = run_people(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!("people ({}) in {}", out.total_people, out.library_db);
                for p in &out.people {
                    println!(
                        "  #{} {} (assets={}, faces={}, cover_face={:?})",
                        p.id, p.name, p.asset_count, p.face_count, p.cover_face_id
                    );
                }
            }
        }
        Command::ImportJson(args) => {
            let out = run_import_json(&args)?;
            print_import_json(&out, args.json_output)?;
            if !out.errors.is_empty() {
                return Err(UvError::InvalidInput(format!(
                    "import-json terminou com {} erro(s)",
                    out.errors.len()
                )));
            }
        }
        Command::ExportJson(args) => {
            let out = run_export_json(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!(
                    "export-json {} ({} bytes) from {}: {} assets, {} detached, {} manual tags, {} AI tags, {} people, {} faces, {} stages, {} roots, next_asset_id={}",
                    out.json_path,
                    out.bytes,
                    out.library_db,
                    out.assets,
                    out.detached_assets,
                    out.tags_manual,
                    out.tags_ai,
                    out.people,
                    out.faces,
                    out.stages,
                    out.roots,
                    out.next_asset_id
                );
            }
        }
    }
    Ok(())
}

fn print_import_json(out: &ImportJsonOut, json_output: bool) -> Result<(), UvError> {
    if json_output {
        return print_json_pretty(out);
    }
    println!(
        "import-json{}: {} lidos, {} importados, {} ignorados | tags manual={} ia={} (legado ignorado={}) | pessoas={} | rostos={} (ignorados={}, embeddings={}) | derivadas={} | estágios={} (legado={})",
        if out.dry_run { " (dry-run)" } else { "" },
        out.assets_read,
        out.assets_imported,
        out.assets_skipped,
        out.tags_manual,
        out.tags_ai,
        out.tags_legacy_skipped,
        out.people,
        out.faces_imported,
        out.faces_skipped,
        out.face_embeddings,
        out.derivatives,
        out.stages_recorded,
        out.stages_legacy,
    );
    for error in &out.errors {
        eprintln!("  erro: {error}");
    }
    Ok(())
}

fn print_json_pretty<T: Serialize>(value: &T) -> Result<(), UvError> {
    println!(
        "{}",
        serde_json::to_string_pretty(value).map_err(|e| UvError::InvalidInput(e.to_string()))?
    );
    Ok(())
}

fn run_index_generation_cli(args: IndexGenerationArgs) -> Result<(), UvError> {
    match args.action {
        IndexGenerationCommand::List(list) => {
            let out = run_index_generation_list(&list)?;
            if list.json {
                return print_json_pretty(&out);
            }
            println!(
                "index generation list {}: published={} building={} ({} generation(s))",
                out.library_db,
                out.published_generation,
                option_id(out.building_generation),
                out.generations.len()
            );
            for generation in &out.generations {
                println!(
                    "  id={} state={} base={} assets={} vectors={} manifest={}",
                    generation.id,
                    generation.state,
                    option_id(generation.base_generation),
                    generation.asset_count,
                    generation.vector_count,
                    generation.manifest_sha256.as_deref().unwrap_or("-")
                );
            }
            Ok(())
        }
        IndexGenerationCommand::Publish(publish) => {
            let json = publish.json;
            let out = run_index_generation_publish(&publish)?;
            print_index_generation_action(&out, json)
        }
        IndexGenerationCommand::Abandon(abandon) => {
            let json = abandon.json;
            let out = run_index_generation_abandon(&abandon)?;
            print_index_generation_action(&out, json)
        }
    }
}

fn print_index_generation_action(
    out: &IndexGenerationActionOut,
    json: bool,
) -> Result<(), UvError> {
    if json {
        return print_json_pretty(out);
    }
    println!(
        "index generation {} {}: state={} published={} building={}",
        out.action,
        out.generation.id,
        out.generation.state,
        out.published_generation,
        option_id(out.building_generation)
    );
    Ok(())
}

fn option_id(value: Option<i64>) -> String {
    value.map_or_else(|| "-".to_owned(), |id| id.to_string())
}

/// Builds the ANN generation that matches the published SQLite generation.
pub fn run_ann_build(args: &AnnBuildArgs) -> Result<AnnBuildOut, UvError> {
    let db_path = ann_library_db(&args.library)?;
    let space = args.space.to_space();
    let index = SqliteVecIndex::open(&db_path)?;
    let model = resolve_ann_model(&index, space, args.model.as_deref())?;
    let report = index.rebuild_ann_index(space, model)?;
    Ok(AnnBuildOut::from_report(&db_path, &report))
}

/// Compares the ANN path with the exact path over deterministic real-vector queries.
pub fn run_ann_check(args: &AnnCheckArgs) -> Result<AnnCheckOut, UvError> {
    if args.k == 0 {
        return Err(UvError::InvalidInput(
            "ann check requires --k greater than zero".to_owned(),
        ));
    }
    if args.queries == 0 {
        return Err(UvError::InvalidInput(
            "ann check requires --queries greater than zero".to_owned(),
        ));
    }
    if !args.recall.is_finite() || args.recall < 0.0 {
        return Err(UvError::InvalidInput(
            "ann check --recall must be a finite, non-negative number".to_owned(),
        ));
    }
    if !args.tie_eps.is_finite() || args.tie_eps < 0.0 {
        return Err(UvError::InvalidInput(
            "ann check --tie-eps must be a finite, non-negative number".to_owned(),
        ));
    }

    let db_path = ann_library_db(&args.library)?;
    let space = args.space.to_space();
    let index = SqliteVecIndex::open(&db_path)?;
    let model = resolve_ann_model(&index, space, args.model.as_deref())?;

    let sqlite_generation = index
        .with_conn(IndexGenerationRepo::published_generation_if_supported)?
        .ok_or_else(|| {
            UvError::Other(
                "the library has no published SQLite index generation; index media first"
                    .to_owned(),
            )
        })?;
    let Some(ann_generation) = index.ann_published_generation(space, model)? else {
        return Err(ann_not_published_error(
            space,
            model,
            sqlite_generation,
            &db_path,
        ));
    };
    if ann_generation != sqlite_generation {
        return Err(UvError::Other(format!(
            "the published ANN index is generation {ann_generation} but SQLite is at generation \
             {sqlite_generation}; run `uv-cli ann build --library {} --space {} --model {}`",
            db_path.display(),
            space.as_str(),
            model
        )));
    }

    let (dim, vectors) = index.with_conn(|conn| {
        let dim = ann_dominant_dim(conn, space, model, sqlite_generation)?.ok_or_else(|| {
            UvError::Other(format!(
                "no published {} vectors were found for model {} in generation {sqlite_generation}",
                space.as_str(),
                model
            ))
        })?;
        let vectors = ann_sample_query_vectors(
            conn,
            space,
            model,
            sqlite_generation,
            dim,
            args.queries,
            args.seed,
        )?;
        Ok((dim, vectors))
    })?;
    if vectors.is_empty() {
        return Err(UvError::Other(format!(
            "the published {} generation has no decodable vectors for model {}",
            space.as_str(),
            model
        )));
    }
    let queries = vectors.len();

    // The default model is the dominant matrix model, so warm the resident matrix once: the
    // exact leg then scans memory instead of decoding every BLOB from SQLite 50 times.
    if args.model.is_none() {
        let _ = index.load_matrix(space)?;
    }

    // ANN first for every query, then the untouched exact path. `set_ann_enabled(false)`
    // guarantees the comparison runs through the old matrix/row-scan code.
    index.reset_ann_query_stats();
    index.set_ann_enabled(true);
    let mut matched = 0_usize;
    let mut compared = 0_usize;
    let mut threshold_matched = 0_usize;
    for vector in &vectors {
        let bytes = ann_query_f32_bytes(vector);
        let query = uv_core::KnnQuery {
            space,
            model,
            vector: &bytes,
            dim,
            k: args.k,
            filter: None,
        };
        let approximate = index.knn_with_full_query(&query, None)?;
        index.set_ann_enabled(false);
        let exact = index.knn_with_full_query(&query, None)?;
        index.set_ann_enabled(true);

        let expected = args.k.min(exact.len());
        if expected == 0 {
            continue;
        }
        let exact_keys: HashSet<i64> = exact
            .iter()
            .take(expected)
            .map(|neighbor| neighbor.vec_rowid)
            .collect();
        let approximate_keys: HashSet<i64> = approximate
            .iter()
            .take(args.k)
            .map(|neighbor| neighbor.vec_rowid)
            .collect();
        matched += exact_keys
            .iter()
            .filter(|vec_rowid| approximate_keys.contains(vec_rowid))
            .count();
        compared += expected;

        // Tie-aware quality: ANN's k-th distance must be at least as good as the exact k-th
        // distance (smaller is closer). Near-duplicate corpora make the strict top-k set
        // arbitrary, but a worse k-th distance is a real quality regression.
        if let (Some(ann_kth), Some(exact_kth)) =
            (approximate.get(expected - 1), exact.get(expected - 1))
            && ann_kth.distance <= exact_kth.distance + args.tie_eps
        {
            threshold_matched += 1;
        }
    }
    let stats = index.ann_query_stats();
    let recall = if compared == 0 {
        0.0
    } else {
        matched as f64 / compared as f64
    };
    let threshold_recall = if queries == 0 {
        0.0
    } else {
        threshold_matched as f64 / queries as f64
    };

    let mut failures: Vec<String> = Vec::new();
    if stats.served == 0 {
        failures.push(format!(
            "the ANN path was not served for any query (fallbacks: {})",
            stats.fallbacks()
        ));
    }
    if compared == 0 {
        failures.push("the exact path returned no neighbours to compare".to_owned());
    } else if recall < args.recall && threshold_recall < args.recall {
        failures.push(format!(
            "recall@{} {:.4} (strict) and {:.4} (k-th distance, eps {:.4}) are both below the required {:.4}",
            args.k, recall, threshold_recall, args.tie_eps, args.recall
        ));
    }
    let failure = (!failures.is_empty()).then(|| failures.join("; "));

    Ok(AnnCheckOut {
        library_db: db_path.to_string_lossy().into_owned(),
        space: space.as_str().to_owned(),
        model: model.as_str().to_owned(),
        sqlite_generation,
        ann_generation,
        dim,
        k: args.k,
        queries,
        requested_queries: args.queries,
        seed: args.seed,
        recall,
        threshold_recall,
        tie_eps: args.tie_eps,
        required_recall: args.recall,
        matched,
        compared,
        stats: stats.into(),
        passed: failure.is_none(),
        failure,
    })
}

impl AnnBuildOut {
    fn from_report(library_db: &Path, report: &AnnBuildReport) -> Self {
        Self {
            library_db: library_db.to_string_lossy().into_owned(),
            space: report.space.as_str().to_owned(),
            model: report.model.as_str().to_owned(),
            status: ann_build_status_str(report.status).to_owned(),
            published: report.is_published(),
            generation: report.generation,
            dim: report.dim,
            vectors: report.vectors,
            skipped: report.skipped,
            ann_dir: report
                .ann_dir
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
        }
    }
}

fn ann_build_status_str(status: AnnBuildStatus) -> &'static str {
    match status {
        AnnBuildStatus::Published => "published",
        AnnBuildStatus::AlreadyPublished => "already_published",
        AnnBuildStatus::SkippedNoLibraryRoot => "skipped_no_library_root",
        AnnBuildStatus::SkippedNoPublishedGeneration => "skipped_no_published_generation",
        AnnBuildStatus::SkippedEmptyCorpus => "skipped_empty_corpus",
        AnnBuildStatus::SkippedGenerationChanged => "skipped_generation_changed",
    }
}

/// Resolves `--library` to an existing, absolute `library.db`.
///
/// `:memory:` is rejected up front: the ANN store lives next to the database file.
fn ann_library_db(library: &Path) -> Result<PathBuf, UvError> {
    let raw = library.to_string_lossy();
    if raw == ":memory:" || raw.starts_with("file::memory:") {
        return Err(UvError::InvalidInput(
            "ANN commands require a file-backed library: an in-memory database has no \
             `<library>/ann` directory"
                .to_owned(),
        ));
    }
    let (db_path, _) = resolve_library_paths(library);
    if !db_path.exists() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    let db_path = if db_path.is_absolute() {
        db_path
    } else {
        std::env::current_dir()?.join(db_path)
    };
    Ok(db_path)
}

fn ann_not_published_error(
    space: Space,
    model: ModelId,
    sqlite_generation: i64,
    db_path: &Path,
) -> UvError {
    UvError::Other(format!(
        "no ANN index is published for {} model {} (SQLite generation {sqlite_generation}); \
         run `uv-cli ann build --library {} --space {} --model {}`",
        space.as_str(),
        model,
        db_path.display(),
        space.as_str(),
        model
    ))
}

/// Dense kNN channels executed by the search orchestrator, with the model each one queries.
const ANN_SEARCH_CHANNELS: [(Space, ModelId); 3] = [
    (Space::Visual, model_ids::EMBED_GEMMA2_VISION),
    (Space::Audio, model_ids::EMBED_GEMMA2_AUDIO),
    (Space::Text, model_ids::EMBED_GEMMA2_TEXT),
];

/// Enables the ANN path for a search command and returns the dense spaces it can serve.
///
/// Only spaces with vectors for the model search actually queries are required: an empty space
/// has nothing to approximate and its ANN build would be skipped as an empty corpus. A missing or
/// stale namespace is a hard error with the exact `ann build` command to run.
fn enable_ann_for_search(index: &SqliteVecIndex, db_path: &Path) -> Result<Vec<Space>, UvError> {
    if index.ann_library_root().is_none() {
        return Err(UvError::InvalidInput(
            "--ann requires a file-backed library: an in-memory database has no `<library>/ann` \
             directory"
                .to_owned(),
        ));
    }
    let generation = index
        .with_conn(IndexGenerationRepo::published_generation_if_supported)?
        .ok_or_else(|| {
            UvError::Other(
                "--ann requires a published SQLite index generation; index media first".to_owned(),
            )
        })?;

    let mut served = Vec::new();
    let mut problems = Vec::new();
    for (space, model) in ANN_SEARCH_CHANNELS {
        let vectors =
            index.with_conn(|conn| ann_generation_vector_count(conn, space, model, generation))?;
        if vectors == 0 {
            continue;
        }
        match index.ann_published_generation(space, model)? {
            Some(ann_generation) if ann_generation == generation => served.push(space),
            Some(ann_generation) => problems.push(format!(
                "{} model {}: published ANN generation {ann_generation} != SQLite generation \
                 {generation}; run `uv-cli ann build --library {} --space {} --model {}`",
                space.as_str(),
                model,
                db_path.display(),
                space.as_str(),
                model
            )),
            None => problems.push(format!(
                "{} model {}: no ANN is published for SQLite generation {generation}; run \
                 `uv-cli ann build --library {} --space {} --model {}`",
                space.as_str(),
                model,
                db_path.display(),
                space.as_str(),
                model
            )),
        }
    }

    if !problems.is_empty() {
        return Err(UvError::Other(format!(
            "--ann cannot use the ANN index: {}",
            problems.join("; ")
        )));
    }
    if served.is_empty() {
        return Err(UvError::Other(format!(
            "the published SQLite generation {generation} has no dense search vectors; --ann has \
             nothing to serve"
        )));
    }
    index.set_ann_enabled(true);
    Ok(served)
}

/// Keeps only ANN-served spaces in the dense channels of a benchmark run.
fn scope_bench_dense_channels(orchestrator: &mut SearchOrchestrator, served: &[Space]) {
    let mut config = *orchestrator.pipeline_config();
    config.channels.visual = served.contains(&Space::Visual);
    config.channels.audio = served.contains(&Space::Audio);
    config.channels.text = served.contains(&Space::Text);
    orchestrator.set_pipeline_config(config);
}

fn ann_generation_vector_count(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
) -> Result<i64, UvError> {
    let mut sql = String::from(
        "SELECT COUNT(*) FROM vec_map m
         WHERE m.space = ?1 AND m.model_id = ?2 AND m.generation = ?3",
    );
    if let Some(predicate) = ann_tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    conn.query_row(
        &sql,
        rusqlite::params![space.as_str(), model.as_str(), generation],
        |row| row.get(0),
    )
    .map_db()
}

/// Rebuilds and publishes the ANN namespace of every `(space, model)` with vectors in the
/// generation just published by `index reindex --vectors-only`.
///
/// Every pair is attempted so the printed report lists what did publish; the caller returns an
/// error only afterwards, keeping the partial success visible instead of hiding it.
fn run_ann_after_reindex(
    library: &Path,
    out: &IndexReindexOut,
) -> Result<ReindexAnnReport, UvError> {
    let db_path = ann_library_db(library)?;
    let index = SqliteVecIndex::open(&db_path)?;
    let generation = out.published_generation;
    let published_now = index
        .with_conn(IndexGenerationRepo::published_generation_if_supported)?
        .unwrap_or(generation);
    if published_now != generation {
        return Err(UvError::Database(format!(
            "published generation changed after reindex: report says {generation}, database says \
             {published_now}"
        )));
    }

    let pairs = index.with_conn(|conn| ann_dominant_pairs(conn, generation))?;
    let mut spaces = Vec::with_capacity(pairs.len());
    let mut failures = Vec::new();
    for (space, model) in pairs {
        match index.rebuild_ann_index(space, ann_model_id(&model)) {
            Ok(report) => {
                let entry = AnnBuildOut::from_report(&db_path, &report);
                if report.is_published() {
                    spaces.push(entry);
                } else {
                    failures.push(format!(
                        "{} model {}: status {} (no ANN was published)",
                        space.as_str(),
                        model,
                        entry.status
                    ));
                    spaces.push(entry);
                }
            }
            Err(error) => failures.push(format!("{} model {}: {error}", space.as_str(), model)),
        }
    }
    Ok(ReindexAnnReport {
        published_generation: generation,
        spaces,
        failures,
    })
}

/// Dominant `(space, model)` pairs of one generation, ordered by space.
fn ann_dominant_pairs(conn: &Connection, generation: i64) -> Result<Vec<(Space, String)>, UvError> {
    let mut sql = String::from(
        "SELECT m.space, m.model_id, COUNT(*) AS vectors
         FROM vec_map m
         WHERE m.generation = ?1",
    );
    if let Some(predicate) = ann_tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    sql.push_str(
        " GROUP BY m.space, m.model_id ORDER BY m.space ASC, vectors DESC, m.model_id ASC",
    );

    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map([generation], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;

    let mut pairs = Vec::new();
    let mut seen = HashSet::new();
    for (raw_space, model) in rows {
        if !seen.insert(raw_space.clone()) {
            continue;
        }
        let space = parse_ann_space(&raw_space).ok_or_else(|| {
            UvError::InvalidInput(format!("unsupported vector space in vec_map: {raw_space}"))
        })?;
        pairs.push((space, model));
    }
    Ok(pairs)
}

fn parse_ann_space(raw: &str) -> Option<Space> {
    match raw {
        "visual" => Some(Space::Visual),
        "audio" => Some(Space::Audio),
        "text" => Some(Space::Text),
        "face" => Some(Space::Face),
        _ => None,
    }
}

/// Resolves `--model`, defaulting to the dominant model of the published generation.
fn resolve_ann_model(
    index: &SqliteVecIndex,
    space: Space,
    model: Option<&str>,
) -> Result<ModelId, UvError> {
    if let Some(raw) = model {
        let raw = raw.trim();
        if raw.is_empty() {
            return Err(UvError::InvalidInput(
                "ann --model must not be empty".to_owned(),
            ));
        }
        return Ok(ann_model_id(raw));
    }
    let Some(generation) =
        index.with_conn(IndexGenerationRepo::published_generation_if_supported)?
    else {
        return Err(UvError::Other(
            "the library has no published SQLite index generation; index media first".to_owned(),
        ));
    };
    let dominant = index.with_conn(|conn| ann_dominant_model(conn, space, generation))?;
    let Some(model) = dominant else {
        return Err(UvError::Other(format!(
            "no published {} vectors were found in generation {generation}; pass --model or \
             index media first",
            space.as_str()
        )));
    };
    Ok(ann_model_id(&model))
}

/// Interns a CLI model string for the short-lived process.
///
/// [`ModelId`] borrows a `&'static str`; leaking one string per invocation is bounded and keeps
/// the ANN cache key stable for the whole command.
fn ann_model_id(raw: &str) -> ModelId {
    let interned: &'static str = Box::leak(raw.to_owned().into_boxed_str());
    ModelId::new(interned)
}

/// Dominant `model_id` of `(space, generation)`, mirroring the matrix load rule.
fn ann_dominant_model(
    conn: &Connection,
    space: Space,
    generation: i64,
) -> Result<Option<String>, UvError> {
    let mut sql = String::from(
        "
        SELECT COALESCE(LENGTH(f.embedding_f16) / 2, m.dim) AS elem_dim, m.model_id
        FROM vec_map m
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE m.space = ?1 AND m.generation = ?2
        ",
    );
    if let Some(predicate) = ann_tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    sql.push_str(
        " GROUP BY m.model_id, elem_dim
          ORDER BY COUNT(*) DESC, m.model_id ASC, elem_dim DESC
          LIMIT 1",
    );
    conn.query_row(&sql, rusqlite::params![space.as_str(), generation], |row| {
        row.get(1)
    })
    .optional()
    .map_db()
}

/// Dominant element dimension of `(space, model)`, mirroring `rebuild_ann_index`.
fn ann_dominant_dim(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
) -> Result<Option<usize>, UvError> {
    let mut sql = String::from(
        "
        SELECT COALESCE(LENGTH(f.embedding_f16) / 2, m.dim) AS elem_dim
        FROM vec_map m
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE m.space = ?1 AND m.model_id = ?2 AND m.generation = ?3
        ",
    );
    if let Some(predicate) = ann_tombstone_predicate(conn, "m")? {
        sql.push_str(&format!(" AND {predicate}"));
    }
    sql.push_str(
        " GROUP BY elem_dim
          ORDER BY COUNT(*) DESC, elem_dim DESC
          LIMIT 1",
    );
    let dim: Option<i64> = conn
        .query_row(
            &sql,
            rusqlite::params![space.as_str(), model.as_str(), generation],
            |row| row.get(0),
        )
        .optional()
        .map_db()?;
    Ok(dim
        .and_then(|dim| usize::try_from(dim).ok())
        .filter(|dim| *dim > 0))
}

/// Samples real published vectors at deterministic row offsets.
fn ann_sample_query_vectors(
    conn: &Connection,
    space: Space,
    model: ModelId,
    generation: i64,
    dim: usize,
    count: usize,
    seed: u64,
) -> Result<Vec<Vec<f32>>, UvError> {
    let table = ann_vec_table(space);
    let mut base = format!(
        "
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        LEFT JOIN vec_full_blobs f
          ON f.space = m.space AND f.vec_rowid = m.vec_rowid
        WHERE m.space = ?1 AND m.model_id = ?2 AND m.generation = ?3
          AND COALESCE(LENGTH(f.embedding_f16) / 2, m.dim) = ?4
        "
    );
    if let Some(predicate) = ann_tombstone_predicate(conn, "m")? {
        base.push_str(&format!(" AND {predicate}"));
    }

    let count_sql = format!("SELECT COUNT(*) {base}");
    let total: i64 = conn
        .query_row(
            &count_sql,
            rusqlite::params![space.as_str(), model.as_str(), generation, dim as i64],
            |row| row.get(0),
        )
        .map_db()?;
    let total = usize::try_from(total.max(0)).unwrap_or(usize::MAX);
    let offsets = ann_sample_offsets(total, count, seed);

    let row_sql = format!(
        "SELECT m.vec_rowid, v.embedding, f.embedding_f16 {base} ORDER BY m.vec_rowid LIMIT 1 OFFSET ?5"
    );
    let mut stmt = conn.prepare(&row_sql).map_db()?;
    let mut vectors = Vec::with_capacity(offsets.len());
    for offset in offsets {
        let row = stmt
            .query_row(
                rusqlite::params![
                    space.as_str(),
                    model.as_str(),
                    generation,
                    dim as i64,
                    offset as i64
                ],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, Vec<u8>>(1)?,
                        row.get::<_, Option<Vec<u8>>>(2)?,
                    ))
                },
            )
            .optional()
            .map_db()?;
        let Some((_vec_rowid, raw, full)) = row else {
            continue;
        };
        if let Some(vector) = decode_ann_query_vector(dim, &raw, full.as_deref()) {
            vectors.push(vector);
        }
    }
    Ok(vectors)
}

/// Deterministic sample without replacement (partial Fisher-Yates over an implicit array).
fn ann_sample_offsets(total: usize, count: usize, seed: u64) -> Vec<usize> {
    let take = count.min(total);
    if take == 0 {
        return Vec::new();
    }
    if take == total {
        return (0..total).collect();
    }
    let mut swapped: HashMap<usize, usize> = HashMap::with_capacity(take);
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut offsets = Vec::with_capacity(take);
    for index in 0..take {
        state = ann_splitmix64(state);
        let pick = index + (state % (total - index) as u64) as usize;
        let current = *swapped.get(&index).unwrap_or(&index);
        let picked = *swapped.get(&pick).unwrap_or(&pick);
        swapped.insert(index, picked);
        swapped.insert(pick, current);
        offsets.push(picked);
    }
    offsets.sort_unstable();
    offsets
}

fn ann_splitmix64(state: u64) -> u64 {
    let mut value = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn ann_query_f32_bytes(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Decodes one stored vector to `f32`, mirroring the ANN build layouts.
fn decode_ann_query_vector(dim: usize, raw: &[u8], full: Option<&[u8]>) -> Option<Vec<f32>> {
    if dim == 0 {
        return None;
    }
    if let Some(blob) = full {
        if blob.len() != dim * 2 {
            return None;
        }
        return Some(decode_f16_bytes(blob));
    }
    if raw.len() == dim * 4 {
        decode_ann_f32(raw)
    } else if raw.len() == dim * 2 {
        Some(decode_f16_bytes(raw))
    } else if raw.len() == dim {
        Some(
            uv_core::bytes_to_i8_vec(raw)
                .into_iter()
                .map(f32::from)
                .collect(),
        )
    } else {
        None
    }
}

fn decode_ann_f32(raw: &[u8]) -> Option<Vec<f32>> {
    let (chunks, remainder) = raw.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    let values: Vec<f32> = chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    values
        .iter()
        .all(|value| value.is_finite())
        .then_some(values)
}

/// SQL predicate shared with the index: hides rows deleted after their creation.
fn ann_tombstone_predicate(conn: &Connection, alias: &str) -> Result<Option<String>, UvError> {
    let present: bool = conn
        .query_row(
            "SELECT EXISTS(
               SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'space_journal'
             )",
            [],
            |row| row.get(0),
        )
        .map_db()?;
    if !present {
        return Ok(None);
    }
    Ok(Some(format!(
        "NOT EXISTS (
           SELECT 1 FROM space_journal j
           WHERE j.operation = 'delete'
             AND j.space = {alias}.space AND j.model_id = {alias}.model_id
             AND j.asset_id = {alias}.asset_id AND j.ref_kind = {alias}.ref_kind
             AND j.ref_id IS {alias}.ref_id AND j.scene_id IS {alias}.scene_id
             AND j.frame_id IS {alias}.frame_id AND j.ts_ms IS {alias}.ts_ms
             AND j.deleted_at_ms >= {alias}.created_at
         )"
    )))
}

fn ann_vec_table(space: Space) -> &'static str {
    match space {
        Space::Visual => "vec_visual",
        Space::Audio => "vec_audio",
        Space::Text => "vec_text",
        Space::Face => "vec_face",
    }
}

pub fn run_db_check(args: &DbCheckArgs) -> Result<DbCheckOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    let conn = open_rw(&db_path)?;
    let report = db_check(&conn)?;
    Ok(DbCheckOut {
        library_db: db_path.to_string_lossy().into_owned(),
        integrity_ok: report.integrity_ok,
        foreign_keys_ok: report.foreign_keys_ok,
        schema_version: report.schema_version,
        journal_mode: report.journal_mode,
    })
}

pub fn run_setup(args: &SetupArgs) -> Result<SetupOut, UvError> {
    let (library_db, cache_dir_str, integrity_ok, foreign_keys_ok) =
        if let Some(lib) = args.library.as_ref() {
            let (db_path, cache_dir) = resolve_library_paths(lib);
            fs::create_dir_all(&cache_dir)?;
            let conn = open_rw(&db_path)?;
            let report = db_check(&conn)?;
            if !report.integrity_ok || !report.foreign_keys_ok {
                return Err(UvError::Database(
                    "library database failed integrity/foreign_key check during setup".to_owned(),
                ));
            }
            (
                Some(db_path.to_string_lossy().into_owned()),
                Some(cache_dir.to_string_lossy().into_owned()),
                Some(report.integrity_ok),
                Some(report.foreign_keys_ok),
            )
        } else {
            (None, None, None, None)
        };

    let prov_opts = ProvisionOptions {
        allow_download: !args.offline,
        generate_compact_fallback: !args.strict,
        force_redownload: args.latest && !args.offline,
        ignore_pinned_checksum_for_remote: args.latest && !args.offline,
        ..ProvisionOptions::default()
    };
    let report = ensure_models_provisioned(args.models_dir.as_deref(), None, &prov_opts)?;

    if !args.offline {
        let _ = ensure_directml_runtime_provisioned(Some(&report.models_dir), true, &|msg| {
            eprintln!("[uv-cli setup] {msg}")
        });
    }

    let hw = detect_nvidia_cuda_hardware();
    if (args.cuda || args.bundle_cuda || (args.auto_cuda && hw.nvidia_gpu_present))
        && !args.offline
        && let Err(err) = ensure_cuda_runtime_provisioned(
            Some(&report.models_dir),
            args.bundle_cuda,
            true,
            &|msg| eprintln!("[uv-cli setup] {msg}"),
        )
    {
        if args.cuda || args.bundle_cuda {
            return Err(err);
        }
        eprintln!(
            "[uv-cli setup] aviso: falha ao baixar runtime CUDA ({err}); DirectML/CPU ativo como fallback."
        );
    }
    let cuda_status = inspect_cuda_runtime(Some(&report.models_dir));

    let ocr_engine = check_system_ocr_available();

    Ok(SetupOut {
        library_db,
        cache_dir: cache_dir_str,
        integrity_ok,
        foreign_keys_ok,
        models_dir: report.models_dir.to_string_lossy().into_owned(),
        manifest_path: report.manifest_path.to_string_lossy().into_owned(),
        verified_models: report.verified_models,
        downloaded_count: report.downloaded_count,
        generated_count: report.generated_count,
        already_verified_count: report.already_verified_count,
        ffmpeg_available: probe_cli_tool("ffmpeg"),
        ffprobe_available: probe_cli_tool("ffprobe"),
        system_ocr_available: ocr_engine != SystemOcrEngine::Unavailable,
        system_ocr_engine: ocr_engine.as_str().to_owned(),
        nvidia_gpu_detected: hw.nvidia_gpu_present,
        nvidia_gpu_detail: hw.detail,
        cuda_runtime_ready: cuda_status.ready,
    })
}

pub fn run_duplicates(args: &DuplicatesArgs) -> Result<DuplicatesOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    let conn = open_rw(&db_path)?;
    let groups = find_duplicates(
        &conn,
        &DuplicateOptions {
            phash_max_distance: args.phash_max_distance,
            visual_cosine_threshold: args.visual_threshold,
        },
    )?;
    let total_duplicate_assets = groups.iter().map(|g| g.assets.len()).sum();
    Ok(DuplicatesOut {
        library_db: db_path.to_string_lossy().into_owned(),
        total_groups: groups.len(),
        total_duplicate_assets,
        groups,
    })
}

/// Prefix of a hardlink entry written by `space apply --hardlink`.
const SPACE_LINK_PREFIX: &str = "space-link-";
/// Prefix of an undo entry written by `space undo`.
const SPACE_RESTORE_PREFIX: &str = "space-restore-";
/// Windows `MAX_PATH` limit used by the move executor; longer paths are refused.
const SPACE_MAX_PATH_CHARS: usize = 259;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceRiskOut {
    /// Stable machine-readable kind (`missing_file`, `cross_volume`, ...).
    pub kind: String,
    /// `error` (the copy cannot be used) or `warning` (it can, with a caveat).
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_id: Option<AssetId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceMemberOut {
    pub asset_id: AssetId,
    pub rel_path: String,
    pub path: String,
    pub volume_id: String,
    pub size_bytes: u64,
    pub exists: bool,
    /// `true` when the file size and 128-bit content hash still match the catalog.
    pub hash_ok: bool,
    pub same_volume_as_canonical: bool,
    /// Eligible for a same-volume hardlink in `space apply`.
    pub linkable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceGroupOut {
    pub group_id: String,
    pub content_hash: String,
    pub size_bytes: u64,
    pub canonical_asset_id: AssetId,
    pub canonical_path: String,
    pub members: Vec<SpaceMemberOut>,
    /// Copies beyond the canonical one (never fewer than zero).
    pub extra_copies: usize,
    /// Nominal bytes reclaimable if every extra copy were removed/quarantined.
    pub reclaimable_bytes: u64,
    /// Extra copies that can become hardlinks on the canonical volume.
    pub hardlinkable_copies: usize,
    pub hardlink_reclaimable_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceReportOut {
    pub library_db: String,
    pub generated_at_ms: i64,
    /// Active assets (`missing`/`ignored` excluded).
    pub assets: usize,
    /// Sum of `assets.size_bytes`; deliberately logical, not physical.
    pub total_logical_bytes: u64,
    pub exact_duplicate_groups: usize,
    /// Extra copies across every exact group (sum of `members.len() - 1`).
    pub duplicate_copies: usize,
    pub reclaimable_bytes: u64,
    pub hardlink_candidates: usize,
    pub hardlink_reclaimable_bytes: u64,
    /// Active assets without a usable 128-bit `content_hash`.
    pub assets_without_hash: usize,
    pub risks: Vec<SpaceRiskOut>,
    pub groups: Vec<SpaceGroupOut>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpaceItemStatus {
    Planned,
    Done,
    Failed,
    Skipped,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceApplyItemOut {
    pub asset_id: AssetId,
    pub canonical_asset_id: AssetId,
    pub canonical_path: String,
    pub path: String,
    pub size_bytes: u64,
    pub status: SpaceItemStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceApplyOut {
    pub library_db: String,
    pub mode: String,
    pub dry_run: bool,
    pub hardlink: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal_path: Option<String>,
    /// Eligible copies found before execution.
    pub planned: usize,
    pub hardlinked: usize,
    /// Nominal bytes reclaimed by links created in this run.
    pub bytes_reclaimed: u64,
    /// Bytes that a dry-run would reclaim.
    pub bytes_planned: u64,
    pub failed: usize,
    pub skipped: usize,
    pub report: SpaceReportOut,
    pub items: Vec<SpaceApplyItemOut>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceUndoItemOut {
    pub move_id: String,
    pub asset_id: AssetId,
    pub canonical_path: String,
    pub path: String,
    pub size_bytes: u64,
    pub status: SpaceItemStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceUndoOut {
    pub library_db: String,
    pub journal_path: String,
    pub undone: usize,
    pub failed: usize,
    pub skipped: usize,
    pub bytes_restored: u64,
    pub items: Vec<SpaceUndoItemOut>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
struct SpaceAssetRow {
    id: AssetId,
    volume_id: String,
    mount_path: String,
    rel_path: String,
    size_bytes: i64,
    content_hash: Option<[u8; 16]>,
    abs_path: PathBuf,
}

/// Reports logical size, exact duplicate groups, reclaimable bytes, and data risks.
pub fn run_space_report(args: &SpaceReportArgs) -> Result<SpaceReportOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    build_space_report(&db_path, &args.library)
}

fn build_space_report(db_path: &Path, library: &Path) -> Result<SpaceReportOut, UvError> {
    build_space_report_with_assets(db_path, library).map(|(report, _)| report)
}

fn build_space_report_with_assets(
    db_path: &Path,
    library: &Path,
) -> Result<(SpaceReportOut, Vec<SpaceAssetRow>), UvError> {
    let conn = open_rw(db_path)?;
    let (rows, invalid_hashes) = load_space_assets(&conn, library)?;
    let mut total_logical_bytes = 0_u64;
    for row in &rows {
        total_logical_bytes =
            total_logical_bytes.saturating_add(u64::try_from(row.size_bytes).unwrap_or(0));
    }
    let assets_without_hash =
        invalid_hashes + rows.iter().filter(|row| row.content_hash.is_none()).count();
    let by_id: HashMap<AssetId, &SpaceAssetRow> = rows.iter().map(|row| (row.id, row)).collect();

    // Reuse the canonical duplicate detector (uv-index) and keep only exact-hash groups: a
    // hardlink is only safe when both paths have the same bytes, never for a near-duplicate.
    // A library without any repeated hash skips the detector entirely (its near-duplicate pass is
    // quadratic and cannot produce an exact group).
    let mut seen_hashes = HashSet::new();
    let has_exact_candidates = rows
        .iter()
        .filter_map(|row| row.content_hash)
        .any(|hash| !seen_hashes.insert(hash));
    let duplicate_groups = if has_exact_candidates {
        find_duplicates(&conn, &DuplicateOptions::default())?
    } else {
        Vec::new()
    };
    let mut groups = Vec::new();
    let mut risks = Vec::new();

    for group in duplicate_groups {
        if group.match_kind != DuplicateMatchKind::ExactHash {
            continue;
        }
        // A near-duplicate edge can merge two exact-hash groups into one uv-index group. Split it
        // back by `(content_hash, size)` so a near-duplicate never blocks a safe exact pair.
        let mut exact: BTreeMap<([u8; 16], i64), Vec<&SpaceAssetRow>> = BTreeMap::new();
        for asset in &group.assets {
            if let Some(row) = by_id.get(&asset.asset_id).copied()
                && let Some(hash) = row.content_hash
            {
                exact.entry((hash, row.size_bytes)).or_default().push(row);
            }
        }
        for ((hash, declared_size), mut members) in exact {
            if members.len() < 2 {
                continue;
            }
            members.sort_by_key(|member| (space_volume_key(member), member.id));

            let size_bytes = u64::try_from(declared_size).unwrap_or(0);
            let mut volume_counts: BTreeMap<String, usize> = BTreeMap::new();
            for member in &members {
                *volume_counts.entry(space_volume_key(member)).or_default() += 1;
            }
            let best_volume = volume_counts
                .iter()
                .max_by(|(key_a, count_a), (key_b, count_b)| {
                    count_a.cmp(count_b).then_with(|| key_b.cmp(key_a))
                })
                .map(|(key, _)| key.clone());
            let canonical_id = best_volume
                .as_ref()
                .and_then(|volume| {
                    members
                        .iter()
                        .find(|member| {
                            member.id == group.recommended_keep_id
                                && &space_volume_key(member) == volume
                        })
                        .or_else(|| {
                            members
                                .iter()
                                .filter(|member| &space_volume_key(member) == volume)
                                .min_by_key(|member| member.id)
                        })
                })
                .map_or(members[0].id, |member| member.id);
            let canonical = members
                .iter()
                .find(|member| member.id == canonical_id)
                .copied()
                .unwrap_or(members[0]);

            let canonical_verify =
                verify_space_file(canonical.abs_path.as_path(), hash, size_bytes);
            let canonical_ok = canonical_verify.is_ok();
            if size_bytes == 0 {
                risks.push(SpaceRiskOut {
                kind: "zero_byte_group".to_owned(),
                severity: "warning".to_owned(),
                asset_id: Some(canonical.id),
                path: Some(canonical.abs_path.to_string_lossy().into_owned()),
                message:
                    "arquivos vazios não liberam espaço; o grupo foi mantido apenas no relatório"
                        .to_owned(),
            });
            }

            let mut out_members = Vec::with_capacity(members.len());
            for member in &members {
                let is_canonical = member.id == canonical.id;
                let exists = member.abs_path.is_file();
                let verify_error = if is_canonical {
                    canonical_verify.clone().err()
                } else if !exists {
                    Some("arquivo ausente no disco".to_owned())
                } else {
                    verify_space_file(member.abs_path.as_path(), hash, size_bytes).err()
                };
                let hash_ok = exists && verify_error.is_none();
                let same = is_canonical || space_same_volume(canonical, member);
                let same_path =
                    space_path_key(&canonical.abs_path) == space_path_key(&member.abs_path);
                let too_long =
                    member.abs_path.to_string_lossy().chars().count() > SPACE_MAX_PATH_CHARS;
                let linkable = !is_canonical
                    && canonical_ok
                    && hash_ok
                    && same
                    && !same_path
                    && size_bytes > 0
                    && !too_long;

                if let Some(error) = verify_error.as_ref() {
                    risks.push(SpaceRiskOut {
                        kind: if exists {
                            "content_changed".to_owned()
                        } else {
                            "missing_file".to_owned()
                        },
                        severity: "error".to_owned(),
                        asset_id: Some(member.id),
                        path: Some(member.abs_path.to_string_lossy().into_owned()),
                        message: error.clone(),
                    });
                }
                if !is_canonical && hash_ok {
                    if !same {
                        risks.push(SpaceRiskOut {
                            kind: "cross_volume".to_owned(),
                            severity: "warning".to_owned(),
                            asset_id: Some(member.id),
                            path: Some(member.abs_path.to_string_lossy().into_owned()),
                            message: "duplicata exata em outro volume; hardlink não é possível"
                                .to_owned(),
                        });
                    }
                    if same_path {
                        risks.push(SpaceRiskOut {
                        kind: "duplicate_path".to_owned(),
                        severity: "error".to_owned(),
                        asset_id: Some(member.id),
                        path: Some(member.abs_path.to_string_lossy().into_owned()),
                        message: "dois assets apontam para o mesmo caminho; o path não pode ser vinculado a si mesmo"
                            .to_owned(),
                    });
                    }
                    if too_long {
                        risks.push(SpaceRiskOut {
                        kind: "path_too_long".to_owned(),
                        severity: "warning".to_owned(),
                        asset_id: Some(member.id),
                        path: Some(member.abs_path.to_string_lossy().into_owned()),
                        message: format!(
                            "o caminho excede {SPACE_MAX_PATH_CHARS} caracteres; hardlink recusado"
                        ),
                    });
                    }
                }

                out_members.push(SpaceMemberOut {
                    asset_id: member.id,
                    rel_path: member.rel_path.clone(),
                    path: member.abs_path.to_string_lossy().into_owned(),
                    volume_id: member.volume_id.clone(),
                    size_bytes: u64::try_from(member.size_bytes).unwrap_or(0),
                    exists,
                    hash_ok,
                    same_volume_as_canonical: same,
                    linkable,
                    error: verify_error,
                });
            }

            let extra_copies = out_members.len().saturating_sub(1);
            let hardlinkable_copies = out_members.iter().filter(|member| member.linkable).count();
            groups.push(SpaceGroupOut {
                group_id: format!("{}_{}", group.group_id, hex::encode(hash)),
                content_hash: hex::encode(hash),
                size_bytes,
                canonical_asset_id: canonical.id,
                canonical_path: canonical.abs_path.to_string_lossy().into_owned(),
                members: out_members,
                extra_copies,
                reclaimable_bytes: size_bytes.saturating_mul(extra_copies as u64),
                hardlinkable_copies,
                hardlink_reclaimable_bytes: size_bytes.saturating_mul(hardlinkable_copies as u64),
            });
        }
    }

    if assets_without_hash > 0 {
        risks.push(SpaceRiskOut {
            kind: "hash_missing".to_owned(),
            severity: "warning".to_owned(),
            asset_id: None,
            path: None,
            message: format!(
                "{assets_without_hash} asset(s) sem content_hash válido; duplicatas exatas podem não ser detectadas"
            ),
        });
    }

    groups.sort_by(|left, right| {
        right
            .hardlink_reclaimable_bytes
            .cmp(&left.hardlink_reclaimable_bytes)
            .then_with(|| right.reclaimable_bytes.cmp(&left.reclaimable_bytes))
            .then_with(|| left.group_id.cmp(&right.group_id))
    });
    risks.sort_by(|left, right| {
        left.kind
            .cmp(&right.kind)
            .then_with(|| left.path.cmp(&right.path))
            .then_with(|| left.asset_id.cmp(&right.asset_id))
    });

    let duplicate_copies = groups.iter().map(|group| group.extra_copies).sum();
    let reclaimable_bytes = groups.iter().map(|group| group.reclaimable_bytes).sum();
    let hardlink_candidates = groups.iter().map(|group| group.hardlinkable_copies).sum();
    let hardlink_reclaimable_bytes = groups
        .iter()
        .map(|group| group.hardlink_reclaimable_bytes)
        .sum();

    let report = SpaceReportOut {
        library_db: db_path.to_string_lossy().into_owned(),
        generated_at_ms: uv_db::now_unix_ms(),
        assets: rows.len(),
        total_logical_bytes,
        exact_duplicate_groups: groups.len(),
        duplicate_copies,
        reclaimable_bytes,
        hardlink_candidates,
        hardlink_reclaimable_bytes,
        assets_without_hash,
        risks,
        groups,
    };
    Ok((report, rows))
}

fn load_space_assets(
    conn: &Connection,
    library: &Path,
) -> Result<(Vec<SpaceAssetRow>, usize), UvError> {
    let mut stmt = conn
        .prepare(
            "
            SELECT a.id, a.volume_id, a.rel_path, a.size_bytes, a.content_hash,
                   COALESCE(v.mount_path, '')
            FROM assets a
            LEFT JOIN volumes v ON v.id = a.volume_id
            WHERE a.status NOT IN ('missing', 'ignored')
            ORDER BY a.id ASC
            ",
        )
        .map_err(|error| UvError::Database(error.to_string()))?;
    let raw_rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, AssetId>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, Option<Vec<u8>>>(4)?,
                row.get::<_, String>(5)?,
            ))
        })
        .map_err(|error| UvError::Database(error.to_string()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| UvError::Database(error.to_string()))?;

    let mut rows = Vec::with_capacity(raw_rows.len());
    let mut invalid_hashes = 0_usize;
    for (id, volume_id, rel_path, size_bytes, content_hash, mount_path) in raw_rows {
        let content_hash = match content_hash {
            Some(bytes) => match <[u8; 16]>::try_from(bytes.as_slice()) {
                Ok(hash) => Some(hash),
                Err(_) => {
                    invalid_hashes += 1;
                    None
                }
            },
            None => None,
        };
        let abs_path = space_asset_path(library, &volume_id, &mount_path, &rel_path);
        rows.push(SpaceAssetRow {
            id,
            volume_id,
            mount_path,
            rel_path,
            size_bytes,
            content_hash,
            abs_path,
        });
    }
    Ok((rows, invalid_hashes))
}

fn space_asset_path(library: &Path, volume_id: &str, mount_path: &str, rel_path: &str) -> PathBuf {
    let mut candidates = Vec::with_capacity(3);
    if !mount_path.is_empty() {
        candidates.push(PathBuf::from(mount_path).join(rel_path));
    }
    if let Some(root) = volume_id.strip_prefix("root:") {
        candidates.push(PathBuf::from(root).join(rel_path));
    }
    candidates.push(library.join(rel_path));
    let chosen = candidates
        .iter()
        .find(|candidate| candidate.is_file())
        .cloned()
        .or_else(|| candidates.into_iter().next())
        .unwrap_or_else(|| library.join(rel_path));
    uv_platform::normalize_local_path(&chosen)
}

fn space_volume_key(asset: &SpaceAssetRow) -> String {
    space_volume_key_parts(&asset.volume_id, &asset.mount_path)
}

fn space_volume_key_parts(volume_id: &str, mount_path: &str) -> String {
    let raw = match volume_id.strip_prefix("root:") {
        Some(root) => root,
        None if mount_path.is_empty() => volume_id,
        None => mount_path,
    };
    let normalized = uv_platform::normalize_local_path(Path::new(raw));
    let text = normalized.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        text.to_ascii_lowercase()
    } else {
        text
    }
}

fn space_same_volume(left: &SpaceAssetRow, right: &SpaceAssetRow) -> bool {
    let left_key = space_volume_key(left);
    let right_key = space_volume_key(right);
    let keys_equal = if cfg!(windows) {
        left_key.eq_ignore_ascii_case(&right_key)
    } else {
        left_key == right_key
    };
    keys_equal && same_volume(&left.abs_path, &right.abs_path)
}

fn space_path_key(path: &Path) -> String {
    let normalized = uv_platform::normalize_local_path(path);
    let text = normalized.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        text.to_ascii_lowercase()
    } else {
        text
    }
}

fn verify_space_file(path: &Path, expected: [u8; 16], size_bytes: u64) -> Result<(), String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("arquivo inacessível ({}): {error}", path.display()))?;
    if !metadata.is_file() {
        return Err("o caminho não é um arquivo regular".to_owned());
    }
    if metadata.len() != size_bytes {
        return Err(format!(
            "tamanho divergente: catálogo={size_bytes}, disco={}",
            metadata.len()
        ));
    }
    let actual = content_hash(path)
        .map_err(|error| format!("falha ao calcular o hash de {}: {error}", path.display()))?;
    if actual != expected {
        return Err(
            "hash do conteúdo divergiu do catálogo; reindexe antes de liberar espaço".to_owned(),
        );
    }
    Ok(())
}

/// Plans or executes exact-duplicate reclamation.
pub fn run_space_apply(args: &SpaceApplyArgs) -> Result<SpaceApplyOut, UvError> {
    if !args.dry_run && !args.hardlink {
        return Err(UvError::InvalidInput(
            "space apply requer --dry-run ou --hardlink".to_owned(),
        ));
    }
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    let journal_path = args.journal.clone();
    if args.hardlink && !args.dry_run && journal_path.is_none() {
        return Err(UvError::InvalidInput(
            "space apply --hardlink requer --journal".to_owned(),
        ));
    }
    if let Some(journal) = journal_path.as_deref() {
        ensure_space_output_path("journal", journal, &space_library_protected_paths(&db_path))?;
        ensure_dedicated_space_journal(journal)?;
    }
    if let Some(report_path) = args.report.as_deref()
        && report_path.is_dir()
    {
        return Err(UvError::InvalidInput(format!(
            "--report deve ser um arquivo, não uma pasta: {}",
            report_path.display()
        )));
    }

    let mut warnings = Vec::new();
    let mut active_targets = HashSet::new();
    if args.hardlink && !args.dry_run {
        let journal = journal_path
            .as_deref()
            .ok_or_else(|| UvError::InvalidInput("journal ausente".to_owned()))?;
        let entries = read_space_journal_strict(journal, false)?;
        active_targets = active_space_link_targets(&entries);
    }

    let (report, assets) = build_space_report_with_assets(&db_path, &args.library)?;
    if let (Some(journal), Some(report_path)) = (journal_path.as_deref(), args.report.as_deref())
        && space_path_key(journal) == space_path_key(report_path)
    {
        return Err(UvError::InvalidInput(
            "--journal e --report devem ser arquivos diferentes".to_owned(),
        ));
    }
    let mut protected_paths = space_library_protected_paths(&db_path);
    protected_paths.extend(assets.iter().map(|row| space_path_key(&row.abs_path)));
    if let Some(journal) = journal_path.as_deref() {
        ensure_space_output_path("journal", journal, &protected_paths)?;
    }
    if let Some(report_path) = args.report.as_deref() {
        ensure_space_output_path("report", report_path, &protected_paths)?;
    }
    let mut out = SpaceApplyOut {
        library_db: report.library_db.clone(),
        mode: if args.dry_run {
            "dry_run".to_owned()
        } else {
            "hardlink".to_owned()
        },
        dry_run: args.dry_run,
        hardlink: args.hardlink,
        report_path: args
            .report
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        journal_path: journal_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        planned: 0,
        hardlinked: 0,
        bytes_reclaimed: 0,
        bytes_planned: 0,
        failed: 0,
        skipped: 0,
        report,
        items: Vec::new(),
        warnings: Vec::new(),
    };

    for group in &out.report.groups {
        let Some(canonical) = group
            .members
            .iter()
            .find(|member| member.asset_id == group.canonical_asset_id)
        else {
            continue;
        };
        let hash = parse_space_hash(&group.content_hash)?;
        for member in &group.members {
            if member.asset_id == canonical.asset_id {
                continue;
            }
            if !member.linkable {
                out.skipped += 1;
                out.items.push(SpaceApplyItemOut {
                    asset_id: member.asset_id,
                    canonical_asset_id: canonical.asset_id,
                    canonical_path: canonical.path.clone(),
                    path: member.path.clone(),
                    size_bytes: group.size_bytes,
                    status: SpaceItemStatus::Skipped,
                    error: Some(member.error.clone().unwrap_or_else(|| {
                        "cópia não elegível para hardlink (volume, caminho ou hash)".to_owned()
                    })),
                });
                continue;
            }
            if active_targets.contains(&space_path_key(Path::new(&member.path))) {
                out.skipped += 1;
                out.items.push(SpaceApplyItemOut {
                    asset_id: member.asset_id,
                    canonical_asset_id: canonical.asset_id,
                    canonical_path: canonical.path.clone(),
                    path: member.path.clone(),
                    size_bytes: group.size_bytes,
                    status: SpaceItemStatus::Skipped,
                    error: Some("já aplicado por uma entrada ativa do journal".to_owned()),
                });
                continue;
            }

            out.planned += 1;
            out.bytes_planned = out.bytes_planned.saturating_add(group.size_bytes);
            if args.dry_run {
                out.items.push(SpaceApplyItemOut {
                    asset_id: member.asset_id,
                    canonical_asset_id: canonical.asset_id,
                    canonical_path: canonical.path.clone(),
                    path: member.path.clone(),
                    size_bytes: group.size_bytes,
                    status: SpaceItemStatus::Planned,
                    error: None,
                });
                continue;
            }

            let journal = journal_path.as_deref().ok_or_else(|| {
                UvError::InvalidInput("space apply --hardlink requer --journal".to_owned())
            })?;
            let link_result = link_space_copy(
                Path::new(&canonical.path),
                Path::new(&member.path),
                hash,
                group.size_bytes,
            );
            match link_result {
                Ok(()) => {
                    let entry = space_link_entry(canonical, member, hash);
                    match append_move_journal_entry(journal, &entry) {
                        Ok(()) => {
                            out.hardlinked += 1;
                            out.bytes_reclaimed =
                                out.bytes_reclaimed.saturating_add(group.size_bytes);
                            out.items.push(SpaceApplyItemOut {
                                asset_id: member.asset_id,
                                canonical_asset_id: canonical.asset_id,
                                canonical_path: canonical.path.clone(),
                                path: member.path.clone(),
                                size_bytes: group.size_bytes,
                                status: SpaceItemStatus::Done,
                                error: None,
                            });
                        }
                        Err(error) => {
                            let revert = restore_independent_copy(
                                Path::new(&canonical.path),
                                Path::new(&member.path),
                                hash,
                                group.size_bytes,
                            );
                            let revert_note = match revert {
                                Ok(()) => "a cópia independente foi restaurada".to_owned(),
                                Err(revert_error) => {
                                    let warning = format!(
                                        "{}: hardlink criado, journal falhou e a reversão falhou: {revert_error}",
                                        member.path
                                    );
                                    warnings.push(warning.clone());
                                    warning
                                }
                            };
                            out.failed += 1;
                            out.items.push(SpaceApplyItemOut {
                                asset_id: member.asset_id,
                                canonical_asset_id: canonical.asset_id,
                                canonical_path: canonical.path.clone(),
                                path: member.path.clone(),
                                size_bytes: group.size_bytes,
                                status: SpaceItemStatus::Failed,
                                error: Some(format!(
                                    "falha ao gravar o journal: {error}; {revert_note}"
                                )),
                            });
                        }
                    }
                }
                Err(error) => {
                    out.failed += 1;
                    out.items.push(SpaceApplyItemOut {
                        asset_id: member.asset_id,
                        canonical_asset_id: canonical.asset_id,
                        canonical_path: canonical.path.clone(),
                        path: member.path.clone(),
                        size_bytes: group.size_bytes,
                        status: SpaceItemStatus::Failed,
                        error: Some(error),
                    });
                }
            }
        }
    }

    out.warnings = warnings;
    if let Some(path) = &args.report {
        write_json_pretty(path, &out)?;
    }
    Ok(out)
}

fn link_space_copy(
    canonical: &Path,
    duplicate: &Path,
    hash: [u8; 16],
    size_bytes: u64,
) -> Result<(), String> {
    let parent = duplicate
        .parent()
        .ok_or_else(|| "a cópia não tem pasta pai".to_owned())?;
    let temp = space_temp_path(parent, duplicate);
    fs::hard_link(canonical, &temp).map_err(|error| {
        format!(
            "criar hardlink de {} em {}: {error}",
            canonical.display(),
            temp.display()
        )
    })?;
    let result = (|| -> Result<(), String> {
        verify_space_file(&temp, hash, size_bytes)?;
        fs::rename(&temp, duplicate).map_err(|error| {
            format!(
                "substituir a cópia {} pelo hardlink: {error}",
                duplicate.display()
            )
        })?;
        if let Err(error) = verify_space_file(duplicate, hash, size_bytes) {
            let revert = restore_independent_copy(canonical, duplicate, hash, size_bytes);
            let note = match revert {
                Ok(()) => "a cópia independente foi restaurada".to_owned(),
                Err(revert_error) => {
                    format!("a reversão também falhou: {revert_error}")
                }
            };
            return Err(format!("verificação pós-hardlink falhou: {error}; {note}"));
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn restore_independent_copy(
    canonical: &Path,
    duplicate: &Path,
    hash: [u8; 16],
    size_bytes: u64,
) -> Result<(), String> {
    let parent = duplicate
        .parent()
        .ok_or_else(|| "a cópia não tem pasta pai".to_owned())?;
    let temp = space_temp_path(parent, duplicate);
    let result = (|| -> Result<(), String> {
        let mut input = File::open(canonical)
            .map_err(|error| format!("abrir a canônica {}: {error}", canonical.display()))?;
        let mut output = File::options()
            .create_new(true)
            .write(true)
            .open(&temp)
            .map_err(|error| format!("criar {}: {error}", temp.display()))?;
        std::io::copy(&mut input, &mut output)
            .map_err(|error| format!("copiar {}: {error}", canonical.display()))?;
        output
            .sync_all()
            .map_err(|error| format!("sincronizar {}: {error}", temp.display()))?;
        drop(output);
        verify_space_file(&temp, hash, size_bytes)?;
        fs::rename(&temp, duplicate).map_err(|error| {
            format!(
                "restaurar a cópia independente em {}: {error}",
                duplicate.display()
            )
        })?;
        verify_space_file(duplicate, hash, size_bytes)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn space_temp_path(parent: &Path, duplicate: &Path) -> PathBuf {
    let stamp = uv_db::now_unix_ms();
    let name = duplicate
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "copia".to_owned());
    for attempt in 0..1000_u32 {
        let candidate = parent.join(format!(
            ".uv-space-{}-{stamp}-{attempt}-{name}.tmp",
            std::process::id()
        ));
        if candidate.symlink_metadata().is_err() {
            return candidate;
        }
    }
    parent.join(format!(
        ".uv-space-{}-{stamp}-{name}.tmp",
        std::process::id()
    ))
}

fn space_link_entry(
    canonical: &SpaceMemberOut,
    duplicate: &SpaceMemberOut,
    hash: [u8; 16],
) -> MoveJournalEntry {
    let now_ms = uv_db::now_unix_ms();
    MoveJournalEntry {
        move_id: space_move_id(
            "space-link",
            Path::new(&canonical.path),
            Path::new(&duplicate.path),
            "",
            now_ms,
        ),
        asset_id: duplicate.asset_id,
        source: canonical.path.clone(),
        target: duplicate.path.clone(),
        content_hash: hex::encode(hash),
        mode: MoveJournalMode::Copy,
        timestamp_ms: now_ms,
        status: MoveJournalStatus::Done,
        error: None,
        from_volume_id: Some(canonical.volume_id.clone()),
        from_rel_path: Some(canonical.rel_path.clone()),
        to_volume_id: Some(duplicate.volume_id.clone()),
        to_rel_path: Some(duplicate.rel_path.clone()),
        undo_of: None,
    }
}

fn space_restore_entry(
    link: &MoveJournalEntry,
    status: MoveJournalStatus,
    error: Option<String>,
) -> MoveJournalEntry {
    let now_ms = uv_db::now_unix_ms();
    MoveJournalEntry {
        move_id: space_move_id(
            "space-restore",
            Path::new(&link.source),
            Path::new(&link.target),
            &link.move_id,
            now_ms,
        ),
        asset_id: link.asset_id,
        source: link.source.clone(),
        target: link.target.clone(),
        content_hash: link.content_hash.clone(),
        mode: MoveJournalMode::Copy,
        timestamp_ms: now_ms,
        status,
        error,
        from_volume_id: link.from_volume_id.clone(),
        from_rel_path: link.from_rel_path.clone(),
        to_volume_id: link.to_volume_id.clone(),
        to_rel_path: link.to_rel_path.clone(),
        undo_of: Some(link.move_id.clone()),
    }
}

fn space_move_id(
    prefix: &str,
    canonical: &Path,
    duplicate: &Path,
    seed: &str,
    now_ms: i64,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(prefix.as_bytes());
    hasher.update(canonical.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    hasher.update(duplicate.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    hasher.update(seed.as_bytes());
    hasher.update(&now_ms.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    format!("{prefix}-{}", &hasher.finalize().to_hex()[..16])
}

/// Restores every hardlink recorded by a `space apply --hardlink` journal.
pub fn run_space_undo(args: &SpaceUndoArgs) -> Result<SpaceUndoOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    let (asset_path_keys, known_volume_ids) = {
        let conn = open_rw(&db_path)?;
        let (assets, _) = load_space_assets(&conn, &args.library)?;
        let asset_path_keys: HashSet<String> = assets
            .iter()
            .map(|row| space_path_key(&row.abs_path))
            .collect();
        let known_volume_ids: HashSet<String> = {
            let mut stmt = conn
                .prepare("SELECT id FROM volumes")
                .map_err(|error| UvError::Database(error.to_string()))?;
            let rows = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(|error| UvError::Database(error.to_string()))?;
            rows.collect::<Result<HashSet<_>, _>>()
                .map_err(|error| UvError::Database(error.to_string()))?
        };
        (asset_path_keys, known_volume_ids)
    };
    let mut protected_paths = space_library_protected_paths(&db_path);
    protected_paths.extend(asset_path_keys.iter().cloned());
    ensure_space_output_path("journal", &args.journal, &protected_paths)?;
    ensure_dedicated_space_journal(&args.journal)?;
    let entries = read_space_journal_strict(&args.journal, true)?;
    let undone_ids: HashSet<String> = entries
        .iter()
        .filter(|entry| {
            entry.move_id.starts_with(SPACE_RESTORE_PREFIX)
                && entry.status == MoveJournalStatus::Undone
        })
        .filter_map(|entry| entry.undo_of.clone())
        .collect();
    let mut links: Vec<&MoveJournalEntry> = entries
        .iter()
        .filter(|entry| {
            entry.move_id.starts_with(SPACE_LINK_PREFIX)
                && entry.status == MoveJournalStatus::Done
                && !undone_ids.contains(&entry.move_id)
        })
        .collect();
    links.sort_by(|left, right| {
        left.timestamp_ms
            .cmp(&right.timestamp_ms)
            .then_with(|| left.move_id.cmp(&right.move_id))
    });
    for link in &links {
        let target_known = asset_path_keys.contains(&space_path_key(Path::new(&link.target)));
        let volume_known = link
            .to_volume_id
            .as_deref()
            .is_some_and(|volume| known_volume_ids.contains(volume));
        if !target_known && !volume_known {
            return Err(UvError::InvalidInput(format!(
                "journal não pertence à biblioteca {}: alvo {} / volume {} desconhecidos",
                db_path.display(),
                link.target,
                link.to_volume_id.as_deref().unwrap_or("-")
            )));
        }
    }

    let mut out = SpaceUndoOut {
        library_db: db_path.to_string_lossy().into_owned(),
        journal_path: args.journal.to_string_lossy().into_owned(),
        undone: 0,
        failed: 0,
        skipped: 0,
        bytes_restored: 0,
        items: Vec::new(),
        warnings: Vec::new(),
    };

    for link in links.into_iter().rev() {
        let hash = match parse_space_hash(&link.content_hash) {
            Ok(hash) => hash,
            Err(error) => {
                out.failed += 1;
                out.items.push(SpaceUndoItemOut {
                    move_id: link.move_id.clone(),
                    asset_id: link.asset_id,
                    canonical_path: link.source.clone(),
                    path: link.target.clone(),
                    size_bytes: 0,
                    status: SpaceItemStatus::Failed,
                    error: Some(error.to_string()),
                });
                continue;
            }
        };
        let canonical = Path::new(&link.source);
        let duplicate = Path::new(&link.target);
        let outcome = undo_space_link(canonical, duplicate, hash);
        let entry = match &outcome {
            Ok(()) => {
                let size_bytes = fs::metadata(duplicate).map(|meta| meta.len()).unwrap_or(0);
                out.undone += 1;
                out.bytes_restored = out.bytes_restored.saturating_add(size_bytes);
                out.items.push(SpaceUndoItemOut {
                    move_id: link.move_id.clone(),
                    asset_id: link.asset_id,
                    canonical_path: link.source.clone(),
                    path: link.target.clone(),
                    size_bytes,
                    status: SpaceItemStatus::Done,
                    error: None,
                });
                space_restore_entry(link, MoveJournalStatus::Undone, None)
            }
            Err(error) => {
                out.failed += 1;
                out.items.push(SpaceUndoItemOut {
                    move_id: link.move_id.clone(),
                    asset_id: link.asset_id,
                    canonical_path: link.source.clone(),
                    path: link.target.clone(),
                    size_bytes: 0,
                    status: SpaceItemStatus::Failed,
                    error: Some(error.clone()),
                });
                space_restore_entry(link, MoveJournalStatus::UndoFailed, Some(error.clone()))
            }
        };
        if let Err(error) = append_move_journal_entry(&args.journal, &entry) {
            out.warnings.push(format!(
                "não foi possível gravar o journal {}: {error}",
                args.journal.display()
            ));
        }
    }

    Ok(out)
}

fn undo_space_link(canonical: &Path, duplicate: &Path, hash: [u8; 16]) -> Result<(), String> {
    if space_path_key(canonical) == space_path_key(duplicate) {
        return Err(
            "journal inválido: a canônica e a cópia apontam para o mesmo caminho".to_owned(),
        );
    }
    let canonical_meta = fs::metadata(canonical)
        .map_err(|error| format!("canônica inacessível ({}): {error}", canonical.display()))?;
    if !canonical_meta.is_file() {
        return Err("a canônica não é um arquivo regular".to_owned());
    }
    let size_bytes = canonical_meta.len();
    verify_space_file(canonical, hash, size_bytes)?;
    if duplicate.symlink_metadata().is_ok() {
        let duplicate_meta = fs::metadata(duplicate)
            .map_err(|error| format!("cópia inacessível ({}): {error}", duplicate.display()))?;
        if !duplicate_meta.is_file() {
            return Err("a cópia não é um arquivo regular; nada foi restaurado".to_owned());
        }
        verify_space_file(duplicate, hash, size_bytes)
            .map_err(|error| format!("arquivo divergente; nada foi restaurado: {error}"))?;
    }
    restore_independent_copy(canonical, duplicate, hash, size_bytes)
}

fn space_library_protected_paths(db_path: &Path) -> HashSet<String> {
    let mut paths = HashSet::new();
    paths.insert(space_path_key(db_path));
    paths.insert(space_path_key(&db_path.with_file_name("library.json")));
    for suffix in ["-wal", "-shm"] {
        let mut sibling = db_path.as_os_str().to_os_string();
        sibling.push(suffix);
        paths.insert(space_path_key(Path::new(&sibling)));
    }
    paths
}

fn ensure_space_output_path(
    kind: &str,
    path: &Path,
    protected: &HashSet<String>,
) -> Result<(), UvError> {
    if protected.contains(&space_path_key(path)) {
        return Err(UvError::InvalidInput(format!(
            "{kind} não pode sobrescrever um arquivo da biblioteca ou um asset: {}",
            path.display()
        )));
    }
    Ok(())
}

fn ensure_dedicated_space_journal(path: &Path) -> Result<(), UvError> {
    let reserved = std::ffi::OsStr::new(uv_ingest::move_executor::MOVE_JOURNAL_FILE);
    if path.file_name().is_some_and(|name| name == reserved) {
        return Err(UvError::InvalidInput(format!(
            "o journal do space não pode ser {} (reservado ao move executor); use um arquivo dedicado",
            path.display()
        )));
    }
    Ok(())
}

fn read_space_journal_strict(
    path: &Path,
    require_exists: bool,
) -> Result<Vec<MoveJournalEntry>, UvError> {
    if path.symlink_metadata().is_err() {
        if require_exists {
            return Err(UvError::InvalidInput(format!(
                "journal não encontrado: {}",
                path.display()
            )));
        }
        return Ok(Vec::new());
    }
    if !path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "o journal não é um arquivo: {}",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let mut entries = Vec::new();
    let mut ids = HashSet::new();
    for (line_no, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|error| {
            UvError::InvalidInput(format!(
                "journal inválido ({} linha {}): {error}",
                path.display(),
                line_no + 1
            ))
        })?;
        let line = line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() {
            continue;
        }
        let entry: MoveJournalEntry = serde_json::from_str(line).map_err(|error| {
            UvError::InvalidInput(format!(
                "journal inválido ({} linha {}): {error}",
                path.display(),
                line_no + 1
            ))
        })?;
        if !ids.insert(entry.move_id.clone()) {
            return Err(UvError::InvalidInput(format!(
                "journal inválido ({} linha {}): move_id duplicado {}",
                path.display(),
                line_no + 1,
                entry.move_id
            )));
        }
        if entry.source.is_empty() || entry.target.is_empty() {
            return Err(UvError::InvalidInput(format!(
                "journal inválido ({} linha {}): caminho de origem/destino vazio",
                path.display(),
                line_no + 1
            )));
        }
        parse_space_hash(&entry.content_hash).map_err(|error| {
            UvError::InvalidInput(format!(
                "journal inválido ({} linha {}): {error}",
                path.display(),
                line_no + 1
            ))
        })?;
        if entry.move_id.starts_with(SPACE_LINK_PREFIX) {
            if entry.mode != MoveJournalMode::Copy || entry.status != MoveJournalStatus::Done {
                return Err(UvError::InvalidInput(format!(
                    "journal inválido ({} linha {}): entrada de hardlink fora do estado esperado",
                    path.display(),
                    line_no + 1
                )));
            }
            if entry.undo_of.is_some() {
                return Err(UvError::InvalidInput(format!(
                    "journal inválido ({} linha {}): hardlink não pode ter undo_of",
                    path.display(),
                    line_no + 1
                )));
            }
        } else if entry.move_id.starts_with(SPACE_RESTORE_PREFIX) {
            if entry.mode != MoveJournalMode::Copy
                || !matches!(
                    entry.status,
                    MoveJournalStatus::Undone | MoveJournalStatus::UndoFailed
                )
            {
                return Err(UvError::InvalidInput(format!(
                    "journal inválido ({} linha {}): entrada de undo fora do estado esperado",
                    path.display(),
                    line_no + 1
                )));
            }
            if entry.undo_of.is_none() {
                return Err(UvError::InvalidInput(format!(
                    "journal inválido ({} linha {}): undo sem undo_of",
                    path.display(),
                    line_no + 1
                )));
            }
        } else {
            return Err(UvError::InvalidInput(format!(
                "journal inválido ({} linha {}): entrada não pertence ao space apply",
                path.display(),
                line_no + 1
            )));
        }
        entries.push(entry);
    }

    let links: HashMap<&str, &MoveJournalEntry> = entries
        .iter()
        .filter(|entry| entry.move_id.starts_with(SPACE_LINK_PREFIX))
        .map(|entry| (entry.move_id.as_str(), entry))
        .collect();
    let mut undone_seen: HashSet<&str> = HashSet::new();
    for entry in &entries {
        if !entry.move_id.starts_with(SPACE_RESTORE_PREFIX) {
            continue;
        }
        let undo_of = entry.undo_of.as_deref().ok_or_else(|| {
            UvError::InvalidInput("journal inválido: undo sem undo_of".to_owned())
        })?;
        let link = links.get(undo_of).ok_or_else(|| {
            UvError::InvalidInput(format!(
                "journal inválido: undo aponta para um hardlink inexistente ({undo_of})"
            ))
        })?;
        if link.asset_id != entry.asset_id
            || link.source != entry.source
            || link.target != entry.target
            || !link.content_hash.eq_ignore_ascii_case(&entry.content_hash)
        {
            return Err(UvError::InvalidInput(format!(
                "journal inválido: a entrada de undo não corresponde ao hardlink {undo_of}"
            )));
        }
        if entry.status == MoveJournalStatus::Undone && !undone_seen.insert(undo_of) {
            return Err(UvError::InvalidInput(format!(
                "journal inválido: o hardlink {undo_of} foi desfeito mais de uma vez"
            )));
        }
    }
    Ok(entries)
}

fn active_space_link_targets(entries: &[MoveJournalEntry]) -> HashSet<String> {
    let undone: HashSet<String> = entries
        .iter()
        .filter(|entry| {
            entry.move_id.starts_with(SPACE_RESTORE_PREFIX)
                && entry.status == MoveJournalStatus::Undone
        })
        .filter_map(|entry| entry.undo_of.clone())
        .collect();
    entries
        .iter()
        .filter(|entry| {
            entry.move_id.starts_with(SPACE_LINK_PREFIX)
                && entry.status == MoveJournalStatus::Done
                && !undone.contains(&entry.move_id)
        })
        .map(|entry| space_path_key(Path::new(&entry.target)))
        .collect()
}

fn parse_space_hash(raw: &str) -> Result<[u8; 16], UvError> {
    let bytes = hex::decode(raw.trim())
        .map_err(|error| UvError::InvalidInput(format!("hash inválido no journal: {error}")))?;
    <[u8; 16]>::try_from(bytes.as_slice())
        .map_err(|_| UvError::InvalidInput("hash do journal não tem 16 bytes".to_owned()))
}

fn print_space_report_summary(out: &SpaceReportOut) {
    println!(
        "space report: {} assets, {} bytes lógicos, {} grupos exatos, {} cópias extras, {} bytes recuperáveis (hardlink: {} bytes em {} cópias), {} riscos",
        out.assets,
        out.total_logical_bytes,
        out.exact_duplicate_groups,
        out.duplicate_copies,
        out.reclaimable_bytes,
        out.hardlink_reclaimable_bytes,
        out.hardlink_candidates,
        out.risks.len()
    );
    for group in out.groups.iter().take(50) {
        println!(
            "  [{}] size={} keep={} copias={} hardlink={} ({} bytes)",
            group.content_hash,
            group.size_bytes,
            group.canonical_path,
            group.extra_copies,
            group.hardlinkable_copies,
            group.hardlink_reclaimable_bytes
        );
    }
    for risk in &out.risks {
        eprintln!(
            "  risco [{}] {}: {} ({})",
            risk.kind,
            risk.path.as_deref().unwrap_or("-"),
            risk.message,
            risk.severity
        );
    }
}

fn print_space_apply_summary(out: &SpaceApplyOut) {
    println!(
        "space apply ({}): planned={} hardlinked={} failed={} skipped={} bytes_reclaimed={} bytes_planned={} journal={}",
        out.mode,
        out.planned,
        out.hardlinked,
        out.failed,
        out.skipped,
        out.bytes_reclaimed,
        out.bytes_planned,
        out.journal_path.as_deref().unwrap_or("-")
    );
    for item in &out.items {
        if item.status == SpaceItemStatus::Failed {
            eprintln!(
                "  falha [{}]: {}",
                item.path,
                item.error.as_deref().unwrap_or("-")
            );
        }
    }
    for warning in &out.warnings {
        eprintln!("  aviso: {warning}");
    }
}

fn print_space_undo_summary(out: &SpaceUndoOut) {
    println!(
        "space undo: undone={} failed={} skipped={} bytes_restored={} journal={}",
        out.undone, out.failed, out.skipped, out.bytes_restored, out.journal_path
    );
    for item in &out.items {
        if item.status == SpaceItemStatus::Failed {
            eprintln!(
                "  falha [{}]: {}",
                item.path,
                item.error.as_deref().unwrap_or("-")
            );
        }
    }
    for warning in &out.warnings {
        eprintln!("  aviso: {warning}");
    }
}

pub fn run_people(args: &PeopleArgs) -> Result<PeopleOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    if args.cluster {
        let db = DbWriterActor::spawn(&db_path, WriterConfig::default())?;
        let res = cluster_faces(&db, &FaceClusterOptions::default());
        let shutdown_res = db.shutdown();
        let _ = res?;
        shutdown_res?;
    }
    let conn = open_rw(&db_path)?;
    let people = PersonFaceRepo::list_people_with_counts(&conn, args.include_hidden)?;
    Ok(PeopleOut {
        library_db: db_path.to_string_lossy().into_owned(),
        total_people: people.len(),
        people,
    })
}

fn probe_cli_tool(name: &str) -> bool {
    ProcessCommand::new(name)
        .arg("-version")
        .output()
        .is_ok_and(|out| out.status.success())
}

pub fn run_index(args: &IndexArgs) -> Result<IndexOut, UvError> {
    let library = args.library.as_deref().ok_or_else(|| {
        UvError::InvalidInput("index requires --library (or use `index generation ...`)".to_owned())
    })?;
    let root = args.root.as_deref().ok_or_else(|| {
        UvError::InvalidInput("index requires --root to ingest a media folder".to_owned())
    })?;
    let (db_path, cache_dir) = resolve_library_paths(library);
    let profile = match args.profile {
        CliProfile::M0 => IngestProfile::M0Default,
        CliProfile::Full => IngestProfile::Full,
    };

    let cancel = CancelToken::new();
    let (effective_root, temp_stage) = prepare_limited_root(root, args.limit, &cancel)?;

    let start = Instant::now();
    let stats = ingest_directory_into_library_on_volume(
        &db_path,
        &cache_dir,
        &effective_root,
        root,
        profile,
    )?;
    let elapsed = start.elapsed();

    if let Some(stage_dir) = temp_stage {
        let _ = fs::remove_dir_all(stage_dir);
    }

    let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
    let processed = (stats.added + stats.modified + stats.skipped_unchanged).max(1);
    Ok(IndexOut {
        library_db: db_path.to_string_lossy().into_owned(),
        root: root.to_string_lossy().into_owned(),
        scanned: stats.scanned,
        added: stats.added,
        skipped_unchanged: stats.skipped_unchanged,
        moved_or_renamed: stats.moved_or_renamed,
        modified: stats.modified,
        missing_marked: stats.missing_marked,
        restored: stats.restored,
        jobs_executed: stats.jobs_executed,
        jobs_skipped: stats.jobs_skipped,
        jobs_failed: stats.jobs_failed,
        thumbs_generated: stats.thumbs_generated,
        embeddings_computed: stats.embeddings_computed,
        elapsed_ms: elapsed.as_millis(),
        throughput_img_s: (processed as f64) / elapsed_secs,
    })
}

pub fn run_search(args: &SearchArgs) -> Result<SearchOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let runtime = SearchRuntime::open(
        &db_path,
        SearchRuntimeOptions {
            mode,
            require_real: false,
            manager_config: None,
            ..SearchRuntimeOptions::default()
        },
    )?;
    if args.ann {
        enable_ann_for_search(runtime.index(), &db_path)?;
    }

    let req = SearchRequest {
        query: args.query.clone(),
        mode,
        filters: AssetFilter::default(),
        limit: args.limit,
        group_into_moments: true,
    };
    let cancel = CancelToken::new();
    let out = runtime.search(&req, SearchToken(1), &cancel, &mut |_| {})?;
    let rel_map = load_asset_rel_map(runtime.index())?;

    let moments = out
        .moments
        .into_iter()
        .map(|m| SearchMomentOut {
            asset_id: m.asset,
            rel_path: rel_map
                .get(&m.asset)
                .cloned()
                .unwrap_or_else(|| format!("asset:{}", m.asset)),
            kind: m.kind,
            start_ms: m.start_ms,
            end_ms: m.end_ms,
            score: m.score,
            thumbnail: m.thumbnail,
            evidence: m.evidence,
        })
        .collect();

    Ok(SearchOut {
        query: args.query.clone(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        took_ms: out.took_ms,
        visual_hits: out.channels.visual_hits,
        audio_hits: out.channels.audio_hits,
        text_hits: out.channels.text_hits,
        fts_hits: out.channels.fts_hits,
        face_hits: out.channels.face_hits,
        reranked: out.channels.reranked,
        moments,
    })
}

pub fn run_bench_ingest(args: &BenchIngestArgs) -> Result<BenchIngestOut, UvError> {
    ensure_photos_fixture(&args.root, args.limit)?;

    let lib_root = args
        .library
        .clone()
        .unwrap_or_else(|| PathBuf::from("target/uv-cli-bench/ingest-bench"));
    let (db_path, cache_dir) = resolve_library_paths(&lib_root);

    // Start from scratch so D3 measures full cold ingestion of `limit` photos.
    if db_path.exists() {
        let _ = fs::remove_file(&db_path);
    }
    let wal = PathBuf::from(format!("{}-wal", db_path.display()));
    let shm = PathBuf::from(format!("{}-shm", db_path.display()));
    let _ = fs::remove_file(wal);
    let _ = fs::remove_file(shm);
    if cache_dir.exists() {
        let _ = fs::remove_dir_all(&cache_dir);
    }

    let cancel = CancelToken::new();
    let (effective_root, temp_stage) = prepare_limited_root(&args.root, Some(args.limit), &cancel)?;

    let start = Instant::now();
    let stats = ingest_directory_into_library(
        &db_path,
        &cache_dir,
        &effective_root,
        IngestProfile::M0Default,
    )?;
    let elapsed = start.elapsed();

    if let Some(stage_dir) = temp_stage {
        let _ = fs::remove_dir_all(stage_dir);
    }

    let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
    let photos_ingested = stats.added + stats.modified;
    let out = BenchIngestOut {
        env: BuildEnvInfo::capture(),
        root: args.root.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        photos_ingested,
        thumbs_generated: stats.thumbs_generated,
        embeddings_computed: stats.embeddings_computed,
        jobs_executed: stats.jobs_executed,
        elapsed_ms: elapsed.as_millis(),
        elapsed_secs,
        throughput_img_s: (photos_ingested as f64) / elapsed_secs,
        pass_le_600s: elapsed_secs <= 600.0,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
    }
    Ok(out)
}

fn bench_search_model_policy(require_real: bool, allow_deterministic: bool) -> (bool, bool) {
    let require_real = require_real || !allow_deterministic;
    (require_real, !require_real)
}

/// Converts the CLI [`BenchFilter`] into a core [`AssetFilter`].
///
/// Public so the conversion (notably the inclusive UTC `date:` year range mapped onto
/// `assets.captured_at`) can be unit tested without opening a library.
pub fn bench_asset_filter(filter: &BenchFilter) -> Result<AssetFilter, UvError> {
    let mut asset_filter = AssetFilter::default();
    match filter {
        BenchFilter::None => {}
        BenchFilter::Photo => asset_filter.kinds = Some(vec![AssetKind::Photo]),
        BenchFilter::Video => asset_filter.kinds = Some(vec![AssetKind::Video]),
        BenchFilter::Favorite => asset_filter.favorite_only = true,
        BenchFilter::Date { .. } => {
            asset_filter.date = filter.date_range_ms().map_err(UvError::InvalidInput)?;
        }
    }
    Ok(asset_filter)
}

fn bench_budget_ms(flag: &str, value: f64) -> Result<f64, UvError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(UvError::InvalidInput(format!(
            "--{flag} must be a positive finite number of milliseconds, got {value}"
        )));
    }
    Ok(value)
}

pub fn run_bench_search(args: &BenchSearchArgs) -> Result<BenchSearchOut, UvError> {
    let p50_budget_ms = bench_budget_ms("p50-ms", args.p50_ms)?;
    let p95_budget_ms = bench_budget_ms("p95-ms", args.p95_ms)?;
    let queries_path = &args.queries;
    let golden_path = queries_path
        .parent()
        .unwrap_or_else(|| Path::new("fixtures"))
        .join("golden.jsonl");
    if !queries_path.is_file() {
        ensure_queries_and_golden(queries_path, &golden_path)?;
    }
    let queries = load_labeled_queries(queries_path)?;
    if queries.is_empty() {
        return Err(UvError::InvalidInput("queries file is empty".to_owned()));
    }

    let (db_path, _) = resolve_or_ensure_bench_library(args.library.as_deref())?;
    let mut during_snapshot = match args.during_ingest.as_deref() {
        Some(media_root) => Some(DuringIngestSnapshot::prepare(
            &db_path,
            media_root,
            args.during_ingest_limit,
        )?),
        None => None,
    };
    let benchmark_db = during_snapshot
        .as_ref()
        .map_or_else(|| db_path.clone(), |snapshot| snapshot.db_path.clone());
    let (require_real, deterministic_fallback_allowed) =
        bench_search_model_policy(args.require_real, args.allow_deterministic);
    let mut during_worker = None;

    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let bench_filter = bench_asset_filter(&args.filter)?;
    let cancel = CancelToken::new();

    // Cold single first query including fresh `SqliteVecIndex::open` + first embedding/query run.
    let first_q = queries
        .iter()
        .find(|q| q.query == "cachorro na praia")
        .unwrap_or(&queries[0]);
    let cold_first_start = Instant::now();
    {
        let cold_runtime = SearchRuntime::open(
            &benchmark_db,
            SearchRuntimeOptions {
                mode,
                require_real,
                manager_config: None,
                channel_parallelism: args.channel_parallelism,
            },
        )?;
        if args.ann {
            enable_ann_for_search(cold_runtime.index(), &benchmark_db)?;
        }
        let _ = cold_runtime.search(
            &SearchRequest {
                query: first_q.query.clone(),
                mode,
                filters: bench_filter.clone(),
                limit: args.limit,
                group_into_moments: true,
            },
            SearchToken(1),
            &cancel,
            &mut |_| {},
        )?;
    }
    let cold_first_query_ms = cold_first_start.elapsed().as_secs_f64() * 1000.0;

    // Cold pass across all benchmark queries on a fresh connection before warmup.
    let mut runtime = SearchRuntime::open(
        &benchmark_db,
        SearchRuntimeOptions {
            mode,
            require_real,
            manager_config: None,
            channel_parallelism: args.channel_parallelism,
        },
    )?;
    if !args.query_cache {
        runtime.orchestrator_mut().set_query_cache_capacity(0);
    } else if args.query_cache_capacity > 0 {
        runtime
            .orchestrator_mut()
            .set_query_cache_capacity(args.query_cache_capacity);
    }
    if args.ann {
        let served = enable_ann_for_search(runtime.index(), &benchmark_db)?;
        // Spaces with no published vectors cannot be ANN-served: keep their dense channels off so
        // the reported counters describe only queries the ANN index can actually answer.
        scope_bench_dense_channels(runtime.orchestrator_mut(), &served);
    }
    let orchestrator = runtime.orchestrator();

    let mut cold_samples = Vec::with_capacity(queries.len());
    for (idx, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let _ = orchestrator.search(
            &SearchRequest {
                query: q.query.clone(),
                mode,
                filters: bench_filter.clone(),
                limit: args.limit,
                group_into_moments: true,
            },
            SearchToken((idx + 10) as u64),
            &cancel,
            &mut |_| {},
        )?;
        cold_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // Warm runs: `repeat` passes over the query suite, discarding first `warmup` passes.
    // Concurrent ingest and its counters start only with the first measured pass, so cold/warmup
    // activity cannot be used as evidence of overlap with reported warm latencies.
    let repeat = args.repeat.max(1);
    let warmup = args.warmup.min(repeat.saturating_sub(1));
    let mut warm_samples = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut first_partial_samples = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut hydration_partial_assets = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut hydration_total_assets = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut hydration_partial_queries = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut hydration_total_queries = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut timing_embed_ms = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut timing_retrieval_ms = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut timing_hydration_ms = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut timing_rerank_ms = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut timing_aggregation_ms = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut tok_id = 1000_u64;
    for rep in 0..repeat {
        if rep == warmup {
            // ANN counters start with the first measured pass, mirroring the latency window.
            runtime.index().reset_ann_query_stats();
        }
        if rep == warmup
            && let Some(snapshot) = during_snapshot.as_ref()
        {
            let worker = DuringIngestWorker::start(snapshot, require_real)?;
            worker.begin_samples()?;
            during_worker = Some(worker);
        }
        for q in &queries {
            tok_id += 1;
            let t0 = Instant::now();
            let output = orchestrator.search(
                &SearchRequest {
                    query: q.query.clone(),
                    mode,
                    filters: bench_filter.clone(),
                    limit: args.limit,
                    group_into_moments: true,
                },
                SearchToken(tok_id),
                &cancel,
                &mut |_| {},
            )?;
            if rep >= warmup {
                warm_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                if let Some(first_ms) = output.first_partial_ms {
                    first_partial_samples.push(first_ms as f64);
                }
                hydration_partial_assets.push(output.hydration.partial_assets);
                hydration_total_assets.push(output.hydration.total_assets);
                hydration_partial_queries.push(output.hydration.partial_queries);
                hydration_total_queries.push(output.hydration.total_queries);
                timing_embed_ms.push(output.timings.query_embed_ms);
                timing_retrieval_ms.push(output.timings.retrieval_ms);
                timing_hydration_ms.push(output.timings.hydration_ms);
                timing_rerank_ms.push(output.timings.rerank_ms);
                timing_aggregation_ms.push(output.timings.aggregation_ms);
            }
        }
    }

    let cold_pass = LatencySummary::from_samples(&cold_samples);
    let warm = LatencySummary::from_samples(&warm_samples);
    let first_partial = LatencySummary::from_samples(&first_partial_samples);
    let hydration = HydrationReport::from_samples(
        &hydration_partial_assets,
        &hydration_total_assets,
        &hydration_partial_queries,
        &hydration_total_queries,
    );
    let timings = Some(SearchTimingsReport::from_samples(
        &timing_embed_ms,
        &timing_retrieval_ms,
        &timing_hydration_ms,
        &timing_rerank_ms,
        &timing_aggregation_ms,
    ));
    let measured_search_calls = (repeat - warmup) * queries.len();
    let mut during_ingest = None;
    if let Some(worker) = during_worker.as_ref() {
        let _ = worker.end_samples()?;
    }
    if let Some(worker) = during_worker {
        during_ingest =
            Some(worker.finish(
                during_snapshot.as_ref().ok_or_else(|| {
                    UvError::Database("during-ingest snapshot missing".to_owned())
                })?,
                warm.clone(),
                measured_search_calls,
            )?);
    }
    let query_cache = Some(runtime.query_cache_stats());
    let ann = args
        .ann
        .then(|| AnnQueryStatsOut::from(runtime.index().ann_query_stats()));
    drop(runtime);
    let queries_sha256 = {
        let bytes = fs::read(queries_path)?;
        format!("{:x}", Sha256::digest(bytes))
    };
    let db_meta = fs::metadata(&benchmark_db)?;
    let db_modified_unix_ms = db_meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0);
    let index_rows = {
        let conn = uv_db::open_ro(&benchmark_db)?;
        let mut stmt = conn
            .prepare("SELECT space, COUNT(*) FROM vec_map GROUP BY space")
            .map_db()?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .map_db()?;
        let mut map = BTreeMap::new();
        for row in rows {
            let (space, count) = row.map_db()?;
            map.insert(space, count.max(0) as usize);
        }
        map
    };
    if let Some(snapshot) = during_snapshot.as_mut() {
        snapshot.cleanup()?;
        if let Some(report) = during_ingest.as_mut() {
            report.temporary_files_removed = true;
        }
    }
    let benchmark_snapshot_db = during_snapshot
        .as_ref()
        .map(|snapshot| snapshot.db_path.to_string_lossy().into_owned());
    let benchmark_db_scope = if benchmark_snapshot_db.is_some() {
        "temporary_snapshot_during_ingest"
    } else {
        "source_library"
    };
    let out = BenchSearchOut {
        env: BuildEnvInfo::capture(),
        queries_path: queries_path.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        benchmark_snapshot_db: benchmark_snapshot_db.clone(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        queries_count: queries.len(),
        repeat,
        warmup,
        limit: args.limit,
        cold_first_query_ms,
        cold_pass,
        pass_p50_le_60ms: warm.p50_ms <= p50_budget_ms,
        pass_p95_lt_150ms: warm.p95_ms < p95_budget_ms,
        warm,
        pass_first_partial_p95_le_budget: first_partial.p95_ms <= args.first_card_ms,
        first_partial,
        hydration: Some(hydration),
        timings,
        during_ingest,
        query_cache,
        ann,
        manifest: BenchSearchManifest {
            queries_sha256,
            db_bytes: db_meta.len(),
            db_modified_unix_ms,
            filter: args.filter.to_string(),
            p50_budget_ms,
            p95_budget_ms,
            require_real,
            deterministic_fallback_allowed,
            benchmark_snapshot_db,
            benchmark_db_scope: benchmark_db_scope.to_owned(),
            index_rows,
        },
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
    }
    Ok(out)
}

pub fn run_bench_thumbs(args: &BenchThumbsArgs) -> Result<BenchThumbsOut, UvError> {
    let count = args.count.max(1);
    let thumb_dir = PathBuf::from("target/uv-cli-bench/thumb-cache");
    if thumb_dir.exists() {
        let _ = fs::remove_dir_all(&thumb_dir);
    }
    fs::create_dir_all(&thumb_dir)?;

    let pool_size = 16usize;
    let pool: Vec<RgbaImage> = (0..pool_size)
        .map(|seed| make_test_rgba(640, 480, seed as u8))
        .collect();

    let thumbnailer = DefaultThumbnailer::with_ffmpeg(None);
    let mut cache_keys = Vec::with_capacity(count);
    let t0 = Instant::now();

    for i in 0..count {
        let src = &pool[i % pool_size];
        let digest = blake3::hash(format!("thumb-{i}").as_bytes());
        let hash16: [u8; 16] = digest.as_bytes()[..16]
            .try_into()
            .map_err(|_| UvError::InvalidInput("hash slice length mismatch".to_owned()))?;
        let rel = content_addressed_rel_path(&hash16, ThumbVariant::Thumb256, None, "jpg");
        let out_path = thumb_dir.join(&rel);
        let _res = thumbnailer.thumbnail_from_rgba(
            src,
            ThumbRequest {
                variant: ThumbVariant::Thumb256,
                max_edge_px: 256,
                ts_ms: None,
                out_path: out_path.clone(),
            },
        )?;
        cache_keys.push(out_path);
    }

    let elapsed = t0.elapsed();
    let cache_hits_verified = cache_keys.iter().filter(|p| p.is_file()).count();
    let _ = fs::remove_dir_all(&thumb_dir);

    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
    let thumbs_per_sec = (count as f64) / elapsed_secs;
    let out = BenchThumbsOut {
        env: BuildEnvInfo::capture(),
        count,
        cache_hits_verified,
        elapsed_ms,
        thumbs_per_sec,
        thumbs_per_min: thumbs_per_sec * 60.0,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
    }
    Ok(out)
}

pub fn run_eval(args: &EvalArgs) -> Result<EvalOut, UvError> {
    let queries_path = &args.queries;
    let std_queries = queries_path
        .parent()
        .unwrap_or_else(|| Path::new("fixtures"))
        .join("queries.jsonl");
    if !queries_path.is_file() {
        ensure_queries_and_golden(&std_queries, queries_path)?;
    }
    let queries = load_labeled_queries(queries_path)?;
    if queries.is_empty() {
        return Err(UvError::InvalidInput(
            "eval queries file is empty".to_owned(),
        ));
    }

    let (db_path, _) = resolve_or_ensure_bench_library(args.library.as_deref())?;

    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let runtime = SearchRuntime::open(
        &db_path,
        SearchRuntimeOptions {
            mode,
            require_real: false,
            manager_config: None,
            ..SearchRuntimeOptions::default()
        },
    )?;
    let rel_map = load_asset_rel_map(runtime.index())?;
    let orchestrator = runtime.orchestrator();
    let cancel = CancelToken::new();

    let mut per_query = Vec::with_capacity(queries.len());
    let mut sum_recall = 0.0;
    let mut sum_recall_normalized = 0.0;
    let mut sum_success = 0.0;
    let mut sum_mrr_at_10 = 0.0;
    let mut sum_mrr_at_100 = 0.0;
    let mut sum_ndcg = 0.0;
    let mut lat_samples = Vec::with_capacity(queries.len());

    for (idx, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let out = orchestrator.search(
            &SearchRequest {
                query: q.query.clone(),
                mode,
                filters: AssetFilter::default(),
                limit: 20,
                group_into_moments: true,
            },
            SearchToken((idx + 1) as u64),
            &cancel,
            &mut |_| {},
        )?;
        let took_ms = t0.elapsed().as_secs_f64() * 1000.0;
        lat_samples.push(took_ms);

        let ranked_paths: Vec<String> = out
            .moments
            .iter()
            .filter_map(|m| rel_map.get(&m.asset).cloned())
            .collect();
        let rel_set: HashSet<String> = q.relevant_rel_paths.iter().cloned().collect();
        let metrics = score_query_ranking(&ranked_paths, &rel_set);

        sum_recall += metrics.recall_at_10;
        sum_recall_normalized += metrics.recall_normalized_at_10;
        sum_success += metrics.success_at_10;
        sum_mrr_at_10 += metrics.mrr_at_10;
        sum_mrr_at_100 += metrics.mrr_at_100;
        sum_ndcg += metrics.ndcg_at_10;

        per_query.push(QueryEvalResult {
            id: q.id.clone(),
            query: q.query.clone(),
            recall_at_10: metrics.recall_at_10,
            recall_normalized_at_10: metrics.recall_normalized_at_10,
            success_at_10: metrics.success_at_10,
            mrr_at_10: metrics.mrr_at_10,
            mrr_at_100: metrics.mrr_at_100,
            ndcg_at_10: metrics.ndcg_at_10,
            took_ms,
            returned_top10: ranked_paths.into_iter().take(10).collect(),
            expected_count: rel_set.len(),
        });
    }

    let n = queries.len() as f64;
    let recall_at_10 = sum_recall / n;
    let recall_normalized_at_10 = sum_recall_normalized / n;
    let success_at_10 = sum_success / n;
    let mrr_at_10 = sum_mrr_at_10 / n;
    let mrr_at_100 = sum_mrr_at_100 / n;
    let ndcg_at_10 = sum_ndcg / n;

    let out = EvalOut {
        env: BuildEnvInfo::capture(),
        queries_path: queries_path.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        summary: EvalSummary {
            metrics_version: 2,
            queries_evaluated: queries.len(),
            recall_at_10,
            recall_normalized_at_10,
            success_at_10,
            mrr_at_10,
            mrr_at_100,
            ndcg_at_10,
            pass_recall_ge_0_75: recall_at_10 >= 0.75,
            pass_mrr_gt_0_65: mrr_at_10 > 0.65,
            pass_ndcg_gt_0_70: ndcg_at_10 > 0.70,
            latency: LatencySummary::from_samples(&lat_samples),
        },
        per_query,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
        let md_path = out_path.with_extension("md");
        fs::write(&md_path, render_eval_markdown(&out))?;
    }
    Ok(out)
}

pub fn run_bench_suite(args: &BenchSuiteArgs) -> Result<M0BenchmarkSuiteReport, UvError> {
    ensure_photos_fixture(&args.root, args.limit)?;
    ensure_queries_and_golden(&args.queries, &args.golden)?;

    let suite_lib = PathBuf::from("target/uv-cli-bench/suite-library");
    let bench_ingest = run_bench_ingest(&BenchIngestArgs {
        root: args.root.clone(),
        limit: args.limit,
        library: Some(suite_lib.clone()),
        out: None,
        json: false,
    })?;

    let db_check = run_db_check(&DbCheckArgs {
        library: suite_lib.clone(),
        json: false,
    })?;
    if !db_check.integrity_ok || !db_check.foreign_keys_ok {
        return Err(UvError::Database("D2 db check failed in suite".to_owned()));
    }

    let bench_search = run_bench_search(&BenchSearchArgs {
        queries: args.queries.clone(),
        repeat: args.repeat,
        warmup: args.warmup,
        limit: 10,
        library: Some(suite_lib.clone()),
        mode: CliSearchMode::Fast,
        require_real: false,
        allow_deterministic: false,
        query_cache: false,
        query_cache_capacity: 0,
        channel_parallelism: 0,
        first_card_ms: 50.0,
        p50_ms: 60.0,
        p95_ms: 150.0,
        filter: BenchFilter::None,
        during_ingest: None,
        during_ingest_limit: 32,
        ann: false,
        out: None,
        json: false,
    })?;

    let bench_thumbs = run_bench_thumbs(&BenchThumbsArgs {
        count: args.thumbs_count,
        out: None,
        json: false,
    })?;

    let eval = run_eval(&EvalArgs {
        queries: args.golden.clone(),
        library: Some(suite_lib),
        out: None,
        mode: CliSearchMode::Fast,
        json: false,
    })?;

    let report = M0BenchmarkSuiteReport {
        env: BuildEnvInfo::capture(),
        db_check,
        bench_ingest,
        bench_search,
        bench_thumbs,
        eval,
    };

    write_json_pretty(&args.out, &report)?;
    let md_path = args.out.with_extension("md");
    fs::write(&md_path, render_suite_markdown(&report))?;
    Ok(report)
}

pub(crate) fn ingest_directory_into_library(
    db_path: &Path,
    cache_dir: &Path,
    root: &Path,
    profile: IngestProfile,
) -> Result<IngestStats, UvError> {
    ingest_directory_into_library_on_volume(db_path, cache_dir, root, root, profile)
}

/// Ingests `scan_root` but registers `volume_root` as the `root:<path>` volume.
///
/// `--limit` scans a temporary staged tree that mirrors the original relative layout; using the
/// original root as the volume keeps `abs_path = volume_root/rel_path` valid after the stage is
/// deleted and lets a later full scan match the already-indexed rows.
pub(crate) fn ingest_directory_into_library_on_volume(
    db_path: &Path,
    cache_dir: &Path,
    scan_root: &Path,
    volume_root: &Path,
    profile: IngestProfile,
) -> Result<IngestStats, UvError> {
    let manager = Arc::new(OrtModelManager::from_default_models(
        ModelManagerConfig::default(),
    ));
    ingest_directory_into_library_with_manager_on_volume(
        db_path,
        cache_dir,
        scan_root,
        volume_root,
        profile,
        manager,
    )
}

/// Ingests `root` reusing `manager` instead of building a default (fallback-prone) one.
///
/// Evaluation must index and query with the same real models (UV2-02), so the harness passes a
/// `StrictManifest` manager to both [`IngestOrchestrator::with_model_manager`] and
/// [`uv_search::SearchRuntime::from_manager`].
pub(crate) fn ingest_directory_into_library_with_manager(
    db_path: &Path,
    cache_dir: &Path,
    root: &Path,
    profile: IngestProfile,
    manager: Arc<OrtModelManager>,
) -> Result<IngestStats, UvError> {
    ingest_directory_into_library_with_manager_on_volume(
        db_path, cache_dir, root, root, profile, manager,
    )
}

pub(crate) fn ingest_directory_into_library_with_manager_on_volume(
    db_path: &Path,
    cache_dir: &Path,
    scan_root: &Path,
    volume_root: &Path,
    profile: IngestProfile,
    manager: Arc<OrtModelManager>,
) -> Result<IngestStats, UvError> {
    let db = DbWriterActor::spawn(db_path, WriterConfig::default())?;
    let vec_index = Arc::new(SqliteVecIndex::open(db_path)?);
    let config = IngestConfig::with_profile(cache_dir, profile);
    let orchestrator =
        IngestOrchestrator::with_model_manager(db.clone(), vec_index, config, manager);
    // F2.8: the app addresses assets by `root:<path>` volumes. The CLI must register the same
    // volume instead of an OS volume, otherwise `assets.rel_path` is relative to the scan root and
    // no consumer can rebuild the absolute path from `volume_id`/`mount_path`.
    let volume_owned = volume_root.to_path_buf();
    let volume_id =
        db.write_interactive(move |conn| uv_ingest::ensure_root_volume(conn, &volume_owned))?;
    let cancel = CancelToken::new();
    let res = orchestrator.ingest_root_on_volume(scan_root, &volume_id, &cancel, None);
    let shutdown_res = db.shutdown();
    let stats = res?;
    shutdown_res?;
    Ok(stats)
}

fn resolve_or_ensure_bench_library(
    explicit_library: Option<&Path>,
) -> Result<(PathBuf, PathBuf), UvError> {
    if let Some(lib) = explicit_library {
        let (db_path, cache_dir) = resolve_library_paths(lib);
        if !db_path.is_file() {
            return Err(UvError::InvalidInput(format!(
                "library database not found: {}",
                db_path.display()
            )));
        }
        return Ok((db_path, cache_dir));
    }

    let default_root = PathBuf::from("target/uv-cli-bench/eval-library");
    ensure_benchmark_library(&default_root, Path::new("fixtures/photos-1k"), 1000)
}

fn ensure_benchmark_library(
    lib_root: &Path,
    photos_root: &Path,
    expected_min_assets: usize,
) -> Result<(PathBuf, PathBuf), UvError> {
    let (db_path, cache_dir) = resolve_library_paths(lib_root);
    let ready_count = if db_path.is_file() {
        let conn = open_rw(&db_path)?;
        conn.query_row(
            "SELECT COUNT(*) FROM assets WHERE status = 'ready'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0) as usize
    } else {
        0
    };

    if ready_count < expected_min_assets {
        ensure_photos_fixture(photos_root, expected_min_assets)?;
        let _ = ingest_directory_into_library(
            &db_path,
            &cache_dir,
            photos_root,
            IngestProfile::M0Default,
        )?;
    }

    Ok((db_path, cache_dir))
}

pub(crate) fn load_asset_rel_map(
    index: &SqliteVecIndex,
) -> Result<HashMap<AssetId, String>, UvError> {
    index.with_conn(|conn| {
        let mut stmt = conn
            .prepare("SELECT id, rel_path FROM assets")
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, AssetId>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| UvError::Database(e.to_string()))?;
        let mut map = HashMap::new();
        for row in rows {
            let (id, rel) = row.map_err(|e| UvError::Database(e.to_string()))?;
            map.insert(id, rel);
        }
        Ok(map)
    })
}

/// Evaluation-only rel map: exact duplicates resolve to the canonical's neutral file (F6.22.1).
///
/// The eval library is re-ingested from the neutral media, so it can discover exact duplicates
/// even when the source library did not link them. Scoring must see one representative per group;
/// otherwise a label for the canonical misses the duplicate's rel path (and vice versa).
pub(crate) fn load_asset_rel_map_canonical(
    index: &SqliteVecIndex,
) -> Result<HashMap<AssetId, String>, UvError> {
    index.with_conn(|conn| {
        let mut stmt = conn
            .prepare("SELECT id, rel_path FROM assets")
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, AssetId>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| UvError::Database(e.to_string()))?;
        let mut rel_by_id = HashMap::new();
        for row in rows {
            let (id, rel) = row.map_err(|e| UvError::Database(e.to_string()))?;
            rel_by_id.insert(id, rel);
        }
        let mut map = rel_by_id.clone();
        for (duplicate, canonical) in AssetDuplicateRepo::canonical_map(conn)? {
            if let Some(rel) = rel_by_id.get(&canonical) {
                map.insert(duplicate, rel.clone());
            }
        }
        Ok(map)
    })
}

fn prepare_limited_root(
    root: &Path,
    limit: Option<usize>,
    cancel: &CancelToken,
) -> Result<(PathBuf, Option<PathBuf>), UvError> {
    let Some(max_files) = limit else {
        return Ok((root.to_path_buf(), None));
    };
    let discovered = scan_directory(root, cancel)?;
    if discovered.len() <= max_files {
        return Ok((root.to_path_buf(), None));
    }

    let stamp = uv_db::now_unix_ms();
    let stage = std::env::temp_dir().join(format!("uv-cli-stage-{stamp}"));
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    fs::create_dir_all(&stage)?;

    for item in discovered.into_iter().take(max_files) {
        let dst = stage.join(&item.rel_path);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::hard_link(&item.abs_path, &dst).is_err() {
            fs::copy(&item.abs_path, &dst)?;
        }
    }
    Ok((stage.clone(), Some(stage)))
}

fn make_test_rgba(width: u32, height: u32, seed: u8) -> RgbaImage {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(((x as u8).wrapping_add(seed)).wrapping_mul(3));
            data.push(((y as u8).wrapping_add(seed)).wrapping_mul(5));
            data.push(((x ^ y) as u8).wrapping_add(seed));
            data.push(255);
        }
    }
    RgbaImage {
        width,
        height,
        data,
    }
}

pub fn run_bench_app(args: &BenchAppArgs) -> Result<BenchAppOut, UvError> {
    use uv_app::service::{AppService, AppServiceConfig};
    use uv_core::AppCommand;

    let source_label = args
        .library
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "synthetic".to_owned());
    let (lib_dir, synthetic) =
        prepare_bench_library(args.library.as_deref(), args.synthetic_assets)?;

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });

    let started = Instant::now();
    service.send(AppCommand::OpenLibrary {
        path: lib_dir.clone(),
    })?;
    wait_for_library_opened(&service, Duration::from_secs(120))?;
    let open_ms = started.elapsed().as_secs_f64() * 1000.0;

    let snapshot = service.snapshot();
    let assets = snapshot.assets.len();
    let with_tags = snapshot
        .assets
        .iter()
        .filter(|asset| !asset.ai_tags.is_empty())
        .count();
    let distinct_tags: HashSet<&str> = snapshot
        .assets
        .iter()
        .flat_map(|asset| asset.ai_tags.iter().map(String::as_str))
        .collect();

    let queries = [
        "praia",
        "aniversário",
        "gato",
        "cidade",
        "família",
        "2023",
        "vídeo",
        "retrato",
        "ocr",
        "pessoa",
    ];
    let reps = args.search_reps.max(1);
    let mut latencies = Vec::with_capacity(queries.len() * reps);
    for rep in 0..reps {
        for (index, query) in queries.iter().enumerate() {
            let token = SearchToken(((rep * queries.len() + index) as u64) + 1);
            let started = Instant::now();
            service.send(AppCommand::Search {
                token,
                request: SearchRequest {
                    query: (*query).to_owned(),
                    mode: SearchMode::Fast,
                    filters: AssetFilter::default(),
                    limit: 50,
                    group_into_moments: true,
                },
            })?;
            wait_for_search_finished(&service, token, Duration::from_secs(60))?;
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
        }
    }
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let percentile = |p: f64| -> f64 {
        if latencies.is_empty() {
            0.0
        } else {
            latencies[((latencies.len() - 1) as f64 * p).round() as usize]
        }
    };

    let grid = uv_app::grid::run_spike_grid_50k(50_000);
    let out = BenchAppOut {
        env: BuildEnvInfo::capture(),
        library: source_label,
        synthetic,
        assets,
        open_ms,
        search_p50_ms: percentile(0.50),
        search_p95_ms: percentile(0.95),
        search_p99_ms: percentile(0.99),
        queries: latencies.len(),
        tag_coverage: if assets == 0 {
            0.0
        } else {
            with_tags as f64 / assets as f64
        },
        distinct_tags: distinct_tags.len(),
        process_rss_mb: process_rss_mb(),
        grid_item_count: grid.item_count,
        grid_frame_p50_ms: grid.frame_time_p50_ms,
        grid_frame_p99_ms: grid.frame_time_p99_ms,
        grid_ram_mb: grid.total_estimated_ram_mb,
    };

    service.shutdown().ok();
    let _ = fs::remove_dir_all(&lib_dir);
    Ok(out)
}

fn prepare_bench_library(
    source: Option<&Path>,
    synthetic_assets: usize,
) -> Result<(PathBuf, bool), UvError> {
    use uv_app::service::{AssetStages, CatalogAsset, LibraryCatalog, StageProvenance};
    use uv_core::LibraryId;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("uv-app-bench-{}-{stamp}", std::process::id()));
    fs::create_dir_all(dir.join("cache"))?;

    if let Some(path) = source {
        let catalog_path = if path.is_file() {
            path.to_path_buf()
        } else {
            path.join("library.json")
        };
        let raw = fs::read_to_string(&catalog_path)?;
        let mut catalog: LibraryCatalog = serde_json::from_str(&raw)
            .map_err(|error| UvError::InvalidInput(format!("invalid library.json: {error}")))?;
        // Never scan or mutate the user's real library during a benchmark.
        catalog.paused = true;
        catalog.roots.clear();
        fs::write(
            dir.join("library.json"),
            serde_json::to_string(&catalog)
                .map_err(|error| UvError::InvalidInput(error.to_string()))?,
        )?;
        return Ok((dir, false));
    }

    let count = synthetic_assets.max(1);
    let mut assets = Vec::with_capacity(count);
    for index in 0..count {
        let id = index as i64 + 1;
        let vector: Vec<f32> = (0..768)
            .map(|dim| (((index * 131 + dim * 17) % 97) as f32) / 97.0)
            .collect();
        let tags = vec![format!("tag{}", index % 50), "praia".to_owned()];
        let caption = format!("mídia sintética {index} na praia");
        let mut asset = CatalogAsset {
            id,
            path: dir.join(format!("synthetic/{index:05}.jpg")),
            rel_path: format!("synthetic/{index:05}.jpg"),
            file_name: format!("{index:05}.jpg"),
            kind: AssetKind::Photo,
            ai_caption: Some(caption.clone()),
            ai_tags: tags.clone(),
            text_blob: format!("{caption} {}", tags.join(" ")),
            visual_vec_f32: Some(vector),
            ..Default::default()
        };
        asset.stages = AssetStages {
            visual_embedding: StageProvenance::done(),
            caption: StageProvenance::done(),
            tags: StageProvenance::done(),
            ..Default::default()
        };
        assets.push(asset);
    }
    let catalog = LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Synthetic bench".to_owned(),
        roots: Vec::new(),
        paused: true,
        next_asset_id: count as i64 + 1,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    };
    fs::write(
        dir.join("library.json"),
        serde_json::to_string(&catalog)
            .map_err(|error| UvError::InvalidInput(error.to_string()))?,
    )?;
    Ok((dir, true))
}

fn wait_for_library_opened(
    service: &uv_app::service::AppService,
    timeout: Duration,
) -> Result<(), UvError> {
    use uv_core::AppEvent;

    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(event) = service.events().recv_timeout(Duration::from_millis(20))
            && matches!(event, AppEvent::LibraryOpened { .. })
        {
            return Ok(());
        }
    }
    Err(UvError::Platform(
        "timed out waiting for LibraryOpened".to_owned(),
    ))
}

fn wait_for_search_finished(
    service: &uv_app::service::AppService,
    expected: SearchToken,
    timeout: Duration,
) -> Result<(), UvError> {
    use uv_core::AppEvent;

    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(event) = service.events().recv_timeout(Duration::from_millis(20))
            && let AppEvent::SearchFinished { token, .. } = event
            && token == expected
        {
            return Ok(());
        }
    }
    Err(UvError::Platform(format!(
        "timed out waiting for SearchFinished({})",
        expected.0
    )))
}

fn process_rss_mb() -> f64 {
    let output = ProcessCommand::new("tasklist")
        .args([
            "/FI",
            &format!("PID eq {}", std::process::id()),
            "/FO",
            "CSV",
            "/NH",
        ])
        .output();
    let Ok(output) = output else {
        return 0.0;
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let Some(last) = text.split(',').next_back() else {
        return 0.0;
    };
    let value = last
        .trim()
        .trim_matches('"')
        .trim_end_matches(" K")
        .replace(['.', ','], "");
    value
        .parse::<f64>()
        .map(|kilobytes| kilobytes / 1024.0)
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_search_keeps_real_models_as_the_default() {
        assert_eq!(bench_search_model_policy(false, false), (true, false));
        assert_eq!(bench_search_model_policy(true, false), (true, false));
        assert_eq!(bench_search_model_policy(false, true), (false, true));
        assert_eq!(bench_search_model_policy(true, true), (true, false));
    }

    #[test]
    fn bench_asset_filter_maps_the_legacy_values() {
        assert_eq!(
            bench_asset_filter(&BenchFilter::None).unwrap(),
            AssetFilter::default()
        );
        assert_eq!(
            bench_asset_filter(&BenchFilter::Photo).unwrap().kinds,
            Some(vec![AssetKind::Photo])
        );
        assert_eq!(
            bench_asset_filter(&BenchFilter::Video).unwrap().kinds,
            Some(vec![AssetKind::Video])
        );
        assert!(
            bench_asset_filter(&BenchFilter::Favorite)
                .unwrap()
                .favorite_only
        );
    }

    #[test]
    fn bench_asset_filter_converts_date_years_to_inclusive_utc_bounds() {
        let millis_per_day = 86_400_000;
        let filter = bench_asset_filter(&BenchFilter::Date {
            start_year: Some(2020),
            end_year: Some(2025),
        })
        .expect("date filter");
        let date = filter.date.expect("AssetFilter.date");
        assert_eq!(
            date.start_ms,
            Some(uv_search::days_from_civil(2020, 1, 1) * millis_per_day)
        );
        assert_eq!(
            date.end_ms,
            Some(uv_search::days_from_civil(2026, 1, 1) * millis_per_day - 1),
            "the end bound is the last millisecond of the end year"
        );

        let open_start = bench_asset_filter(&BenchFilter::Date {
            start_year: None,
            end_year: Some(2025),
        })
        .expect("open-start date filter");
        let date = open_start.date.expect("AssetFilter.date");
        assert_eq!(date.start_ms, None);
        assert_eq!(
            date.end_ms,
            Some(uv_search::days_from_civil(2026, 1, 1) * millis_per_day - 1)
        );

        let open_end = bench_asset_filter(&BenchFilter::Date {
            start_year: Some(2020),
            end_year: None,
        })
        .expect("open-end date filter");
        let date = open_end.date.expect("AssetFilter.date");
        assert_eq!(
            date.start_ms,
            Some(uv_search::days_from_civil(2020, 1, 1) * millis_per_day)
        );
        assert_eq!(date.end_ms, None);
    }

    #[test]
    fn bench_asset_filter_rejects_invalid_date_ranges() {
        for filter in [
            BenchFilter::Date {
                start_year: Some(2025),
                end_year: Some(2020),
            },
            BenchFilter::Date {
                start_year: None,
                end_year: None,
            },
            BenchFilter::Date {
                start_year: Some(1899),
                end_year: Some(2025),
            },
            BenchFilter::Date {
                start_year: Some(2020),
                end_year: Some(2101),
            },
        ] {
            let error = bench_asset_filter(&filter).expect_err("invalid date range must fail");
            assert!(
                matches!(error, UvError::InvalidInput(_)),
                "{filter}: {error:?}"
            );
        }
    }

    #[test]
    fn bench_budget_rejects_non_positive_or_non_finite_values() {
        assert_eq!(bench_budget_ms("p50-ms", 60.0).unwrap(), 60.0);
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                bench_budget_ms("p50-ms", value).is_err(),
                "{value} must be rejected"
            );
        }
    }

    #[test]
    fn eval_rel_map_resolves_duplicates_to_the_canonical() {
        let dir = std::env::temp_dir().join(format!(
            "uv-cli-rel-map-{}-{}",
            std::process::id(),
            uv_db::now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        let db_path = dir.join("library.db");
        {
            let conn = uv_db::open_rw(&db_path).expect("open db");
            conn.execute(
                "INSERT INTO volumes (id, label, kind, state) VALUES ('root:E:/x', 'x', 'fixed', 'online')",
                [],
            )
            .expect("volume");
            conn.execute(
                "INSERT INTO assets
                   (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
                    created_at, updated_at)
                 VALUES ('root:E:/x', 'canonical.jpg', 'canonical.jpg', 'photo', 1, 1, 'ready', 1, 1),
                        ('root:E:/x', 'copy.jpg', 'copy.jpg', 'photo', 1, 1, 'ready', 1, 1)",
                [],
            )
            .expect("assets");
            let canonical: i64 = conn
                .query_row(
                    "SELECT id FROM assets WHERE rel_path = 'canonical.jpg'",
                    [],
                    |row| row.get(0),
                )
                .expect("canonical id");
            let duplicate: i64 = conn
                .query_row(
                    "SELECT id FROM assets WHERE rel_path = 'copy.jpg'",
                    [],
                    |row| row.get(0),
                )
                .expect("duplicate id");
            conn.execute(
                "INSERT INTO asset_duplicates (asset_id, canonical_id, created_at)
                 VALUES (?1, ?2, 1)",
                rusqlite::params![duplicate, canonical],
            )
            .expect("duplicate link");
        }
        let index = SqliteVecIndex::open(&db_path).expect("open index");
        let map = load_asset_rel_map_canonical(&index).expect("rel map");
        let mapped_to_canonical = map
            .values()
            .filter(|rel| rel.as_str() == "canonical.jpg")
            .count();
        assert_eq!(
            mapped_to_canonical, 2,
            "the canonical and its exact duplicate must share the canonical neutral file"
        );
        drop(index);
        let _ = fs::remove_dir_all(&dir);
    }
}
