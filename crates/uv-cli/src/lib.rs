//! UltraVision CLI library exposing M0 gate checks, indexing, search, benchmarks, and evaluation.

pub mod ablate;
pub mod asr;
pub mod audit;
pub mod bench_scale;
pub mod bench_search_during_ingest;
pub mod calibrate;
pub mod cli;
pub mod commands;
pub mod eval_set;
pub mod feedback;
pub mod fixtures;
pub mod import_json;
pub mod library_ops;
pub mod metrics;
pub mod reindex;
pub mod report;

pub use ablate::{
    AblationBaselineRef, AblationGitInfo, AblationGridConfig, AblationIndexFingerprint,
    AblationModelEvidence, AblationModelFile, AblationModelSpec, AblationParity, AblationReport,
    AblationRun, AblationVariantConfig, render_ablation_table, run_eval_ablate,
};
pub use asr::{AsrTranscribeIn, AsrTranscribeOut, AsrVadOut, run_asr_transcribe, run_asr_vad};
pub use audit::{
    EvalAuditCoverage, EvalAuditCoverageRow, EvalAuditProvenanceModes, EvalAuditReport,
    EvalAuditStage, EvalAuditStrict, EvalAuditVectors, render_eval_audit_table, run_eval_audit,
};
pub use bench_scale::{
    BENCH_SCALE_MODEL_ID, BenchScaleCleanup, BenchScaleColdResult,
    BenchScaleConcurrentScenarioResult, BenchScaleConfig, BenchScaleGitInfo, BenchScaleHardware,
    BenchScaleManifest, BenchScaleMemory, BenchScaleMemoryReading, BenchScaleReport,
    BenchScaleScenarioResult, BenchScaleTimings, ConcurrentIngestReport, VectorSpaceModelDimCount,
    run_bench_scale,
};
pub use bench_search_during_ingest::{
    DuringIngestReport, DuringIngestSampleCounts, DuringIngestSnapshot, DuringIngestStats,
    DuringIngestWorker,
};
pub use calibrate::{
    CalibrationReport, CalibrationRun, render_calibration_table, run_eval_calibrate,
};
pub use cli::{
    AsrCommand, AsrProvider, AsrTranscribeArgs, AsrVadArgs, BenchCommand, BenchFilter,
    BenchIngestArgs, BenchScaleArgs, BenchSearchArgs, BenchSuiteArgs, BenchThumbsArgs, Cli,
    CliProfile, CliSearchMode, Command, DbBackupArgs, DbCheckArgs, DbCommand, DbResetArgs,
    DbRestoreArgs, DuplicatesArgs, EvalAblateArgs, EvalArgs, EvalAuditArgs, EvalBuildArgs,
    EvalCalibrateArgs, EvalCommand, EvalExplainArgs, EvalFeedbackArgs, EvalFeedbackCommand,
    EvalFeedbackExportArgs, EvalFeedbackStatsArgs, EvalFreezeArgs, EvalProfile, EvalRunArgs,
    EvalSplit, ExportJsonArgs, ImportJsonArgs, IndexAction, IndexArgs, IndexGenerationAbandonArgs,
    IndexGenerationArgs, IndexGenerationCommand, IndexGenerationListArgs,
    IndexGenerationPublishArgs, PeopleArgs, SearchArgs, SetupArgs,
};
pub use commands::{
    BenchIngestOut, BenchSearchOut, BenchThumbsOut, DbCheckOut, DuplicatesOut, EvalOut, IndexOut,
    PeopleOut, SearchMomentOut, SearchOut, SetupOut, run_bench_ingest, run_bench_search,
    run_bench_suite, run_bench_thumbs, run_cli, run_db_check, run_duplicates, run_eval, run_index,
    run_people, run_search, run_setup,
};
pub use eval_set::{
    EvalBaseline, EvalBuildOut, EvalExplainOut, EvalExplainQueryOut, EvalFreezeOut, EvalLabel,
    EvalLabelAudit, EvalManifest, EvalManifestEntry, EvalQuery, EvalQueryDraft, EvalRoleProvenance,
    EvalSetQueryResult, EvalSetSummary, FrozenFile, FrozenSet, GradedRankingMetrics, audit_labels,
    run_eval_build, run_eval_explain, run_eval_freeze, run_eval_set, score_graded_ranking,
};
pub use feedback::{
    EvalFeedbackExportOut, EvalFeedbackStatsOut, run_eval_feedback_export, run_eval_feedback_stats,
};
pub use fixtures::{
    LabeledQuery, PTBR_THEMES, default_100_labeled_queries, ensure_photos_fixture,
    ensure_queries_and_golden, expected_rel_path, load_labeled_queries, resolve_library_paths,
};
pub use import_json::{
    IMPORT_VOLUME_ID, ImportJsonOut, LEGACY_REASON, load_catalog, resolve_catalog_path,
    resolve_db_path, run_import_json,
};
pub use library_ops::{
    DbBackupOut, DbResetOut, DbRestoreOut, ExportJsonOut, IndexGenerationActionOut,
    IndexGenerationListOut, IndexGenerationOut, run_db_backup, run_db_reset, run_db_restore,
    run_export_json, run_index_generation_abandon, run_index_generation_list,
    run_index_generation_publish,
};
pub use metrics::{
    EvalSummary, LatencySummary, QueryEvalResult, RankingMetrics, score_query_ranking,
};
pub use reindex::{IndexReindexArgs, IndexReindexOut, IndexReindexStatsOut, run_index_reindex};
pub use report::{
    BuildEnvInfo, M0BenchmarkSuiteReport, render_eval_markdown, render_suite_markdown,
    write_json_pretty,
};
