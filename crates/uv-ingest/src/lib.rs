//! Idempotent ingestion job queue, lease recovery, and multimodal pipeline orchestration.

pub mod move_executor;
pub mod move_plan;
pub mod orchestrator;
pub mod organize;
pub mod pipeline;
pub mod queue;
pub mod scanner;

pub use move_executor::{
    DEFAULT_MOVE_UNDO_RETENTION_DAYS, MOVE_JOURNAL_FILE, MoveExecutorOptions, MoveItemReport,
    MoveItemStatus, MoveJournalEntry, MoveJournalMode, MoveJournalStatus, MoveRunReport,
    MoveUndoItemReport, MoveUndoOptions, MoveUndoReport, append_move_journal_entry,
    default_move_undo_retention, ensure_root_volume, execute_move_plan,
    execute_move_plan_on_connection, read_move_journal, root_volume_id, same_volume, undo_moves,
    undo_moves_on_connection,
};
pub use move_plan::{
    CollisionPolicy, MoveCriterion, MoveGrouping, MoveMode, MovePlan, MovePlanOptions, PlannedMove,
    SkippedMove, plan_moves, sanitize_component, sanitize_file_name,
};
pub use orchestrator::IngestOrchestrator;
pub use orchestrator::ReindexBatchStats;
pub use organize::{
    BestShotOptions, BurstCandidate, BurstGroup, DuplicateAssetInfo, DuplicateGroup,
    DuplicateMatchKind, DuplicateOptions, FaceClusterOptions, FaceClusterReport,
    FaceClusterSummary, OrganizationReport, cluster_faces, compute_rgba_sharpness_and_quality,
    find_duplicates, select_best_shots,
};
pub use pipeline::{
    DEFAULT_MAX_INFLIGHT_JOBS, IngestConfig, IngestProfile, IngestStats, KeyframePolicy,
    MAX_INFLIGHT_JOBS, StageClassStats, StageOutcome, StageStats, dynamic_to_rgba,
    f32_bytes_to_vec, load_wav_mono_16k, matryoshka_to_vector_parts, plan_keyframe_timestamps,
    write_waveform_png,
};
pub use queue::{
    BACKOFF_SCHEDULE_MS, DEFAULT_LEASE_MS, DEFAULT_LEASE_RENEW_MS, DEFAULT_MAX_ATTEMPTS,
    JobPriority, JobQueue, RetryDisposition, StageClass, backoff_delay_ms, compute_input_key,
    job_kinds,
};
pub use scanner::{
    DiscoveredFile, classify_extension, is_supported_media_path, normalize_rel_path, scan_directory,
};
pub use uv_db::{JobRecord, JobState};

pub fn crate_name() -> &'static str {
    "uv-ingest"
}

#[cfg(test)]
mod tests {
    use super::crate_name;

    #[test]
    fn skeleton_compiles() {
        assert_eq!(crate_name(), "uv-ingest");
    }
}
