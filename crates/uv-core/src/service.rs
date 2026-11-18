use crate::ids::{AssetId, LibraryId, PersonId, PlaceId, SceneId, SearchToken, TagId, TsMs};
use crate::media::AssetKind;
use crate::traits::platform::VolumeState;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Default cosine threshold for a free-text custom tag (F3.4).
///
/// Tags are scored by comparing the EmbeddingGemma 2 text embedding of the tag with each asset's
/// visual vector. `0.25` keeps loose visual matches without flooding the grid; the user can raise
/// it per tag (e.g. `0.40` for "surfista de camisa azul") to trade recall for precision.
pub const DEFAULT_CUSTOM_TAG_THRESHOLD: f32 = 0.25;

/// A user-created free-text tag scored against the visual space (F3.4).
///
/// Custom tags are **saved queries**, not evidence: scoring them never writes `asset_tags` and
/// never changes the real tags of an asset. `threshold` is the cosine similarity cutoff applied to
/// the versioned visual model ([`crate::ids::model_ids::EMBED_GEMMA2_VISION`]) at query time, so a
/// model reindex only changes the scores, never this record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomTag {
    /// Stable id used by the UI to run/remove the tag; empty means "derive from `name`".
    pub id: String,
    /// Free text in any language (PT-BR slang and adult terms included), e.g. "gótica".
    pub name: String,
    /// Inclusive cosine cutoff in `0.0..=1.0`.
    pub threshold: f32,
    /// Creation timestamp in UTC milliseconds.
    pub created_at_ms: i64,
}

impl CustomTag {
    /// Clamps a user-provided threshold into the valid cosine range.
    #[must_use]
    pub fn clamped_threshold(threshold: f32) -> f32 {
        if threshold.is_finite() {
            threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_CUSTOM_TAG_THRESHOLD
        }
    }
}

/// Cosine threshold used by a batch face reclustering run to put two faces in the same person.
///
/// F3.9: grouping is the automatic decision, so it stays conservative (`0.55`). The app used to
/// group at `0.40`, which produced over-merged people; the batch command raises it while the
/// incremental scan path keeps the same constant so both paths agree.
pub const FACE_CLUSTER_GROUPING_THRESHOLD: f32 = 0.55;

/// Cosine threshold above which two existing people are only **suggested** for a merge (F3.9).
///
/// Suggestions never change data: they are shown in the people view and the user confirms the
/// merge. It is deliberately higher than [`FACE_CLUSTER_GROUPING_THRESHOLD`] because merging two
/// named people is destructive (it can only be reverted through the `person_merges` undo log).
pub const FACE_CLUSTER_SUGGESTION_THRESHOLD: f32 = 0.68;

/// Default minimum face quality (detector confidence) accepted by a batch reclustering run (F3.9).
///
/// Faces below this confidence are left out of the clustering input: a blurry or tiny face has an
/// unreliable embedding, so clustering it creates false identities. `0.5` keeps clearly detected
/// faces and drops the noise floor. `locked_person` faces are never filtered: the user pinned them.
pub const FACE_CLUSTER_MIN_QUALITY: f32 = 0.5;

/// Default minimum normalized bbox side (width **and** height, `0.0..=1.0`) of a clusterable face.
///
/// F3.9: `0.04` is roughly 40 px on a 1024 px frame — below that the ArcFace embedding carries
/// more interpolation noise than identity. Combined with [`FACE_CLUSTER_MIN_QUALITY`] this is the
/// app-side quality gate (the app face record has no blur score; see the F3.9 notes).
pub const FACE_CLUSTER_MIN_BBOX_SIDE: f32 = 0.04;

/// Quality gate and thresholds of one batch face reclustering run (F3.9).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceReclusterOptions {
    /// Minimum detector confidence (`0.0..=1.0`) a face needs to enter the clustering input.
    pub min_quality: f32,
    /// Minimum normalized bbox width **and** height a face needs to enter the clustering input.
    pub min_bbox_side: f32,
    /// Cosine threshold to join an existing person cluster.
    pub grouping_threshold: f32,
    /// Cosine threshold above which two people are only suggested for a merge.
    pub suggestion_threshold: f32,
}

impl Default for FaceReclusterOptions {
    fn default() -> Self {
        Self {
            min_quality: FACE_CLUSTER_MIN_QUALITY,
            min_bbox_side: FACE_CLUSTER_MIN_BBOX_SIDE,
            grouping_threshold: FACE_CLUSTER_GROUPING_THRESHOLD,
            suggestion_threshold: FACE_CLUSTER_SUGGESTION_THRESHOLD,
        }
    }
}

/// Report of one batch face reclustering run (F3.9).
///
/// Published in `UiSnapshot::face_recluster_report` and rendered as a progress line, because
/// `AppEvent` cannot gain variants without touching `ui/mod.rs` (owned by another executor while
/// F3.9 landed).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FaceReclusterReport {
    /// Effective quality gate (`min_quality`).
    pub min_quality: f32,
    /// Effective minimum bbox side.
    pub min_bbox_side: f32,
    /// Effective grouping threshold.
    pub grouping_threshold: f32,
    /// Effective suggestion threshold.
    pub suggestion_threshold: f32,
    /// Faces present in the catalog before the run.
    pub faces_total: usize,
    /// Faces that passed the quality gate.
    pub faces_eligible: usize,
    /// Faces dropped by the quality gate (low confidence / tiny bbox / no embedding).
    pub faces_filtered: usize,
    /// Faces left assigned to a person after the run.
    pub faces_clustered: usize,
    /// People (clusters) before the run.
    pub people_before: usize,
    /// People (clusters) after the run.
    pub people_after: usize,
    /// Pairs of people the run suggests for a merge (never merged automatically).
    pub merge_suggestions: usize,
    /// Wall-clock duration of the run.
    pub duration_ms: u64,
}

/// Per-stage tally of one batch quality reindex (F3.10).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexStageTally {
    /// `asset_stage_status.stage` key (`visual_embedding`, `caption`, `tags`, ...).
    pub stage: String,
    /// Assets whose stage is `done` after the run.
    pub done: usize,
    /// Assets whose stage is `failed` after the run.
    pub failed: usize,
    /// Assets whose stage is `skipped` after the run (no model, unsupported media, ...).
    pub skipped: usize,
    /// Assets whose stage is still `pending`/`running` after the run.
    pub pending: usize,
    /// Model ids that produced the `done` rows of this stage.
    pub model_ids: Vec<String>,
}

/// Coverage and failure report of one batch quality reindex (F3.10).
///
/// Written to `<library>/reindex-report.json`, published in `UiSnapshot::reindex_report` and
/// summarized in one `AppEvent::ScanProgress` line when the run finishes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReindexReport {
    /// Library the run belonged to.
    pub library_id: String,
    /// UTC milliseconds when the run started.
    pub started_at_ms: i64,
    /// UTC milliseconds when the run finished.
    pub finished_at_ms: i64,
    /// The run only selected assets with legacy/pending stages.
    pub only_legacy: bool,
    /// The requested asset cap, when one was given.
    pub limit: Option<usize>,
    /// Assets in the library that are candidates at all (not missing/ignored/other).
    pub assets_total: usize,
    /// Assets selected for this run (after `only_legacy` and `limit`).
    pub assets_selected: usize,
    /// Assets whose AI artifacts were invalidated and re-queued successfully.
    pub assets_reprocessed: usize,
    /// Assets skipped because the source file is gone.
    pub assets_skipped: usize,
    /// Assets with at least one failed stage or requeue error.
    pub assets_failed: usize,
    /// The run was cancelled (pause, library switch or shutdown) before finishing.
    pub cancelled: bool,
    /// Per-stage coverage.
    pub stages: Vec<ReindexStageTally>,
    /// Distinct model ids used by the `done` stages of this run.
    pub model_ids: Vec<String>,
    /// Human-readable failures (`rel_path: error`), bounded to the first 200 entries.
    pub failures: Vec<String>,
}

/// Serializable request for the physical organization planner (F6.13 phase C).
///
/// The service builds the `MoveGrouping` list from the open catalog and the pure planner, so the
/// UI never needs to know the database layout. `template` accepts the criterion keys in folder
/// order: `person`, `person_group`, `query`, `similar`, `year_month`, `camera`, `place`, `kind`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovePlanSpec {
    /// Registered root (or a new folder that will be attached) where the tree is created.
    pub destination_root: PathBuf,
    /// Folder levels, in order. Empty means the default `person/year_month/kind`.
    pub template: Vec<String>,
    /// Copy instead of move. Copy mode never changes the catalog location.
    #[serde(default)]
    pub copy_instead_of_move: bool,
    /// Assets to organize. Empty means every asset of the library.
    #[serde(default)]
    pub asset_ids: Vec<AssetId>,
    /// Free-text query used by the `query` criterion (the current search term).
    #[serde(default)]
    pub query: Option<String>,
    /// Folder name used by the `similar` criterion instead of the generated duplicate group id.
    #[serde(default)]
    pub similar_group: Option<String>,
}

impl MovePlanSpec {
    /// Default template of the organize panel.
    #[must_use]
    pub fn default_template() -> Vec<String> {
        vec![
            "person".to_owned(),
            "year_month".to_owned(),
            "kind".to_owned(),
        ]
    }
}

/// How a human judged one search result for the current query (F6.20).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalFeedbackVerdict {
    Irrelevant,
    Relevant,
    Graded,
}

impl EvalFeedbackVerdict {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Irrelevant => "irrelevant",
            Self::Relevant => "relevant",
            Self::Graded => "graded",
        }
    }

    #[must_use]
    pub fn from_db(value: &str) -> Option<Self> {
        match value {
            "irrelevant" => Some(Self::Irrelevant),
            "relevant" => Some(Self::Relevant),
            "graded" => Some(Self::Graded),
            _ => None,
        }
    }
}

/// One persisted human judgment for a `(query_norm, asset)` pair (F6.20).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalFeedbackView {
    pub query: String,
    pub query_norm: String,
    pub asset: AssetId,
    pub grade: Option<u8>,
    pub verdict: EvalFeedbackVerdict,
    #[serde(default)]
    pub terms: Vec<String>,
    pub context: Option<String>,
    pub search_mode: Option<String>,
    pub updated_at_ms: i64,
}

/// One human judgment for a batch update (F6.20 phase 3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalFeedbackUpdate {
    pub asset: AssetId,
    pub grade: Option<u8>,
    pub verdict: EvalFeedbackVerdict,
    #[serde(default)]
    pub terms: Vec<String>,
    pub context: Option<String>,
}

/// Commands sent from the UI layer (`uv-app`) to the core `AppService`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AppCommand {
    OpenLibrary {
        path: PathBuf,
    },
    CreateLibrary {
        path: PathBuf,
        name: String,
    },
    AddRoot {
        library: LibraryId,
        path: PathBuf,
    },
    RemoveRoot {
        library: LibraryId,
        path: PathBuf,
        remove_assets: bool,
    },
    EjectVolume {
        mount_path: PathBuf,
    },
    ScanNow {
        library: LibraryId,
    },
    UpdateLibraryIndex {
        library: LibraryId,
        root: Option<PathBuf>,
    },
    ReindexLibrary {
        library: LibraryId,
        root: Option<PathBuf>,
    },
    /// Batch quality reindex of the AI artifacts of the open library (F3.10).
    ///
    /// DB mode only (`library.db`): selects assets (all, or only those whose stages are
    /// `legacy_unverified`/pending/failed), invalidates their AI artifacts and re-queues the
    /// `uv-ingest` stage jobs on a background worker. User data is preserved: rating, favorite,
    /// note, manual tags, pinned faces/people and XMP edits are never touched. A report is
    /// written to `<library>/reindex-report.json`.
    ///
    /// The F3.10 plan names this command `ReindexLibrary`, but that variant already exists above
    /// (the UI's full re-scan) and cannot gain fields without editing `ui/mod.rs`, so the quality
    /// path is a distinct command.
    ReindexLibraryQuality {
        library: LibraryId,
        /// Only assets whose AI evidence still needs work are selected: `legacy_unverified`,
        /// `failed` or `running` stage rows, or no `done` stage at all. Assets fully `done` are
        /// skipped (plain `pending` rows are materialized for stages a media kind does not run).
        only_legacy: bool,
        /// Hard cap on how many assets this run reprocesses.
        limit: Option<usize>,
    },
    PurgeUnusedIndexCache {
        library: LibraryId,
    },
    PauseIndexing {
        library: LibraryId,
        paused: bool,
    },
    Search {
        request: SearchRequest,
        token: SearchToken,
    },
    CancelSearch {
        token: SearchToken,
    },
    /// Scores a free-text custom tag across the whole library without reindexing (F3.4).
    ///
    /// `tag` is embedded with EmbeddingGemma 2 and compared against the visual vectors already
    /// stored for every asset. This is a **saved query**, not evidence: nothing is written to
    /// `asset_tags`. `threshold: None` uses the tag's saved threshold when it exists, otherwise
    /// [`DEFAULT_CUSTOM_TAG_THRESHOLD`].
    ScoreCustomTag {
        library: LibraryId,
        tag: String,
        threshold: Option<f32>,
        limit: usize,
    },
    /// Creates or replaces a free-text custom tag in the open library (F3.4).
    ///
    /// An empty `tag.id` asks the service to derive a stable id from the name.
    SaveCustomTag {
        library: LibraryId,
        tag: CustomTag,
    },
    /// Removes a saved custom tag by id (F3.4). Existing assets are untouched.
    RemoveCustomTag {
        library: LibraryId,
        id: String,
    },
    /// Loads one keyset page of the grid in DB mode (F2.5).
    ///
    /// `cursor: None` restarts paging with a fresh first page (used when the library, filter or
    /// search changes); `Some(cursor)` appends the page that follows `cursor` to the already
    /// loaded assets. In the JSON path this command is a no-op.
    LoadAssetPage {
        library: LibraryId,
        filter: AssetFilter,
        /// `(capture sort key, asset id)` of the last item already shown; `None` starts over.
        cursor: Option<(i64, i64)>,
        limit: usize,
    },
    OpenAsset {
        asset: AssetId,
        ts_ms: Option<TsMs>,
    },
    SetRating {
        asset: AssetId,
        rating: i32,
    },
    /// Sets the same rating on many assets in one write (F5.4 batch bar).
    ///
    /// The rating is clamped to `0..=5`. Assets that already carry the value are skipped, so a
    /// batch action only persists the rows it really changed.
    SetRatingMany {
        assets: Vec<AssetId>,
        rating: i32,
    },
    /// Saves one human relevance judgment for the current search (F6.20).
    ///
    /// `grade` is optional; the one-click inspector path uses `Some(1)`/`Some(0)` with
    /// [`EvalFeedbackVerdict::Relevant`]/[`EvalFeedbackVerdict::Irrelevant`]. Terms and context are
    /// optional and never enter the search ranking automatically.
    SetEvalFeedback {
        query: String,
        asset: AssetId,
        grade: Option<u8>,
        verdict: EvalFeedbackVerdict,
        terms: Vec<String>,
        context: Option<String>,
        mode: SearchMode,
    },
    /// Removes one human judgment (session undo of a first-time feedback).
    DeleteEvalFeedback {
        query: String,
        asset: AssetId,
    },
    /// Loads the human judgments for one query so the inspector can show the current state.
    LoadEvalFeedback {
        query: String,
    },
    /// Saves the same judgment for several assets in one transaction (F6.20 phase 3).
    SetEvalFeedbackBatch {
        query: String,
        updates: Vec<EvalFeedbackUpdate>,
        mode: SearchMode,
    },
    /// Removes human judgments for several assets in one transaction (batch undo).
    DeleteEvalFeedbackBatch {
        query: String,
        assets: Vec<AssetId>,
    },
    ToggleFavorite {
        asset: AssetId,
    },
    /// Sets an explicit favorite state on many assets (F5.4/F5.5).
    ///
    /// Unlike [`Self::ToggleFavorite`] this is idempotent, which is what the batch bar and the
    /// favorite undo need: restoring a mixed selection must not flip the assets that already
    /// matched.
    SetFavoriteMany {
        assets: Vec<AssetId>,
        favorite: bool,
    },
    CreateTag {
        name: String,
    },
    TagAssets {
        assets: Vec<AssetId>,
        tag: TagId,
    },
    /// Removes one tag from many assets (F5.4 batch bar and F5.5 tag undo).
    UntagAssets {
        assets: Vec<AssetId>,
        tag: TagId,
    },
    /// Removes assets from the visible catalog (F5.4 context menu).
    ///
    /// The files on disk are never deleted: the entries move to the detached set (like an ejected
    /// volume), so they can be restored by re-adding the root. The UI must confirm this action.
    RemoveAssets {
        assets: Vec<AssetId>,
    },
    /// Scores the catalog against one asset's visual vector (F5.4 "buscar similares").
    ///
    /// Only assets with a verified visual embedding are scored; the source asset is excluded from
    /// the results. The outcome arrives as `SearchStarted`/`SearchFinished`, like any other search.
    SearchSimilar {
        asset: AssetId,
        token: SearchToken,
        limit: usize,
    },
    RenamePerson {
        person: PersonId,
        name: String,
    },
    RejectFace {
        face: i64,
        person: PersonId,
    },
    MergePeople {
        target: PersonId,
        sources: Vec<PersonId>,
    },
    /// Re-clusters every face of the library in one batch (F3.9).
    ///
    /// Faces below the quality gate (`min_quality`, default [`FACE_CLUSTER_MIN_QUALITY`]) and
    /// below [`FACE_CLUSTER_MIN_BBOX_SIDE`] are left out of the clustering input. `locked_person`
    /// faces and faces of a user-named person keep their assignment. People are never merged
    /// automatically: pairs above [`FACE_CLUSTER_SUGGESTION_THRESHOLD`] become suggestions only.
    ReclusterFaces {
        library: LibraryId,
        /// Overrides [`FACE_CLUSTER_MIN_QUALITY`] for this run.
        min_quality: Option<f32>,
    },
    /// Undoes one recorded `MergePeople` (F3.9).
    ///
    /// Restores every face the merge moved back to the source person (with its previous
    /// `locked_person` flag) and re-creates the source person with its old name. The merge log is
    /// the `person_merges` table in DB mode and a session log for JSON-only libraries.
    UndoMerge {
        library: LibraryId,
        /// `person_merges.id` (DB mode) or the session id (JSON mode).
        merge_id: i64,
    },
    AssignFaceToPerson {
        face: i64,
        target_person: Option<PersonId>,
    },
    ExportXmp {
        assets: Vec<AssetId>,
    },
    /// Removes one AI-generated tag from a single asset (F5.8).
    ///
    /// Only the `asset.ai_tags` evidence entry is dropped; other AI tags, the manual tags and the
    /// stage provenance of the remaining evidence are untouched. The FTS row is refreshed by the
    /// persistence path, so the tag stops matching searches immediately.
    RemoveAiTag {
        asset: AssetId,
        tag: String,
    },
    /// Renames (corrects) one AI-generated tag of a single asset (F5.8).
    ///
    /// The rename is case-insensitive on `from` and never deletes the other AI tags. When `to`
    /// already exists on the asset (as AI or as a manual tag) the duplicate is collapsed instead of
    /// creating two rows.
    RenameAiTag {
        asset: AssetId,
        from: String,
        to: String,
    },
    /// Promotes one AI-generated tag to a manual tag of the same asset (F5.8).
    ///
    /// The tag becomes user-owned (`asset_tags.source = 'manual'`) and leaves `ai_tags`, so a
    /// later reindex cannot silently remove the user's correction.
    PromoteAiTag {
        asset: AssetId,
        tag: String,
    },
    /// Resolves one duplicate group (F5.12).
    ///
    /// `signature` is the stable id of the group (its sorted asset ids), because the display
    /// `group_id` (`dup-exact-1`, ...) is regenerated on every duplicate pass. The decision is
    /// persisted with the library, so "ignorar grupo" survives a restart.
    ResolveDuplicateGroup {
        library: LibraryId,
        signature: String,
        action: DuplicateGroupAction,
    },
    /// Builds a dry-run move plan and publishes the counts/warnings (F6.13 phase C).
    PreviewMovePlan {
        library: LibraryId,
        spec: MovePlanSpec,
    },
    /// Executes a move plan on a background worker (F6.13 phase C).
    ///
    /// The watcher is stopped before the first rename and restarted after the last database
    /// update, so a move never triggers an incremental reindex cascade. The asset ids, derivatives
    /// and vectors are preserved; only `volume_id`, `rel_path`, `file_name` and the FTS row change.
    ExecuteMovePlan {
        library: LibraryId,
        spec: MovePlanSpec,
    },
    /// Reverses the move journal entries inside `RuntimeSettings::move_journal_retention_days`.
    UndoMoves {
        library: LibraryId,
    },
    /// Deletes media files from disk and removes their catalog rows (F6.13 duplicate cleanup).
    ///
    /// The command refuses to delete an asset that is the canonical row of an exact duplicate:
    /// the `asset_duplicates` foreign key is `ON DELETE RESTRICT`, so removing it would lose the
    /// duplicate's artifact resolution. Delete the duplicates first.
    DeleteAssets {
        library: LibraryId,
        assets: Vec<AssetId>,
    },
    Shutdown,
}

/// What the user decided about one duplicate group (F5.12).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DuplicateGroupAction {
    /// Keep the highest-resolution/quality asset and mark every other member as not kept.
    KeepBest,
    /// Hide the group from the duplicates view until it is restored.
    Ignore,
    /// Drop a previous keep/ignore decision for this group.
    Restore,
}

/// Aggregate asset and job counts for an open library.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryCounts {
    pub total_assets: u64,
    pub photos: u64,
    pub videos: u64,
    pub audios: u64,
    pub pending_jobs: u64,
}

/// Per-channel hit counts reported when a search finishes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelStats {
    pub visual_hits: usize,
    pub audio_hits: usize,
    pub text_hits: usize,
    pub fts_hits: usize,
    pub face_hits: usize,
    pub reranked: usize,
}

/// Lifecycle state of an ONNX model managed by `uv-ml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelState {
    Missing,
    Verifying,
    Installed,
    Loading,
    Loaded,
    Error(String),
}

/// Asynchronous events pushed from the core `AppService` to the UI layer (`uv-app`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AppEvent {
    LibraryOpened {
        library: LibraryId,
        counts: LibraryCounts,
    },
    ScanProgress {
        done: u64,
        total: u64,
        current: Option<String>,
        /// Stage/class the pipeline reported for this run (F4.6), e.g. `Rápido: thumb`.
        ///
        /// `None` when the producer has no stage to report; the UI never invents one.
        #[serde(default)]
        stage: Option<String>,
        /// Measured rate in items per second (F4.6); `None` until a sample window exists.
        #[serde(default)]
        rate_per_sec: Option<f32>,
        /// Measured remaining time in milliseconds (F4.6); `None` when the rate is unknown or the
        /// run already finished, so the UI shows "calculando…" instead of a frozen estimate.
        #[serde(default)]
        eta_ms: Option<u64>,
        /// Time elapsed since the run started, in milliseconds (F4.6).
        #[serde(default)]
        elapsed_ms: u64,
        /// Assets already usable in the grid (fast pass done) while heavy AI stages continue
        /// (F4.10). `0` means the producer does not track the split.
        #[serde(default)]
        ready_assets: u64,
    },
    /// Heavy enrichment progress after the fast pass (F5.19).
    ///
    /// `done_assets` counts assets with no queued/running heavy job; `queued_jobs`/`running_jobs`
    /// count jobs, not assets, so a video can contribute several pending stages at once.
    HeavyProgress {
        total_assets: u64,
        done_assets: u64,
        queued_jobs: u64,
        running_jobs: u64,
        failed_jobs: u64,
        active: bool,
    },
    /// Face clustering finished and `people` now contains the detected clusters (F5.20).
    PeopleClustered {
        people: usize,
        faces: usize,
    },
    JobFailed {
        asset: Option<AssetId>,
        kind: String,
        error: String,
    },
    SearchStarted {
        token: SearchToken,
    },
    SearchPartial {
        token: SearchToken,
        items: Vec<Moment>,
    },
    SearchFinished {
        token: SearchToken,
        items: Vec<Moment>,
        took_ms: u64,
        channels: ChannelStats,
    },
    /// Human judgments for one normalized query were loaded (F6.20).
    EvalFeedbackLoaded {
        query: String,
        items: Vec<EvalFeedbackView>,
    },
    /// One human judgment was saved or updated (F6.20).
    EvalFeedbackSaved {
        query: String,
        item: EvalFeedbackView,
    },
    /// One human judgment was removed by undo (F6.20).
    EvalFeedbackDeleted {
        query: String,
        asset: AssetId,
    },
    /// Several human judgments were saved in one batch (F6.20 phase 3).
    EvalFeedbackBatchSaved {
        query: String,
        items: Vec<EvalFeedbackView>,
    },
    /// Several human judgments were removed in one batch (batch undo).
    EvalFeedbackBatchDeleted {
        query: String,
        assets: Vec<AssetId>,
    },
    AssetUpdated {
        asset: AssetId,
    },
    /// One or more people merges were recorded and can be undone (F5.5).
    ///
    /// `merge_ids` are the `person_merges` ids (DB mode) or session ids (JSON mode) in the order
    /// they were recorded, so the UI can offer "Desfazer" with the exact records of this action.
    PersonMerged {
        library: LibraryId,
        merge_ids: Vec<i64>,
    },
    /// A free-text custom tag was created or updated (F3.4).
    CustomTagSaved {
        library: LibraryId,
        tag: CustomTag,
    },
    /// A free-text custom tag was removed (F3.4).
    CustomTagRemoved {
        library: LibraryId,
        id: String,
    },
    /// A smart folder was created, edited or removed (F5.12).
    ///
    /// Smart folders are saved queries: no asset changed, so the UI only has to reload the
    /// snapshot that lists them.
    SmartFoldersChanged {
        library: LibraryId,
    },
    /// A free-text custom tag finished scoring (F3.4).
    ///
    /// `items` are catalog assets above `threshold`, ordered by visual similarity. `total` is the
    /// number of assets above the threshold before `limit` truncation and `vector_count` is how
    /// many assets had a usable visual vector at all (so the UI can tell "no vectors" from "below
    /// threshold"). `model_id` is the versioned visual-space model used for the scores and
    /// `text_model_id` the model that embedded the tag text.
    CustomTagScored {
        library: LibraryId,
        tag: String,
        threshold: f32,
        model_id: String,
        text_model_id: String,
        items: Vec<Moment>,
        total: usize,
        vector_count: usize,
    },
    /// One grid page finished loading (F2.5). `count` is the number of assets in this page.
    AssetPageLoaded {
        library: LibraryId,
        count: usize,
        has_more: bool,
    },
    /// An XMP sidecar export finished (F5.8).
    ///
    /// `written` counts sidecars created/updated by this app, `preserved` counts sidecars that
    /// already belonged to another tool (they are never overwritten) and `failed` counts writes
    /// that returned an I/O error. Nothing is reported as exported unless the file really holds
    /// our payload.
    XmpExported {
        written: usize,
        preserved: usize,
        failed: usize,
    },
    /// A dry-run move plan was built (F6.13 phase C).
    ///
    /// `sample` holds up to eight `origem → destino` lines for the preview; `free_bytes` is the
    /// free space of the destination volume when it could be identified.
    MovePlanPreview {
        library: LibraryId,
        moves: usize,
        skipped: usize,
        total_bytes: u64,
        free_bytes: Option<u64>,
        /// Moves whose source and destination are on different volumes (copy + verify path).
        cross_volume: usize,
        warnings: Vec<String>,
        sample: Vec<String>,
    },
    /// A move plan finished (F6.13 phase C).
    MovePlanExecuted {
        library: LibraryId,
        moved: usize,
        copied: usize,
        failed: usize,
        skipped: usize,
        bytes: u64,
        warnings: Vec<String>,
        failures: Vec<String>,
    },
    /// The move journal undo finished (F6.13 phase C).
    MovesUndone {
        library: LibraryId,
        undone: usize,
        failed: usize,
        skipped: usize,
        warnings: Vec<String>,
    },
    /// A destructive duplicate cleanup finished (F6.13 phase C).
    AssetsDeleted {
        library: LibraryId,
        deleted: usize,
        failed: usize,
        failures: Vec<String>,
    },
    VolumeStateChanged {
        volume: String,
        state: VolumeState,
    },
    ModelStateChanged {
        model: String,
        state: ModelState,
    },
    Error {
        message: String,
    },
}

/// Search execution depth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SearchMode {
    #[default]
    Fast,
    Deep,
}

/// Inclusive UTC millisecond timestamp bounds for asset capture date filtering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DateRange {
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
}

/// Multimodal search query dispatched from the UI or CLI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    pub mode: SearchMode,
    pub filters: AssetFilter,
    pub limit: usize,
    pub group_into_moments: bool,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            mode: SearchMode::Fast,
            filters: AssetFilter::default(),
            limit: 100,
            group_into_moments: true,
        }
    }
}

/// Aspect-ratio bucket used in [`AspectRatioFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AspectRatioKind {
    Portrait,
    Landscape,
    Square,
}

/// Structured aspect-ratio filter constraint (`width / height`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AspectRatioFilter {
    #[serde(default)]
    pub kind: Option<AspectRatioKind>,
    /// Inclusive minimum aspect ratio scaled by 1000 (e.g. `1777` for ~16:9).
    #[serde(default)]
    pub min_x1000: Option<u32>,
    /// Inclusive maximum aspect ratio scaled by 1000.
    #[serde(default)]
    pub max_x1000: Option<u32>,
}

/// Minimum persisted adult score treated as adult content (F3.8).
///
/// The score is local and derived from calibrated SigLIP adult tags corroborated by skin
/// proportion (see `uv_ml::adult_score`). `0.5` is the documented boundary: a strong adult tag
/// alone already crosses it, while skin proportion by itself can never create the evidence.
pub const ADULT_SCORE_THRESHOLD: f32 = 0.5;

/// Structured filter constraints applied alongside vector/lexical retrieval.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetFilter {
    pub kinds: Option<Vec<AssetKind>>,
    pub date: Option<DateRange>,
    pub people: Vec<PersonId>,
    pub places: Vec<PlaceId>,
    pub tags: Vec<TagId>,
    pub volumes: Vec<String>,
    pub min_rating: Option<i32>,
    pub favorite_only: bool,
    pub has_speech: Option<bool>,
    pub has_text: Option<bool>,
    /// Dominant color filter: `#RRGGBB` hex or color family name (`azul`, `vermelho`, `verde`, etc.).
    #[serde(default)]
    pub dominant_color: Option<String>,
    /// Aspect ratio filter (`portrait`, `landscape`, `square`, or thousandths bounds).
    #[serde(default)]
    pub aspect_ratio: Option<AspectRatioFilter>,
    /// Optional adult-content filter (F3.8). `None` means "no filter" (the default):
    /// adult content stays indexed, tagged and searchable. `Some(true)` keeps assets whose
    /// persisted `adult_score` is at/above [`ADULT_SCORE_THRESHOLD`]; `Some(false)` keeps the
    /// rest, treating assets without a score as "not adult".
    #[serde(default)]
    pub adult: Option<bool>,
}

/// Ranked asset or video temporal interval returned by search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moment {
    pub asset: AssetId,
    pub kind: AssetKind,
    pub start_ms: Option<TsMs>,
    pub end_ms: Option<TsMs>,
    pub score: f32,
    pub evidence: Vec<Evidence>,
    pub thumbnail: Option<String>,
}

/// Explainability chip describing why a `Moment` matched a search query.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Evidence {
    Visual {
        score: f32,
        scene: Option<SceneId>,
        ts_ms: Option<TsMs>,
    },
    Speech {
        segment: i64,
        text: String,
        start_ms: TsMs,
        end_ms: TsMs,
    },
    Ocr {
        block: i64,
        text: String,
        ts_ms: TsMs,
    },
    Person {
        person: PersonId,
        name: String,
        score: f32,
    },
    Place {
        name: String,
        distance_m: Option<u32>,
    },
    Meta {
        label: String,
        value: String,
    },
}
