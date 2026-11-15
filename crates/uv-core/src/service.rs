use crate::ids::{AssetId, LibraryId, PersonId, PlaceId, SceneId, SearchToken, TagId, TsMs};
use crate::media::AssetKind;
use crate::traits::platform::VolumeState;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
    ToggleFavorite {
        asset: AssetId,
    },
    CreateTag {
        name: String,
    },
    TagAssets {
        assets: Vec<AssetId>,
        tag: TagId,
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
    AssignFaceToPerson {
        face: i64,
        target_person: Option<PersonId>,
    },
    ExportXmp {
        assets: Vec<AssetId>,
    },
    Shutdown,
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
    AssetUpdated {
        asset: AssetId,
    },
    /// One grid page finished loading (F2.5). `count` is the number of assets in this page.
    AssetPageLoaded {
        library: LibraryId,
        count: usize,
        has_more: bool,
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
