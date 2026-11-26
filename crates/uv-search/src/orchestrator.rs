use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rusqlite::{Connection, params, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};
use uv_core::{
    AppEvent, AssetFilter, AssetId, AssetKind, CancelToken, ChannelStats, EMBEDDING_SEARCH_DIM,
    Embedder, Evidence, ModelId, Moment, PersonId, PlaceId, PlannerContext, QueryPlan, Reranker,
    SceneId, SearchMode, SearchRequest, SearchToken, Space, TagId, TextInput, TextRole, TsMs,
    UvError, model_ids,
};
use uv_db::{
    AssetRepo, IndexGenerationRepo, NewSearchImpression, PersonFaceRepo, PersonSummary, SearchRepo,
    SmartFolderRecord, SpaceJournalRepo, SqliteResultExt, TagAlbumRepo, now_unix_ms,
};
use uv_index::{
    AssetMetadataHint, CandidateFeatures, ChannelBreakdown, ChannelHit, DiversityItem,
    DuplicateGroup, DuplicateOptions, FusedCandidate, LinearPersonalizer, PersonalizerWeights,
    RrfChannel, RrfConfig, SearchDiversityConfig, SqliteVecIndex, diversity_order, find_duplicates,
    fuse_rrf,
};
use uv_ml::EmbeddingGemma2Embedder;

use crate::normalizer::normalize_ptbr;
use crate::parser::{DetailedQueryPlan, DeterministicQueryPlanner};
use crate::pipeline::SearchPipelineConfig;

const DEFAULT_MOMENT_WINDOW_MS: TsMs = 5_000;

/// Default number of retrieval channels executed concurrently (UV2-37).
///
/// Chosen to match the default `uv_db::ReadPoolConfig`'s four read-only connections: more workers
/// than pooled readers cannot run SQL in parallel anyway. Every search clamps the effective value
/// to the number of enabled channels, so a simple FTS-only query never spawns four threads. The
/// result, fusion order and trace are independent of this value; `1` restores the fully sequential
/// path exactly.
pub const DEFAULT_CHANNEL_PARALLELISM: usize = 4;

/// Rows per `IN (...)` batch when hydrating per-asset/per-vector metadata (UV2-39).
///
/// Kept well under SQLite's default `SQLITE_MAX_VARIABLE_NUMBER` (999 on older builds) so the
/// search path never depends on a build-time limit being raised.
const HYDRATION_CHUNK_SIZE: usize = 500;

/// Statements `hydrate_asset_chunk` prepares per chunk: assets, derivatives, places and scenes.
const ASSET_CONTEXT_STATEMENTS_PER_CHUNK: usize = 4;

/// Default number of fully-ranked searches kept in the query result cache (UV2-35).
///
/// A cycle over more distinct queries than the capacity evicts everything before the next round,
/// so 128 covers the 100-query benchmark set with headroom while keeping the cache small (entries
/// hold one page of moments plus the trace).
pub const DEFAULT_QUERY_CACHE_CAPACITY: usize = 128;

type EmbeddedQuery = (Vec<u8>, usize, Option<Vec<f32>>);
type CatalogMaps = (
    PlannerContext,
    HashMap<String, PersonId>,
    HashMap<String, PlaceId>,
    HashMap<String, TagId>,
);
type VecRowTarget = (AssetId, Option<SceneId>, Option<TsMs>);
type MomentWindowEntry = ((Option<SceneId>, Option<TsMs>), Vec<Evidence>);
/// Best face per asset: `(confidence, scene, ts, person, name)`.
type FaceCandidate = (f32, Option<SceneId>, Option<TsMs>, PersonId, String);

/// Cheap catalog fingerprint used to invalidate the planner cache (UV2-102).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
struct CatalogVersion {
    assets: i64,
    max_asset_updated_at: i64,
    people: i64,
    max_person_name: String,
    places: i64,
    max_place_name: String,
    tags: i64,
    max_tag_name: String,
}

struct CachedCatalog {
    version: CatalogVersion,
    maps: CatalogMaps,
}

/// Result of one query-cache lookup (UV2-35).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryCacheOutcome {
    /// The query was served from the cache; telemetry was regenerated.
    Hit,
    /// The query was executed and its result inserted into the cache.
    Miss,
    /// Caching is disabled (capacity `0`) or the key could not be serialized.
    Bypass,
}

/// Cumulative query-cache diagnostics exposed by [`SearchOrchestrator`] (UV2-35).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub evictions: u64,
    /// Number of times the whole cache was dropped because the catalog fingerprint, published
    /// generation, `space_journal` watermark or personalizer weights/revision changed.
    pub invalidations: u64,
    pub entries: usize,
    pub capacity: usize,
}

/// Everything a cache hit needs to answer a search without touching the index or the models.
#[derive(Clone, Debug)]
struct CachedSearch {
    plan: DetailedQueryPlan,
    moments: Vec<Moment>,
    /// Moments emitted by `SearchPartial` (before Deep reranking/personalization).
    partial_moments: Vec<Moment>,
    channels: ChannelStats,
    trace: SearchTrace,
    effective_mode: SearchMode,
    filters_json: Option<String>,
}

/// Snapshot that must stay stable for cached results to remain valid.
///
/// The personalizer is included as an explicit revision **and** as its current linear weights.
/// Callers that mutate the personalizer out of band must still call
/// [`SearchOrchestrator::note_personalization_changed`] (or [`SearchOrchestrator::invalidate_query_cache`]).
#[derive(Clone, Debug, PartialEq)]
struct QueryCacheStamp {
    catalog: CatalogVersion,
    generation: Option<i64>,
    journal_id: Option<i64>,
    personalization_revision: u64,
    personalizer_weights: Option<PersonalizerWeights>,
}

#[derive(Default)]
struct QueryResultCache {
    capacity: usize,
    stamp: Option<QueryCacheStamp>,
    entries: HashMap<String, Arc<CachedSearch>>,
    /// Least-recently-used key first.
    order: VecDeque<String>,
    hits: u64,
    misses: u64,
    insertions: u64,
    evictions: u64,
    invalidations: u64,
    last_outcome: Option<QueryCacheOutcome>,
}

impl QueryResultCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            ..Self::default()
        }
    }

    fn stats(&self) -> QueryCacheStats {
        QueryCacheStats {
            hits: self.hits,
            misses: self.misses,
            insertions: self.insertions,
            evictions: self.evictions,
            invalidations: self.invalidations,
            entries: self.entries.len(),
            capacity: self.capacity,
        }
    }

    fn clear_entries(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn evict_to_capacity(&mut self) {
        while self.entries.len() > self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if self.entries.remove(&oldest).is_some() {
                self.evictions += 1;
            }
        }
    }

    /// Drops every entry when `stamp` moved; counts one invalidation per stamp change.
    fn sync_stamp(&mut self, stamp: &QueryCacheStamp) {
        match self.stamp.as_ref() {
            Some(current) if current == stamp => {}
            Some(_) => {
                self.clear_entries();
                self.invalidations += 1;
                self.stamp = Some(stamp.clone());
            }
            None => self.stamp = Some(stamp.clone()),
        }
    }

    fn lookup(&mut self, key: &str, stamp: &QueryCacheStamp) -> Option<Arc<CachedSearch>> {
        if self.capacity == 0 {
            self.last_outcome = Some(QueryCacheOutcome::Bypass);
            return None;
        }
        self.sync_stamp(stamp);
        match self.entries.get(key).cloned() {
            Some(entry) => {
                self.hits += 1;
                self.last_outcome = Some(QueryCacheOutcome::Hit);
                if let Some(position) = self.order.iter().position(|cached| cached == key) {
                    self.order.remove(position);
                }
                self.order.push_back(key.to_owned());
                Some(entry)
            }
            None => {
                self.misses += 1;
                self.last_outcome = Some(QueryCacheOutcome::Miss);
                None
            }
        }
    }

    fn insert(&mut self, key: String, entry: Arc<CachedSearch>) {
        if self.capacity == 0 {
            return;
        }
        let replaced = self.entries.contains_key(&key);
        self.entries.insert(key.clone(), entry);
        if let Some(position) = self.order.iter().position(|cached| cached == &key) {
            self.order.remove(position);
        }
        self.order.push_back(key);
        if !replaced {
            self.insertions += 1;
        }
        self.evict_to_capacity();
    }

    fn invalidate(&mut self) {
        if !self.entries.is_empty() || self.stamp.is_some() {
            self.clear_entries();
            self.invalidations += 1;
        }
        self.stamp = None;
    }
}

/// Serialized cache key: normalized query, resolved plan/filters and every configuration knob that
/// can change ranking (UV2-35). Serialization keeps float-containing configs hashable/deterministic.
#[derive(Serialize)]
struct QueryCacheKey<'a> {
    normalized_query: &'a str,
    rerank_query: &'a str,
    mode: SearchMode,
    filters: &'a AssetFilter,
    query_plan: &'a QueryPlan,
    matched_people: &'a [String],
    matched_places: &'a [String],
    matched_tags: &'a [String],
    limit: usize,
    group_into_moments: bool,
    pipeline: SearchPipelineConfig,
    diversity: SearchDiversityConfig,
    rrf: &'a RrfConfig,
    personalizer_weights: Option<PersonalizerWeights>,
    catalog: &'a CatalogVersion,
    generation: Option<i64>,
    journal_id: Option<i64>,
}

/// Background telemetry jobs (UV2-102). The event row is still synchronous; the N impressions
/// are written off the search path.
enum TelemetryJob {
    Impressions {
        event_id: i64,
        impressions: Vec<NewSearchImpression>,
    },
    Flush(Sender<()>),
}

/// Abstracts either [`EmbeddingGemma2Embedder`] (providing both `256d i8` and `768d f32` for
/// Stage-2 re-ranking) or any generic [`uv_core::Embedder`] trait object.
#[derive(Clone)]
pub enum SearchEmbedder {
    Gemma2(Arc<EmbeddingGemma2Embedder>),
    Trait(Arc<dyn Embedder>),
}

impl SearchEmbedder {
    fn embed_query(&self, query_text: &str) -> Result<EmbeddedQuery, UvError> {
        match self {
            Self::Gemma2(gemma) => {
                let mat = gemma.embed_text_with_title(query_text, TextRole::Query, None)?;
                let full_f32 = mat.full_f32.to_f32_vec()?;
                let dim = mat.search_i8.dim;
                Ok((mat.search_i8.data, dim, Some(full_f32)))
            }
            Self::Trait(emb) => {
                let mut res = emb.embed_text(&[TextInput {
                    text: query_text.to_owned(),
                    role: TextRole::Query,
                }])?;
                let first = res.pop().ok_or_else(|| {
                    UvError::Inference("embedder returned empty batch".to_owned())
                })?;
                let dim = first.dim;
                Ok((first.data, dim, None))
            }
        }
    }
}

/// Stage-aware retrieval trace for one search.
///
/// Every list is deduplicated by asset, preserving rank order. The trace never changes ranking; it
/// records what the retrieval/rerank/aggregation stages actually produced so evaluation can measure
/// candidate recall at each boundary (UV2-96).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchTrace {
    /// Union of every channel hit, before RRF.
    pub channel_union: Vec<AssetId>,
    /// RRF-fused candidates, before the cross-encoder.
    pub fused: Vec<AssetId>,
    /// Candidates actually sent to the cross-encoder (textual evidence only).
    pub rerank_input: Vec<AssetId>,
    /// Candidates ordered by their post-rerank score, before personalization/aggregation.
    pub post_rerank: Vec<AssetId>,
    /// Assets after moment aggregation, before the final diversity pass.
    pub aggregated: Vec<AssetId>,
    /// Final result assets after diversity.
    pub final_results: Vec<AssetId>,
}

/// How many asset-context rows and SQL statements one search hydrated, split around the first
/// partial (UV2-38b/UV2-39).
///
/// The head-first path hydrates only the RRF head before emitting `SearchPartial` and loads the
/// remaining fused candidates afterwards for the final result. A cache hit hydrates nothing, so
/// every counter is `0` there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HydrationStats {
    /// Unique asset rows hydrated before the first `SearchPartial`.
    pub partial_assets: usize,
    /// Unique asset rows hydrated across the whole search (partial + final phases).
    pub total_assets: usize,
    /// SQL statements executed by hydration before the first `SearchPartial` (UV2-39).
    ///
    /// Counts the fused-candidate priors plus the head hydration: one statement per table per
    /// `HYDRATION_CHUNK_SIZE` batch. Independent of how many assets those batches cover.
    pub partial_queries: usize,
    /// SQL statements executed by hydration across the whole search (priors + head + tail).
    ///
    /// With 4 statements per asset-context chunk this stays in the low tens even for thousands of
    /// candidates, which is the point of the batched `IN (...)` hydration (UV2-39).
    pub total_queries: usize,
}

/// Per-stage wall-clock timings of one search (UV2-38 diagnostics).
///
/// Each stage is measured with an [`Instant`] on the calling thread and rounded down to whole
/// milliseconds, so summing them can be at most a few milliseconds above [`SearchOutput::took_ms`].
/// A stage that does not run is `0` (for example `rerank_ms` in `Fast` mode or with no textual
/// candidates), and a cache hit replays a stored result without running any stage, so every field
/// is `0` there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchTimings {
    /// Query embedding (text/vision) before any retrieval channel runs.
    pub query_embed_ms: u64,
    /// Every retrieval channel, including the parallel channel workers.
    pub retrieval_ms: u64,
    /// Head + tail asset-context hydration.
    pub hydration_ms: u64,
    /// Cross-encoder reranking (`Deep` mode).
    pub rerank_ms: u64,
    /// Moment aggregation: `build_moments`, the diversity pass and the final personalization
    /// reorder (everything between hydration and telemetry except reranking), including the
    /// head-first partial build.
    ///
    /// This is where the end of the pipeline re-groups the final candidates into `Moment`s and
    /// applies diversity/ordering; the head-first fast path skips the final rebuild when the
    /// partial page is already the final page.
    pub aggregation_ms: u64,
}

/// Output summary of a completed search run.
#[derive(Clone, Debug)]
pub struct SearchOutput {
    pub plan: DetailedQueryPlan,
    pub moments: Vec<Moment>,
    pub took_ms: u64,
    pub channels: ChannelStats,
    pub search_event_id: i64,
    pub trace: SearchTrace,
    /// Effective depth after combining the request with planner hints.
    pub effective_mode: SearchMode,
    /// Milliseconds from `SearchStarted` to the `SearchPartial` emission (UV2-38a).
    ///
    /// The partial is produced before the cross-encoder reranker runs, so this value measures
    /// first-paint latency. `None` only when the search failed before a partial could be emitted;
    /// a cached search records its own value because it replays a fresh partial event.
    pub first_partial_ms: Option<u64>,
    /// Head-first hydration diagnostics (UV2-38b/UV2-39).
    pub hydration: HydrationStats,
    /// Per-stage timings for this search (UV2-38 diagnostics).
    pub timings: SearchTimings,
}

/// One asset above the custom-tag threshold, with the visual evidence behind its score (F3.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CustomTagHit {
    pub asset: AssetId,
    pub score: f32,
    pub scene: Option<SceneId>,
    pub ts_ms: Option<TsMs>,
}

/// Result of scoring a free-text custom tag against the visual space (F3.4).
///
/// `hits` are ordered by descending similarity and already truncated to the requested limit;
/// `total` is how many distinct assets among the over-fetched neighbors were above the threshold
/// before truncation and `vector_count` is how many assets had a usable visual vector for the
/// model at all.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CustomTagScore {
    pub hits: Vec<CustomTagHit>,
    pub total: usize,
    pub vector_count: usize,
}

/// Multimodal search orchestrator coordinating PT-BR query planning, kNN (`Visual`/`Audio`/`Text`),
/// FTS5 lexical search, face/scene composite intersection, RRF fusion, optional Deep reranking,
/// linear personalization, `Moment` grouping, and local search telemetry.
pub struct SearchOrchestrator {
    index: Arc<SqliteVecIndex>,
    embedder: SearchEmbedder,
    reranker: Option<Arc<dyn Reranker>>,
    personalizer: Arc<Mutex<LinearPersonalizer>>,
    rrf_config: RrfConfig,
    diversity_config: SearchDiversityConfig,
    pipeline_config: SearchPipelineConfig,
    moment_window_ms: TsMs,
    /// How many retrieval channels may run concurrently (UV2-37); `1` is sequential.
    channel_parallelism: usize,
    /// Cumulative channel workers dispatched to scoped threads (UV2-37 diagnostic).
    channel_tasks_spawned: AtomicUsize,
    catalog_cache: Mutex<Option<CachedCatalog>>,
    catalog_cache_loads: AtomicUsize,
    /// Cumulative asset-context rows hydrated by searches (UV2-38b diagnostic).
    hydration_rows_loaded: AtomicUsize,
    /// Cumulative moment aggregations (`build_moments` + diversity) executed by searches.
    ///
    /// A head-first search whose partial page is provably the final page runs the aggregation
    /// once; a cache hit runs none. This diagnostic never affects results.
    aggregation_builds: AtomicUsize,
    /// Fully-ranked searches keyed by query/plan/filters/config (UV2-35).
    ///
    /// Entries are dropped when the catalog fingerprint, published generation, `space_journal`
    /// watermark or personalizer change. Derivative-only changes (for example a thumbnail
    /// regenerated for an unchanged asset row) are **not** part of the stamp; call
    /// [`SearchOrchestrator::invalidate_query_cache`] after those, or keep the cache disabled.
    query_cache: Mutex<QueryResultCache>,
    personalization_revision: AtomicU64,
    telemetry_tx: Sender<TelemetryJob>,
}

impl SearchOrchestrator {
    pub fn new(
        index: Arc<SqliteVecIndex>,
        embedder: Arc<EmbeddingGemma2Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
    ) -> Self {
        let telemetry_tx = spawn_telemetry_worker(Arc::clone(&index));
        Self {
            index,
            embedder: SearchEmbedder::Gemma2(embedder),
            reranker,
            personalizer: Arc::new(Mutex::new(LinearPersonalizer::default())),
            rrf_config: RrfConfig::default(),
            diversity_config: SearchDiversityConfig::default(),
            pipeline_config: SearchPipelineConfig::default(),
            moment_window_ms: DEFAULT_MOMENT_WINDOW_MS,
            channel_parallelism: DEFAULT_CHANNEL_PARALLELISM,
            channel_tasks_spawned: AtomicUsize::new(0),
            catalog_cache: Mutex::new(None),
            catalog_cache_loads: AtomicUsize::new(0),
            hydration_rows_loaded: AtomicUsize::new(0),
            aggregation_builds: AtomicUsize::new(0),
            query_cache: Mutex::new(QueryResultCache::new(DEFAULT_QUERY_CACHE_CAPACITY)),
            personalization_revision: AtomicU64::new(0),
            telemetry_tx,
        }
    }

    pub fn with_trait_embedder(
        index: Arc<SqliteVecIndex>,
        embedder: Arc<dyn Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
    ) -> Self {
        let telemetry_tx = spawn_telemetry_worker(Arc::clone(&index));
        Self {
            index,
            embedder: SearchEmbedder::Trait(embedder),
            reranker,
            personalizer: Arc::new(Mutex::new(LinearPersonalizer::default())),
            rrf_config: RrfConfig::default(),
            diversity_config: SearchDiversityConfig::default(),
            pipeline_config: SearchPipelineConfig::default(),
            moment_window_ms: DEFAULT_MOMENT_WINDOW_MS,
            channel_parallelism: DEFAULT_CHANNEL_PARALLELISM,
            channel_tasks_spawned: AtomicUsize::new(0),
            catalog_cache: Mutex::new(None),
            catalog_cache_loads: AtomicUsize::new(0),
            hydration_rows_loaded: AtomicUsize::new(0),
            aggregation_builds: AtomicUsize::new(0),
            query_cache: Mutex::new(QueryResultCache::new(DEFAULT_QUERY_CACHE_CAPACITY)),
            personalization_revision: AtomicU64::new(0),
            telemetry_tx,
        }
    }

    pub fn personalizer(&self) -> &Arc<Mutex<LinearPersonalizer>> {
        &self.personalizer
    }

    pub fn rrf_config(&self) -> &RrfConfig {
        &self.rrf_config
    }

    /// Cross-encoder configured for [`uv_core::SearchMode::Deep`], when one was supplied.
    ///
    /// `None` in fast mode (and for callers that build the orchestrator without a reranker);
    /// `Some(BgeReranker)` when [`crate::SearchRuntime`] built a deep runtime, which is what
    /// UV2-03 verifies.
    pub fn reranker(&self) -> Option<&Arc<dyn Reranker>> {
        self.reranker.as_ref()
    }

    pub fn set_rrf_config(&mut self, config: RrfConfig) {
        self.rrf_config = config;
    }

    pub fn diversity_config(&self) -> &SearchDiversityConfig {
        &self.diversity_config
    }

    pub fn set_diversity_config(&mut self, config: SearchDiversityConfig) {
        self.diversity_config = config;
    }

    /// Explicit channel/personalization policy used by evaluation ablations (UV2-107).
    pub fn pipeline_config(&self) -> &SearchPipelineConfig {
        &self.pipeline_config
    }

    /// Changes the pipeline without rebuilding models or the index.
    ///
    /// Defaults preserve production behavior; disabled channels produce no hits at all.
    pub fn set_pipeline_config(&mut self, config: SearchPipelineConfig) {
        self.pipeline_config = config;
    }

    /// How many independent retrieval channels may run concurrently (UV2-37).
    ///
    /// `1` is the fully sequential path. Any other value is clamped per search to the number of
    /// enabled channels, so a value larger than the work never spawns idle workers. The returned
    /// moments, fusion order, trace and telemetry are identical for every value.
    pub fn channel_parallelism(&self) -> usize {
        self.channel_parallelism
    }

    /// Sets the channel concurrency budget (UV2-37). `0` is treated as `1` (sequential).
    pub fn set_channel_parallelism(&mut self, parallelism: usize) {
        self.channel_parallelism = parallelism.max(1);
    }

    /// Cumulative number of channel workers dispatched to scoped threads (UV2-37 diagnostic).
    ///
    /// Sequential searches (`channel_parallelism == 1`) always add `0`; a parallel search adds one
    /// per enabled channel. This never affects results and exists so tests and benchmarks can prove
    /// the parallel path was actually taken.
    pub fn channel_tasks_spawned(&self) -> usize {
        self.channel_tasks_spawned.load(Ordering::Relaxed)
    }

    /// Number of times the planner catalog maps were actually reloaded (UV2-102 diagnostic).
    pub fn catalog_cache_loads(&self) -> usize {
        self.catalog_cache_loads.load(Ordering::Relaxed)
    }

    /// Cumulative number of asset-context rows hydrated by searches (UV2-38b diagnostic).
    ///
    /// Counts unique asset ids loaded per search, so a first page that hydrates `limit` candidates
    /// for the partial and the rest for the final result adds the full candidate count. Cache hits
    /// hydrate nothing and therefore add `0`.
    pub fn hydration_rows_loaded(&self) -> usize {
        self.hydration_rows_loaded.load(Ordering::Relaxed)
    }

    /// Cumulative number of moment aggregations executed by searches (diagnostic).
    ///
    /// Counts each `build_moments` + diversity pass, including the head-first partial build. A
    /// search whose partial page is already the final page adds `1` (the partial build is reused
    /// instead of rebuilding); a cache hit adds `0`. This never affects results.
    pub fn aggregation_builds(&self) -> usize {
        self.aggregation_builds.load(Ordering::Relaxed)
    }

    /// Cumulative query result cache diagnostics (UV2-35).
    pub fn query_cache_stats(&self) -> QueryCacheStats {
        self.query_cache
            .lock()
            .map(|cache| cache.stats())
            .unwrap_or_default()
    }

    /// Outcome of the most recent cache lookup (`None` before the first search).
    pub fn last_query_cache_outcome(&self) -> Option<QueryCacheOutcome> {
        self.query_cache
            .lock()
            .ok()
            .and_then(|cache| cache.last_outcome)
    }

    /// Number of fully-ranked searches the cache may retain (`0` disables it).
    ///
    /// Shrinking the capacity evicts the least-recently-used entries immediately.
    pub fn set_query_cache_capacity(&mut self, capacity: usize) {
        if let Ok(mut cache) = self.query_cache.lock() {
            cache.capacity = capacity;
            cache.evict_to_capacity();
        }
    }

    /// Drops every cached search and counts one invalidation (UV2-35).
    ///
    /// Call after mutating the `space_journal`/catalog through a path that does not bump the
    /// fingerprint, or after replacing the personalizer wholesale.
    pub fn invalidate_query_cache(&self) {
        if let Ok(mut cache) = self.query_cache.lock() {
            cache.invalidate();
        }
    }

    /// Marks the personalizer as changed so cached results never survive a feedback update.
    ///
    /// [`LinearPersonalizer::record_feedback`] changes the linear weights, which the cache already
    /// detects. This explicit revision covers out-of-band mutations (for example loading a
    /// persisted personalizer into the same lock) where weights may coincide numerically.
    pub fn note_personalization_changed(&self) {
        self.personalization_revision
            .fetch_add(1, Ordering::Relaxed);
        self.invalidate_query_cache();
    }

    /// Blocks until every queued telemetry job has been written (tests and graceful shutdown).
    pub fn flush_telemetry(&self) {
        let (tx, rx) = mpsc::channel();
        if self.telemetry_tx.send(TelemetryJob::Flush(tx)).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Returns the planner catalog maps and the fingerprint they were loaded from.
    ///
    /// Maps are reused while the catalog fingerprint is unchanged (UV2-102); the fingerprint is
    /// also part of the query cache stamp (UV2-35).
    fn catalog_maps_with_version(
        &self,
        now_ms: i64,
    ) -> Result<(CatalogMaps, CatalogVersion), UvError> {
        let version = self.index.with_read_conn(catalog_version)?;
        let mut cache = self
            .catalog_cache
            .lock()
            .map_err(|_| UvError::Other("catalog cache lock poisoned".to_owned()))?;
        if let Some(cached) = cache.as_ref()
            && cached.version == version
        {
            let mut maps = cached.maps.clone();
            maps.0.now_unix_ms = now_ms;
            return Ok((maps, version));
        }
        let maps = self
            .index
            .with_read_conn(|conn| load_catalog_maps(conn, now_ms))?;
        self.catalog_cache_loads.fetch_add(1, Ordering::Relaxed);
        *cache = Some(CachedCatalog {
            version: version.clone(),
            maps: maps.clone(),
        });
        Ok((maps, version))
    }

    /// Current cache stamp: catalog, published generation, journal watermark and personalizer.
    fn query_cache_stamp(&self, catalog: CatalogVersion) -> Result<QueryCacheStamp, UvError> {
        let (generation, journal_id) = self.index.with_read_conn(|conn| {
            Ok((
                IndexGenerationRepo::published_generation_if_supported(conn)?,
                SpaceJournalRepo::latest_id_if_supported(conn)?,
            ))
        })?;
        let personalizer_weights = if self.pipeline_config.personalization {
            let personalizer = self
                .personalizer
                .lock()
                .map_err(|_| UvError::Other("personalizer lock poisoned".to_owned()))?;
            Some(*personalizer.weights())
        } else {
            None
        };
        Ok(QueryCacheStamp {
            catalog,
            generation,
            journal_id,
            personalization_revision: self.personalization_revision.load(Ordering::Relaxed),
            personalizer_weights,
        })
    }

    /// Convenience synchronous wrapper returning ranked `Moment`s.
    pub fn search_sync(&self, request: &SearchRequest) -> Result<Vec<Moment>, UvError> {
        let cancel = CancelToken::new();
        let mut sink = |_evt: AppEvent| {};
        let out = self.search(request, SearchToken(0), &cancel, &mut sink)?;
        Ok(out.moments)
    }

    /// Executes a cancellable multimodal search, emitting `SearchStarted`, `SearchPartial`,
    /// and `SearchFinished` events.
    pub fn search(
        &self,
        request: &SearchRequest,
        token: SearchToken,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(AppEvent),
    ) -> Result<SearchOutput, UvError> {
        let started = Instant::now();
        on_event(AppEvent::SearchStarted { token });
        cancel.check()?;

        let limit = request.limit.max(1);
        let now_ms = now_unix_ms();

        // 1. Planner catalog maps (cached by catalog fingerprint, UV2-102).
        let ((planner_ctx, people_map, place_map, tag_map), catalog) =
            self.catalog_maps_with_version(now_ms)?;
        let planner = DeterministicQueryPlanner::with_catalog_maps(people_map, place_map, tag_map);
        let detailed_plan = planner.parse_detailed(&request.query, &planner_ctx);
        let merged_filter = merge_filters(&request.filters, &detailed_plan.plan.filters);
        let effective_mode = match (request.mode, detailed_plan.plan.mode) {
            (SearchMode::Deep, _) | (_, SearchMode::Deep) => SearchMode::Deep,
            _ => SearchMode::Fast,
        };

        cancel.check()?;

        // 1b. Query result cache (UV2-35). The plan is resolved first because relative dates and
        // catalog entities make the effective filter part of the key. Telemetry is never cached.
        let cache_stamp = self.query_cache_stamp(catalog.clone())?;
        let normalized_query = normalize_ptbr(request.query.trim());
        let cache_key = QueryCacheKey {
            normalized_query: &normalized_query,
            rerank_query: &request.query,
            mode: effective_mode,
            filters: &merged_filter,
            query_plan: &detailed_plan.plan,
            matched_people: &detailed_plan.matched_people_names,
            matched_places: &detailed_plan.matched_place_names,
            matched_tags: &detailed_plan.matched_tag_names,
            limit,
            group_into_moments: request.group_into_moments,
            pipeline: self.pipeline_config,
            diversity: self.diversity_config,
            rrf: &self.rrf_config,
            personalizer_weights: cache_stamp.personalizer_weights,
            catalog: &catalog,
            generation: cache_stamp.generation,
            journal_id: cache_stamp.journal_id,
        };
        let cache_key = serde_json::to_string(&cache_key).ok();

        let cached = match cache_key.as_deref() {
            Some(key) => self
                .query_cache
                .lock()
                .map_err(|_| UvError::Other("query cache lock poisoned".to_owned()))?
                .lookup(key, &cache_stamp),
            None => {
                if let Ok(mut cache) = self.query_cache.lock() {
                    cache.last_outcome = Some(QueryCacheOutcome::Bypass);
                }
                None
            }
        };

        if let Some(cached) = cached {
            let partial_ms = started.elapsed().as_millis() as u64;
            on_event(AppEvent::SearchPartial {
                token,
                items: cached.partial_moments.clone(),
            });
            cancel.check()?;
            let took_ms = started.elapsed().as_millis() as u64;
            let search_event_id = self.record_telemetry(
                request,
                cached.filters_json.clone(),
                cached.effective_mode,
                &cached.moments,
                took_ms,
                now_ms,
            )?;
            on_event(AppEvent::SearchFinished {
                token,
                items: cached.moments.clone(),
                took_ms,
                channels: cached.channels,
            });
            return Ok(SearchOutput {
                plan: cached.plan.clone(),
                moments: cached.moments.clone(),
                took_ms,
                channels: cached.channels,
                search_event_id,
                trace: cached.trace.clone(),
                effective_mode: cached.effective_mode,
                first_partial_ms: Some(partial_ms),
                hydration: HydrationStats::default(),
                timings: SearchTimings::default(),
            });
        }

        // 2. Embed query text (with mandatory `task: search result | query: ` prefix).
        let semantic_query = match detailed_plan.plan.semantic_text.as_deref() {
            Some(s) => s.trim(),
            None if has_any_filter(&merged_filter) => "",
            None => request.query.trim(),
        };

        let mut channel_hits: Vec<ChannelHit> = Vec::new();
        let mut stats = ChannelStats::default();
        let channels = self.pipeline_config.channels;

        // 2. The dense query embedding runs on the calling thread and **before** any worker is
        // spawned: `SearchEmbedder` is not required to be `Sync`, and every dense channel needs the
        // same query vector (UV2-37).
        let embed_started = Instant::now();
        let embedded_query = if !semantic_query.is_empty() && channels.any_dense() {
            Some(self.embedder.embed_query(semantic_query)?)
        } else {
            None
        };
        let query_embed_ms = embed_started.elapsed().as_millis() as u64;

        // Every retrieval channel below, including the parallel workers, counts as `retrieval_ms`.
        let retrieval_started = Instant::now();

        // 2d. Lexical channels: asset fields (`FtsLexical`), caption, speech and OCR.
        // 2e. Face channel when the request filters by person.
        let fts_query = if detailed_plan.plan.lexical_terms.is_empty() {
            if has_any_filter(&merged_filter) && detailed_plan.plan.semantic_text.is_none() {
                String::new()
            } else {
                request.query.clone()
            }
        } else {
            detailed_plan.plan.lexical_terms.join(" ")
        };

        // The filter allow-list is shared by the lexical and face channels, so it is loaded once
        // before the workers start (read-only pool, never the writer connection).
        let allowed_assets = if has_any_filter(&merged_filter) {
            self.index
                .with_read_conn(|conn| load_filtered_asset_set(conn, &merged_filter))?
        } else {
            None
        };
        let allowed_ref = allowed_assets.as_ref();

        // Jobs are pushed in the exact order the sequential path produced its hits: visual, audio,
        // text, asset fields, caption, speech, OCR, face. `run_channel_jobs` returns one output per
        // job in this order, so concatenating below rebuilds the very same `channel_hits` vector;
        // RRF ranks, trace and telemetry cannot depend on thread scheduling (UV2-37).
        let index = self.index.as_ref();
        let k_knn = (limit * 2).max(50);
        let knn_filter = filter_for_knn(&merged_filter);
        let lexical_limit = limit * 2;
        let mut jobs: Vec<ChannelJob<'_, ChannelOutput>> = Vec::new();

        if let Some((q_bytes, q_dim, q_full_f32)) = embedded_query.as_ref() {
            let q_bytes = q_bytes.as_slice();
            let q_dim = *q_dim;
            let q_full_f32 = q_full_f32.as_deref();
            for (enabled, space, model, channel) in [
                (
                    channels.visual,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    RrfChannel::Visual,
                ),
                (
                    channels.audio,
                    Space::Audio,
                    model_ids::EMBED_GEMMA2_AUDIO,
                    RrfChannel::Audio,
                ),
                (
                    channels.text,
                    Space::Text,
                    model_ids::EMBED_GEMMA2_TEXT,
                    RrfChannel::Text,
                ),
            ] {
                if !enabled {
                    continue;
                }
                jobs.push(Box::new(move || {
                    run_knn_channel(
                        index, space, model, q_bytes, q_dim, k_knn, knn_filter, q_full_f32, channel,
                    )
                    .map(|hits| ChannelOutput::Knn { channel, hits })
                }));
            }
        }

        if !fts_query.trim().is_empty() {
            for (source, enabled) in [
                (LexicalSource::AssetFields, channels.fts_lexical),
                (LexicalSource::Caption, channels.caption),
                (LexicalSource::Speech, channels.speech),
                (LexicalSource::Ocr, channels.ocr),
            ] {
                if !enabled {
                    continue;
                }
                let query = fts_query.as_str();
                jobs.push(Box::new(move || {
                    run_lexical_task(index, source, query, lexical_limit, allowed_ref)
                }));
            }
        }

        if channels.face && !merged_filter.people.is_empty() {
            let people = merged_filter.people.as_slice();
            jobs.push(Box::new(move || {
                index
                    .with_read_conn(|conn| run_face_channel(conn, people, allowed_ref))
                    .map(|hits| ChannelOutput::Face { hits })
            }));
        }

        let channel_outputs = run_channel_jobs(
            jobs,
            self.channel_parallelism,
            cancel,
            &self.channel_tasks_spawned,
        )?;

        for output in channel_outputs {
            match output {
                ChannelOutput::Knn { channel, hits } => {
                    match channel {
                        RrfChannel::Visual => stats.visual_hits = hits.len(),
                        RrfChannel::Audio => stats.audio_hits = hits.len(),
                        RrfChannel::Text => stats.text_hits = hits.len(),
                        _ => {}
                    }
                    channel_hits.extend(hits);
                }
                // `ChannelStats` has no per-source field for caption/OCR/speech yet, so `fts_hits`
                // aggregates every lexical FTS5 hit.
                ChannelOutput::Lexical { hits } => {
                    stats.fts_hits += hits.len();
                    channel_hits.extend(hits);
                }
                ChannelOutput::Face { hits } => {
                    stats.face_hits = hits.len();
                    channel_hits.extend(hits);
                }
            }
        }

        // If no search terms were supplied (filter-only browsing), pull matching assets directly.
        // The fallback is lexical evidence and must not leak into visual-only ablations.
        if channel_hits.is_empty()
            && has_any_filter(&merged_filter)
            && self.pipeline_config.channels.fts_lexical
        {
            let filter_assets = self
                .index
                .with_read_conn(|conn| AssetRepo::list_filtered(conn, &merged_filter, limit, 0))?;
            for (rank, rec) in filter_assets.into_iter().enumerate() {
                channel_hits.push(ChannelHit {
                    channel: RrfChannel::FtsLexical,
                    asset_id: rec.id,
                    scene_id: None,
                    ts_ms: None,
                    rank,
                    raw_score: 0.5,
                    evidence: Some(Evidence::Meta {
                        label: "file".to_owned(),
                        value: rec.file_name,
                    }),
                    is_rare_fts_term: false,
                });
            }
        }

        cancel.check()?;

        // Defense in depth: a disabled channel must never create a candidate, even if a future
        // retrieval path forgets its local guard.
        channel_hits.retain(|hit| self.pipeline_config.channels.enables(hit.channel));
        let trace_channel_union = unique_asset_ids(channel_hits.iter().map(|hit| hit.asset_id));
        let retrieval_ms = retrieval_started.elapsed().as_millis() as u64;

        // 3. RRF Fusion (k = 60) + Metadata priors.
        //
        // Fusion only consumes favorite/rating, so those priors are loaded for every candidate with
        // a narrow projection. The full asset context is hydrated head-first in step 3b (UV2-38b).
        let candidate_ids: Vec<AssetId> = {
            let set: HashSet<AssetId> = channel_hits.iter().map(|h| h.asset_id).collect();
            set.into_iter().collect()
        };
        let (meta_hints, priors_queries) = self
            .index
            .with_read_conn(|conn| load_asset_priors(conn, &candidate_ids))?;

        let mut rrf_cfg = self.rrf_config.clone();
        self.pipeline_config.apply_to_rrf(&mut rrf_cfg);
        if !merged_filter.people.is_empty() {
            // Boost composite face + scene intersection strongly when a person was requested.
            rrf_cfg.scene_intersection_boost = 0.08;
            rrf_cfg.temporal_intersection_boost = 0.04;
        }
        let mut fused = fuse_rrf(&channel_hits, &meta_hints, &rrf_cfg);
        let trace_fused = unique_asset_ids(fused.iter().map(|cand| cand.asset_id));
        let mut trace_rerank_input = Vec::new();
        let mut trace_post_rerank = trace_fused.clone();

        // Diversity over-fetches when enabled so the pass can replace near-duplicates with distinct
        // results sitting just below the requested limit.
        let moment_cap = if self.diversity_config.enabled {
            limit.saturating_mul(4)
        } else {
            limit
        };

        // 3b. Head-first partial (UV2-38b). Hydrate only the RRF head needed to paint `limit`
        // moments, emit `SearchPartial`, then hydrate the tail for the final result. Starting at
        // `limit` covers the common case; diversity extends the head to the `limit * 4` over-fetch
        // only when the first page cannot fill `limit` distinct assets.
        let mut head_len = limit.min(fused.len());
        // Hydration time and statement counts are summed over the head, the optional diversity
        // extension and the tail (UV2-38/UV2-39).
        let mut hydration_nanos: u128 = 0;
        // Aggregation covers the partial build, the final personalization/ordering and the final
        // build + diversity pass. It is reported as `SearchTimings::aggregation_ms`.
        let mut aggregation_nanos: u128 = 0;
        let head_started = Instant::now();
        let (mut head_ctx, head_queries) = self.index.with_read_conn(|conn| {
            load_asset_context(conn, &fused_asset_ids(&fused[..head_len]))
        })?;
        hydration_nanos += head_started.elapsed().as_nanos();
        // The priors batch also runs before the partial, so it counts in the partial phase.
        let mut partial_queries = priors_queries + head_queries;
        let partial_started = Instant::now();
        let (mut partial_moments, mut partial_aggregated_ids) = build_partial_moments(
            &fused[..head_len],
            &channel_hits,
            &head_ctx,
            request.group_into_moments,
            self.moment_window_ms,
            moment_cap,
            limit,
            &self.diversity_config,
        );
        aggregation_nanos += partial_started.elapsed().as_nanos();
        self.aggregation_builds.fetch_add(1, Ordering::Relaxed);
        if self.diversity_config.enabled && head_len < fused.len() {
            let distinct_assets: HashSet<AssetId> =
                partial_moments.iter().map(|moment| moment.asset).collect();
            if distinct_assets.len() < limit {
                let extended_len = moment_cap.min(fused.len());
                let extra_started = Instant::now();
                let (extra, extra_queries) = self.index.with_read_conn(|conn| {
                    load_asset_context(conn, &fused_asset_ids(&fused[head_len..extended_len]))
                })?;
                hydration_nanos += extra_started.elapsed().as_nanos();
                partial_queries += extra_queries;
                head_ctx.extend(extra);
                head_len = extended_len;
                let rebuild_started = Instant::now();
                (partial_moments, partial_aggregated_ids) = build_partial_moments(
                    &fused[..head_len],
                    &channel_hits,
                    &head_ctx,
                    request.group_into_moments,
                    self.moment_window_ms,
                    moment_cap,
                    limit,
                    &self.diversity_config,
                );
                aggregation_nanos += rebuild_started.elapsed().as_nanos();
                self.aggregation_builds.fetch_add(1, Ordering::Relaxed);
            }
        }
        let partial_hydrated_assets = head_ctx.len();
        self.hydration_rows_loaded
            .fetch_add(partial_hydrated_assets, Ordering::Relaxed);

        on_event(AppEvent::SearchPartial {
            token,
            items: partial_moments.clone(),
        });
        // UV2-38a: timestamp the partial here, i.e. before any reranker call below. Nothing may
        // reorder the partial moments after this point without emitting a separate final event.
        let first_partial_ms = started.elapsed().as_millis() as u64;

        cancel.check()?;

        // 3c. Hydrate the remaining fused candidates for reranking, personalization and the final
        // aggregation. Merged with the head context this is exactly the map loaded by the previous
        // all-at-once path, so the final result and trace are unchanged.
        let mut asset_ctx = head_ctx;
        let mut total_queries = partial_queries;
        if head_len < fused.len() {
            let rest_started = Instant::now();
            let (rest, rest_queries) = self.index.with_read_conn(|conn| {
                load_asset_context(conn, &fused_asset_ids(&fused[head_len..]))
            })?;
            hydration_nanos += rest_started.elapsed().as_nanos();
            total_queries += rest_queries;
            self.hydration_rows_loaded
                .fetch_add(rest.len(), Ordering::Relaxed);
            asset_ctx.extend(rest);
        }
        let hydration_ms = (hydration_nanos / 1_000_000) as u64;
        let total_hydrated_assets = asset_ctx.len();

        // 4. Optional Deep mode cross-encoder Reranker on Top-50 candidates with textual evidence.
        //
        // A cross-encoder compares the query against a document made of text. Purely visual (or
        // audio) candidates have no text to compare, so they are never sent to it; reranking them
        // would only add an untrained prior.
        let mut rerank_bonuses: HashMap<AssetId, f32> = HashMap::new();
        let mut rerank_nanos: u128 = 0;
        if effective_mode == SearchMode::Deep
            && let Some(reranker) = &self.reranker
            && !fused.is_empty()
            && !request.query.trim().is_empty()
        {
            let textual: Vec<(usize, &FusedCandidate)> = fused
                .iter()
                .enumerate()
                .filter(|(_, cand)| cand.breakdown.has_textual_evidence())
                .take(50)
                .collect();
            trace_rerank_input = unique_asset_ids(textual.iter().map(|(_, cand)| cand.asset_id));
            if !textual.is_empty() {
                let docs: Vec<String> = textual
                    .iter()
                    .map(|(_, c)| build_rerank_doc(c.asset_id, &asset_ctx, &c.evidence))
                    .collect();
                let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();
                let rerank_started = Instant::now();
                let ranked = reranker.rerank(&request.query, &doc_refs, textual.len())?;
                rerank_nanos += rerank_started.elapsed().as_nanos();
                stats.reranked = ranked.len();
                for (doc_idx, score) in ranked {
                    if let Some((_, cand)) = textual.get(doc_idx) {
                        rerank_bonuses.insert(cand.asset_id, score * 0.25);
                    }
                }
                trace_post_rerank = post_rerank_order(&fused, &rerank_bonuses);
            }
        }

        // 5. Linear Personalizer reordering. The ablation switch removes both the linear model
        // and the favorite/rating priors applied to `rrf_cfg` above.
        //
        // The head-first partial is already the final page when it was built over every fused
        // candidate and the final ordering leaves both the sequence and the scores untouched.
        // Snapshotting the fused order (only in that case) lets step 6 prove it and reuse the
        // partial instead of rebuilding moments and re-running the diversity pass.
        let fused_order: Option<Vec<(AssetId, f32)>> = (head_len == fused.len()).then(|| {
            fused
                .iter()
                .map(|cand| (cand.asset_id, cand.rrf_score))
                .collect()
        });
        let personalization_started = Instant::now();
        let reordered_fused: Vec<FusedCandidate> = if self.pipeline_config.personalization {
            let personalized_order: Vec<(FusedCandidate, f32)> = {
                let personalizer = self
                    .personalizer
                    .lock()
                    .map_err(|_| UvError::Other("personalizer lock poisoned".to_owned()))?;
                let inputs: Vec<(FusedCandidate, AssetId, f32, CandidateFeatures)> = fused
                    .drain(..)
                    .map(|cand| {
                        let asset_id = cand.asset_id;
                        let base =
                            cand.rrf_score + rerank_bonuses.get(&asset_id).copied().unwrap_or(0.0);
                        let feat = build_candidate_features(asset_id, &cand.breakdown, &asset_ctx);
                        (cand, asset_id, base, feat)
                    })
                    .collect();
                personalizer.rerank(inputs)
            };
            personalized_order
                .into_iter()
                .map(|(mut cand, final_score)| {
                    cand.rrf_score = final_score;
                    cand
                })
                .collect()
        } else {
            let mut scored: Vec<(FusedCandidate, f32)> = fused
                .into_iter()
                .map(|mut cand| {
                    let score =
                        cand.rrf_score + rerank_bonuses.get(&cand.asset_id).copied().unwrap_or(0.0);
                    cand.rrf_score = score;
                    (cand, score)
                })
                .collect();
            scored.sort_by(|(left, left_score), (right, right_score)| {
                right_score
                    .total_cmp(left_score)
                    .then_with(|| left.asset_id.cmp(&right.asset_id))
            });
            scored.into_iter().map(|(cand, _)| cand).collect()
        };
        aggregation_nanos += personalization_started.elapsed().as_nanos();

        // 6. Group into Moments (5s windows for video) + attach Evidence & thumbnails, then apply
        // the F6.14 diversity pass on the final order.
        //
        // When the partial was built over every fused candidate and the final order is exactly the
        // fused order with unchanged scores, `build_moments` + `apply_diversity` would reproduce
        // the partial bit for bit, so it is reused instead of recomputed.
        let partial_is_final = fused_order.is_some_and(|order| {
            reordered_fused.len() == order.len()
                && reordered_fused
                    .iter()
                    .zip(&order)
                    .all(|(cand, (asset, score))| {
                        cand.asset_id == *asset && cand.rrf_score == *score
                    })
        });
        let final_aggregation_started = Instant::now();
        let (moments, trace_aggregated) = if partial_is_final {
            (partial_moments.clone(), partial_aggregated_ids)
        } else {
            self.aggregation_builds.fetch_add(1, Ordering::Relaxed);
            let aggregated_moments = build_moments(
                &reordered_fused,
                &channel_hits,
                &asset_ctx,
                request.group_into_moments,
                self.moment_window_ms,
                moment_cap,
            );
            let trace_aggregated =
                unique_asset_ids(aggregated_moments.iter().map(|moment| moment.asset));
            (
                apply_diversity(
                    aggregated_moments,
                    &asset_ctx,
                    &self.diversity_config,
                    limit,
                ),
                trace_aggregated,
            )
        };
        aggregation_nanos += final_aggregation_started.elapsed().as_nanos();
        let trace_final = unique_asset_ids(moments.iter().map(|moment| moment.asset));

        let took_ms = started.elapsed().as_millis() as u64;

        let trace = SearchTrace {
            channel_union: trace_channel_union,
            fused: trace_fused,
            rerank_input: trace_rerank_input,
            post_rerank: trace_post_rerank,
            aggregated: trace_aggregated,
            final_results: trace_final,
        };

        // 7. Record local search telemetry. The event row stays synchronous (it returns the id);
        // the N impressions are queued to the background worker (UV2-102). A cache hit takes this
        // same path below, so every search gets a fresh event id and fresh impressions.
        let filters_json = serde_json::to_string(&merged_filter).ok();
        let search_event_id = self.record_telemetry(
            request,
            filters_json.clone(),
            effective_mode,
            &moments,
            took_ms,
            now_ms,
        )?;

        // 7b. Cache the plan/moments/channels/trace (never the telemetry) for the next identical
        // query (UV2-35).
        if let Some(key) = cache_key {
            let cached = Arc::new(CachedSearch {
                plan: detailed_plan.clone(),
                moments: moments.clone(),
                partial_moments,
                channels: stats,
                trace: trace.clone(),
                effective_mode,
                filters_json,
            });
            if let Ok(mut cache) = self.query_cache.lock() {
                cache.insert(key, cached);
            }
        }

        // 8. Emit SearchFinished
        on_event(AppEvent::SearchFinished {
            token,
            items: moments.clone(),
            took_ms,
            channels: stats,
        });

        Ok(SearchOutput {
            plan: detailed_plan,
            moments,
            took_ms,
            channels: stats,
            search_event_id,
            trace,
            effective_mode,
            first_partial_ms: Some(first_partial_ms),
            hydration: HydrationStats {
                partial_assets: partial_hydrated_assets,
                total_assets: total_hydrated_assets,
                partial_queries,
                total_queries,
            },
            timings: SearchTimings {
                query_embed_ms,
                retrieval_ms,
                hydration_ms,
                rerank_ms: (rerank_nanos / 1_000_000) as u64,
                aggregation_ms: (aggregation_nanos / 1_000_000) as u64,
            },
        })
    }

    /// Writes the search event and queues its impressions (UV2-102/UV2-35).
    ///
    /// Always creates a new `search_events` row: cached searches must remain independently
    /// attributable in telemetry.
    fn record_telemetry(
        &self,
        request: &SearchRequest,
        filters_json: Option<String>,
        mode: SearchMode,
        moments: &[Moment],
        took_ms: u64,
        now_ms: i64,
    ) -> Result<i64, UvError> {
        let impressions: Vec<NewSearchImpression> = moments
            .iter()
            .enumerate()
            .map(|(rank, moment)| NewSearchImpression {
                event_id: 0,
                asset_id: moment.asset,
                ts_ms: moment.start_ms,
                rank: rank as i32,
                score: Some(f64::from(moment.score)),
                channel: Some(primary_channel_label(&moment.evidence).to_owned()),
                clicked: false,
                dwell_ms: None,
                feedback: None,
            })
            .collect();
        let search_event_id = self.index.with_conn(|conn| {
            SearchRepo::log_search_event(
                conn,
                &uv_db::NewSearchEvent {
                    query: request.query.clone(),
                    filters_json,
                    mode,
                    planner: "deterministic".to_owned(),
                    result_count: Some(moments.len() as i32),
                    latency_ms: Some(took_ms as i64),
                    created_at: now_ms,
                },
            )
        })?;
        if let Err(error) = self.telemetry_tx.send(TelemetryJob::Impressions {
            event_id: search_event_id,
            impressions,
        }) {
            eprintln!("[uv-search] telemetry queue closed: {error}");
        }
        Ok(search_event_id)
    }

    /// Scores a free-text custom tag against the visual vectors already in `library.db` (F3.4).
    ///
    /// The tag text is embedded with EmbeddingGemma 2 (`EMBED_GEMMA2_TEXT`) and compared with the
    /// versioned visual space (`EMBED_GEMMA2_VISION`) using the same kNN path as search: a resident
    /// F2.7 `fp16` matrix when available, otherwise the F2.15/F2.19 SQL fallback (including the
    /// `f32[768]` rows the app writes). Nothing is written: this is a saved query, not a tag.
    ///
    /// `limit` caps the returned hits; `k` over-fetches to compensate for scene vectors that
    /// repeat the same asset and for the threshold filtering.
    pub fn score_custom_tag(
        &self,
        text: &str,
        threshold: f32,
        limit: usize,
    ) -> Result<CustomTagScore, UvError> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(CustomTagScore::default());
        }
        let threshold = threshold.clamp(0.0, 1.0);
        let limit = limit.max(1);

        let (q_bytes, q_dim, _q_full) = self.embedder.embed_query(text)?;
        if q_dim != EMBEDDING_SEARCH_DIM {
            return Ok(CustomTagScore::default());
        }

        // The UI needs to distinguish "no visual vectors at all" (indexing/model issue) from
        // "nothing crossed the threshold" (adjustable by the user).
        let vector_count = self.index.with_read_conn(|conn| {
            SearchRepo::count_live_vectors(
                conn,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION.as_str(),
            )
        })?;
        if vector_count == 0 {
            return Ok(CustomTagScore {
                hits: Vec::new(),
                total: 0,
                vector_count,
            });
        }

        let k = limit.saturating_mul(4).clamp(200, 20_000);
        let knn_query = uv_core::KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &q_bytes,
            dim: q_dim,
            k,
            filter: None,
        };
        // Custom tags are scored in the same Matryoshka window as the query (256d). Passing the
        // full 768d vector here would compare zero-padded 768d fixture/stored vectors and dilute
        // the cosine; the full vector is only needed by the search rerank path.
        let neighbors = self.index.knn_with_full_query(&knn_query, None)?;
        if neighbors.is_empty() {
            return Ok(CustomTagScore {
                hits: Vec::new(),
                total: 0,
                vector_count,
            });
        }

        let rowids: Vec<i64> = neighbors.iter().map(|n| n.vec_rowid).collect();
        let (meta_map, _queries) = self
            .index
            .with_read_conn(|conn| load_vec_map_rows(conn, Space::Visual, &rowids))?;

        // Scene keyframes can produce several rows per asset; keep the best-scoring one.
        let mut best: HashMap<AssetId, CustomTagHit> = HashMap::new();
        for neighbor in neighbors {
            let Some((asset_id, scene, ts_ms)) = meta_map.get(&neighbor.vec_rowid).copied() else {
                continue;
            };
            let score = (1.0 - neighbor.distance).clamp(0.0, 1.0);
            if score < threshold {
                continue;
            }
            let hit = CustomTagHit {
                asset: asset_id,
                score,
                scene,
                ts_ms,
            };
            match best.get_mut(&asset_id) {
                Some(existing) if score > existing.score => *existing = hit,
                Some(_) => {}
                None => {
                    best.insert(asset_id, hit);
                }
            }
        }

        let mut hits: Vec<CustomTagHit> = best.into_values().collect();
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.asset.cmp(&b.asset))
        });
        let total = hits.len();
        hits.truncate(limit);
        Ok(CustomTagScore {
            hits,
            total,
            vector_count,
        })
    }

    /// Lists all configured smart folders ordered by name.
    pub fn list_smart_folders(&self) -> Result<Vec<SmartFolderRecord>, UvError> {
        self.index.with_read_conn(TagAlbumRepo::list_smart_folders)
    }

    /// Evaluates a persisted `smart_folders` entry by ID, parsing its `query_json` into a
    /// [`SearchRequest`] and running the full search pipeline.
    pub fn eval_smart_folder(
        &self,
        smart_folder_id: i64,
        token: SearchToken,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(AppEvent),
    ) -> Result<SearchOutput, UvError> {
        let query_json: String = self.index.with_read_conn(|conn| {
            conn.query_row(
                "SELECT query_json FROM smart_folders WHERE id = ?1",
                params![smart_folder_id],
                |r| r.get(0),
            )
            .map_db()
        })?;
        let req = parse_smart_folder_query(&query_json)?;
        self.search(&req, token, cancel, on_event)
    }

    /// Lists people along with face counts, asset counts, and cover asset IDs.
    pub fn list_people(&self, include_hidden: bool) -> Result<Vec<PersonSummary>, UvError> {
        self.index
            .with_read_conn(|conn| PersonFaceRepo::list_people_with_counts(conn, include_hidden))
    }

    /// Lists exact (`content_hash`) and near (`phash` / `vec_visual`) duplicate asset groups.
    pub fn list_duplicate_groups(
        &self,
        opts: &DuplicateOptions,
    ) -> Result<Vec<DuplicateGroup>, UvError> {
        self.index
            .with_read_conn(|conn| find_duplicates(conn, opts))
    }
}

/// One retrieval-channel job dispatched by [`run_channel_jobs`] (UV2-37).
type ChannelJob<'a, T> = Box<dyn FnOnce() -> Result<T, UvError> + Send + 'a>;

/// Output of one independent retrieval channel, tagged so the caller can rebuild `ChannelStats`
/// and `channel_hits` in the exact sequential order regardless of completion order.
#[derive(Debug)]
enum ChannelOutput {
    Knn {
        channel: RrfChannel,
        hits: Vec<ChannelHit>,
    },
    Lexical {
        hits: Vec<ChannelHit>,
    },
    Face {
        hits: Vec<ChannelHit>,
    },
}

/// The four lexical FTS5 sources emitted as distinct channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LexicalSource {
    AssetFields,
    Caption,
    Speech,
    Ocr,
}

/// Runs independent retrieval channels with up to `parallelism` concurrent scoped threads.
///
/// `parallelism == 1` (or a single job) runs the callables inline, one at a time, producing the
/// same hits as the previous sequential orchestrator. Otherwise jobs are dispatched in fixed waves
/// and each wave is joined in **job order**, so the returned vector always matches the input order;
/// callers therefore get the same `channel_hits`, RRF ranks, trace and telemetry for every value.
/// The first error in job order is propagated. A token cancelled before dispatch or while a wave
/// runs yields [`UvError::Cancelled`] after the wave is joined; `std::thread::scope` guarantees no
/// worker outlives the call. A panicking worker is converted into an error instead of being
/// swallowed.
fn run_channel_jobs<'a, T: Send + 'a>(
    jobs: Vec<ChannelJob<'a, T>>,
    parallelism: usize,
    cancel: &CancelToken,
    spawned: &AtomicUsize,
) -> Result<Vec<T>, UvError> {
    cancel.check()?;
    let total = jobs.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let parallelism = parallelism.max(1).min(total);
    if parallelism == 1 {
        let mut outputs = Vec::with_capacity(total);
        for job in jobs {
            cancel.check()?;
            outputs.push(job()?);
        }
        return Ok(outputs);
    }

    let mut pending = jobs.into_iter();
    let mut outputs = Vec::with_capacity(total);
    while outputs.len() < total {
        cancel.check()?;
        let wave: Vec<ChannelJob<'a, T>> = pending.by_ref().take(parallelism).collect();
        if wave.is_empty() {
            break;
        }
        spawned.fetch_add(wave.len(), Ordering::Relaxed);
        let joined = std::thread::scope(|scope| {
            let handles: Vec<_> = wave.into_iter().map(|job| scope.spawn(job)).collect();
            handles
                .into_iter()
                .map(|handle| handle.join())
                .collect::<Vec<_>>()
        });

        // Cancellation observed while the wave ran wins over worker errors, like the sequential
        // path's `cancel.check()?` between channels. `scope` has already joined every worker.
        cancel.check()?;
        for joined in joined {
            match joined {
                Ok(result) => outputs.push(result?),
                Err(payload) => return Err(channel_worker_panic(payload)),
            }
        }
    }
    Ok(outputs)
}

/// Turns a scoped-thread panic payload into a normal search error.
fn channel_worker_panic(payload: Box<dyn std::any::Any + Send>) -> UvError {
    let message = payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic payload".to_owned());
    UvError::Other(format!("retrieval channel worker panicked: {message}"))
}

/// Runs one dense kNN channel through the index's read-only pool.
///
/// Free function (not a method) so scoped workers only need `&SqliteVecIndex`, which is `Sync`;
/// the embedder and the rest of the orchestrator are never shared between threads.
#[allow(clippy::too_many_arguments)]
fn run_knn_channel(
    index: &SqliteVecIndex,
    space: Space,
    model: ModelId,
    q_bytes: &[u8],
    q_dim: usize,
    k: usize,
    filter: Option<&AssetFilter>,
    full_query_f32: Option<&[f32]>,
    channel: RrfChannel,
) -> Result<Vec<ChannelHit>, UvError> {
    if q_dim != EMBEDDING_SEARCH_DIM {
        return Ok(Vec::new());
    }
    let knn_query = uv_core::KnnQuery {
        space,
        model,
        vector: q_bytes,
        dim: q_dim,
        k,
        filter,
    };
    let neighbors = index.knn_with_full_query(&knn_query, full_query_f32)?;
    if neighbors.is_empty() {
        return Ok(Vec::new());
    }

    let rowids: Vec<i64> = neighbors.iter().map(|n| n.vec_rowid).collect();
    let (meta_map, _queries) =
        index.with_read_conn(|conn| load_vec_map_rows(conn, space, &rowids))?;

    let mut hits = Vec::with_capacity(neighbors.len());
    for (rank, neighbor) in neighbors.into_iter().enumerate() {
        if let Some((asset_id, scene_id, ts_ms)) = meta_map.get(&neighbor.vec_rowid).copied() {
            let score = (1.0 - neighbor.distance).clamp(0.0, 1.0);
            let evidence = match channel {
                RrfChannel::Visual => Some(Evidence::Visual {
                    score,
                    scene: scene_id,
                    ts_ms,
                }),
                RrfChannel::Audio => Some(Evidence::Meta {
                    label: "audio".to_owned(),
                    value: format!("{score:.2}"),
                }),
                RrfChannel::Text => Some(Evidence::Meta {
                    label: "semantic_text".to_owned(),
                    value: format!("{score:.2}"),
                }),
                _ => None,
            };

            hits.push(ChannelHit {
                channel,
                asset_id,
                scene_id,
                ts_ms,
                rank,
                raw_score: score,
                evidence,
                is_rare_fts_term: false,
            });
        }
    }
    Ok(hits)
}

/// Runs one lexical FTS5 source on a pooled read-only connection.
fn run_lexical_task(
    index: &SqliteVecIndex,
    source: LexicalSource,
    query: &str,
    limit: usize,
    allowed: Option<&HashSet<AssetId>>,
) -> Result<ChannelOutput, UvError> {
    let hits =
        index.with_read_conn(|conn| run_lexical_channel(conn, source, query, limit, allowed))?;
    Ok(ChannelOutput::Lexical { hits })
}

#[derive(Deserialize)]
struct SmartFolderPayload {
    #[serde(default)]
    query: String,
    #[serde(default)]
    mode: SearchMode,
    #[serde(default)]
    filters: AssetFilter,
    #[serde(default = "default_smart_limit")]
    limit: usize,
    #[serde(default = "default_smart_group")]
    group_into_moments: bool,
}

fn default_smart_limit() -> usize {
    100
}

fn default_smart_group() -> bool {
    true
}

/// Parses a `smart_folders.query_json` payload into a [`SearchRequest`].
///
/// Accepts a full or partial JSON [`SearchRequest`], a bare JSON [`AssetFilter`], or a plain
/// query string.
pub fn parse_smart_folder_query(query_json: &str) -> Result<SearchRequest, UvError> {
    let trimmed = query_json.trim();
    if trimmed.is_empty() {
        return Ok(SearchRequest::default());
    }
    if let Ok(req) = serde_json::from_str::<SearchRequest>(trimmed) {
        return Ok(req);
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(obj) = val.as_object() {
            if obj.contains_key("query") || obj.contains_key("filters") {
                let p: SmartFolderPayload = serde_json::from_value(val).map_err(|e| {
                    UvError::InvalidInput(format!("invalid smart folder query_json: {e}"))
                })?;
                return Ok(SearchRequest {
                    query: p.query,
                    mode: p.mode,
                    filters: p.filters,
                    limit: p.limit.max(1),
                    group_into_moments: p.group_into_moments,
                });
            }
            if let Ok(filters) = serde_json::from_value::<AssetFilter>(val) {
                return Ok(SearchRequest {
                    filters,
                    ..SearchRequest::default()
                });
            }
        } else if let Some(q) = val.as_str() {
            return Ok(SearchRequest {
                query: q.to_owned(),
                ..SearchRequest::default()
            });
        }
    }
    Ok(SearchRequest {
        query: trimmed.to_owned(),
        ..SearchRequest::default()
    })
}

struct AssetCtx {
    kind: AssetKind,
    file_name: String,
    note: Option<String>,
    rating: i32,
    favorite: bool,
    /// 64-bit perceptual hash (`assets.phash`), used by the F6.14 diversity pass.
    phash: Option<i64>,
    thumbnail: Option<String>,
    places: Vec<String>,
    scenes: HashMap<SceneId, (TsMs, TsMs)>,
}

fn catalog_version(conn: &Connection) -> Result<CatalogVersion, UvError> {
    conn.query_row(
        "
        SELECT
          (SELECT COUNT(*) FROM assets),
          (SELECT COALESCE(MAX(updated_at), 0) FROM assets),
          (SELECT COUNT(*) FROM people),
          (SELECT COALESCE(MAX(name), '') FROM people),
          (SELECT COUNT(*) FROM places),
          (SELECT COALESCE(MAX(name), '') FROM places),
          (SELECT COUNT(*) FROM tags),
          (SELECT COALESCE(MAX(name), '') FROM tags)
        ",
        [],
        |row| {
            Ok(CatalogVersion {
                assets: row.get(0)?,
                max_asset_updated_at: row.get(1)?,
                people: row.get(2)?,
                max_person_name: row.get(3)?,
                places: row.get(4)?,
                max_place_name: row.get(5)?,
                tags: row.get(6)?,
                max_tag_name: row.get(7)?,
            })
        },
    )
    .map_db()
}

fn load_catalog_maps(conn: &Connection, now_ms: i64) -> Result<CatalogMaps, UvError> {
    let mut known_people = Vec::new();
    let mut people_map = HashMap::new();
    {
        let mut stmt = conn
            .prepare("SELECT id, name FROM people WHERE hidden = 0")
            .map_db()?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
            .map_db()?;
        for row in rows {
            let (id, name) = row.map_db()?;
            people_map.insert(normalize_ptbr(&name), id);
            known_people.push(name);
        }
    }

    let mut known_places = Vec::new();
    let mut place_map = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT id, name FROM places").map_db()?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
            .map_db()?;
        for row in rows {
            let (id, name) = row.map_db()?;
            place_map.insert(normalize_ptbr(&name), id);
            known_places.push(name);
        }
    }

    let mut known_tags = Vec::new();
    let mut tag_map = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT id, name FROM tags").map_db()?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
            .map_db()?;
        for row in rows {
            let (id, name) = row.map_db()?;
            tag_map.insert(normalize_ptbr(&name), id);
            known_tags.push(name);
        }
    }

    Ok((
        PlannerContext {
            known_people,
            known_places,
            known_tags,
            now_unix_ms: now_ms,
        },
        people_map,
        place_map,
        tag_map,
    ))
}

fn merge_filters(explicit: &AssetFilter, parsed: &AssetFilter) -> AssetFilter {
    let mut out = explicit.clone();
    if out.kinds.is_none() {
        out.kinds.clone_from(&parsed.kinds);
    }
    if out.date.is_none() {
        out.date = parsed.date;
    }
    for p in &parsed.people {
        if !out.people.contains(p) {
            out.people.push(*p);
        }
    }
    for pl in &parsed.places {
        if !out.places.contains(pl) {
            out.places.push(*pl);
        }
    }
    for t in &parsed.tags {
        if !out.tags.contains(t) {
            out.tags.push(*t);
        }
    }
    for v in &parsed.volumes {
        if !out.volumes.contains(v) {
            out.volumes.push(v.clone());
        }
    }
    if out.min_rating.is_none() {
        out.min_rating = parsed.min_rating;
    }
    out.favorite_only = out.favorite_only || parsed.favorite_only;
    if out.has_speech.is_none() {
        out.has_speech = parsed.has_speech;
    }
    if out.has_text.is_none() {
        out.has_text = parsed.has_text;
    }
    if out.dominant_color.is_none() {
        out.dominant_color.clone_from(&parsed.dominant_color);
    }
    if out.aspect_ratio.is_none() {
        out.aspect_ratio.clone_from(&parsed.aspect_ratio);
    }
    // The adult filter is opt-in and the query token is the strongest signal: an explicit
    // `adulto:sim`/`adulto:não` in the text overrides the app-level default carried by the
    // request, while the request still applies when the query says nothing (F3.8).
    out.adult = parsed.adult.or(out.adult);
    out
}

fn has_any_filter(f: &AssetFilter) -> bool {
    f.kinds.as_ref().is_some_and(|k| !k.is_empty())
        || f.date.is_some()
        || !f.people.is_empty()
        || !f.places.is_empty()
        || !f.tags.is_empty()
        || !f.volumes.is_empty()
        || f.min_rating.is_some()
        || f.favorite_only
        || f.has_speech.is_some()
        || f.has_text.is_some()
        || f.dominant_color.is_some()
        || f.aspect_ratio.is_some()
        || f.adult.is_some()
}

/// UV2-100: an empty filter must not be pushed to kNN, otherwise the matrix fast path is skipped.
fn filter_for_knn(filter: &AssetFilter) -> Option<&AssetFilter> {
    if has_any_filter(filter) {
        Some(filter)
    } else {
        None
    }
}

fn load_filtered_asset_set(
    conn: &Connection,
    filter: &AssetFilter,
) -> Result<Option<HashSet<AssetId>>, UvError> {
    if !has_any_filter(filter) {
        return Ok(None);
    }
    // UV2-101: no silent 100k cap. The full filtered set is the correctness boundary; memory is
    // one AssetId per matching asset (a few MB at 500k).
    let records = AssetRepo::list_filtered(conn, filter, i64::MAX as usize, 0)?;
    Ok(Some(records.into_iter().map(|r| r.id).collect()))
}

/// Loads `vec_map` metadata for `rowids` in `IN (...)` batches (UV2-39).
///
/// The previous implementation issued one `SELECT` per neighbor (N+1). Missing rowids are simply
/// absent from the map, exactly like the per-row lookup that swallowed `QueryReturnedNoRows`. The
/// returned count is how many statements ran, one per chunk (UV2-39 diagnostic).
fn load_vec_map_rows(
    conn: &Connection,
    space: Space,
    rowids: &[i64],
) -> Result<(HashMap<i64, VecRowTarget>, usize), UvError> {
    let mut map = HashMap::with_capacity(rowids.len());
    let mut queries = 0;
    for chunk in rowids.chunks(HYDRATION_CHUNK_SIZE) {
        queries += 1;
        // `?1` is the space; rowids start at `?2`.
        let placeholders = bind_placeholders(chunk.len(), 2);
        let sql = format!(
            "SELECT vec_rowid, asset_id, scene_id, ts_ms FROM vec_map \
             WHERE space = ?1 AND vec_rowid IN ({placeholders})"
        );
        let mut args: Vec<Value> = Vec::with_capacity(chunk.len() + 1);
        args.push(Value::Text(space.as_str().to_owned()));
        args.extend(chunk.iter().map(|rowid| Value::Integer(*rowid)));

        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map(params_from_iter(args), |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    (
                        row.get::<_, AssetId>(1)?,
                        row.get::<_, Option<SceneId>>(2)?,
                        row.get::<_, Option<TsMs>>(3)?,
                    ),
                ))
            })
            .map_db()?;
        for row in rows {
            let (rowid, target) = row.map_db()?;
            map.insert(rowid, target);
        }
    }
    Ok((map, queries))
}

/// Builds `?first, ?first+1, ...` for an `IN (...)` clause.
fn bind_placeholders(count: usize, first: usize) -> String {
    (0..count)
        .map(|offset| format!("?{}", first + offset))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `asset_fts` columns that make up the asset-field lexical channel. The `caption` column is
/// deliberately excluded: captions are fused as their own [`RrfChannel::Caption`] channel.
const ASSET_LEXICAL_COLUMNS: &str = "{file_name note tags people place}";

/// Scopes a sanitized FTS5 query to one column set, repeating the filter per term.
///
/// `sanitize_fts5_query` returns `"term1"* "term2"*` (implicit AND), which is rewritten to
/// `colset : "term1"* colset : "term2"*` so every term must match inside `columns`.
fn scoped_fts_query(columns: &str, raw_query: &str) -> Option<String> {
    let sanitized = uv_db::sanitize_fts5_query(raw_query)?;
    let scoped: Vec<String> = sanitized
        .split_whitespace()
        .map(|term| format!("{columns} : {term}"))
        .collect();
    (!scoped.is_empty()).then(|| scoped.join(" "))
}

/// Emits one channel per lexical source instead of collapsing them into `FtsLexical`:
/// asset fields (file name, note, tags, people, place), verified caption, speech and OCR.
///
/// Sequential wrapper kept for tests that want every enabled source on one connection.
/// The parallel search path runs each source as its own scoped worker through
/// [`run_lexical_channel`] (UV2-37); both produce the same hits in the same source order.
#[cfg(test)]
fn run_fts_channels(
    conn: &Connection,
    query: &str,
    limit: usize,
    allowed: Option<&HashSet<AssetId>>,
    channels: &crate::pipeline::SearchChannels,
) -> Result<Vec<ChannelHit>, UvError> {
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut hits = Vec::new();
    for (source, enabled) in [
        (LexicalSource::AssetFields, channels.fts_lexical),
        (LexicalSource::Caption, channels.caption),
        (LexicalSource::Speech, channels.speech),
        (LexicalSource::Ocr, channels.ocr),
    ] {
        if enabled {
            hits.extend(run_lexical_channel(conn, source, query, limit, allowed)?);
        }
    }
    Ok(hits)
}

/// Runs one lexical FTS5 source (UV2-37 worker body).
fn run_lexical_channel(
    conn: &Connection,
    source: LexicalSource,
    query: &str,
    limit: usize,
    allowed: Option<&HashSet<AssetId>>,
) -> Result<Vec<ChannelHit>, UvError> {
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut hits = Vec::new();
    // UV2-101: when an asset filter is active, fetch all lexical matches and filter before
    // truncating. Applying `LIMIT` first can drop every allowed asset that sits below the top-N.
    let fetch_limit = if allowed.is_some() {
        i64::MAX as usize
    } else {
        limit
    };

    match source {
        // Asset fields -> `FtsLexical` (tags, note, people, place and the explicit file-name
        // bonus).
        LexicalSource::AssetFields => {
            if let Some(fts_query) = scoped_fts_query(ASSET_LEXICAL_COLUMNS, query) {
                let mut stmt = conn
                    .prepare(
                        "
                SELECT af.rowid, bm25(asset_fts) AS rank, a.file_name
                FROM asset_fts af
                JOIN assets a ON a.id = af.rowid
                WHERE asset_fts MATCH ?1
                ORDER BY rank ASC, af.rowid ASC
                LIMIT ?2
                ",
                    )
                    .map_db()?;
                let rows = stmt
                    .query_map(params![fts_query, fetch_limit as i64], |r| {
                        Ok((
                            r.get::<_, AssetId>(0)?,
                            r.get::<_, f64>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    })
                    .map_db()?
                    .collect::<Result<Vec<_>, _>>()
                    .map_db()?;
                let filtered: Vec<_> = rows
                    .into_iter()
                    .filter(|(asset_id, _, _)| allowed.is_none_or(|set| set.contains(asset_id)))
                    .take(limit)
                    .collect();
                let rare = filtered.len() <= 5;
                for (rank, (asset_id, bm25_rank, file_name)) in filtered.into_iter().enumerate() {
                    hits.push(ChannelHit {
                        channel: RrfChannel::FtsLexical,
                        asset_id,
                        scene_id: None,
                        ts_ms: None,
                        rank,
                        raw_score: bm25_to_score(bm25_rank),
                        evidence: Some(Evidence::Meta {
                            label: "match".to_owned(),
                            value: file_name,
                        }),
                        is_rare_fts_term: rare,
                    });
                }
            }
        }
        // Verified AI caption -> `Caption`.
        LexicalSource::Caption => {
            if let Some(fts_query) = scoped_fts_query("caption", query) {
                let mut stmt = conn
                    .prepare(
                        "
                SELECT af.rowid, bm25(asset_fts) AS rank, COALESCE(a.ai_caption, '')
                FROM asset_fts af
                JOIN assets a ON a.id = af.rowid
                WHERE asset_fts MATCH ?1
                ORDER BY rank ASC, af.rowid ASC
                LIMIT ?2
                ",
                    )
                    .map_db()?;
                let rows = stmt
                    .query_map(params![fts_query, fetch_limit as i64], |r| {
                        Ok((
                            r.get::<_, AssetId>(0)?,
                            r.get::<_, f64>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    })
                    .map_db()?
                    .collect::<Result<Vec<_>, _>>()
                    .map_db()?;
                let filtered: Vec<_> = rows
                    .into_iter()
                    .filter(|(asset_id, _, _)| allowed.is_none_or(|set| set.contains(asset_id)))
                    .take(limit)
                    .collect();
                let rare = filtered.len() <= 5;
                for (rank, (asset_id, bm25_rank, caption)) in filtered.into_iter().enumerate() {
                    if caption.trim().is_empty() {
                        continue;
                    }
                    hits.push(ChannelHit {
                        channel: RrfChannel::Caption,
                        asset_id,
                        scene_id: None,
                        ts_ms: None,
                        rank,
                        raw_score: bm25_to_score(bm25_rank),
                        evidence: Some(Evidence::Meta {
                            label: "caption".to_owned(),
                            value: caption,
                        }),
                        is_rare_fts_term: rare,
                    });
                }
            }
        }
        // Spoken ASR text -> `Speech`.
        LexicalSource::Speech => {
            let speech_hits = SearchRepo::search_transcript_fts(conn, query, fetch_limit)?;
            let speech_hits: Vec<_> = speech_hits
                .into_iter()
                .filter(|h| allowed.is_none_or(|set| set.contains(&h.asset_id)))
                .take(limit)
                .collect();
            let rare_speech = speech_hits.len() <= 5;
            for (rank, h) in speech_hits.into_iter().enumerate() {
                hits.push(ChannelHit {
                    channel: RrfChannel::Speech,
                    asset_id: h.asset_id,
                    scene_id: h.scene_id,
                    ts_ms: Some(h.start_ms),
                    rank,
                    raw_score: bm25_to_score(h.bm25_rank),
                    evidence: Some(Evidence::Speech {
                        segment: h.segment_id,
                        text: h.text,
                        start_ms: h.start_ms,
                        end_ms: h.end_ms,
                    }),
                    is_rare_fts_term: rare_speech,
                });
            }
        }
        // Recognized frame text -> `Ocr`.
        LexicalSource::Ocr => {
            let ocr_hits = SearchRepo::search_ocr_fts(conn, query, fetch_limit)?;
            let ocr_hits: Vec<_> = ocr_hits
                .into_iter()
                .filter(|h| allowed.is_none_or(|set| set.contains(&h.asset_id)))
                .take(limit)
                .collect();
            let rare_ocr = ocr_hits.len() <= 5;
            for (rank, h) in ocr_hits.into_iter().enumerate() {
                hits.push(ChannelHit {
                    channel: RrfChannel::Ocr,
                    asset_id: h.asset_id,
                    scene_id: h.scene_id,
                    ts_ms: Some(h.ts_ms),
                    rank,
                    raw_score: bm25_to_score(h.bm25_rank),
                    evidence: Some(Evidence::Ocr {
                        block: h.block_id,
                        text: h.text,
                        ts_ms: h.ts_ms,
                    }),
                    is_rare_fts_term: rare_ocr,
                });
            }
        }
    }

    Ok(hits)
}

fn bm25_to_score(bm25_rank: f64) -> f32 {
    // SQLite FTS5 `bm25()` returns negative scores where larger magnitude = better match.
    let mag = (-bm25_rank).max(0.0) as f32;
    0.5 + 0.5 * (mag / (1.0 + mag))
}

/// Emits one [`RrfChannel::Face`] hit per asset that has a face of one of the requested people.
///
/// The score is the detector confidence stored on the face (`faces.det_confidence`); it is never
/// invented. Assets are ranked by their best confidence, with `asset_id` as a stable tie-break.
fn run_face_channel(
    conn: &Connection,
    people: &[PersonId],
    allowed: Option<&HashSet<AssetId>>,
) -> Result<Vec<ChannelHit>, UvError> {
    if people.is_empty() {
        return Ok(Vec::new());
    }

    let mut args: Vec<Value> = Vec::with_capacity(people.len());
    let placeholders: Vec<String> = people
        .iter()
        .map(|p| {
            args.push(Value::Integer(*p));
            format!("?{}", args.len())
        })
        .collect();

    let sql = format!(
        "
        SELECT f.asset_id, f.scene_id, f.ts_ms, f.person_id, p.name, f.det_confidence
        FROM faces f
        JOIN people p ON p.id = f.person_id
        WHERE f.person_id IN ({})
        ORDER BY f.det_confidence IS NULL, f.det_confidence DESC, f.id ASC
        ",
        placeholders.join(", ")
    );

    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(args), |r| {
            Ok((
                r.get::<_, AssetId>(0)?,
                r.get::<_, Option<SceneId>>(1)?,
                r.get::<_, Option<TsMs>>(2)?,
                r.get::<_, PersonId>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Option<f64>>(5)?,
            ))
        })
        .map_db()?;

    // Best face per asset: `(score, scene, ts, person, name)`.
    let mut best: HashMap<AssetId, FaceCandidate> = HashMap::new();
    for row in rows {
        let (asset_id, scene_id, ts_ms, person_id, name, conf) = row.map_db()?;
        if allowed.is_some_and(|set| !set.contains(&asset_id)) {
            continue;
        }
        // A face without a stored detector score has unknown confidence; rank it as `0.0`
        // instead of fabricating a value.
        let score = conf.unwrap_or(0.0).clamp(0.0, 1.0) as f32;
        match best.get(&asset_id) {
            Some((current, ..)) if *current >= score => {}
            _ => {
                best.insert(asset_id, (score, scene_id, ts_ms, person_id, name));
            }
        }
    }

    let mut entries: Vec<_> = best.into_iter().collect();
    entries.sort_by(|(asset_a, (score_a, ..)), (asset_b, (score_b, ..))| {
        score_b
            .total_cmp(score_a)
            .then_with(|| asset_a.cmp(asset_b))
    });

    Ok(entries
        .into_iter()
        .enumerate()
        .map(
            |(rank, (asset_id, (score, scene_id, ts_ms, person_id, name)))| ChannelHit {
                channel: RrfChannel::Face,
                asset_id,
                scene_id,
                ts_ms,
                rank,
                raw_score: score,
                evidence: Some(Evidence::Person {
                    person: person_id,
                    name,
                    score,
                }),
                is_rare_fts_term: false,
            },
        )
        .collect())
}

/// Loads the favorite/rating priors RRF needs, without hydrating the full asset context (UV2-38b).
///
/// `fuse_rrf` only reads [`AssetMetadataHint`], so the head-first path can fuse the complete
/// candidate set with this narrow projection and defer scenes/places/thumbnails to the head and
/// final hydration phases.
fn load_asset_priors(
    conn: &Connection,
    asset_ids: &[AssetId],
) -> Result<(HashMap<AssetId, AssetMetadataHint>, usize), UvError> {
    let mut unique = Vec::with_capacity(asset_ids.len());
    let mut seen = HashSet::with_capacity(asset_ids.len());
    for &asset_id in asset_ids {
        if seen.insert(asset_id) {
            unique.push(asset_id);
        }
    }

    let mut map = HashMap::with_capacity(unique.len());
    let mut queries = 0;
    for chunk in unique.chunks(HYDRATION_CHUNK_SIZE) {
        queries += 1;
        let placeholders = bind_placeholders(chunk.len(), 1);
        let sql = format!("SELECT id, rating, favorite FROM assets WHERE id IN ({placeholders})");
        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map(params_from_iter(chunk.iter().copied()), |row| {
                Ok((
                    row.get::<_, AssetId>(0)?,
                    row.get::<_, i32>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .map_db()?;
        for row in rows {
            let (asset_id, rating, favorite) = row.map_db()?;
            map.insert(
                asset_id,
                AssetMetadataHint {
                    favorite: favorite != 0,
                    rating,
                },
            );
        }
    }
    Ok((map, queries))
}

/// Loads asset metadata, thumbnail, places and scenes for the given assets in `IN (...)` batches.
///
/// Replaces the per-asset N+1 (`AssetRepo::get_by_id` plus one query each for derivatives, places
/// and scenes) without changing what is loaded (UV2-39). Assets that disappeared between
/// candidate retrieval and hydration are skipped, exactly like the previous `get_by_id` miss.
fn load_asset_context(
    conn: &Connection,
    asset_ids: &[AssetId],
) -> Result<(HashMap<AssetId, AssetCtx>, usize), UvError> {
    let mut unique = Vec::with_capacity(asset_ids.len());
    let mut seen = HashSet::with_capacity(asset_ids.len());
    for &asset_id in asset_ids {
        if seen.insert(asset_id) {
            unique.push(asset_id);
        }
    }

    let mut map = HashMap::with_capacity(unique.len());
    let mut queries = 0;
    for chunk in unique.chunks(HYDRATION_CHUNK_SIZE) {
        hydrate_asset_chunk(conn, chunk, &mut map)?;
        queries += ASSET_CONTEXT_STATEMENTS_PER_CHUNK;
    }
    Ok((map, queries))
}

fn hydrate_asset_chunk(
    conn: &Connection,
    chunk: &[AssetId],
    map: &mut HashMap<AssetId, AssetCtx>,
) -> Result<(), UvError> {
    let placeholders = bind_placeholders(chunk.len(), 1);

    // 1. Core asset fields used by ranking, reranking and moments.
    let sql = format!(
        "SELECT id, kind, file_name, note, rating, favorite, phash FROM assets \
         WHERE id IN ({placeholders})"
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(params_from_iter(chunk.iter().copied()), |row| {
            Ok((
                row.get::<_, AssetId>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, i32>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, Option<i64>>(6)?,
            ))
        })
        .map_db()?;
    for row in rows {
        let (asset_id, kind, file_name, note, rating, favorite, phash) = row.map_db()?;
        map.insert(
            asset_id,
            AssetCtx {
                kind: asset_kind_from_str(&kind),
                file_name,
                note,
                rating,
                favorite: favorite != 0,
                phash,
                thumbnail: None,
                places: Vec::new(),
                scenes: HashMap::new(),
            },
        );
    }
    drop(stmt);

    // 2. Best thumbnail/poster/keyframe per asset, with the same preference order as before.
    let sql = format!(
        "SELECT asset_id, rel_path FROM derivatives \
         WHERE asset_id IN ({placeholders}) \
           AND kind IN ('thumb256', 'poster', 'keyframe') \
         ORDER BY asset_id, \
           CASE kind WHEN 'thumb256' THEN 0 WHEN 'poster' THEN 1 ELSE 2 END, id ASC"
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(params_from_iter(chunk.iter().copied()), |row| {
            Ok((row.get::<_, AssetId>(0)?, row.get::<_, String>(1)?))
        })
        .map_db()?;
    for row in rows {
        let (asset_id, rel_path) = row.map_db()?;
        if let Some(ctx) = map.get_mut(&asset_id)
            && ctx.thumbnail.is_none()
        {
            ctx.thumbnail = Some(rel_path);
        }
    }
    drop(stmt);

    // 3. Place names, ordered by `place_id` per asset (the previous per-asset PK scan order).
    let sql = format!(
        "SELECT ap.asset_id, pl.name FROM asset_places ap \
         JOIN places pl ON pl.id = ap.place_id \
         WHERE ap.asset_id IN ({placeholders}) \
         ORDER BY ap.asset_id, ap.place_id"
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(params_from_iter(chunk.iter().copied()), |row| {
            Ok((row.get::<_, AssetId>(0)?, row.get::<_, String>(1)?))
        })
        .map_db()?;
    for row in rows {
        let (asset_id, name) = row.map_db()?;
        if let Some(ctx) = map.get_mut(&asset_id) {
            ctx.places.push(name);
        }
    }
    drop(stmt);

    // 4. Scene intervals used by `Moment` grouping.
    let sql = format!(
        "SELECT asset_id, id, start_ms, end_ms FROM scenes WHERE asset_id IN ({placeholders})"
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(params_from_iter(chunk.iter().copied()), |row| {
            Ok((
                row.get::<_, AssetId>(0)?,
                row.get::<_, SceneId>(1)?,
                row.get::<_, TsMs>(2)?,
                row.get::<_, TsMs>(3)?,
            ))
        })
        .map_db()?;
    for row in rows {
        let (asset_id, scene_id, start_ms, end_ms) = row.map_db()?;
        if let Some(ctx) = map.get_mut(&asset_id) {
            ctx.scenes.insert(scene_id, (start_ms, end_ms));
        }
    }

    Ok(())
}

/// Mirrors `uv_db::AssetRepo`'s stored `assets.kind` decoding.
fn asset_kind_from_str(kind: &str) -> AssetKind {
    match kind {
        "photo" => AssetKind::Photo,
        "video" => AssetKind::Video,
        "audio" => AssetKind::Audio,
        _ => AssetKind::Other,
    }
}

fn build_rerank_doc(
    asset_id: AssetId,
    asset_ctx: &HashMap<AssetId, AssetCtx>,
    evidences: &[Evidence],
) -> String {
    let mut parts = Vec::new();
    if let Some(ctx) = asset_ctx.get(&asset_id) {
        parts.push(ctx.file_name.clone());
        if let Some(note) = &ctx.note {
            parts.push(note.clone());
        }
        parts.extend(ctx.places.iter().cloned());
    }
    for ev in evidences {
        match ev {
            Evidence::Speech { text, .. } | Evidence::Ocr { text, .. } => parts.push(text.clone()),
            Evidence::Person { name, .. } | Evidence::Place { name, .. } => {
                parts.push(name.clone())
            }
            Evidence::Meta { value, .. } => parts.push(value.clone()),
            Evidence::Visual { .. } => {}
        }
    }
    parts.join(" | ")
}

fn build_candidate_features(
    asset_id: AssetId,
    breakdown: &ChannelBreakdown,
    asset_ctx: &HashMap<AssetId, AssetCtx>,
) -> CandidateFeatures {
    let (rating, favorite) = asset_ctx
        .get(&asset_id)
        .map(|ctx| {
            (
                (ctx.rating as f32) / 5.0,
                if ctx.favorite { 1.0 } else { 0.0 },
            )
        })
        .unwrap_or((0.0, 0.0));

    CandidateFeatures {
        visual_score: breakdown.visual_score,
        text_score: breakdown.text_score,
        audio_score: breakdown.audio_score,
        person_match: breakdown.face_score,
        // Any exact-text channel counts as an exact match, so caption/OCR/speech hits keep the
        // same personalizer prior they had when they were all fused as `FtsLexical`.
        exact_match: breakdown.lexical_score(),
        rating,
        favorite,
        click_boost: 0.0,
    }
}

fn apply_diversity(
    moments: Vec<Moment>,
    asset_ctx: &HashMap<AssetId, AssetCtx>,
    config: &SearchDiversityConfig,
    limit: usize,
) -> Vec<Moment> {
    if !config.enabled || moments.len() <= 1 {
        return moments.into_iter().take(limit).collect();
    }
    let phashes: HashMap<AssetId, i64> = asset_ctx
        .iter()
        .filter_map(|(asset_id, ctx)| ctx.phash.map(|hash| (*asset_id, hash)))
        .collect();
    if phashes.is_empty() {
        return moments.into_iter().take(limit).collect();
    }
    let items: Vec<DiversityItem> = moments
        .iter()
        .map(|moment| DiversityItem {
            asset_id: moment.asset,
            score: moment.score,
        })
        .collect();
    let order = diversity_order(&items, &phashes, config, limit);
    // The order is a permutation without repeats, so the selected moments can be moved out instead
    // of deep-cloned (`Moment` carries its evidence strings).
    let mut slots: Vec<Option<Moment>> = moments.into_iter().map(Some).collect();
    order
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .collect()
}

/// Builds the `SearchPartial` page from the already-hydrated RRF head (UV2-38b).
///
/// Returns the page and the pre-diversity asset order, so a search whose partial is already the
/// final page can reuse both without rebuilding (`SearchTimings::aggregation_ms` diagnostics).
#[allow(clippy::too_many_arguments)]
fn build_partial_moments(
    fused: &[FusedCandidate],
    hits: &[ChannelHit],
    asset_ctx: &HashMap<AssetId, AssetCtx>,
    group_into_moments: bool,
    window_ms: TsMs,
    moment_cap: usize,
    limit: usize,
    diversity: &SearchDiversityConfig,
) -> (Vec<Moment>, Vec<AssetId>) {
    let aggregated = build_moments(
        fused,
        hits,
        asset_ctx,
        group_into_moments,
        window_ms,
        moment_cap,
    );
    let aggregated_ids = unique_asset_ids(aggregated.iter().map(|moment| moment.asset));
    (
        apply_diversity(aggregated, asset_ctx, diversity, limit),
        aggregated_ids,
    )
}

fn build_moments(
    fused: &[FusedCandidate],
    hits: &[ChannelHit],
    asset_ctx: &HashMap<AssetId, AssetCtx>,
    group_into_moments: bool,
    window_ms: TsMs,
    limit: usize,
) -> Vec<Moment> {
    let mut moments = Vec::new();
    // Only videos group hits into windows; index the channel hits once per build instead of
    // scanning the whole hit list for every candidate (the previous shape was O(candidates×hits)).
    // Within an asset the original `hits.iter().filter(...)` order is preserved.
    let mut hits_by_asset: Option<HashMap<AssetId, Vec<&ChannelHit>>> = None;

    for cand in fused {
        let Some(ctx) = asset_ctx.get(&cand.asset_id) else {
            continue;
        };

        let mut base_evidence = cand.evidence.clone();
        for place in &ctx.places {
            let already_has_place = base_evidence
                .iter()
                .any(|e| matches!(e, Evidence::Place { name, .. } if name == place));
            if !already_has_place {
                base_evidence.push(Evidence::Place {
                    name: place.clone(),
                    distance_m: None,
                });
            }
        }

        if group_into_moments && ctx.kind == AssetKind::Video {
            // Group video hits into temporal windows (`5000ms` buckets or scene intervals).
            let mut windows: HashMap<(Option<SceneId>, Option<TsMs>), Vec<Evidence>> =
                HashMap::new();

            let grouped = hits_by_asset.get_or_insert_with(|| {
                let mut grouped: HashMap<AssetId, Vec<&ChannelHit>> = HashMap::new();
                for hit in hits {
                    grouped.entry(hit.asset_id).or_default().push(hit);
                }
                grouped
            });
            for h in grouped
                .get(&cand.asset_id)
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                let key = if let Some(sid) = h.scene_id {
                    (Some(sid), None)
                } else if let Some(ts) = h.ts_ms {
                    let bucket = (ts.max(0) / window_ms.max(1)) * window_ms.max(1);
                    (None, Some(bucket))
                } else {
                    (cand.scene_id, cand.ts_ms)
                };
                let bucket_evs = windows.entry(key).or_default();
                if let Some(ev) = &h.evidence {
                    bucket_evs.push(ev.clone());
                }
            }

            if windows.is_empty() {
                moments.push(Moment {
                    asset: cand.asset_id,
                    kind: ctx.kind,
                    start_ms: cand.ts_ms,
                    end_ms: cand.ts_ms.map(|t| t + window_ms),
                    score: cand.rrf_score,
                    evidence: base_evidence,
                    thumbnail: ctx.thumbnail.clone(),
                });
            } else {
                // Prioritize the window matching `cand.scene_id` / highest evidence density.
                let mut win_list: Vec<MomentWindowEntry> = windows.into_iter().collect();
                win_list.sort_by(|(ka, eva), (kb, evb)| {
                    let a_primary = ka.0 == cand.scene_id && cand.scene_id.is_some();
                    let b_primary = kb.0 == cand.scene_id && cand.scene_id.is_some();
                    b_primary
                        .cmp(&a_primary)
                        .then_with(|| evb.len().cmp(&eva.len()))
                });

                for ((sid, bucket_start), mut win_evs) in win_list {
                    for place in &ctx.places {
                        win_evs.push(Evidence::Place {
                            name: place.clone(),
                            distance_m: None,
                        });
                    }
                    let (start_ms, end_ms) = if let Some(s) = sid
                        && let Some(&(s_ms, e_ms)) = ctx.scenes.get(&s)
                    {
                        (Some(s_ms), Some(e_ms))
                    } else if let Some(b) = bucket_start {
                        (Some(b), Some(b + window_ms))
                    } else {
                        (cand.ts_ms, cand.ts_ms.map(|t| t + window_ms))
                    };

                    let is_primary = sid == cand.scene_id || cand.scene_id.is_none();
                    let win_score = if is_primary {
                        cand.rrf_score
                    } else {
                        cand.rrf_score * 0.85
                    };

                    moments.push(Moment {
                        asset: cand.asset_id,
                        kind: ctx.kind,
                        start_ms,
                        end_ms,
                        score: win_score,
                        evidence: win_evs,
                        thumbnail: ctx.thumbnail.clone(),
                    });
                }
            }
        } else {
            let (start_ms, end_ms) = if let Some(sid) = cand.scene_id
                && let Some(&(s_ms, e_ms)) = ctx.scenes.get(&sid)
            {
                (Some(s_ms), Some(e_ms))
            } else {
                (cand.ts_ms, cand.ts_ms.map(|t| t + window_ms))
            };

            moments.push(Moment {
                asset: cand.asset_id,
                kind: ctx.kind,
                start_ms,
                end_ms,
                score: cand.rrf_score,
                evidence: base_evidence,
                thumbnail: ctx.thumbnail.clone(),
            });
        }
    }

    moments.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.asset.cmp(&b.asset))
    });
    moments.truncate(limit);
    moments
}

fn primary_channel_label(evidence: &[Evidence]) -> &'static str {
    for ev in evidence {
        match ev {
            Evidence::Visual { .. } => return "visual",
            Evidence::Person { .. } => return "face",
            Evidence::Speech { .. } => return "speech",
            Evidence::Ocr { .. } => return "ocr",
            Evidence::Place { .. } => return "place",
            Evidence::Meta { label, .. } if label == "caption" => return "caption",
            Evidence::Meta { .. } => {}
        }
    }
    "hybrid"
}

fn spawn_telemetry_worker(index: Arc<SqliteVecIndex>) -> Sender<TelemetryJob> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("uv-search-telemetry".to_owned())
        .spawn(move || {
            while let Ok(job) = rx.recv() {
                match job {
                    TelemetryJob::Impressions {
                        event_id,
                        impressions,
                    } => {
                        let result = index.with_conn(|conn| {
                            for mut impression in impressions {
                                impression.event_id = event_id;
                                SearchRepo::log_impression(conn, &impression)?;
                            }
                            Ok(())
                        });
                        if let Err(error) = result {
                            eprintln!("[uv-search] telemetry write failed: {error}");
                        }
                    }
                    TelemetryJob::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        })
        .expect("spawn uv-search telemetry worker");
    tx
}

impl Drop for SearchOrchestrator {
    fn drop(&mut self) {
        let (tx, rx) = mpsc::channel();
        if self.telemetry_tx.send(TelemetryJob::Flush(tx)).is_ok() {
            let _ = rx.recv();
        }
        // `telemetry_tx` is dropped after this body; the worker then leaves `recv()` and exits.
    }
}

fn fused_asset_ids(fused: &[FusedCandidate]) -> Vec<AssetId> {
    fused.iter().map(|cand| cand.asset_id).collect()
}

fn unique_asset_ids(ids: impl IntoIterator<Item = AssetId>) -> Vec<AssetId> {
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();
    for id in ids {
        if seen.insert(id) {
            ordered.push(id);
        }
    }
    ordered
}

fn post_rerank_order(
    fused: &[FusedCandidate],
    rerank_bonuses: &HashMap<AssetId, f32>,
) -> Vec<AssetId> {
    let mut scored: Vec<(usize, f32)> = fused
        .iter()
        .enumerate()
        .map(|(index, cand)| {
            let bonus = rerank_bonuses.get(&cand.asset_id).copied().unwrap_or(0.0);
            (index, cand.rrf_score + bonus)
        })
        .collect();
    scored.sort_by(|(left_index, left), (right_index, right)| {
        right
            .total_cmp(left)
            .then_with(|| left_index.cmp(right_index))
    });
    unique_asset_ids(scored.into_iter().map(|(index, _)| fused[index].asset_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::SearchChannels;
    use uv_db::{
        AssetStatus, CapturedSrc, NewAsset, NewOcrBlock, NewTranscriptSegment, VolumeRecord,
        VolumeRepo,
    };

    #[test]
    fn planner_cache_reuses_maps_until_the_catalog_changes() {
        let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
        let orchestrator = SearchOrchestrator::new(
            Arc::clone(&index),
            Arc::new(EmbeddingGemma2Embedder::default()),
            None,
        );
        let _ = orchestrator.catalog_maps_with_version(1_000).unwrap();
        let _ = orchestrator.catalog_maps_with_version(2_000).unwrap();
        assert_eq!(orchestrator.catalog_cache_loads(), 1);

        index
            .with_conn(|conn| Ok(seed_test_asset(conn, "novo.jpg", Some("cache"))))
            .unwrap();
        let _ = orchestrator.catalog_maps_with_version(3_000).unwrap();
        assert_eq!(orchestrator.catalog_cache_loads(), 2);
    }

    fn lexical_request(query: &str) -> SearchRequest {
        SearchRequest {
            query: query.to_owned(),
            ..SearchRequest::default()
        }
    }

    fn seed_lexical_catalog(index: &SqliteVecIndex) {
        index
            .with_conn(|conn| {
                seed_test_asset(conn, "girassol.jpg", Some("girassol amarelo"));
                seed_test_asset(conn, "tulipa.jpg", Some("tulipa vermelha"));
                Ok(())
            })
            .unwrap();
    }

    /// UV2-35: identical queries hit the cache, distinct queries miss, capacity evicts the LRU.
    #[test]
    fn query_cache_reports_hits_misses_and_evictions() {
        let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
        seed_lexical_catalog(&index);
        let mut orchestrator = SearchOrchestrator::new(
            Arc::clone(&index),
            Arc::new(EmbeddingGemma2Embedder::default()),
            None,
        );

        let first = orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        assert!(!first.is_empty());
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(QueryCacheOutcome::Miss)
        );
        assert_eq!(orchestrator.query_cache_stats().misses, 1);

        let second = orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        assert_eq!(first, second, "a cache hit must preserve the moments");
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(QueryCacheOutcome::Hit)
        );
        let stats = orchestrator.query_cache_stats();
        assert_eq!((stats.hits, stats.misses, stats.insertions), (1, 1, 1));
        assert_eq!(stats.entries, 1);

        // A second key with capacity 1 evicts the least-recently-used entry.
        orchestrator.set_query_cache_capacity(1);
        orchestrator
            .search_sync(&lexical_request("tulipa"))
            .unwrap();
        let stats = orchestrator.query_cache_stats();
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.capacity, 1);

        // Capacity 0 disables the cache without executing anything stale.
        orchestrator.set_query_cache_capacity(0);
        orchestrator
            .search_sync(&lexical_request("tulipa"))
            .unwrap();
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(QueryCacheOutcome::Bypass)
        );
        assert_eq!(orchestrator.query_cache_stats().entries, 0);
    }

    /// UV2-35: a catalog change invalidates every cached result.
    #[test]
    fn query_cache_invalidates_when_the_catalog_changes() {
        let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
        seed_lexical_catalog(&index);
        let orchestrator = SearchOrchestrator::new(
            Arc::clone(&index),
            Arc::new(EmbeddingGemma2Embedder::default()),
            None,
        );

        orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        assert_eq!(orchestrator.query_cache_stats().hits, 1);

        index
            .with_conn(|conn| {
                seed_test_asset(conn, "margarida.jpg", Some("margarida branca"));
                Ok(())
            })
            .unwrap();

        orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        let stats = orchestrator.query_cache_stats();
        assert_eq!(stats.invalidations, 1);
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(QueryCacheOutcome::Miss)
        );
    }

    /// UV2-35: personalizer feedback must not be masked by a stale cached ranking.
    #[test]
    fn query_cache_invalidates_on_explicit_personalization_revision() {
        let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
        seed_lexical_catalog(&index);
        let orchestrator = SearchOrchestrator::new(
            Arc::clone(&index),
            Arc::new(EmbeddingGemma2Embedder::default()),
            None,
        );

        orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        assert_eq!(orchestrator.query_cache_stats().hits, 1);

        orchestrator.note_personalization_changed();
        orchestrator
            .search_sync(&lexical_request("girassol"))
            .unwrap();
        let stats = orchestrator.query_cache_stats();
        assert!(stats.invalidations >= 1);
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(QueryCacheOutcome::Miss)
        );
    }

    /// UV2-39: `vec_map` hydration spans multiple `IN` chunks and tolerates missing rowids.
    #[test]
    fn vec_map_hydration_batches_chunks_and_tolerates_missing_rowids() {
        let index = SqliteVecIndex::in_memory().unwrap();
        index
            .with_conn(|conn| {
                let even = seed_test_asset(conn, "even.jpg", None);
                let odd = seed_test_asset(conn, "odd.jpg", None);
                let mut stmt = conn
                    .prepare(
                        "INSERT INTO vec_map
                           (space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, ts_ms,
                            model_id, dim, created_at)
                         VALUES ('visual', ?1, 'photo', ?2, ?2, NULL, NULL, 'test', 256, 0)",
                    )
                    .unwrap();
                for rowid in 0..1_200_i64 {
                    let asset = if rowid % 2 == 0 { even } else { odd };
                    stmt.execute(params![rowid, asset]).unwrap();
                }
                drop(stmt);

                // Three chunks of 500; the last 50 rowids do not exist.
                let rowids: Vec<i64> = (0..1_250).collect();
                let (map, queries) = load_vec_map_rows(conn, Space::Visual, &rowids)?;
                assert_eq!(queries, 3, "one statement per chunk (UV2-39)");
                assert_eq!(map.len(), 1_200);
                assert_eq!(map.get(&0).map(|row| row.0), Some(even));
                assert_eq!(map.get(&1).map(|row| row.0), Some(odd));
                assert_eq!(map.get(&1_199).map(|row| row.0), Some(odd));
                assert!(!map.contains_key(&1_200));
                assert!(!map.contains_key(&1_249));
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn empty_filter_keeps_the_matrix_fast_path() {
        assert!(filter_for_knn(&AssetFilter::default()).is_none());
        let filtered = AssetFilter {
            favorite_only: true,
            ..AssetFilter::default()
        };
        assert!(filter_for_knn(&filtered).is_some());
    }

    fn seed_test_asset(conn: &Connection, file_name: &str, note: Option<&str>) -> AssetId {
        let volume_id = "vol-test";
        VolumeRepo::upsert(
            conn,
            &VolumeRecord {
                id: volume_id.to_owned(),
                label: "Test".to_owned(),
                kind: uv_core::VolumeKind::Fixed,
                serial: None,
                mount_path: None,
                fs: None,
                total_bytes: None,
                free_bytes: None,
                last_seen_at: None,
                state: uv_core::VolumeState::Online,
            },
        )
        .unwrap();
        AssetRepo::upsert(
            conn,
            &NewAsset {
                volume_id: volume_id.to_owned(),
                rel_path: file_name.to_owned(),
                file_name: file_name.to_owned(),
                ext: Some("jpg".to_owned()),
                kind: AssetKind::Photo,
                mime: Some("image/jpeg".to_owned()),
                size_bytes: 2048,
                mtime_ns: 1000,
                ctime_ns: None,
                content_hash: None,
                quick_hash: None,
                phash: None,
                dominant_color: None,
                aspect_ratio: None,
                burst_group_id: None,
                width: Some(1920),
                height: Some(1080),
                duration_ms: None,
                orientation: None,
                rotation: None,
                has_audio: Some(false),
                captured_at: Some(1000),
                captured_src: Some(CapturedSrc::Exif),
                gps_lat: None,
                gps_lon: None,
                gps_alt: None,
                camera_make: None,
                camera_model: None,
                lens: None,
                iso: None,
                f_number: None,
                exposure: None,
                focal_len: None,
                codec_video: None,
                codec_audio: None,
                fps: None,
                bitrate_bps: None,
                color_primaries: None,
                hdr: None,
                rating: 0,
                favorite: false,
                note: note.map(str::to_owned),
                status: AssetStatus::Ready,
                error: None,
                indexed_at: Some(1000),
                now_ms: 1000,
            },
        )
        .unwrap()
    }

    fn channels_for(index: &SqliteVecIndex, query: &str) -> Vec<(RrfChannel, AssetId)> {
        index
            .with_conn(|conn| run_fts_channels(conn, query, 10, None, &SearchChannels::all()))
            .unwrap()
            .into_iter()
            .map(|hit| (hit.channel, hit.asset_id))
            .collect()
    }

    /// F3.6: caption, OCR and speech are distinct channels; asset fields stay in `FtsLexical`.
    #[test]
    fn lexical_channels_are_emitted_separately() {
        let index = SqliteVecIndex::in_memory().unwrap();
        let asset = index
            .with_conn(|conn| {
                let asset = seed_test_asset(conn, "arquivo_neutro.jpg", Some("anotacao girassol"));
                AssetRepo::set_ai_caption(conn, asset, Some("girafa amarela azul no zologico"))?;
                SearchRepo::insert_ocr_block(
                    conn,
                    &NewOcrBlock {
                        asset_id: asset,
                        scene_id: None,
                        frame_id: None,
                        ts_ms: 500,
                        x1: 0.0,
                        y1: 0.0,
                        x2: 0.5,
                        y2: 0.5,
                        text: "BILHETE AZUL".to_owned(),
                        confidence: Some(0.9),
                        lang: Some("pt".to_owned()),
                        model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
                        created_at: 1000,
                    },
                )?;
                SearchRepo::insert_transcript_segment(
                    conn,
                    &NewTranscriptSegment {
                        asset_id: asset,
                        scene_id: None,
                        start_ms: 0,
                        end_ms: 1000,
                        text: "falamos de bicicleta".to_owned(),
                        lang: Some("pt".to_owned()),
                        speaker_label: None,
                        avg_logprob: None,
                        no_speech_prob: None,
                        model_id: model_ids::ASR_PARAKEET_V3.to_string(),
                        created_at: 1000,
                        words: Vec::new(),
                    },
                )?;
                Ok(asset)
            })
            .unwrap();

        assert_eq!(
            channels_for(&index, "girafa"),
            vec![(RrfChannel::Caption, asset)]
        );
        assert_eq!(
            channels_for(&index, "girassol"),
            vec![(RrfChannel::FtsLexical, asset)]
        );
        assert_eq!(
            channels_for(&index, "bilhete"),
            vec![(RrfChannel::Ocr, asset)]
        );
        assert_eq!(
            channels_for(&index, "bicicleta"),
            vec![(RrfChannel::Speech, asset)]
        );

        // A term present in two text sources fans out into one hit per channel.
        assert_eq!(
            channels_for(&index, "azul"),
            vec![(RrfChannel::Caption, asset), (RrfChannel::Ocr, asset)]
        );
    }

    /// F3.6: the caption channel carries the caption text as evidence, not the file name.
    #[test]
    fn caption_channel_evidence_is_the_caption_text() {
        let index = SqliteVecIndex::in_memory().unwrap();
        let hits = index
            .with_conn(|conn| {
                let asset = seed_test_asset(conn, "nome_que_nao_casa.jpg", None);
                AssetRepo::set_ai_caption(conn, asset, Some("um cavalo branco na neve"))?;
                run_fts_channels(conn, "cavalo", 10, None, &SearchChannels::all())
            })
            .unwrap();

        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].channel, RrfChannel::Caption);
        match hits[0].evidence.as_ref() {
            Some(Evidence::Meta { label, value }) => {
                assert_eq!(label, "caption");
                assert_eq!(value, "um cavalo branco na neve");
            }
            other => panic!("expected caption evidence, got {other:?}"),
        }
    }

    fn asset_ctx(phash: Option<i64>) -> AssetCtx {
        AssetCtx {
            kind: AssetKind::Photo,
            file_name: "asset.jpg".to_owned(),
            note: None,
            rating: 0,
            favorite: false,
            phash,
            thumbnail: None,
            places: Vec::new(),
            scenes: HashMap::new(),
        }
    }

    fn moment(asset: AssetId, score: f32) -> Moment {
        Moment {
            asset,
            kind: AssetKind::Photo,
            start_ms: None,
            end_ms: None,
            score,
            evidence: Vec::new(),
            thumbnail: None,
        }
    }

    /// F6.14: `assets.phash` reaches the search context and feeds the diversity pass.
    #[test]
    fn asset_context_loads_the_stored_phash() {
        let index = SqliteVecIndex::in_memory().unwrap();
        index
            .with_conn(|conn| {
                let asset = seed_test_asset(conn, "phash.jpg", None);
                conn.execute(
                    "UPDATE assets SET phash = ?1 WHERE id = ?2",
                    params![123_i64, asset],
                )
                .map_db()?;
                let (ctx, queries) = load_asset_context(conn, &[asset])?;
                assert_eq!(
                    queries, ASSET_CONTEXT_STATEMENTS_PER_CHUNK,
                    "one chunk hydrates assets, derivatives, places and scenes"
                );
                assert_eq!(ctx.get(&asset).and_then(|ctx| ctx.phash), Some(123));
                Ok(())
            })
            .unwrap();
    }

    /// F6.14: near-duplicates move to the tail and distinct results keep their place.
    #[test]
    fn diversity_pass_collapses_near_duplicates_and_keeps_distinct_results() {
        let asset_ctx = HashMap::from([
            (1, asset_ctx(Some(0))),
            (2, asset_ctx(Some(1))),
            (3, asset_ctx(Some(0x5555_5555_5555_5555_u64 as i64))),
            (4, asset_ctx(Some(0x3333_3333_3333_3333_u64 as i64))),
        ]);
        let moments = vec![
            moment(1, 1.0),
            moment(2, 0.99),
            moment(3, 0.9),
            moment(4, 0.8),
        ];
        let config = SearchDiversityConfig {
            enabled: true,
            phash_max_distance: 4,
            mmr_lambda: 1.0,
        };

        let diversified = apply_diversity(moments, &asset_ctx, &config, 10);
        assert_eq!(
            diversified
                .iter()
                .map(|moment| moment.asset)
                .collect::<Vec<_>>(),
            vec![1, 3, 4, 2]
        );
    }

    /// UV2-101: the asset filter must be applied before the lexical `LIMIT`.
    #[test]
    fn fts_filter_is_applied_before_the_limit() {
        let index = SqliteVecIndex::in_memory().unwrap();
        index
            .with_conn(|conn| {
                let mut ids = Vec::new();
                for name in ["a.jpg", "b.jpg", "c.jpg"] {
                    ids.push(seed_test_asset(conn, name, Some("termo comum")));
                }
                let allowed: HashSet<AssetId> = [*ids.last().unwrap()].into_iter().collect();
                let hits =
                    run_fts_channels(conn, "termo", 1, Some(&allowed), &SearchChannels::all())?;
                assert_eq!(hits.len(), 1, "the allowed asset must survive the limit");
                assert_eq!(hits[0].asset_id, *ids.last().unwrap());
                Ok(())
            })
            .unwrap();
    }

    /// UV2-37: scoped workers must actually overlap (each waits for the other) while the result
    /// keeps job order, and both dispatches are counted.
    #[test]
    fn channel_jobs_overlap_and_return_in_job_order() {
        let (first_tx, first_rx) = mpsc::channel::<u8>();
        let (second_tx, second_rx) = mpsc::channel::<u8>();
        let timeout = std::time::Duration::from_secs(10);
        let jobs: Vec<ChannelJob<'static, usize>> = vec![
            Box::new(move || {
                first_tx
                    .send(0)
                    .map_err(|_| UvError::Other("test channel closed".to_owned()))?;
                second_rx.recv_timeout(timeout).map_err(|_| {
                    UvError::Other("first channel never overlapped the second".to_owned())
                })?;
                Ok(0)
            }),
            Box::new(move || {
                second_tx
                    .send(1)
                    .map_err(|_| UvError::Other("test channel closed".to_owned()))?;
                first_rx.recv_timeout(timeout).map_err(|_| {
                    UvError::Other("second channel never overlapped the first".to_owned())
                })?;
                Ok(1)
            }),
        ];
        let spawned = AtomicUsize::new(0);
        let outputs = run_channel_jobs(jobs, 2, &CancelToken::new(), &spawned).unwrap();
        assert_eq!(outputs, vec![0, 1]);
        assert_eq!(spawned.load(Ordering::Relaxed), 2);
    }

    /// UV2-37: a token cancelled before dispatch must not start a single worker, sequentially or
    /// in parallel, and must return the sequential error.
    #[test]
    fn cancelled_token_prevents_channel_jobs_from_starting() {
        let token = CancelToken::new();
        token.cancel();
        for parallelism in [1, 4] {
            let ran = Arc::new(AtomicUsize::new(0));
            let ran_in_job = Arc::clone(&ran);
            let jobs: Vec<ChannelJob<'static, usize>> = vec![Box::new(move || {
                ran_in_job.fetch_add(1, Ordering::Relaxed);
                Ok(0)
            })];
            let spawned = AtomicUsize::new(0);
            let err = run_channel_jobs(jobs, parallelism, &token, &spawned)
                .expect_err("a cancelled token must fail before dispatch");
            assert!(matches!(err, UvError::Cancelled), "{err}");
            assert_eq!(ran.load(Ordering::Relaxed), 0);
            assert_eq!(spawned.load(Ordering::Relaxed), 0);
        }
    }

    /// UV2-37: a cancellation requested by a running channel is observed after the wave is joined
    /// (no worker is left pending) and surfaces as the same [`UvError::Cancelled`].
    #[test]
    fn cancellation_requested_by_a_running_channel_is_propagated_after_join() {
        let token = CancelToken::new();
        let worker_token = token.clone();
        let ran = Arc::new(AtomicUsize::new(0));
        let first_ran = Arc::clone(&ran);
        let second_ran = Arc::clone(&ran);
        let jobs: Vec<ChannelJob<'static, usize>> = vec![
            Box::new(move || {
                first_ran.fetch_add(1, Ordering::Relaxed);
                worker_token.cancel();
                Ok(0)
            }),
            Box::new(move || {
                second_ran.fetch_add(1, Ordering::Relaxed);
                Ok(1)
            }),
        ];
        let spawned = AtomicUsize::new(0);
        let err = run_channel_jobs(jobs, 2, &token, &spawned)
            .expect_err("cancellation during the wave must be observed");
        assert!(matches!(err, UvError::Cancelled), "{err}");
        assert_eq!(ran.load(Ordering::Relaxed), 2, "both workers were joined");
        assert_eq!(spawned.load(Ordering::Relaxed), 2);
    }

    /// UV2-37: a panicking worker becomes an error instead of disappearing silently.
    #[test]
    fn panicking_channel_is_reported_as_an_error() {
        let jobs: Vec<ChannelJob<'static, usize>> =
            vec![Box::new(|| panic!("boom")), Box::new(|| Ok(1))];
        let err = run_channel_jobs(jobs, 2, &CancelToken::new(), &AtomicUsize::new(0))
            .expect_err("a panicking channel must fail the search");
        assert!(
            matches!(&err, UvError::Other(message) if message.contains("panicked") && message.contains("boom")),
            "{err}"
        );
    }

    /// UV2-37: the default budget is shared by the orchestrator and the runtime options.
    #[test]
    fn default_channel_parallelism_is_four() {
        let mut orchestrator = SearchOrchestrator::new(
            Arc::new(SqliteVecIndex::in_memory().unwrap()),
            Arc::new(EmbeddingGemma2Embedder::default()),
            None,
        );
        assert_eq!(
            orchestrator.channel_parallelism(),
            DEFAULT_CHANNEL_PARALLELISM
        );
        assert_eq!(DEFAULT_CHANNEL_PARALLELISM, 4);
        orchestrator.set_channel_parallelism(0);
        assert_eq!(orchestrator.channel_parallelism(), 1, "0 means sequential");
    }
}
