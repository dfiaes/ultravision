use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rusqlite::{Connection, params, types::Value};
use serde::Deserialize;
use uv_core::{
    AppEvent, AssetFilter, AssetId, AssetKind, CancelToken, ChannelStats, EMBEDDING_SEARCH_DIM,
    Embedder, Evidence, ModelId, Moment, PersonId, PlaceId, PlannerContext, Reranker, SceneId,
    SearchMode, SearchRequest, SearchToken, Space, TagId, TextInput, TextRole, TsMs, UvError,
    model_ids,
};
use uv_db::{
    AssetRepo, NewSearchImpression, PersonFaceRepo, PersonSummary, SearchRepo, SmartFolderRecord,
    SqliteResultExt, TagAlbumRepo, now_unix_ms,
};
use uv_index::{
    AssetMetadataHint, CandidateFeatures, ChannelBreakdown, ChannelHit, DiversityItem,
    DuplicateGroup, DuplicateOptions, FusedCandidate, LinearPersonalizer, RrfChannel, RrfConfig,
    SearchDiversityConfig, SqliteVecIndex, diversity_order, find_duplicates, fuse_rrf,
};
use uv_ml::EmbeddingGemma2Embedder;

use crate::normalizer::normalize_ptbr;
use crate::parser::{DetailedQueryPlan, DeterministicQueryPlanner};
use crate::pipeline::{SearchChannels, SearchPipelineConfig};

const DEFAULT_MOMENT_WINDOW_MS: TsMs = 5_000;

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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
#[derive(Clone, Debug, Default)]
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
    catalog_cache: Mutex<Option<CachedCatalog>>,
    catalog_cache_loads: AtomicUsize,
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
            catalog_cache: Mutex::new(None),
            catalog_cache_loads: AtomicUsize::new(0),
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
            catalog_cache: Mutex::new(None),
            catalog_cache_loads: AtomicUsize::new(0),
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

    /// Number of times the planner catalog maps were actually reloaded (UV2-102 diagnostic).
    pub fn catalog_cache_loads(&self) -> usize {
        self.catalog_cache_loads.load(Ordering::Relaxed)
    }

    /// Blocks until every queued telemetry job has been written (tests and graceful shutdown).
    pub fn flush_telemetry(&self) {
        let (tx, rx) = mpsc::channel();
        if self.telemetry_tx.send(TelemetryJob::Flush(tx)).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Returns the planner catalog maps, reusing them while the catalog fingerprint is unchanged.
    fn catalog_maps(&self, now_ms: i64) -> Result<CatalogMaps, UvError> {
        let version = self.index.with_conn(catalog_version)?;
        let mut cache = self
            .catalog_cache
            .lock()
            .map_err(|_| UvError::Other("catalog cache lock poisoned".to_owned()))?;
        if let Some(cached) = cache.as_ref()
            && cached.version == version
        {
            let mut maps = cached.maps.clone();
            maps.0.now_unix_ms = now_ms;
            return Ok(maps);
        }
        let maps = self
            .index
            .with_conn(|conn| load_catalog_maps(conn, now_ms))?;
        self.catalog_cache_loads.fetch_add(1, Ordering::Relaxed);
        *cache = Some(CachedCatalog {
            version,
            maps: maps.clone(),
        });
        Ok(maps)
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
        let (planner_ctx, people_map, place_map, tag_map) = self.catalog_maps(now_ms)?;
        let planner = DeterministicQueryPlanner::with_catalog_maps(people_map, place_map, tag_map);
        let detailed_plan = planner.parse_detailed(&request.query, &planner_ctx);
        let merged_filter = merge_filters(&request.filters, &detailed_plan.plan.filters);
        let effective_mode = match (request.mode, detailed_plan.plan.mode) {
            (SearchMode::Deep, _) | (_, SearchMode::Deep) => SearchMode::Deep,
            _ => SearchMode::Fast,
        };

        cancel.check()?;

        // 2. Embed query text (with mandatory `task: search result | query: ` prefix).
        let semantic_query = match detailed_plan.plan.semantic_text.as_deref() {
            Some(s) => s.trim(),
            None if has_any_filter(&merged_filter) => "",
            None => request.query.trim(),
        };

        let mut channel_hits: Vec<ChannelHit> = Vec::new();
        let mut stats = ChannelStats::default();

        if !semantic_query.is_empty() && self.pipeline_config.channels.any_dense() {
            let (q_bytes, q_dim, q_full_f32) = self.embedder.embed_query(semantic_query)?;
            let k_knn = (limit * 2).max(50);

            // 2a. kNN Visual
            if self.pipeline_config.channels.visual {
                let visual_hits = self.run_knn_channel(
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    &q_bytes,
                    q_dim,
                    k_knn,
                    &merged_filter,
                    q_full_f32.as_deref(),
                    RrfChannel::Visual,
                )?;
                stats.visual_hits = visual_hits.len();
                channel_hits.extend(visual_hits);
            }

            cancel.check()?;

            // 2b. kNN Audio
            if self.pipeline_config.channels.audio {
                let audio_hits = self.run_knn_channel(
                    Space::Audio,
                    model_ids::EMBED_GEMMA2_AUDIO,
                    &q_bytes,
                    q_dim,
                    k_knn,
                    &merged_filter,
                    q_full_f32.as_deref(),
                    RrfChannel::Audio,
                )?;
                stats.audio_hits = audio_hits.len();
                channel_hits.extend(audio_hits);
            }

            cancel.check()?;

            // 2c. kNN Text
            if self.pipeline_config.channels.text {
                let text_hits = self.run_knn_channel(
                    Space::Text,
                    model_ids::EMBED_GEMMA2_TEXT,
                    &q_bytes,
                    q_dim,
                    k_knn,
                    &merged_filter,
                    q_full_f32.as_deref(),
                    RrfChannel::Text,
                )?;
                stats.text_hits = text_hits.len();
                channel_hits.extend(text_hits);
            }
        }

        cancel.check()?;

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

        let (fts_hits, face_hits) = self.index.with_conn(|conn| {
            let allowed_assets = load_filtered_asset_set(conn, &merged_filter)?;
            let fts = run_fts_channels(
                conn,
                &fts_query,
                limit * 2,
                allowed_assets.as_ref(),
                &self.pipeline_config.channels,
            )?;
            let faces = if self.pipeline_config.channels.face {
                run_face_channel(conn, &merged_filter.people, allowed_assets.as_ref())?
            } else {
                Vec::new()
            };
            Ok((fts, faces))
        })?;
        // `ChannelStats` has no per-source field for caption/OCR/speech yet, so `fts_hits`
        // aggregates every lexical FTS5 hit.
        stats.fts_hits = fts_hits.len();
        stats.face_hits = face_hits.len();
        channel_hits.extend(fts_hits);
        channel_hits.extend(face_hits);

        // If no search terms were supplied (filter-only browsing), pull matching assets directly.
        // The fallback is lexical evidence and must not leak into visual-only ablations.
        if channel_hits.is_empty()
            && has_any_filter(&merged_filter)
            && self.pipeline_config.channels.fts_lexical
        {
            let filter_assets = self
                .index
                .with_conn(|conn| AssetRepo::list_filtered(conn, &merged_filter, limit, 0))?;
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

        // 3. RRF Fusion (k = 60) + Metadata priors
        let candidate_ids: Vec<AssetId> = {
            let set: HashSet<AssetId> = channel_hits.iter().map(|h| h.asset_id).collect();
            set.into_iter().collect()
        };
        let asset_ctx = self
            .index
            .with_conn(|conn| load_asset_context(conn, &candidate_ids))?;

        let meta_hints: HashMap<AssetId, AssetMetadataHint> = asset_ctx
            .iter()
            .map(|(id, ctx)| {
                (
                    *id,
                    AssetMetadataHint {
                        favorite: ctx.favorite,
                        rating: ctx.rating,
                    },
                )
            })
            .collect();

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

        // Emit SearchPartial immediately before Deep cross-encoder reranking. The cap over-fetches
        // when diversity is enabled so the pass can replace near-duplicates with distinct results
        // that sit just below the requested limit.
        let moment_cap = if self.diversity_config.enabled {
            limit.saturating_mul(4)
        } else {
            limit
        };
        let partial_moments = apply_diversity(
            build_moments(
                &fused,
                &channel_hits,
                &asset_ctx,
                request.group_into_moments,
                self.moment_window_ms,
                moment_cap,
            ),
            &asset_ctx,
            &self.diversity_config,
            limit,
        );
        on_event(AppEvent::SearchPartial {
            token,
            items: partial_moments,
        });

        cancel.check()?;

        // 4. Optional Deep mode cross-encoder Reranker on Top-50 candidates with textual evidence.
        //
        // A cross-encoder compares the query against a document made of text. Purely visual (or
        // audio) candidates have no text to compare, so they are never sent to it; reranking them
        // would only add an untrained prior.
        let mut rerank_bonuses: HashMap<AssetId, f32> = HashMap::new();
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
                let ranked = reranker.rerank(&request.query, &doc_refs, textual.len())?;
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

        // 6. Group into Moments (5s windows for video) + attach Evidence & thumbnails, then apply
        // the F6.14 diversity pass on the final order.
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
        let moments = apply_diversity(
            aggregated_moments,
            &asset_ctx,
            &self.diversity_config,
            limit,
        );
        let trace_final = unique_asset_ids(moments.iter().map(|moment| moment.asset));

        let took_ms = started.elapsed().as_millis() as u64;

        // 7. Record local search telemetry. The event row stays synchronous (it returns the id);
        // the N impressions are queued to the background worker (UV2-102).
        let filters_json = serde_json::to_string(&merged_filter).ok();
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
                    mode: effective_mode,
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
            trace: SearchTrace {
                channel_union: trace_channel_union,
                fused: trace_fused,
                rerank_input: trace_rerank_input,
                post_rerank: trace_post_rerank,
                aggregated: trace_aggregated,
                final_results: trace_final,
            },
            effective_mode,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_knn_channel(
        &self,
        space: Space,
        model: ModelId,
        q_bytes: &[u8],
        q_dim: usize,
        k: usize,
        filter: &AssetFilter,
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
            filter: filter_for_knn(filter),
        };
        let neighbors = self.index.knn_with_full_query(&knn_query, full_query_f32)?;
        if neighbors.is_empty() {
            return Ok(Vec::new());
        }

        let rowids: Vec<i64> = neighbors.iter().map(|n| n.vec_rowid).collect();
        let meta_map = self
            .index
            .with_conn(|conn| load_vec_map_rows(conn, space, &rowids))?;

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
        let vector_count = self.index.with_conn(|conn| {
            conn.query_row(
                "SELECT COUNT(DISTINCT asset_id) FROM vec_map WHERE space = ?1 AND model_id = ?2",
                params![
                    Space::Visual.as_str(),
                    model_ids::EMBED_GEMMA2_VISION.as_str()
                ],
                |row| row.get::<_, i64>(0),
            )
            .map_db()
            .map(|count| usize::try_from(count.max(0)).unwrap_or(usize::MAX))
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
        let meta_map = self
            .index
            .with_conn(|conn| load_vec_map_rows(conn, Space::Visual, &rowids))?;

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
        self.index.with_conn(TagAlbumRepo::list_smart_folders)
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
        let query_json: String = self.index.with_conn(|conn| {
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
            .with_conn(|conn| PersonFaceRepo::list_people_with_counts(conn, include_hidden))
    }

    /// Lists exact (`content_hash`) and near (`phash` / `vec_visual`) duplicate asset groups.
    pub fn list_duplicate_groups(
        &self,
        opts: &DuplicateOptions,
    ) -> Result<Vec<DuplicateGroup>, UvError> {
        self.index.with_conn(|conn| find_duplicates(conn, opts))
    }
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

fn load_vec_map_rows(
    conn: &Connection,
    space: Space,
    rowids: &[i64],
) -> Result<HashMap<i64, VecRowTarget>, UvError> {
    let mut map = HashMap::with_capacity(rowids.len());
    let mut stmt = conn
        .prepare(
            "SELECT asset_id, scene_id, ts_ms FROM vec_map WHERE space = ?1 AND vec_rowid = ?2",
        )
        .map_db()?;
    for &rid in rowids {
        if let Ok(row) = stmt.query_row(params![space.as_str(), rid], |r| {
            Ok((
                r.get::<_, AssetId>(0)?,
                r.get::<_, Option<SceneId>>(1)?,
                r.get::<_, Option<TsMs>>(2)?,
            ))
        }) {
            map.insert(rid, row);
        }
    }
    Ok(map)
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
fn run_fts_channels(
    conn: &Connection,
    query: &str,
    limit: usize,
    allowed: Option<&HashSet<AssetId>>,
    channels: &SearchChannels,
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

    // Asset fields -> `FtsLexical` (tags, note, people, place and the explicit file-name bonus).
    if channels.fts_lexical
        && let Some(fts_query) = scoped_fts_query(ASSET_LEXICAL_COLUMNS, query)
    {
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

    // Verified AI caption -> `Caption`.
    if channels.caption
        && let Some(fts_query) = scoped_fts_query("caption", query)
    {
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

    // Spoken ASR text -> `Speech`.
    if channels.speech {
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
    if channels.ocr {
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

fn load_asset_context(
    conn: &Connection,
    asset_ids: &[AssetId],
) -> Result<HashMap<AssetId, AssetCtx>, UvError> {
    let mut map = HashMap::with_capacity(asset_ids.len());
    for &aid in asset_ids {
        let Some(rec) = AssetRepo::get_by_id(conn, aid)? else {
            continue;
        };

        let thumbnail: Option<String> = conn
            .query_row(
                "
                SELECT rel_path FROM derivatives
                WHERE asset_id = ?1 AND kind IN ('thumb256', 'poster', 'keyframe')
                ORDER BY CASE kind WHEN 'thumb256' THEN 0 WHEN 'poster' THEN 1 ELSE 2 END, id ASC
                LIMIT 1
                ",
                params![aid],
                |r| r.get(0),
            )
            .ok();

        let mut place_stmt = conn
            .prepare(
                "
                SELECT pl.name FROM asset_places ap
                JOIN places pl ON pl.id = ap.place_id
                WHERE ap.asset_id = ?1
                ",
            )
            .map_db()?;
        let places: Vec<String> = place_stmt
            .query_map(params![aid], |r| r.get(0))
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;

        let mut scene_stmt = conn
            .prepare("SELECT id, start_ms, end_ms FROM scenes WHERE asset_id = ?1")
            .map_db()?;
        let mut scenes = HashMap::new();
        let scene_rows = scene_stmt
            .query_map(params![aid], |r| {
                Ok((
                    r.get::<_, SceneId>(0)?,
                    r.get::<_, TsMs>(1)?,
                    r.get::<_, TsMs>(2)?,
                ))
            })
            .map_db()?;
        for sr in scene_rows {
            let (sid, s_ms, e_ms) = sr.map_db()?;
            scenes.insert(sid, (s_ms, e_ms));
        }

        map.insert(
            aid,
            AssetCtx {
                kind: rec.kind,
                file_name: rec.file_name,
                note: rec.note,
                rating: rec.rating,
                favorite: rec.favorite,
                phash: rec.phash,
                thumbnail,
                places,
                scenes,
            },
        );
    }
    Ok(map)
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
    diversity_order(&items, &phashes, config, limit)
        .into_iter()
        .filter_map(|index| moments.get(index).cloned())
        .collect()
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

            for h in hits.iter().filter(|h| h.asset_id == cand.asset_id) {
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
        let _ = orchestrator.catalog_maps(1_000).unwrap();
        let _ = orchestrator.catalog_maps(2_000).unwrap();
        assert_eq!(orchestrator.catalog_cache_loads(), 1);

        index
            .with_conn(|conn| Ok(seed_test_asset(conn, "novo.jpg", Some("cache"))))
            .unwrap();
        let _ = orchestrator.catalog_maps(3_000).unwrap();
        assert_eq!(orchestrator.catalog_cache_loads(), 2);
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
                let ctx = load_asset_context(conn, &[asset])?;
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

    /// F6.14: when every result is a near-duplicate, the pass fills instead of dropping them.
    #[test]
    fn diversity_pass_fills_from_skipped_near_duplicates() {
        let asset_ctx = HashMap::from([
            (1, asset_ctx(Some(0))),
            (2, asset_ctx(Some(1))),
            (3, asset_ctx(Some(2))),
        ]);
        let moments = vec![moment(1, 1.0), moment(2, 0.9), moment(3, 0.8)];
        let config = SearchDiversityConfig {
            enabled: true,
            phash_max_distance: 4,
            mmr_lambda: 1.0,
        };

        let diversified = apply_diversity(moments, &asset_ctx, &config, 3);
        assert_eq!(
            diversified
                .iter()
                .map(|moment| moment.asset)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }
}
