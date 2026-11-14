use std::collections::{HashMap, HashSet};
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
    AssetRepo, PersonFaceRepo, PersonSummary, SearchRepo, SmartFolderRecord, SqliteResultExt,
    TagAlbumRepo, now_unix_ms,
};
use uv_index::{
    AssetMetadataHint, CandidateFeatures, ChannelBreakdown, ChannelHit, DuplicateGroup,
    DuplicateOptions, FusedCandidate, LinearPersonalizer, RrfChannel, RrfConfig, SqliteVecIndex,
    find_duplicates, fuse_rrf,
};
use uv_ml::EmbeddingGemma2Embedder;

use crate::normalizer::normalize_ptbr;
use crate::parser::{DetailedQueryPlan, DeterministicQueryPlanner};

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

/// Output summary of a completed search run.
#[derive(Clone, Debug)]
pub struct SearchOutput {
    pub plan: DetailedQueryPlan,
    pub moments: Vec<Moment>,
    pub took_ms: u64,
    pub channels: ChannelStats,
    pub search_event_id: i64,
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
    moment_window_ms: TsMs,
}

impl SearchOrchestrator {
    pub fn new(
        index: Arc<SqliteVecIndex>,
        embedder: Arc<EmbeddingGemma2Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
    ) -> Self {
        Self {
            index,
            embedder: SearchEmbedder::Gemma2(embedder),
            reranker,
            personalizer: Arc::new(Mutex::new(LinearPersonalizer::default())),
            rrf_config: RrfConfig::default(),
            moment_window_ms: DEFAULT_MOMENT_WINDOW_MS,
        }
    }

    pub fn with_trait_embedder(
        index: Arc<SqliteVecIndex>,
        embedder: Arc<dyn Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
    ) -> Self {
        Self {
            index,
            embedder: SearchEmbedder::Trait(embedder),
            reranker,
            personalizer: Arc::new(Mutex::new(LinearPersonalizer::default())),
            rrf_config: RrfConfig::default(),
            moment_window_ms: DEFAULT_MOMENT_WINDOW_MS,
        }
    }

    pub fn personalizer(&self) -> &Arc<Mutex<LinearPersonalizer>> {
        &self.personalizer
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

        // 1. Load catalog names -> IDs for deterministic PT-BR planning.
        let (planner_ctx, people_map, place_map, tag_map) = self
            .index
            .with_conn(|conn| load_catalog_maps(conn, now_ms))?;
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

        if !semantic_query.is_empty() {
            let (q_bytes, q_dim, q_full_f32) = self.embedder.embed_query(semantic_query)?;
            let k_knn = (limit * 2).max(50);

            // 2a. kNN Visual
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

            cancel.check()?;

            // 2b. kNN Audio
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

            // 2c. kNN Text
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

        cancel.check()?;

        // 2d. FTS5 Lexical (asset_fts, transcript_fts, ocr_fts) + 2e. Faces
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
            let fts = run_fts_channels(conn, &fts_query, limit * 2, allowed_assets.as_ref())?;
            let faces = run_face_channel(conn, &merged_filter.people, allowed_assets.as_ref())?;
            Ok((fts, faces))
        })?;
        stats.fts_hits = fts_hits.len();
        stats.face_hits = face_hits.len();
        channel_hits.extend(fts_hits);
        channel_hits.extend(face_hits);

        // If no search terms were supplied (filter-only browsing), pull matching assets directly.
        if channel_hits.is_empty() && has_any_filter(&merged_filter) {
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
        if !merged_filter.people.is_empty() {
            // Boost composite face + scene intersection strongly when a person was requested.
            rrf_cfg.scene_intersection_boost = 0.08;
            rrf_cfg.temporal_intersection_boost = 0.04;
        }
        let mut fused = fuse_rrf(&channel_hits, &meta_hints, &rrf_cfg);

        // Emit SearchPartial immediately before Deep cross-encoder reranking.
        let partial_moments = build_moments(
            &fused,
            &channel_hits,
            &asset_ctx,
            request.group_into_moments,
            self.moment_window_ms,
            limit,
        );
        on_event(AppEvent::SearchPartial {
            token,
            items: partial_moments,
        });

        cancel.check()?;

        // 4. Optional Deep mode cross-encoder Reranker on Top-50
        let mut rerank_bonuses: HashMap<AssetId, f32> = HashMap::new();
        if effective_mode == SearchMode::Deep
            && let Some(reranker) = &self.reranker
            && !fused.is_empty()
            && !request.query.trim().is_empty()
        {
            let top_n = fused.len().min(50);
            let docs: Vec<String> = fused[..top_n]
                .iter()
                .map(|c| build_rerank_doc(c.asset_id, &asset_ctx, &c.evidence))
                .collect();
            let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();
            let ranked = reranker.rerank(&request.query, &doc_refs, top_n)?;
            stats.reranked = ranked.len();
            for (idx, score) in ranked {
                if let Some(cand) = fused.get(idx) {
                    rerank_bonuses.insert(cand.asset_id, score * 0.25);
                }
            }
        }

        // 5. Linear Personalizer reordering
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

        let reordered_fused: Vec<FusedCandidate> = personalized_order
            .into_iter()
            .map(|(mut cand, final_score)| {
                cand.rrf_score = final_score;
                cand
            })
            .collect();

        // 6. Group into Moments (5s windows for video) + attach Evidence & thumbnails
        let moments = build_moments(
            &reordered_fused,
            &channel_hits,
            &asset_ctx,
            request.group_into_moments,
            self.moment_window_ms,
            limit,
        );

        let took_ms = started.elapsed().as_millis() as u64;

        // 7. Record local search telemetry (`search_events` & `search_impressions`)
        let filters_json = serde_json::to_string(&merged_filter).ok();
        let search_event_id = self.index.with_conn(|conn| {
            let event_id = SearchRepo::log_search_event(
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
            )?;

            for (rank, moment) in moments.iter().enumerate() {
                SearchRepo::log_impression(
                    conn,
                    &uv_db::NewSearchImpression {
                        event_id,
                        asset_id: moment.asset,
                        ts_ms: moment.start_ms,
                        rank: rank as i32,
                        score: Some(f64::from(moment.score)),
                        channel: Some(primary_channel_label(&moment.evidence).to_owned()),
                        clicked: false,
                        dwell_ms: None,
                        feedback: None,
                    },
                )?;
            }
            Ok(event_id)
        })?;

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
            filter: Some(filter),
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
    thumbnail: Option<String>,
    places: Vec<String>,
    scenes: HashMap<SceneId, (TsMs, TsMs)>,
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
}

fn load_filtered_asset_set(
    conn: &Connection,
    filter: &AssetFilter,
) -> Result<Option<HashSet<AssetId>>, UvError> {
    if !has_any_filter(filter) {
        return Ok(None);
    }
    let records = AssetRepo::list_filtered(conn, filter, 100_000, 0)?;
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

fn run_fts_channels(
    conn: &Connection,
    query: &str,
    limit: usize,
    allowed: Option<&HashSet<AssetId>>,
) -> Result<Vec<ChannelHit>, UvError> {
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut hits = Vec::new();

    let asset_hits = SearchRepo::search_asset_fts(conn, query, limit)?;
    let rare_asset_fts = asset_hits.len() <= 5;
    for (rank, h) in asset_hits
        .into_iter()
        .filter(|h| allowed.is_none_or(|set| set.contains(&h.asset_id)))
        .enumerate()
    {
        hits.push(ChannelHit {
            channel: RrfChannel::FtsLexical,
            asset_id: h.asset_id,
            scene_id: None,
            ts_ms: None,
            rank,
            raw_score: bm25_to_score(h.bm25_rank),
            evidence: Some(Evidence::Meta {
                label: "match".to_owned(),
                value: h.file_name,
            }),
            is_rare_fts_term: rare_asset_fts,
        });
    }

    let speech_hits = SearchRepo::search_transcript_fts(conn, query, limit)?;
    let rare_speech = speech_hits.len() <= 5;
    for (rank, h) in speech_hits
        .into_iter()
        .filter(|h| allowed.is_none_or(|set| set.contains(&h.asset_id)))
        .enumerate()
    {
        hits.push(ChannelHit {
            channel: RrfChannel::FtsLexical,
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

    let ocr_hits = SearchRepo::search_ocr_fts(conn, query, limit)?;
    let rare_ocr = ocr_hits.len() <= 5;
    for (rank, h) in ocr_hits
        .into_iter()
        .filter(|h| allowed.is_none_or(|set| set.contains(&h.asset_id)))
        .enumerate()
    {
        hits.push(ChannelHit {
            channel: RrfChannel::FtsLexical,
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

    Ok(hits)
}

fn bm25_to_score(bm25_rank: f64) -> f32 {
    // SQLite FTS5 `bm25()` returns negative scores where larger magnitude = better match.
    let mag = (-bm25_rank).max(0.0) as f32;
    0.5 + 0.5 * (mag / (1.0 + mag))
}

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
        SELECT f.asset_id, f.scene_id, f.ts_ms, f.person_id, p.name, COALESCE(f.det_confidence, 0.9)
        FROM faces f
        JOIN people p ON p.id = f.person_id
        WHERE f.person_id IN ({})
        ORDER BY COALESCE(f.det_confidence, 0.9) DESC, f.id ASC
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
                r.get::<_, f64>(5)?,
            ))
        })
        .map_db()?;

    let mut hits = Vec::new();
    let mut rank = 0usize;
    for row in rows {
        let (asset_id, scene_id, ts_ms, person_id, name, conf) = row.map_db()?;
        if allowed.is_some_and(|set| !set.contains(&asset_id)) {
            continue;
        }
        let score = conf as f32;
        hits.push(ChannelHit {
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
        });
        rank += 1;
    }

    Ok(hits)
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
        exact_match: breakdown.fts_score,
        rating,
        favorite,
        click_boost: 0.0,
    }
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
            Evidence::Meta { .. } => {}
        }
    }
    "hybrid"
}
