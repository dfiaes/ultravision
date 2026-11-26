//! Single search runtime shared by the app, the CLI and the evaluation harness (UV2-00).
//!
//! The runtime owns the model manager, the vector index, the embedder and the
//! [`SearchOrchestrator`] built from them, so every caller runs the exact same query path.
//! Before UV2-00, `eval`/`calibrate` built the default `EmbeddingGemma2Embedder` (no
//! `models_dir`) while ingestion used the real SigLIP 2 weights: queries landed in the
//! deterministic fallback space and the measured Recall@10 was meaningless. Building the
//! runtime through [`SearchRuntime::open`] or [`SearchRuntime::from_manager`] with
//! `require_real` forces `StrictManifest` and refuses to search when a required role has no
//! real ONNX session.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use uv_core::{
    AppEvent, CancelToken, ModelId, ModelRole, Reranker, SearchMode, SearchRequest, SearchToken,
    UvError,
};
use uv_index::SqliteVecIndex;
use uv_ml::{
    BgeReranker, EmbeddingGemma2Embedder, ModelLoadPolicy, ModelManagerConfig, ModelRuntimeInfo,
    OrtModelManager, is_heavy_gpu_role, primary_model_id_for_role,
};

use crate::orchestrator::{
    DEFAULT_CHANNEL_PARALLELISM, QueryCacheOutcome, QueryCacheStats, SearchOrchestrator,
    SearchOutput,
};

/// Options for [`SearchRuntime::open`].
#[derive(Clone, Debug)]
pub struct SearchRuntimeOptions {
    /// Depth used by the orchestrator (also decides whether `Rerank` is required).
    pub mode: SearchMode,
    /// Require real ONNX weights for text/vision (and rerank in deep mode).
    ///
    /// Forces [`ModelLoadPolicy::StrictManifest`] and verifies the roles on construction, so an
    /// evaluation or benchmark never falls back to the deterministic offline embedder.
    pub require_real: bool,
    /// Manager configuration; `None` uses [`ModelManagerConfig::default`] with the workspace
    /// `models/` directory resolved by [`OrtModelManager::from_default_models`].
    pub manager_config: Option<ModelManagerConfig>,
    /// How many independent retrieval channels the orchestrator may run concurrently (UV2-37).
    ///
    /// Defaults to [`DEFAULT_CHANNEL_PARALLELISM`] (4), clamped per search to the number of enabled
    /// channels. `1` is the fully sequential path. The result, fusion order, trace and telemetry
    /// are identical for every value.
    pub channel_parallelism: usize,
}

impl Default for SearchRuntimeOptions {
    fn default() -> Self {
        Self {
            mode: SearchMode::default(),
            require_real: false,
            manager_config: None,
            channel_parallelism: DEFAULT_CHANNEL_PARALLELISM,
        }
    }
}

/// Model manager + index + embedder + orchestrator assembled once and reused by every caller.
pub struct SearchRuntime {
    manager: Arc<OrtModelManager>,
    index: Arc<SqliteVecIndex>,
    embedder: Arc<EmbeddingGemma2Embedder>,
    orchestrator: SearchOrchestrator,
    mode: SearchMode,
    require_real: bool,
}

impl std::fmt::Debug for SearchRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchRuntime")
            .field("mode", &self.mode)
            .field("require_real", &self.require_real)
            .finish_non_exhaustive()
    }
}

impl SearchRuntime {
    /// Opens `db_path` and builds a runtime from a fresh [`OrtModelManager`].
    ///
    /// When `options.require_real` is set the manager runs with `StrictManifest` and
    /// [`SearchRuntime::verify_models`] runs before returning, so a missing weight file fails
    /// here instead of silently degrading the query embedding.
    pub fn open(db_path: &Path, options: SearchRuntimeOptions) -> Result<Self, UvError> {
        let mut config = options.manager_config.unwrap_or_default();
        if options.require_real {
            config.load_policy = ModelLoadPolicy::StrictManifest;
        }
        let manager = Arc::new(OrtModelManager::from_default_models(config));
        Self::from_manager_with(
            db_path,
            manager,
            options.mode,
            options.require_real,
            options.channel_parallelism,
        )
    }

    /// Builds a runtime around an existing manager (already configured by the caller).
    ///
    /// Deep mode gets a real [`BgeReranker`] bound to the same manager, so `--mode deep` never
    /// cross-scores in the deterministic space. Callers that need a non-default channel
    /// concurrency budget use [`SearchRuntime::open`] with [`SearchRuntimeOptions`] or
    /// [`SearchRuntime::set_channel_parallelism`] afterwards.
    pub fn from_manager(
        db_path: &Path,
        manager: Arc<OrtModelManager>,
        mode: SearchMode,
        require_real: bool,
    ) -> Result<Self, UvError> {
        Self::from_manager_with(
            db_path,
            manager,
            mode,
            require_real,
            DEFAULT_CHANNEL_PARALLELISM,
        )
    }

    fn from_manager_with(
        db_path: &Path,
        manager: Arc<OrtModelManager>,
        mode: SearchMode,
        require_real: bool,
        channel_parallelism: usize,
    ) -> Result<Self, UvError> {
        if !db_path.is_file() {
            return Err(UvError::InvalidInput(format!(
                "library database not found: {}",
                db_path.display()
            )));
        }
        let index = Arc::new(SqliteVecIndex::open(db_path)?);
        Self::build(index, manager, mode, require_real, channel_parallelism)
    }

    /// Builds a runtime from already constructed parts (used by the desktop app, which owns the
    /// manager/embedder toolbox and reranks separately).
    pub fn from_parts(
        index: Arc<SqliteVecIndex>,
        embedder: Arc<EmbeddingGemma2Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
        manager: Arc<OrtModelManager>,
    ) -> Self {
        debug_assert!(
            Arc::ptr_eq(embedder.manager(), &manager),
            "SearchRuntime::from_parts requires an embedder built from the same manager"
        );
        let orchestrator =
            SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), reranker);
        Self {
            manager,
            index,
            embedder,
            orchestrator,
            mode: SearchMode::Fast,
            require_real: false,
        }
    }

    fn build(
        index: Arc<SqliteVecIndex>,
        manager: Arc<OrtModelManager>,
        mode: SearchMode,
        require_real: bool,
        channel_parallelism: usize,
    ) -> Result<Self, UvError> {
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let reranker: Option<Arc<dyn Reranker>> = match mode {
            SearchMode::Deep => Some(Arc::new(BgeReranker::new(Arc::clone(&manager)))),
            SearchMode::Fast => None,
        };
        let mut orchestrator =
            SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), reranker);
        orchestrator.set_channel_parallelism(channel_parallelism);
        let runtime = Self {
            manager,
            index,
            embedder,
            orchestrator,
            mode,
            require_real,
        };
        if require_real {
            runtime.verify_models()?;
        }
        Ok(runtime)
    }

    /// Executes a search through the shared orchestrator.
    pub fn search(
        &self,
        request: &SearchRequest,
        token: SearchToken,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(AppEvent),
    ) -> Result<SearchOutput, UvError> {
        self.orchestrator.search(request, token, cancel, on_event)
    }

    pub fn orchestrator(&self) -> &SearchOrchestrator {
        &self.orchestrator
    }

    /// Mutable orchestrator access for callers that sweep fusion/diversity settings.
    pub fn orchestrator_mut(&mut self) -> &mut SearchOrchestrator {
        &mut self.orchestrator
    }

    /// Cumulative query result cache diagnostics (UV2-35).
    pub fn query_cache_stats(&self) -> QueryCacheStats {
        self.orchestrator.query_cache_stats()
    }

    /// Channel concurrency budget used by the orchestrator (UV2-37).
    pub fn channel_parallelism(&self) -> usize {
        self.orchestrator.channel_parallelism()
    }

    /// Changes the channel concurrency budget; `1` is sequential (UV2-37).
    pub fn set_channel_parallelism(&mut self, parallelism: usize) {
        self.orchestrator.set_channel_parallelism(parallelism);
    }

    /// Outcome of the most recent query cache lookup.
    pub fn last_query_cache_outcome(&self) -> Option<QueryCacheOutcome> {
        self.orchestrator.last_query_cache_outcome()
    }

    /// Drops every cached search result (UV2-35).
    pub fn invalidate_query_cache(&self) {
        self.orchestrator.invalidate_query_cache();
    }

    pub fn index(&self) -> &Arc<SqliteVecIndex> {
        &self.index
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }

    pub fn embedder(&self) -> &Arc<EmbeddingGemma2Embedder> {
        &self.embedder
    }

    pub fn mode(&self) -> SearchMode {
        self.mode
    }

    pub fn require_real(&self) -> bool {
        self.require_real
    }

    /// Provenance of the search roles actually committed by the manager.
    ///
    /// Only `EmbedText`, `EmbedVision`, `EmbedAudio` and `Rerank` are search evidence; media
    /// stages (ASR, OCR, faces, VLM) are reported by ingestion, not here. Roles that have not
    /// been acquired yet are absent instead of being reported as real.
    pub fn provenance(&self) -> Vec<ModelRuntimeInfo> {
        self.manager
            .runtime_inventory()
            .into_iter()
            .filter(|info| {
                matches!(
                    info.role,
                    ModelRole::EmbedText
                        | ModelRole::EmbedVision
                        | ModelRole::EmbedAudio
                        | ModelRole::Rerank
                )
            })
            .collect()
    }

    /// [`SearchRuntime::provenance`] keyed by space (`embed_text`, `embed_vision`,
    /// `embed_audio`, `rerank`).
    ///
    /// The baseline and the audit consume one entry per search role. When a role committed more
    /// than one session (for example real plus compact), the non-compact evidence wins so a
    /// placeholder never overwrites a real model.
    pub fn provenance_by_role(&self) -> BTreeMap<String, ModelRuntimeInfo> {
        let mut by_role = BTreeMap::new();
        for info in self.provenance() {
            let Some(key) = provenance_key_for_role(info.role) else {
                continue;
            };
            match by_role.entry(key.to_owned()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(info);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if slot.get().compact && !info.compact {
                        slot.insert(info);
                    }
                }
            }
        }
        by_role
    }

    /// Ensures the roles required by the runtime are backed by real ONNX sessions.
    ///
    /// Uses the sessions the manager already loaded (no inference probe) and rejects an empty
    /// slot or a slot made only of compact placeholder models. `Rerank` is required in
    /// [`SearchMode::Deep`] because that is the cross-encoder the orchestrator will call.
    pub fn verify_models(&self) -> Result<(), UvError> {
        let mut roles = vec![ModelRole::EmbedText, ModelRole::EmbedVision];
        if self.mode == SearchMode::Deep {
            roles.push(ModelRole::Rerank);
        }
        for role in roles {
            self.verify_role(role)?;
        }
        Ok(())
    }

    /// Verifies one role without blocking on the heavy GPU gate.
    ///
    /// A role that is already loaded is checked directly. Otherwise the role is acquired to force
    /// the manager to commit a real session; heavy roles use [`OrtModelManager::try_acquire`] so a
    /// concurrent ingestion job yields a clear "busy" error instead of an unbounded wait on the
    /// heavy-slot condition variable.
    fn verify_role(&self, role: ModelRole) -> Result<(), UvError> {
        if self.has_real_session(role) {
            return Ok(());
        }
        if is_heavy_gpu_role(role) {
            let Some(guard) = self.manager.try_acquire(role)? else {
                return Err(UvError::Inference(format!(
                    "model role busy: {role:?} (heavy GPU slot in use); retry after the current \
                     ingest/job finishes"
                )));
            };
            drop(guard);
        } else {
            let _guard = self.manager.acquire_at(role, Instant::now())?;
        }
        if self.has_real_session(role) {
            Ok(())
        } else {
            Err(UvError::ModelUnavailable(
                primary_model_id_for_role(role).unwrap_or(ModelId("unknown")),
            ))
        }
    }

    fn has_real_session(&self, role: ModelRole) -> bool {
        let sessions = self.manager.sessions_for(role);
        !sessions.is_empty() && sessions.iter().any(|session| !session.is_compact_model())
    }
}

/// Stable provenance key for one search role (`embed_text`, `embed_vision`, `embed_audio`,
/// `rerank`); media-only roles return `None`.
pub fn provenance_key_for_role(role: ModelRole) -> Option<&'static str> {
    match role {
        ModelRole::EmbedText => Some("embed_text"),
        ModelRole::EmbedVision => Some("embed_vision"),
        ModelRole::EmbedAudio => Some("embed_audio"),
        ModelRole::Rerank => Some("rerank"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    use uv_index::RrfConfig;
    use uv_ml::{ModelManifest, embedded_default_manifest_json};

    fn default_manager() -> Arc<OrtModelManager> {
        Arc::new(OrtModelManager::new(ModelManagerConfig::default()))
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "uv-search-runtime-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_nanos())
                .unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// UV2-37: the runtime options carry the default channel budget.
    #[test]
    fn runtime_options_default_to_the_shared_channel_parallelism() {
        let options = SearchRuntimeOptions::default();
        assert_eq!(options.channel_parallelism, DEFAULT_CHANNEL_PARALLELISM);
        assert_eq!(options.channel_parallelism, 4);
    }

    #[test]
    fn from_parts_builds_a_usable_orchestrator() {
        let manager = default_manager();
        let index = Arc::new(SqliteVecIndex::in_memory().expect("in-memory index"));
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));

        let runtime =
            SearchRuntime::from_parts(Arc::clone(&index), embedder, None, Arc::clone(&manager));

        assert!(Arc::ptr_eq(runtime.index(), &index));
        assert!(Arc::ptr_eq(runtime.manager(), &manager));
        assert_eq!(runtime.mode(), SearchMode::Fast);
        assert!(!runtime.require_real());
        assert_eq!(
            runtime.orchestrator().rrf_config().visual_weight,
            RrfConfig::default().visual_weight
        );
    }

    #[test]
    fn provenance_by_role_keys_the_search_roles() {
        let manager = default_manager();
        let index = Arc::new(SqliteVecIndex::in_memory().expect("in-memory index"));
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let runtime = SearchRuntime::from_parts(index, embedder, None, Arc::clone(&manager));

        let text = manager
            .acquire_at(ModelRole::EmbedText, Instant::now())
            .expect("deterministic text slot");
        let vision = manager
            .acquire_at(ModelRole::EmbedVision, Instant::now())
            .expect("deterministic vision slot");

        let by_role = runtime.provenance_by_role();
        assert_eq!(
            by_role.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["embed_text", "embed_vision"]
        );
        for (key, info) in &by_role {
            assert_eq!(Some(key.as_str()), provenance_key_for_role(info.role));
            assert_eq!(
                info.provider,
                uv_ml::ExecutionProviderKind::DeterministicOffline
            );
            assert!(!info.compact, "deterministic slots are never compact");
        }

        drop(text);
        drop(vision);
    }

    #[test]
    fn open_with_a_missing_database_returns_an_error() {
        let missing = std::env::temp_dir().join(format!(
            "uv-search-runtime-missing-{}-{}.db",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_nanos())
                .unwrap_or_default()
        ));
        assert!(!missing.exists());

        let err = SearchRuntime::open(&missing, SearchRuntimeOptions::default())
            .expect_err("a missing database must not be created by the runtime");
        assert!(matches!(err, UvError::InvalidInput(_)), "{err}");
    }

    #[test]
    fn verify_models_without_weights_returns_an_error() {
        let manager = default_manager();
        let index = Arc::new(SqliteVecIndex::in_memory().expect("in-memory index"));
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let runtime = SearchRuntime::from_parts(index, embedder, None, manager);

        let err = runtime
            .verify_models()
            .expect_err("a manager without models must not pass verification");
        assert!(matches!(err, UvError::ModelUnavailable(_)), "{err}");
    }

    #[test]
    fn verify_models_with_an_empty_models_dir_returns_model_unavailable() {
        let models_dir = temp_dir("empty-models");
        let manifest =
            ModelManifest::parse_str(embedded_default_manifest_json()).expect("embedded manifest");
        let manager = Arc::new(OrtModelManager::new(ModelManagerConfig {
            load_policy: ModelLoadPolicy::StrictManifest,
            models_dir: Some(models_dir.clone()),
            manifest: Some(manifest),
            ..ModelManagerConfig::default()
        }));
        let index = Arc::new(SqliteVecIndex::in_memory().expect("in-memory index"));
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let runtime = SearchRuntime::from_parts(index, embedder, None, manager);

        let err = runtime
            .verify_models()
            .expect_err("strict verification must fail with no weights on disk");
        assert!(matches!(err, UvError::ModelUnavailable(_)), "{err}");
        let _ = fs::remove_dir_all(&models_dir);
    }

    #[test]
    fn verify_role_reports_a_busy_heavy_model_instead_of_blocking() {
        let manager = default_manager();
        let index = Arc::new(SqliteVecIndex::in_memory().expect("in-memory index"));
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let runtime = SearchRuntime::from_parts(index, embedder, None, Arc::clone(&manager));

        // Simulates a concurrent ingestion job holding the single heavy GPU slot.
        let busy = manager
            .acquire_at(ModelRole::EmbedVision, Instant::now())
            .expect("deterministic slot");
        let err = runtime
            .verify_role(ModelRole::EmbedVision)
            .expect_err("a busy heavy role must not be awaited");
        assert!(err.to_string().contains("busy"), "{err}");
        drop(busy);
    }
}
