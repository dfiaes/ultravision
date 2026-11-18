//! UV2-00: parity between the app search path and the eval search runtime.
//!
//! The app builds its orchestrator with [`SearchRuntime::from_parts`] (manager/embedder/index it
//! already owns), while eval/CLI use [`SearchRuntime::from_manager`] (fresh index over the same
//! manager). Both must return the same ranking for the same `library.db`, manager configuration
//! and `SearchRequest`; the app additionally remaps the DB row ids to the catalog ids restored
//! from `uv.catalog.asset_ids`, so the comparison is normalized back to `rel_path`.
//!
//! The tests run with the deterministic offline embedder (an empty models directory is exported
//! through `ULTRAVISION_MODELS_DIR`), so they are hermetic and never load real ONNX weights.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, CatalogDbStore, LibraryCatalog,
    RuntimeSettings, StageProvenance, StageStatus,
};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetId, AssetKind, CancelToken, ChannelStats, Evidence,
    LibraryId, Moment, Reranker, SearchMode, SearchRequest, SearchToken, model_ids,
};
use uv_index::SqliteVecIndex;
use uv_ml::{
    BgeReranker, EmbeddingGemma2Embedder, ModelLoadPolicy, ModelManagerConfig, ModelManifest,
    OrtModelManager,
};
use uv_search::SearchRuntime;

/// Enough assets to compare a full top-10 instead of only the whole (small) fixture.
const ASSET_COUNT: usize = 12;
/// Catalog ids deliberately differ from the DB row ids (`1..=ASSET_COUNT`), exactly like an
/// `library.json` import, so the app-side remap is exercised.
const CATALOG_ID_BASE: i64 = 1_001;
const TOP_N: usize = 10;
const QUERY: &str = "praia";

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "uv_search_parity_{name}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn done_stage(model: &str) -> StageProvenance {
    StageProvenance {
        status: StageStatus::Done,
        error: None,
        model_id: Some(model.to_owned()),
        provider: Some("cpu".to_owned()),
        mode: Some("deterministic".to_owned()),
        updated_at_ms: Some(1_700_000_000_000),
    }
}

/// Forces the app and the eval runtime onto the deterministic offline embedder.
///
/// `IngestToolbox` resolves `uv_ml::default_models_dir()`; pointing it at an empty directory makes
/// the manager commit a deterministic slot instead of loading the real SigLIP 2 weights that may
/// exist on a developer machine. Set once (before any service worker starts) and never restored:
/// this binary only checks search parity.
fn force_deterministic_models() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let dir = std::env::temp_dir().join(format!(
            "uv_search_parity_empty_models_{}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create empty models dir");
        // SAFETY: this integration test binary sets the variable once, before spawning the only
        // worker that reads it; the directory has no weights, so no real model is loaded.
        unsafe {
            std::env::set_var("ULTRAVISION_MODELS_DIR", &dir);
        }
    });
}

/// Mirrors the manager `IngestToolbox::new` builds for a headless test: same models directory,
/// manifest resolution and load policy. With `ULTRAVISION_MODELS_DIR` pointing at an empty
/// directory it commits deterministic slots, exactly like the app under test.
fn app_equivalent_manager() -> Arc<OrtModelManager> {
    let models_dir = uv_ml::default_models_dir();
    let manifest = fs::read_to_string(models_dir.join("manifest.json"))
        .ok()
        .and_then(|raw| ModelManifest::parse_str(&raw).ok())
        .or_else(|| ModelManifest::parse_str(uv_ml::embedded_default_manifest_json()).ok());
    let settings = RuntimeSettings::default();
    Arc::new(OrtModelManager::new(ModelManagerConfig {
        ep_preference: settings.execution_provider,
        intra_threads: settings.intra_threads.max(1),
        vram_budget_bytes: (settings.vram_budget_gb.max(1.0) as u64) * 1024 * 1024 * 1024,
        models_dir: Some(models_dir),
        manifest,
        load_policy: ModelLoadPolicy::DeterministicFallback,
        ..ModelManagerConfig::default()
    }))
}

/// A 768d visual vector with a distinct direction per asset; the search compares its first
/// `EMBEDDING_SEARCH_DIM` components, exactly like the Matryoshka query window.
fn visual_vector(seed: usize) -> Vec<f32> {
    let mut vector = vec![0.0_f32; uv_core::EMBEDDING_FULL_DIM];
    for (index, value) in vector.iter_mut().enumerate() {
        *value = (((seed + 1) * 131 + index * 17) % 257) as f32 / 128.0 - 1.0;
    }
    vector[seed % uv_core::EMBEDDING_SEARCH_DIM] += 3.0;
    vector
}

fn parity_catalog(root: &Path) -> LibraryCatalog {
    let modifiers = ["dourada", "tranquila", "azul", "ventosa", "limpa", "quente"];
    let mut assets = Vec::with_capacity(ASSET_COUNT);
    for index in 0..ASSET_COUNT {
        let id = CATALOG_ID_BASE + index as i64;
        let file_name = format!("praia_{index:02}.jpg");
        let extra = modifiers[index % modifiers.len()];
        let caption = format!("praia {extra} numero {index} com detalhe unico {index}");
        let stages = AssetStages {
            visual_embedding: done_stage(model_ids::EMBED_GEMMA2_VISION.as_str()),
            caption: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
            ..AssetStages::default()
        };
        assets.push(CatalogAsset {
            id,
            path: root.join(&file_name),
            rel_path: file_name.clone(),
            file_name,
            kind: AssetKind::Photo,
            file_size_bytes: 2048 + index as u64,
            modified_at_ms: 1_700_100_000_000 + index as i64,
            width: Some(4000),
            height: Some(3000),
            captured_at_ms: Some(1_700_000_000_000 + index as i64 * 1_000),
            content_hash: format!("{index:016x}"),
            aspect_ratio: Some(4.0 / 3.0),
            ai_caption: Some(caption),
            ai_tags: vec![QUERY.to_owned(), extra.to_owned()],
            rating: (index % 6) as i32,
            favorite: index % 2 == 0,
            visual_vec_f32: Some(visual_vector(index)),
            vlm_done: true,
            stages,
            ..CatalogAsset::default()
        });
    }

    LibraryCatalog {
        library_id: LibraryId::new("lib-parity"),
        name: "Paridade app x eval".to_owned(),
        roots: vec![root.to_path_buf()],
        // Keep the catalog paused so opening the library never starts a scan that could mutate
        // the fixture while the eval runtime is opening the same DB.
        paused: true,
        next_asset_id: CATALOG_ID_BASE + ASSET_COUNT as i64,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

/// Seeds the `library.db` once; both the app and the eval runtime open this same file.
fn seed_library(name: &str) -> (TempWorkspace, PathBuf, PathBuf) {
    let workspace = TempWorkspace::new(name);
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let db_path = lib_dir.join("library.db");
    {
        let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
        store
            .save(&parity_catalog(&root))
            .expect("save parity catalog to library.db");
    }
    assert!(db_path.is_file(), "fixture must create library.db");

    // A note lives only in `library.db`: `CatalogAsset` has no note field and `text_blob` stays
    // empty, so finding it proves the app really used the DB orchestrator (not the JSON fallback).
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db for the note");
        let asset_id: AssetId = conn
            .query_row(
                "SELECT id FROM assets WHERE rel_path = 'praia_00.jpg'",
                [],
                |row| row.get(0),
            )
            .expect("note asset row id");
        uv_db::AssetRepo::set_note(
            &conn,
            asset_id,
            Some("girassol dourado"),
            uv_db::now_unix_ms(),
        )
        .expect("write the note-only word");
    }
    (workspace, lib_dir, db_path)
}

fn fixed_request() -> SearchRequest {
    SearchRequest {
        query: QUERY.to_owned(),
        mode: SearchMode::Fast,
        filters: AssetFilter::default(),
        limit: TOP_N,
        group_into_moments: false,
    }
}

fn collect_events_until<F>(service: &AppService, timeout: Duration, mut stop: F) -> Vec<AppEvent>
where
    F: FnMut(&[AppEvent]) -> bool,
{
    let deadline = Instant::now() + timeout;
    let mut events = Vec::new();
    while Instant::now() < deadline {
        while let Ok(event) = service.events().try_recv() {
            events.push(event);
        }
        if stop(&events) {
            return events;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        if let Ok(event) = service
            .events()
            .recv_timeout(remaining.min(Duration::from_millis(25)))
        {
            events.push(event);
            if stop(&events) {
                return events;
            }
        }
    }
    events
}

fn run_app_search(service: &AppService, token: SearchToken) -> (Vec<Moment>, ChannelStats) {
    run_app_search_with(service, token, fixed_request())
}

fn run_app_search_with(
    service: &AppService,
    token: SearchToken,
    request: SearchRequest,
) -> (Vec<Moment>, ChannelStats) {
    service
        .send(AppCommand::Search { token, request })
        .expect("send search");
    let events = collect_events_until(service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchFinished { token: t, .. } if *t == token))
    });
    events
        .iter()
        .find_map(|event| match event {
            AppEvent::SearchFinished {
                token: t,
                items,
                channels,
                ..
            } if *t == token => Some((items.clone(), *channels)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("SearchFinished missing for {token:?}: {events:?}"))
}

/// `rel_path` keyed by DB row id, read directly from `library.db` (what the eval runtime returns).
fn db_rel_paths(db_path: &Path) -> HashMap<AssetId, String> {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    let mut stmt = conn
        .prepare("SELECT id, rel_path FROM assets")
        .expect("prepare asset query");
    let rows = stmt
        .query_map([], |row| {
            Ok((row.get::<_, AssetId>(0)?, row.get::<_, String>(1)?))
        })
        .expect("query assets");
    rows.map(|row| row.expect("asset row")).collect()
}

/// UV2-00 runtime parity: `from_parts` (app construction) and `from_manager` (eval construction)
/// share the **same** manager instance and must rank the same DB row ids in the same order.
#[test]
fn runtime_from_parts_and_from_manager_share_the_same_top10() {
    let (_workspace, _lib_dir, db_path) = seed_library("runtime");
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));
    let index = Arc::new(SqliteVecIndex::open(&db_path).expect("open shared index"));
    let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
    let reranker: Option<Arc<dyn Reranker>> =
        Some(Arc::new(BgeReranker::new(Arc::clone(&manager))));

    let app_side = SearchRuntime::from_parts(index, embedder, reranker, Arc::clone(&manager));
    // `from_parts` always carries the reranker the app builds; `Deep` here is only a way to give
    // the eval runtime the same reranker. The request is `Fast`, so it is only used if the query
    // planner escalates the mode.
    let eval_side =
        SearchRuntime::from_manager(&db_path, Arc::clone(&manager), SearchMode::Deep, false)
            .expect("eval runtime over the same DB/manager");
    assert!(Arc::ptr_eq(app_side.manager(), eval_side.manager()));

    let request = fixed_request();
    let cancel = CancelToken::new();
    let app = app_side
        .search(&request, SearchToken(8001), &cancel, &mut |_| {})
        .expect("app-side search");
    let eval = eval_side
        .search(&request, SearchToken(8002), &cancel, &mut |_| {})
        .expect("eval search");

    let app_ids: Vec<AssetId> = app.moments.iter().map(|moment| moment.asset).collect();
    let eval_ids: Vec<AssetId> = eval.moments.iter().map(|moment| moment.asset).collect();
    assert_eq!(
        app_ids.len(),
        TOP_N,
        "the fixture must fill the top-{TOP_N}: {app_ids:?}"
    );
    assert_eq!(
        eval_ids, app_ids,
        "from_parts and from_manager must rank the same DB row ids in the same order"
    );
    assert_eq!(
        app.channels, eval.channels,
        "both constructions must report the same channel counts"
    );
    assert!(
        app_ids.iter().all(|id| *id < CATALOG_ID_BASE),
        "runtime results stay in the DB row-id space: {app_ids:?}"
    );
}

/// UV2-00 app × eval parity: a real `AppService` search is compared with
/// `SearchRuntime::from_manager` after normalizing both sides to `rel_path`.
#[test]
fn app_service_search_matches_the_eval_runtime_top10_after_catalog_remap() {
    force_deterministic_models();
    let (_workspace, lib_dir, db_path) = seed_library("app_eval");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let opened = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        opened
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "library must open from library.db: {opened:?}"
    );

    // A note-only word proves the app used the DB FTS channel, not the in-memory JSON pipeline.
    let (note_items, _) = run_app_search_with(
        &service,
        SearchToken(7000),
        SearchRequest {
            query: "girassol".to_owned(),
            ..fixed_request()
        },
    );
    assert!(
        !note_items.is_empty(),
        "the note-only search must find its asset: {note_items:?}"
    );
    assert_eq!(
        note_items[0].asset, CATALOG_ID_BASE,
        "the DB row id must be mapped back to the catalog id {CATALOG_ID_BASE}: {note_items:?}"
    );
    assert!(
        note_items[0].evidence.iter().any(|evidence| matches!(
            evidence,
            Evidence::Meta { label, value } if label == "match" && value == "praia_00.jpg"
        )),
        "the note-only word must produce a DB FTS match: {:?}",
        note_items[0].evidence
    );

    let (app_items, app_channels) = run_app_search(&service, SearchToken(7001));
    let snapshot = service.snapshot();
    assert_eq!(
        snapshot.assets.len(),
        ASSET_COUNT,
        "the app must load the whole fixture"
    );
    let catalog_rel_paths: HashMap<AssetId, String> = snapshot
        .assets
        .iter()
        .map(|asset| (asset.id, asset.rel_path.clone()))
        .collect();
    assert!(
        app_items
            .iter()
            .all(|moment| moment.asset >= CATALOG_ID_BASE),
        "the app must remap search results to catalog ids: {:?}",
        app_items
            .iter()
            .map(|moment| moment.asset)
            .collect::<Vec<_>>()
    );
    service.shutdown().expect("shutdown service");

    let manager = app_equivalent_manager();
    // Same reranker presence as `AppService::rebuild_search_runtime`; the request stays `Fast`.
    let runtime = SearchRuntime::from_manager(&db_path, manager, SearchMode::Deep, false)
        .expect("eval runtime over the same DB");
    let cancel = CancelToken::new();
    let eval = runtime
        .search(&fixed_request(), SearchToken(7002), &cancel, &mut |_| {})
        .expect("eval search");

    let row_rel_paths = db_rel_paths(&db_path);
    assert!(
        eval.moments
            .iter()
            .all(|moment| moment.asset < CATALOG_ID_BASE),
        "the eval runtime returns DB row ids: {:?}",
        eval.moments
            .iter()
            .map(|moment| moment.asset)
            .collect::<Vec<_>>()
    );

    let app_paths: Vec<String> = app_items
        .iter()
        .map(|moment| {
            catalog_rel_paths
                .get(&moment.asset)
                .unwrap_or_else(|| panic!("catalog id {} missing from the snapshot", moment.asset))
                .clone()
        })
        .collect();
    let eval_paths: Vec<String> = eval
        .moments
        .iter()
        .map(|moment| {
            row_rel_paths
                .get(&moment.asset)
                .unwrap_or_else(|| panic!("DB row id {} missing from assets", moment.asset))
                .clone()
        })
        .collect();

    assert_eq!(
        app_paths.len(),
        TOP_N,
        "the fixture must fill the app top-{TOP_N}: {app_paths:?}"
    );
    assert_eq!(
        eval_paths, app_paths,
        "app and eval must return the same top-{TOP_N} in the same order after the catalog remap"
    );
    assert_eq!(
        eval.channels, app_channels,
        "the app and eval must report the same channel counts"
    );
}
