//! UV2-00 (G0-A): app × eval search parity with the **real ONNX weights**.
//!
//! [`search_parity_tests`] proves the parity with the deterministic offline embedder (an empty
//! models directory). This binary does the same comparison with the workspace `models/` directory:
//! a real `AppService` search (`from_parts` inside the app) versus `SearchRuntime::from_manager`
//! (the eval/CLI construction), both over the same seeded `library.db`.
//!
//! It lives in its own test binary because `ULTRAVISION_MODELS_DIR` is process-global: the only
//! test here points it at the real weights and nothing else runs in this binary. The `real_`
//! prefix makes `cargo xtask ci-local` skip it; `cargo xtask ci` (which has the GPU/weights) runs
//! it.
//!
//! The request stays in [`SearchMode::Fast`], so the cross-encoder is not part of the comparison.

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
    AppCommand, AppEvent, AssetFilter, AssetId, AssetKind, CancelToken, LibraryId, Moment,
    SearchMode, SearchRequest, SearchToken, model_ids,
};
use uv_ml::{
    ExecutionProviderKind, ModelLoadPolicy, ModelManagerConfig, ModelManifest, ModelRuntimeInfo,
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
/// Loading the real text/vision sessions can take a while on the first query.
const OPEN_TIMEOUT: Duration = Duration::from_secs(120);
const SEARCH_TIMEOUT: Duration = Duration::from_secs(300);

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
            "uv_search_parity_real_{name}_{}_{nanos}",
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

/// Points `uv_ml::default_models_dir()` at the workspace `models/` directory.
///
/// Set once, before the only `AppService` worker starts. The app resolves the same directory
/// through `IngestToolbox::new`, so both the app and the eval manager below read the same
/// `manifest.json` and the same weight files. This binary has a single test, so nothing else can
/// observe the variable.
fn force_real_models() -> PathBuf {
    static INIT: Once = Once::new();
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models");
    assert!(
        models_dir.join("manifest.json").is_file(),
        "real models manifest missing at {}",
        models_dir.display()
    );
    assert!(
        models_dir.join("text").join("model.onnx").is_file(),
        "real text weights missing at {}",
        models_dir.display()
    );
    assert!(
        models_dir.join("vision").join("model.onnx").is_file(),
        "real vision weights missing at {}",
        models_dir.display()
    );
    INIT.call_once(|| {
        // SAFETY: this integration test binary sets the variable once, before spawning the only
        // worker that reads it; the directory contains the real ONNX weights.
        unsafe {
            std::env::set_var("ULTRAVISION_MODELS_DIR", &models_dir);
        }
    });
    models_dir
}

/// Mirrors the manager `IngestToolbox::new` builds for the app, but with
/// [`ModelLoadPolicy::StrictManifest`] so a missing/compact weight fails the eval runtime instead
/// of silently degrading to the deterministic embedder.
fn real_manager() -> Arc<OrtModelManager> {
    let models_dir = uv_ml::default_models_dir();
    let manifest_path = models_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .unwrap_or_else(|error| panic!("read {}: {error}", manifest_path.display()));
    let manifest = ModelManifest::parse_str(&raw)
        .unwrap_or_else(|error| panic!("parse {}: {error}", manifest_path.display()));
    let settings = RuntimeSettings::default();
    Arc::new(OrtModelManager::new(ModelManagerConfig {
        ep_preference: settings.execution_provider,
        intra_threads: settings.intra_threads.max(1),
        vram_budget_bytes: (settings.vram_budget_gb.max(1.0) as u64) * 1024 * 1024 * 1024,
        models_dir: Some(models_dir),
        manifest: Some(manifest),
        load_policy: ModelLoadPolicy::StrictManifest,
        ..ModelManagerConfig::default()
    }))
}

/// Same provenance classification used by the eval harness/audit (`uv-cli`): a role is `"onnx"`
/// only when the committed session is a real, non-compact ONNX model.
fn provenance_mode(info: &ModelRuntimeInfo) -> &'static str {
    if info.provider == ExecutionProviderKind::DeterministicOffline {
        "deterministic"
    } else if info.compact {
        "compact"
    } else {
        "onnx"
    }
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
        library_id: LibraryId::new("lib-parity-real"),
        name: "Paridade app x eval (pesos reais)".to_owned(),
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

fn run_app_search(service: &AppService, token: SearchToken) -> Vec<Moment> {
    service
        .send(AppCommand::Search {
            token,
            request: fixed_request(),
        })
        .expect("send search");
    let events = collect_events_until(service, SEARCH_TIMEOUT, |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchFinished { token: t, .. } if *t == token))
    });
    events
        .iter()
        .find_map(|event| match event {
            AppEvent::SearchFinished {
                token: t, items, ..
            } if *t == token => Some(items.clone()),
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

/// G0-A: the real app search and the eval runtime must rank the same assets, in the same order,
/// with real ONNX text inference on the eval side.
#[test]
fn real_app_service_search_matches_eval_runtime_with_real_weights() {
    let models_dir = force_real_models();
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
    let opened = collect_events_until(&service, OPEN_TIMEOUT, |events| {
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

    let app_items = run_app_search(&service, SearchToken(7101));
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

    // Eval/CLI construction over the same DB and the same real weights.
    let runtime = SearchRuntime::from_manager(&db_path, real_manager(), SearchMode::Fast, false)
        .expect("eval runtime over the same DB");
    let cancel = CancelToken::new();
    let eval = runtime
        .search(&fixed_request(), SearchToken(7102), &cancel, &mut |_| {})
        .expect("eval search with real weights");

    // The query embedding committed a real ONNX EmbedText session; the deterministic offline slot
    // would mean the comparison below is not measuring real inference.
    let by_role = runtime.provenance_by_role();
    let embed_text = by_role
        .get("embed_text")
        .unwrap_or_else(|| panic!("eval runtime never committed embed_text: {by_role:?}"));
    println!(
        "real models dir: {}\neval provenance: {by_role:?}\nembed_text mode: {}",
        models_dir.display(),
        provenance_mode(embed_text)
    );
    assert_eq!(
        provenance_mode(embed_text),
        "onnx",
        "eval embed_text must be real ONNX, got {embed_text:?}"
    );
    assert!(
        !embed_text.compact,
        "eval embed_text must not be a compact placeholder: {embed_text:?}"
    );
    assert_ne!(
        embed_text.provider,
        ExecutionProviderKind::DeterministicOffline,
        "eval embed_text must not be the deterministic offline embedder: {embed_text:?}"
    );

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

    println!("app top-{TOP_N}: {app_paths:?}");
    println!("eval top-{TOP_N}: {eval_paths:?}");

    assert_eq!(
        app_paths.len(),
        TOP_N,
        "the fixture must fill the app top-{TOP_N}: {app_paths:?}"
    );
    assert_eq!(
        eval_paths, app_paths,
        "app and eval must return the same top-{TOP_N} in the same order with real weights"
    );
}
