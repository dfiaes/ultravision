//! F2.4: `library.db` is the durable source of truth for the app catalog.
//!
//! These tests exercise the real store and the real `AppService`: a catalog is written to a
//! temporary DB, read back, and then opened by the service **without any `library.json`**.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, CatalogDbStore, FaceSnippet,
    LibraryCatalog, StageProvenance, StageStatus,
};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetKind, LibraryId, SearchMode, SearchRequest,
    SearchToken, model_ids,
};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv_db_catalog_{name}_{nanos}"));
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
        mode: Some("real".to_owned()),
        updated_at_ms: Some(1_700_000_000_000),
    }
}

fn skipped_stage() -> StageProvenance {
    StageProvenance::skipped("desabilitado")
}

fn sample_catalog(root: &Path) -> LibraryCatalog {
    let mut stages = AssetStages {
        visual_embedding: done_stage(model_ids::EMBED_GEMMA2_VISION.as_str()),
        caption: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
        tags: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
        faces: done_stage(model_ids::FACE_SCRFD_2_5G.as_str()),
        ocr: skipped_stage(),
        asr: skipped_stage(),
        scenes: skipped_stage(),
    };
    stages.ocr.provider = Some("cpu".to_owned());

    let photo = CatalogAsset {
        id: 1,
        path: root.join("praia.jpg"),
        rel_path: "praia.jpg".to_owned(),
        file_name: "praia.jpg".to_owned(),
        kind: AssetKind::Photo,
        file_size_bytes: 2048,
        modified_at_ms: 1_700_000_000_000,
        width: Some(4000),
        height: Some(3000),
        duration_ms: None,
        captured_at_ms: Some(1_699_000_000_000),
        gps_lat: Some(-23.5),
        gps_lon: Some(-46.6),
        camera_make: Some("Fujifilm".to_owned()),
        camera_model: Some("X-T5".to_owned()),
        content_hash: "0123456789abcdef".to_owned(),
        phash: Some(42),
        dominant_color: Some("#3366aa".to_owned()),
        aspect_ratio: Some(4.0 / 3.0),
        thumb_256_path: Some("thumbs/aa/256.jpg".to_owned()),
        thumb_1024_path: Some("thumbs/aa/1024.jpg".to_owned()),
        preview_unavailable: true,
        ai_caption: Some("uma praia ao pôr do sol".to_owned()),
        ai_tags: vec!["oceano".to_owned(), "pôr do sol".to_owned()],
        rating: 4,
        favorite: true,
        tags: vec![7],
        people: vec![3],
        faces: vec![11],
        transcript_segments: Vec::new(),
        ocr_blocks: Vec::new(),
        scenes: Vec::new(),
        face_entries: vec![FaceSnippet {
            face_id: 11,
            person_id: Some(3),
            bbox: [0.10, 0.20, 0.30, 0.40],
            confidence: 0.97,
            embedding: vec![0.10, 0.20, 0.30],
            locked_person: true,
        }],
        duplicate_group: None,
        best_shot_score: 0.0,
        is_best_shot: false,
        text_blob: String::new(),
        visual_vec_f32: Some(vec![0.5, 0.25, -0.125, 1.0]),
        xmp_exported: false,
        vlm_done: true,
        ocr_done: false,
        faces_done: true,
        asr_done: false,
        scenes_done: false,
        stages,
    };

    let video = CatalogAsset {
        id: 2,
        path: root.join("sub").join("viagem.mp4"),
        rel_path: "sub/viagem.mp4".to_owned(),
        file_name: "viagem.mp4".to_owned(),
        kind: AssetKind::Video,
        file_size_bytes: 8192,
        modified_at_ms: 1_700_100_000_000,
        width: Some(1920),
        height: Some(1080),
        duration_ms: Some(15_000),
        captured_at_ms: Some(1_699_100_000_000),
        content_hash: String::new(),
        thumb_256_path: Some("thumbs/bb/256.jpg".to_owned()),
        thumb_1024_path: None,
        rating: 0,
        favorite: false,
        stages: AssetStages {
            visual_embedding: skipped_stage(),
            caption: skipped_stage(),
            tags: skipped_stage(),
            ocr: skipped_stage(),
            faces: skipped_stage(),
            asr: skipped_stage(),
            scenes: skipped_stage(),
        },
        ..CatalogAsset::default()
    };

    let mut tags = HashMap::new();
    tags.insert(7, "viagem".to_owned());
    let mut people = HashMap::new();
    people.insert(3, "Ana".to_owned());

    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Biblioteca DB".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: 3,
        next_tag_id: 8,
        next_person_id: 4,
        next_face_id: 12,
        assets: vec![photo, video],
        detached_assets: Vec::new(),
        tags,
        people,
        smart_folders: Vec::new(),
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

#[test]
fn catalog_round_trips_through_library_db() {
    let workspace = TempWorkspace::new("round_trip");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = sample_catalog(&root);
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path);
    store.save(&catalog).expect("save catalog to library.db");
    assert!(db_path.is_file(), "library.db must exist after save");

    let loaded = store.load().expect("load catalog from library.db");

    // Counts and identity.
    assert_eq!(loaded.assets.len(), 2);
    assert!(loaded.detached_assets.is_empty());
    assert_eq!(loaded.roots, vec![root.clone()]);
    assert_eq!(loaded.name, "Biblioteca DB");
    assert_eq!(loaded.library_id, LibraryId::new("lib-1"));
    assert!(loaded.paused);
    assert_eq!(
        loaded
            .assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![1, 2],
        "catalog asset ids must survive the round trip"
    );
    assert_eq!(loaded.next_asset_id, 3);
    assert_eq!(loaded.next_face_id, 12);

    let photo = loaded
        .assets
        .iter()
        .find(|asset| asset.id == 1)
        .expect("photo");
    assert_eq!(photo.rating, 4);
    assert!(photo.favorite);
    assert_eq!(photo.width, Some(4000));
    assert_eq!(photo.height, Some(3000));
    assert_eq!(photo.content_hash, "0123456789abcdef");
    assert_eq!(photo.camera_model.as_deref(), Some("X-T5"));
    assert_eq!(photo.dominant_color.as_deref(), Some("#3366aa"));
    assert_eq!(photo.thumb_256_path.as_deref(), Some("thumbs/aa/256.jpg"));
    assert_eq!(photo.thumb_1024_path.as_deref(), Some("thumbs/aa/1024.jpg"));
    assert_eq!(photo.path, root.join("praia.jpg"));
    assert_eq!(photo.rel_path, "praia.jpg");

    // Manual + AI tags.
    assert_eq!(photo.tags.len(), 1);
    let manual_tag_name = loaded.tags.get(&photo.tags[0]).expect("manual tag name");
    assert_eq!(manual_tag_name, "viagem");
    assert_eq!(photo.ai_tags, vec!["oceano", "pôr do sol"]);
    assert!(
        photo.preview_unavailable,
        "the F0.9 'sem preview' marker must survive the round trip"
    );

    // People and faces.
    assert_eq!(loaded.people.len(), 1);
    let (ana_id, ana_name) = loaded.people.iter().next().expect("person");
    assert_eq!(ana_name, "Ana");
    assert_eq!(photo.people, vec![*ana_id]);
    assert_eq!(photo.face_entries.len(), 1);
    let face = &photo.face_entries[0];
    assert_eq!(face.person_id, Some(*ana_id));
    assert_eq!(face.bbox, [0.10, 0.20, 0.30, 0.40]);
    assert_eq!(face.embedding, vec![0.10, 0.20, 0.30]);
    assert!((face.confidence - 0.97).abs() < 1e-6);
    assert!(
        face.locked_person,
        "the pinned identity must survive the round trip"
    );

    // The DB row keeps corners, not the `[x1, y1, largura, altura]` pair the app uses.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db for verification");
        let (x1, y1, x2, y2): (f64, f64, f64, f64) = conn
            .query_row(
                "SELECT f.x1, f.y1, f.x2, f.y2
                 FROM faces f JOIN assets a ON a.id = f.asset_id
                 WHERE a.rel_path = 'praia.jpg'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .expect("read face bbox");
        assert!((x1 - 0.1).abs() < 1e-6);
        assert!((y1 - 0.2).abs() < 1e-6);
        assert!(
            (x2 - 0.4).abs() < 1e-6,
            "x2 must be x1 + largura (0.1 + 0.3)"
        );
        assert!(
            (y2 - 0.6).abs() < 1e-6,
            "y2 must be y1 + altura (0.2 + 0.4)"
        );
        let locked: i64 = conn
            .query_row(
                "SELECT f.locked_person
                 FROM faces f JOIN assets a ON a.id = f.asset_id
                 WHERE a.rel_path = 'praia.jpg'",
                [],
                |row| row.get(0),
            )
            .expect("read locked_person");
        assert_eq!(locked, 1);
        let report = uv_db::db_check(&conn).expect("db_check");
        assert_eq!(report.schema_version, 4);
    }

    // Stage provenance and artifacts.
    assert_eq!(photo.stages.visual_embedding.status, StageStatus::Done);
    assert_eq!(
        photo.stages.visual_embedding.model_id.as_deref(),
        Some(model_ids::EMBED_GEMMA2_VISION.as_str())
    );
    assert_eq!(photo.stages.caption.status, StageStatus::Done);
    assert_eq!(photo.stages.ocr.status, StageStatus::Skipped);
    assert_eq!(photo.ai_caption.as_deref(), Some("uma praia ao pôr do sol"));
    assert_eq!(photo.visual_vec_f32, Some(vec![0.5, 0.25, -0.125, 1.0]));
    assert!(photo.vlm_done);
    assert!(!photo.ocr_done);

    let video = loaded
        .assets
        .iter()
        .find(|asset| asset.id == 2)
        .expect("video");
    assert_eq!(video.kind, AssetKind::Video);
    assert_eq!(video.duration_ms, Some(15_000));
    assert_eq!(video.thumb_256_path.as_deref(), Some("thumbs/bb/256.jpg"));
    assert!(video.thumb_1024_path.is_none());
    assert!(
        video.visual_vec_f32.is_none(),
        "skipped stage keeps no vector"
    );
    assert_eq!(video.rating, 0);
    assert!(!video.favorite);

    // Saving the loaded catalog again must be idempotent.
    store.save(&loaded).expect("re-save loaded catalog");
    let reloaded = store.load().expect("reload catalog");
    assert_eq!(reloaded.assets.len(), 2);
    assert_eq!(reloaded.tags.len(), 1);
    assert_eq!(reloaded.people.len(), 1);
    assert_eq!(
        reloaded
            .assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn app_service_opens_a_database_backed_library_without_json() {
    let workspace = TempWorkspace::new("service_open");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = sample_catalog(&root);
    let store = CatalogDbStore::new(lib_dir.join("library.db"));
    store.save(&catalog).expect("save catalog to library.db");

    // The cut is immediate (D23): no `library.json` exists at open time.
    assert!(
        !lib_dir.join("library.json").is_file(),
        "the test must not depend on library.json"
    );

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { counts, .. } if counts.total_assets == 2)),
        "LibraryOpened must report both assets: {events:?}"
    );

    let snapshot = service.snapshot();
    assert_eq!(snapshot.library_name, "Biblioteca DB");
    assert_eq!(snapshot.assets.len(), 2);
    assert_eq!(snapshot.counts.total_assets, 2);
    assert_eq!(snapshot.counts.photos, 1);
    assert_eq!(snapshot.counts.videos, 1);
    assert_eq!(snapshot.roots, vec![root.clone()]);
    assert!(
        snapshot
            .assets
            .iter()
            .any(|asset| asset.id == 1 && asset.rating == 4 && asset.favorite),
        "snapshot must expose the DB-backed metadata"
    );
    assert!(
        snapshot
            .assets
            .iter()
            .any(|asset| asset.file_name == "viagem.mp4"),
        "snapshot must expose the video from the DB"
    );

    service.shutdown().expect("shutdown service");

    // The DB stays the source of truth; the JSON is only an export written after the save.
    assert!(lib_dir.join("library.db").is_file());
    assert!(
        lib_dir.join("library.json").is_file(),
        "the DB save must still export the JSON backup"
    );

    // Reopening from scratch must read the DB again (the JSON backup must not win).
    let reopened = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    reopened
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send reopen library");
    let _ = collect_events_until(&reopened, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    let snapshot = reopened.snapshot();
    assert_eq!(snapshot.assets.len(), 2);
    assert_eq!(
        snapshot
            .assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![1, 2],
        "asset ids must survive service restarts"
    );
    assert!(snapshot.assets.iter().any(
        |asset| asset.file_name == "praia.jpg" && asset.ai_tags == vec!["oceano", "pôr do sol"]
    ));
    reopened.shutdown().expect("shutdown reopened service");
}

/// Runs one search and drains events until its `SearchFinished`.
fn run_search(service: &AppService, token: SearchToken, query: &str) -> Vec<AppEvent> {
    service
        .send(AppCommand::Search {
            token,
            request: SearchRequest {
                query: query.to_owned(),
                mode: SearchMode::Fast,
                filters: AssetFilter::default(),
                limit: 20,
                group_into_moments: false,
            },
        })
        .expect("send search");
    collect_events_until(service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchFinished { token: t, .. } if *t == token))
    })
}

/// F2.6: with `library.db` present the app search must run through the `SearchOrchestrator`
/// (DB FTS5) instead of the in-memory BM25/text blob pipeline.
#[test]
fn app_search_runs_through_the_db_orchestrator() {
    let workspace = TempWorkspace::new("search_orchestrator");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = sample_catalog(&root);
    // Catalog ids deliberately differ from the DB row ids, exactly like an F2.3 `library.json`
    // import: search runs in the DB, so the app must map results back to catalog ids.
    catalog.assets[0].id = 101;
    catalog.assets[1].id = 202;
    catalog.next_asset_id = 203;
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path);
    store.save(&catalog).expect("save catalog to library.db");
    assert!(
        !lib_dir.join("library.json").is_file(),
        "the search test must not depend on library.json"
    );

    // A note lives only in `library.db`: `CatalogAsset` has no note field and `text_blob` is
    // rebuilt without it. Finding this word therefore proves the result came from the DB FTS
    // and not from the in-memory blob/BM25 fallback.
    let photo_db_id: i64 = {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let photo_id = conn
            .query_row(
                "SELECT id FROM assets WHERE rel_path = 'praia.jpg'",
                [],
                |row| row.get(0),
            )
            .expect("photo row id");
        uv_db::AssetRepo::set_note(
            &conn,
            photo_id,
            Some("girassol dourado no campo"),
            uv_db::now_unix_ms(),
        )
        .expect("write note");
        photo_id
    };
    assert_ne!(
        photo_db_id, 101,
        "the DB row id must differ from the catalog id for the remap to be exercised"
    );

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        // The DB orchestrator embeds with the deterministic offline fallback; no real model needed.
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
        "library must open from the DB: {opened:?}"
    );

    // 1. A word from the verified caption ("uma praia ao pôr do sol") must match asset 1.
    let token = SearchToken(301);
    let events = run_search(&service, token, "praia");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchStarted { token: t } if *t == token)),
        "SearchStarted must be forwarded: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchPartial { token: t, .. } if *t == token)),
        "SearchPartial must be forwarded: {events:?}"
    );
    let finished = events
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
        .unwrap_or_else(|| panic!("SearchFinished must be forwarded: {events:?}"));
    assert_eq!(finished.0.len(), 1, "caption word must match one asset");
    assert_eq!(
        finished.0[0].asset, 101,
        "caption match must be the photo, remapped to its catalog id"
    );
    assert_eq!(finished.0[0].kind, AssetKind::Photo);
    assert!(
        finished.1.fts_hits >= 1,
        "the FTS5 channel must be the source of the hit: {:?}",
        finished.1
    );

    // 2. A query with no correspondence must come back empty.
    let token = SearchToken(302);
    let events = run_search(&service, token, "zebra hipopotamo quasar");
    let empty = events.iter().find_map(|event| match event {
        AppEvent::SearchFinished {
            token: t, items, ..
        } if *t == token => Some(items.clone()),
        _ => None,
    });
    assert_eq!(
        empty.as_deref(),
        Some(&[][..]),
        "a query without matches must finish with an empty list"
    );

    // 3. The note-only word proves the orchestrator path (the in-memory blob never saw it).
    let token = SearchToken(303);
    let events = run_search(&service, token, "girassol");
    let note_hit = events.iter().find_map(|event| match event {
        AppEvent::SearchFinished {
            token: t, items, ..
        } if *t == token => Some(items.clone()),
        _ => None,
    });
    let note_hit = note_hit.unwrap_or_else(|| panic!("SearchFinished missing: {events:?}"));
    assert_eq!(
        note_hit.len(),
        1,
        "DB note word must match exactly one asset"
    );
    assert_eq!(
        note_hit[0].asset, 101,
        "DB row id {photo_db_id} must be mapped back to the catalog id 101"
    );

    // The orchestrator also records local search telemetry, which the in-memory path never does.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db for telemetry");
        let logged: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM search_events WHERE query = 'girassol'",
                [],
                |row| row.get(0),
            )
            .expect("read search_events");
        assert_eq!(logged, 1, "the orchestrator must log the search event");
    }

    // A stray cancel must not disturb the actor: the next search still works.
    service
        .send(AppCommand::CancelSearch {
            token: SearchToken(999),
        })
        .expect("cancel unknown token");
    let token = SearchToken(304);
    let events = run_search(&service, token, "praia");
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::SearchFinished { token: t, items, .. } if *t == token && items.len() == 1
        )),
        "the service must stay healthy after a stray cancel: {events:?}"
    );
    let snapshot = service.snapshot();
    assert_eq!(snapshot.assets.len(), 2);

    service.shutdown().expect("shutdown service");
}

/// F2.5: the DB-backed grid is served by keyset pages; `LoadAssetPage` appends without duplicating.
#[test]
fn service_pages_the_grid_and_appends_keyset_pages() {
    let workspace = TempWorkspace::new("paging");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    // Five photos with distinct capture dates, cloned from the round-trip template.
    let mut catalog = sample_catalog(&root);
    let template = catalog.assets[0].clone();
    let mut assets = Vec::new();
    for index in 0..5_i64 {
        let mut asset = template.clone();
        asset.id = 10 + index;
        asset.file_name = format!("page_{index}.jpg");
        asset.rel_path = asset.file_name.clone();
        asset.path = root.join(&asset.file_name);
        // Oldest to newest: page order must be 14, 13, 12, 11, 10.
        asset.captured_at_ms = Some(1_600_000_000_000 + index * 1_000);
        asset.content_hash = String::new();
        assets.push(asset);
    }
    catalog.assets = assets;
    catalog.next_asset_id = 20;

    let store = CatalogDbStore::new(lib_dir.join("library.db"));
    store.save(&catalog).expect("save catalog to library.db");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let _ = collect_events_until(&service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });

    // Opening a DB library loads the first page and activates paging.
    let snapshot = service.snapshot();
    assert!(snapshot.paging_active, "DB libraries must page the grid");
    assert_eq!(
        snapshot.paged_assets.len(),
        5,
        "the default page covers the whole (small) library"
    );
    assert!(!snapshot.page_has_more);
    assert!(snapshot.page_cursor.is_none());
    assert_eq!(
        snapshot.assets.len(),
        5,
        "the full catalog stays available while F1.2/F1.3 are pending"
    );

    let library = snapshot.library_id.clone().expect("library id");

    // Restart paging with an explicit small limit: 2 + 2 + 1.
    service
        .send(AppCommand::LoadAssetPage {
            library: library.clone(),
            filter: AssetFilter::default(),
            cursor: None,
            limit: 2,
        })
        .expect("load first page");
    wait_for_paged_assets(&service, 2);
    let snapshot = service.snapshot();
    assert_eq!(
        snapshot
            .paged_assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![14, 13],
        "the first page must be the newest capture first"
    );
    assert!(snapshot.page_has_more);
    let cursor = snapshot.page_cursor.expect("cursor of the second page");

    service
        .send(AppCommand::LoadAssetPage {
            library: library.clone(),
            filter: AssetFilter::default(),
            cursor: Some(cursor),
            limit: 2,
        })
        .expect("load second page");
    wait_for_paged_assets(&service, 4);
    let snapshot = service.snapshot();
    assert_eq!(
        snapshot
            .paged_assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![14, 13, 12, 11],
        "the second page must be appended in keyset order"
    );
    assert!(snapshot.page_has_more);
    let cursor = snapshot.page_cursor.expect("cursor of the third page");

    service
        .send(AppCommand::LoadAssetPage {
            library,
            filter: AssetFilter::default(),
            cursor: Some(cursor),
            limit: 2,
        })
        .expect("load third page");
    wait_for_paged_assets(&service, 5);
    let snapshot = service.snapshot();
    let ids: Vec<i64> = snapshot.paged_assets.iter().map(|asset| asset.id).collect();
    assert_eq!(ids, vec![14, 13, 12, 11, 10]);
    assert!(
        !snapshot.page_has_more,
        "the last page must clear `has_more`"
    );
    assert!(snapshot.page_cursor.is_none());
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), 5, "no asset may repeat across pages");
    // The paged assets keep the metadata the grid needs (thumbnail + rating).
    assert!(
        snapshot
            .paged_assets
            .iter()
            .all(|asset| asset.thumb_256_path.is_some() && asset.rating == 4 && asset.favorite)
    );

    // Each page emits `AssetPageLoaded` and the last one reports no more pages.
    let events: Vec<AppEvent> = std::iter::from_fn(|| service.events().try_recv().ok()).collect();
    let page_events: Vec<(usize, bool)> = events
        .iter()
        .filter_map(|event| match event {
            AppEvent::AssetPageLoaded {
                count, has_more, ..
            } => Some((*count, *has_more)),
            _ => None,
        })
        .collect();
    assert_eq!(
        page_events,
        vec![(2, true), (2, true), (1, false)],
        "every load must emit its page size and whether more pages exist: {events:?}"
    );

    service.shutdown().expect("shutdown service");
}

/// Waits until the snapshot publishes exactly `expected` paged assets.
fn wait_for_paged_assets(service: &AppService, expected: usize) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if service.snapshot().paged_assets.len() == expected {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!(
        "timed out waiting for {expected} paged assets (got {})",
        service.snapshot().paged_assets.len()
    );
}

#[test]
fn saving_a_pruned_catalog_removes_rows_from_the_database() {
    let workspace = TempWorkspace::new("prune");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = sample_catalog(&root);
    let store = CatalogDbStore::new(lib_dir.join("library.db"));
    store.save(&catalog).expect("initial save");

    catalog.assets.retain(|asset| asset.id == 2);
    catalog.people.clear();
    catalog.tags.clear();
    store.save(&catalog).expect("save pruned catalog");

    let loaded = store.load().expect("load pruned catalog");
    assert_eq!(loaded.assets.len(), 1);
    assert_eq!(loaded.assets[0].id, 2);
    assert!(loaded.people.is_empty());
    assert!(loaded.tags.is_empty());
}
