use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, FaceSnippet, LibraryCatalog,
    RuntimeSettings, SceneSnippet, StageProvenance, is_asset_fully_indexed,
};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetKind, PersonId, SearchMode, SearchRequest, SearchToken,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("uv_step2_{prefix}_{seq}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn collect_events_until<F>(
    service: &AppService,
    timeout: Duration,
    mut predicate: F,
) -> Vec<AppEvent>
where
    F: FnMut(&[AppEvent]) -> bool,
{
    let deadline = std::time::Instant::now() + timeout;
    let mut events = Vec::new();
    while std::time::Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match service.recv_timeout(remaining.min(Duration::from_millis(50))) {
            Ok(Some(ev)) => {
                events.push(ev);
                if predicate(&events) {
                    return events;
                }
            }
            Ok(None) => {}
            Err(_) => break,
        }
    }
    events
}

#[test]
fn test_default_runtime_settings_has_unlimited_audio_transcription() {
    let settings = RuntimeSettings::default();
    assert_eq!(
        settings.max_audio_transcribe_secs, 0,
        "max_audio_transcribe_secs must default to 0 (unlimited)"
    );
}

#[test]
fn test_people_merge_assign_split_and_rename_automerge() {
    let ws = TempWorkspace::new("people_ops");
    let lib_dir = ws.path.join("lib");
    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });

    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "Biblioteca Pessoas".into(),
        })
        .expect("create library");

    collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });

    let catalog_path = lib_dir.join("library.json");
    let mut catalog: LibraryCatalog =
        serde_json::from_str(&fs::read_to_string(&catalog_path).unwrap()).unwrap();

    let p1: PersonId = 1;
    let p2: PersonId = 2;
    let p3: PersonId = 3;
    catalog.people.insert(p1, "Carlos".to_owned());
    catalog.people.insert(p2, "Carlão".to_owned());
    catalog.people.insert(p3, "Mariana".to_owned());
    catalog.next_person_id = 4;

    let face1 = FaceSnippet {
        face_id: 101,
        person_id: Some(p1),
        bbox: [0.1, 0.1, 0.2, 0.2],
        confidence: 0.98,
        embedding: vec![0.5; 512],
        locked_person: false,
    };
    let face2 = FaceSnippet {
        face_id: 102,
        person_id: Some(p2),
        bbox: [0.3, 0.3, 0.2, 0.2],
        confidence: 0.95,
        embedding: vec![0.52; 512],
        locked_person: false,
    };
    let face3 = FaceSnippet {
        face_id: 103,
        person_id: Some(p3),
        bbox: [0.5, 0.5, 0.2, 0.2],
        confidence: 0.99,
        embedding: vec![0.1; 512],
        locked_person: false,
    };

    let asset = CatalogAsset {
        id: 1,
        path: ws.path.join("foto_amigos.jpg"),
        rel_path: "foto_amigos.jpg".into(),
        file_name: "foto_amigos.jpg".into(),
        kind: AssetKind::Photo,
        duration_ms: None,
        width: Some(1920),
        height: Some(1080),
        captured_at_ms: None,
        gps_lat: None,
        gps_lon: None,
        camera_make: None,
        camera_model: None,
        file_size_bytes: 2048,
        modified_at_ms: 1700000000000,
        content_hash: "hash_amigos".into(),
        phash: None,
        dominant_color: None,
        aspect_ratio: None,
        thumb_256_path: None,
        thumb_1024_path: None,
        ai_caption: Some("Amigos conversando na praia".into()),
        ai_tags: vec!["amigos".into(), "praia".into()],
        rating: 0,
        favorite: false,
        tags: Vec::new(),
        people: vec![p1, p2, p3],
        faces: vec![101, 102, 103],
        transcript_segments: Vec::new(),
        ocr_blocks: Vec::new(),
        scenes: Vec::new(),
        face_entries: vec![face1, face2, face3],
        duplicate_group: None,
        best_shot_score: 0.9,
        is_best_shot: true,
        text_blob: "foto_amigos.jpg Carlos Carlão Mariana Amigos conversando na praia amigos praia"
            .into(),
        visual_vec_f32: None,
        xmp_exported: false,
        ..Default::default()
    };
    catalog.assets.push(asset);
    fs::write(
        &catalog_path,
        serde_json::to_string_pretty(&catalog).unwrap(),
    )
    .unwrap();

    // Reopen library to load our fixture
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open library");
    collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });

    let snap = service.snapshot();
    assert_eq!(snap.people.len(), 3);

    // 1) Test MergePeople: Merge p2 ("Carlão") into p1 ("Carlos")
    service
        .send(AppCommand::MergePeople {
            target: p1,
            sources: vec![p2],
        })
        .expect("merge people");

    std::thread::sleep(Duration::from_millis(150));
    let snap_after_merge = service.snapshot();
    assert_eq!(
        snap_after_merge.people.len(),
        2,
        "After merge, should have 2 people"
    );
    let c1 = snap_after_merge
        .people
        .iter()
        .find(|p| p.person_id == p1)
        .expect("Carlos must exist");
    assert_eq!(c1.face_count, 2, "Carlos should now have 2 faces");
    assert!(
        snap_after_merge.people.iter().all(|p| p.person_id != p2),
        "Carlão should be removed"
    );

    // 2) Test AssignFaceToPerson: move face 101 to p3 ("Mariana")
    service
        .send(AppCommand::AssignFaceToPerson {
            face: 101,
            target_person: Some(p3),
        })
        .expect("assign face to p3");

    std::thread::sleep(Duration::from_millis(150));
    let snap_after_assign = service.snapshot();
    let mariana = snap_after_assign
        .people
        .iter()
        .find(|p| p.person_id == p3)
        .expect("Mariana must exist");
    assert_eq!(mariana.face_count, 2, "Mariana should now have 2 faces");

    // 3) Test AssignFaceToPerson with None (split face to new person)
    service
        .send(AppCommand::AssignFaceToPerson {
            face: 101,
            target_person: None,
        })
        .expect("split face to new person");

    std::thread::sleep(Duration::from_millis(150));
    let snap_after_split = service.snapshot();
    assert_eq!(
        snap_after_split.people.len(),
        3,
        "Splitting face creates a new person cluster"
    );

    // 4) Test RenamePerson auto-merge on name collision: rename p3 to "Carlos"
    service
        .send(AppCommand::RenamePerson {
            person: p3,
            name: "Carlos".into(),
        })
        .expect("rename person to existing Carlos");

    std::thread::sleep(Duration::from_millis(150));
    let snap_after_rename = service.snapshot();
    assert_eq!(
        snap_after_rename.people.len(),
        2,
        "Renaming to existing name auto-merges clusters!"
    );

    service.shutdown().expect("clean shutdown");
}

#[test]
fn test_bm25_word_boundary_phrase_match_and_suggestions() {
    let ws = TempWorkspace::new("bm25_search");
    let lib_dir = ws.path.join("lib");
    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });

    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "Biblioteca BM25".into(),
        })
        .expect("create library");

    collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });

    let catalog_path = lib_dir.join("library.json");
    let mut catalog: LibraryCatalog =
        serde_json::from_str(&fs::read_to_string(&catalog_path).unwrap()).unwrap();

    // Asset 1: contains exact phrase "gato brincando" and word "gato"
    let a1 = CatalogAsset {
        id: 1,
        path: ws.path.join("gato_sala.mp4"),
        rel_path: "gato_sala.mp4".into(),
        file_name: "gato_sala.mp4".into(),
        kind: AssetKind::Video,
        duration_ms: Some(10_000),
        width: Some(1920),
        height: Some(1080),
        captured_at_ms: None,
        gps_lat: None,
        gps_lon: None,
        camera_make: None,
        camera_model: None,
        file_size_bytes: 10_000_000,
        modified_at_ms: 1710000000000,
        content_hash: "hash_gato".into(),
        phash: None,
        dominant_color: None,
        aspect_ratio: None,
        thumb_256_path: None,
        thumb_1024_path: None,
        ai_caption: Some("Um belo gato brincando na sala de estar".into()),
        ai_tags: vec!["gato".into(), "brincando".into(), "sala".into()],
        rating: 4,
        favorite: true,
        tags: Vec::new(),
        people: Vec::new(),
        faces: Vec::new(),
        transcript_segments: Vec::new(),
        ocr_blocks: Vec::new(),
        scenes: vec![
            SceneSnippet {
                start_ms: 0,
                end_ms: 5000,
                rep_ts_ms: Some(2500),
                visual_vec_f32: vec![0.1; 768],
                caption: Some("gato saltando no sofá".into()),
            }
        ],
        face_entries: Vec::new(),
        duplicate_group: None,
        best_shot_score: 0.85,
        is_best_shot: true,
        text_blob: "gato_sala.mp4 Um belo gato brincando na sala de estar gato brincando sala gato saltando no sofá".into(),
        visual_vec_f32: Some(vec![0.1; 768]),
        xmp_exported: false,
        stages: AssetStages {
            visual_embedding: StageProvenance::done(),
            caption: StageProvenance::done(),
            tags: StageProvenance::done(),
            scenes: StageProvenance::done(),
            ..Default::default()
        },
        ..Default::default()
    };

    // Asset 2: contains word "gatilho" (should NOT match "gato" under word-boundary BM25!)
    let a2 = CatalogAsset {
        id: 2,
        path: ws.path.join("relatorio_gatilho.pdf"),
        rel_path: "relatorio_gatilho.pdf".into(),
        file_name: "relatorio_gatilho.pdf".into(),
        kind: AssetKind::Other,
        duration_ms: None,
        width: None,
        height: None,
        captured_at_ms: None,
        gps_lat: None,
        gps_lon: None,
        camera_make: None,
        camera_model: None,
        file_size_bytes: 50_000,
        modified_at_ms: 1710000000000,
        content_hash: "hash_gatilho".into(),
        phash: None,
        dominant_color: None,
        aspect_ratio: None,
        thumb_256_path: None,
        thumb_1024_path: None,
        ai_caption: None,
        ai_tags: Vec::new(),
        rating: 0,
        favorite: false,
        tags: Vec::new(),
        people: Vec::new(),
        faces: Vec::new(),
        transcript_segments: Vec::new(),
        ocr_blocks: Vec::new(),
        scenes: Vec::new(),
        face_entries: Vec::new(),
        duplicate_group: None,
        best_shot_score: 0.0,
        is_best_shot: false,
        text_blob: "relatorio_gatilho.pdf relatorio tecnico com gatilho de seguranca".into(),
        visual_vec_f32: None,
        xmp_exported: false,
        ..Default::default()
    };

    catalog.assets.push(a1);
    catalog.assets.push(a2);
    fs::write(
        &catalog_path,
        serde_json::to_string_pretty(&catalog).unwrap(),
    )
    .unwrap();

    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open library");
    collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });

    // 1) Search for exact phrase "gato brincando"
    let token = SearchToken(201);
    service
        .send(AppCommand::Search {
            token,
            request: SearchRequest {
                query: "gato brincando".into(),
                mode: SearchMode::Fast,
                filters: AssetFilter::default(),
                limit: 10,
                group_into_moments: true,
            },
        })
        .expect("search gato brincando");

    let search_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::SearchFinished { token: t, .. } if *t == token))
    });

    let finished = search_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::SearchFinished {
                token: t, items, ..
            } if *t == token => Some(items),
            _ => None,
        })
        .expect("SearchFinished must be received");

    assert_eq!(finished.len(), 1, "Only asset 1 matches 'gato brincando'");
    assert_eq!(finished[0].asset, 1);
    assert!(
        finished[0].score >= 2.0,
        "Score should include exact phrase match bonus (+2.0)"
    );

    // 2) Search for word "gato": should match asset 1, and NOT match "gatilho" (word-boundary!)
    let token2 = SearchToken(202);
    service
        .send(AppCommand::Search {
            token: token2,
            request: SearchRequest {
                query: "gato".into(),
                mode: SearchMode::Fast,
                filters: AssetFilter::default(),
                limit: 10,
                group_into_moments: true,
            },
        })
        .expect("search gato");

    let search_evs2 = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::SearchFinished { token: t, .. } if *t == token2))
    });

    let finished2 = search_evs2
        .iter()
        .find_map(|e| match e {
            AppEvent::SearchFinished {
                token: t, items, ..
            } if *t == token2 => Some(items),
            _ => None,
        })
        .expect("SearchFinished must be received");

    assert_eq!(
        finished2.len(),
        1,
        "Word boundary ensures 'gato' does NOT match 'gatilho'"
    );
    assert_eq!(finished2[0].asset, 1);

    service.shutdown().expect("clean shutdown");
}

fn write_sample_png(path: &std::path::Path, r: u8, g: u8, b: u8) {
    let img: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> =
        image::ImageBuffer::from_pixel(64, 64, image::Rgba([r, g, b, 255]));
    img.save(path).expect("save sample png");
}

#[test]
fn test_is_asset_fully_indexed_logic() {
    let ws = TempWorkspace::new("fully_indexed");
    let cache_dir = ws.path.join("cache");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::create_dir_all(&photos_dir).unwrap();

    let photo_path = photos_dir.join("test.png");
    write_sample_png(&photo_path, 1, 2, 3);
    let meta = fs::metadata(&photo_path).unwrap();

    let thumb256 = "thumb_256.jpg";
    let thumb1024 = "thumb_1024.jpg";
    fs::write(cache_dir.join(thumb256), b"256").unwrap();
    fs::write(cache_dir.join(thumb1024), b"1024").unwrap();

    let mut asset = CatalogAsset {
        id: 1,
        path: photo_path.clone(),
        file_name: "test.png".to_string(),
        file_size_bytes: meta.len(),
        modified_at_ms: meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0),
        thumb_256_path: Some(thumb256.to_string()),
        thumb_1024_path: Some(thumb1024.to_string()),
        visual_vec_f32: Some(vec![0.1; 512]),
        vlm_done: true,
        ocr_done: true,
        faces_done: true,
        asr_done: true,
        scenes_done: true,
        ..Default::default()
    };

    asset.ai_caption = Some("teste de legenda".into());
    asset.stages.visual_embedding = StageProvenance::done();
    asset.stages.caption = StageProvenance::done();
    asset.stages.tags = StageProvenance::done();
    asset.stages.ocr = StageProvenance::done();
    asset.stages.faces = StageProvenance::done();
    asset.stages.asr = StageProvenance::done();
    asset.stages.scenes = StageProvenance::done();

    let settings = RuntimeSettings::default();
    // With compute_embeddings = true and all stages done:
    assert!(is_asset_fully_indexed(&asset, &settings, true, &cache_dir));

    // If visual vector is missing while visual embeddings enabled:
    asset.visual_vec_f32 = None;
    assert!(!is_asset_fully_indexed(&asset, &settings, true, &cache_dir));
    asset.visual_vec_f32 = Some(vec![0.1; 512]);

    // A failed stage must be retried, a legacy artifact must not count as indexed:
    asset.stages.ocr = StageProvenance::failed("OCR falhou");
    assert!(!is_asset_fully_indexed(&asset, &settings, true, &cache_dir));
    asset.stages.ocr = StageProvenance::done();

    asset.stages.visual_embedding = StageProvenance::legacy("artefato legado");
    assert!(!is_asset_fully_indexed(&asset, &settings, true, &cache_dir));
    asset.stages.visual_embedding = StageProvenance::done();

    // If thumb file is deleted:
    fs::remove_file(cache_dir.join(thumb256)).unwrap();
    assert!(!is_asset_fully_indexed(&asset, &settings, true, &cache_dir));

    // Formats with no decoder are marked once and not retried forever.
    asset.preview_unavailable = true;
    asset.thumb_256_path = None;
    asset.thumb_1024_path = None;
    assert!(is_asset_fully_indexed(&asset, &settings, true, &cache_dir));
}

#[test]
fn scan_detects_renamed_file_by_content_hash_and_keeps_one_asset() {
    let ws = TempWorkspace::new("rename_match");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    let original = photos_dir.join("original.png");
    write_sample_png(&original, 12, 34, 56);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "Rename".into(),
        })
        .expect("create");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("add root");
    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });
    std::thread::sleep(Duration::from_millis(100));
    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 1);
    let original_id = snap.assets[0].id;

    let renamed = photos_dir.join("renamed.png");
    fs::rename(&original, &renamed).expect("rename");
    service
        .send(AppCommand::UpdateLibraryIndex {
            library: lib_id,
            root: None,
        })
        .expect("update index");
    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });
    std::thread::sleep(Duration::from_millis(150));

    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 1, "rename must not duplicate the asset");
    assert_eq!(
        snap.assets[0].id, original_id,
        "asset identity must be preserved"
    );
    assert_eq!(
        snap.assets[0]
            .path
            .canonicalize()
            .expect("canonical asset path"),
        renamed.canonicalize().expect("canonical renamed path")
    );
}

#[test]
fn test_nondestructive_remove_root_and_restore() {
    let ws = TempWorkspace::new("nondestruct_root");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    write_sample_png(&photos_dir.join("photo1.png"), 20, 140, 220);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "TestNondestructive".into(),
        })
        .expect("create");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("add root");

    // Wait for initial scan to complete
    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(100));
    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 1, "Should have 1 active asset");
    assert_eq!(snap.detached_asset_count, 0, "No detached assets initially");
    let asset = &snap.assets[0];
    let thumb256 = asset.thumb_256_path.clone().expect("thumb_256_path");
    let thumb1024 = asset.thumb_1024_path.clone().expect("thumb_1024_path");
    let cache_dir = snap.cache_dir.clone().expect("cache_dir");
    assert!(
        cache_dir.join(&thumb256).exists(),
        "thumb 256 exists on disk"
    );
    assert!(
        cache_dir.join(&thumb1024).exists(),
        "thumb 1024 exists on disk"
    );

    // Remove root non-destructively
    service
        .send(AppCommand::RemoveRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
            remove_assets: false,
        })
        .expect("remove root");

    std::thread::sleep(Duration::from_millis(200));
    let snap_after_remove = service.snapshot();
    assert_eq!(
        snap_after_remove.assets.len(),
        0,
        "Active assets must be 0 after remove_root"
    );
    assert_eq!(
        snap_after_remove.detached_asset_count, 1,
        "Asset must move to detached_assets"
    );
    assert!(
        cache_dir.join(&thumb256).exists(),
        "Thumbnails must NOT be deleted on remove_root"
    );
    assert!(
        cache_dir.join(&thumb1024).exists(),
        "Thumbnails must NOT be deleted on remove_root"
    );
    assert!(
        snap_after_remove.unused_cache_bytes > 0,
        "Unused cache bytes must be tracked"
    );

    // Add root back and update index
    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("re-add root");
    service
        .send(AppCommand::UpdateLibraryIndex {
            library: lib_id.clone(),
            root: None,
        })
        .expect("update index");

    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(100));
    let snap_restored = service.snapshot();
    assert_eq!(
        snap_restored.assets.len(),
        1,
        "Asset restored to active assets"
    );
    assert_eq!(
        snap_restored.detached_asset_count, 0,
        "Detached assets restored to 0"
    );
    assert_eq!(
        snap_restored.unused_cache_bytes, 0,
        "Unused cache bytes returns to 0"
    );

    service.shutdown().expect("clean shutdown");
}

#[test]
fn test_smart_update_skips_indexed_and_reindexes_incomplete() {
    let ws = TempWorkspace::new("smart_update");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    write_sample_png(&photos_dir.join("pic1.png"), 10, 20, 30);
    write_sample_png(&photos_dir.join("pic2.png"), 40, 50, 60);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "TestSmartUpdate".into(),
        })
        .expect("create");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("add root");

    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 2,
                    total: 2,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(100));
    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 2, "Expected 2 assets");
    let asset1_id = snap
        .assets
        .iter()
        .find(|a| a.path.to_string_lossy().contains("pic1"))
        .unwrap()
        .id;

    // Rate pic1 as 5 stars and toggle favorite
    service
        .send(AppCommand::SetRating {
            asset: asset1_id,
            rating: 5,
        })
        .expect("set rating");
    service
        .send(AppCommand::ToggleFavorite { asset: asset1_id })
        .expect("toggle favorite");

    std::thread::sleep(Duration::from_millis(100));
    let snap_rated = service.snapshot();
    let a1_rated = snap_rated
        .assets
        .iter()
        .find(|a| a.id == asset1_id)
        .unwrap();
    assert_eq!(a1_rated.rating, 5);
    assert!(a1_rated.favorite);

    // Add a new file pic3.png
    write_sample_png(&photos_dir.join("pic3.png"), 70, 80, 90);

    // UpdateLibraryIndex (smart update): should index pic3 while keeping pic1 and pic2 unchanged
    service
        .send(AppCommand::UpdateLibraryIndex {
            library: lib_id.clone(),
            root: None,
        })
        .expect("update index");

    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 3,
                    total: 3,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(100));
    let snap_updated = service.snapshot();
    assert_eq!(snap_updated.assets.len(), 3, "Now 3 assets");
    let a1_updated = snap_updated
        .assets
        .iter()
        .find(|a| a.id == asset1_id)
        .unwrap();
    assert_eq!(a1_updated.rating, 5, "Rating preserved across smart update");
    assert!(
        a1_updated.favorite,
        "Favorite preserved across smart update"
    );

    // ReindexLibrary (force reprocess): should reprocess but preserve user rating and favorite
    service
        .send(AppCommand::ReindexLibrary {
            library: lib_id.clone(),
            root: None,
        })
        .expect("reindex library");

    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 3,
                    total: 3,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(100));
    let snap_reindexed = service.snapshot();
    assert_eq!(
        snap_reindexed.assets.len(),
        3,
        "Still 3 assets after full reindex"
    );
    let a1_reindexed = snap_reindexed
        .assets
        .iter()
        .find(|a| a.path.to_string_lossy().contains("pic1"))
        .unwrap();
    assert_eq!(
        a1_reindexed.rating, 5,
        "Rating preserved across full reindex"
    );
    assert!(
        a1_reindexed.favorite,
        "Favorite preserved across full reindex"
    );

    service.shutdown().expect("clean shutdown");
}

#[test]
fn remove_root_with_remove_assets_deletes_entries_and_cached_thumbs() {
    let ws = TempWorkspace::new("destructive_root");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    let original = photos_dir.join("photo1.png");
    write_sample_png(&original, 30, 120, 220);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "Destructive".into(),
        })
        .expect("create");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("add root");
    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });
    std::thread::sleep(Duration::from_millis(100));

    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 1);
    let thumb256 = snap.assets[0]
        .thumb_256_path
        .clone()
        .expect("thumb 256 path");
    let thumb1024 = snap.assets[0]
        .thumb_1024_path
        .clone()
        .expect("thumb 1024 path");
    let cache_dir = snap.cache_dir.clone().expect("cache dir");
    assert!(cache_dir.join(&thumb256).is_file());
    assert!(cache_dir.join(&thumb1024).is_file());

    service
        .send(AppCommand::RemoveRoot {
            library: lib_id,
            path: photos_dir.clone(),
            remove_assets: true,
        })
        .expect("remove root");

    std::thread::sleep(Duration::from_millis(300));
    let snap = service.snapshot();
    assert!(snap.assets.is_empty(), "catalog entries must be removed");
    assert_eq!(snap.detached_asset_count, 0, "nothing must stay detached");
    assert!(!cache_dir.join(&thumb256).exists());
    assert!(!cache_dir.join(&thumb1024).exists());
    assert!(
        original.is_file(),
        "original media files must never be deleted"
    );
}

#[test]
fn destructive_root_removal_keeps_thumbs_shared_with_other_roots() {
    let ws = TempWorkspace::new("shared_thumbs");
    let lib_dir = ws.path.join("lib");
    let root_a = ws.path.join("root_a");
    let root_b = ws.path.join("root_b");
    let cache_dir = lib_dir.join("cache");
    fs::create_dir_all(&root_a).expect("mkdir root_a");
    fs::create_dir_all(&root_b).expect("mkdir root_b");
    fs::create_dir_all(cache_dir.join("thumbs")).expect("mkdir cache");
    write_sample_png(&root_a.join("one.png"), 90, 140, 210);
    write_sample_png(&root_b.join("two.png"), 30, 60, 120);
    let shared_thumb = "thumbs/shared.webp";
    fs::write(cache_dir.join(shared_thumb), b"shared thumbnail").expect("write shared thumb");

    let make_asset = |id: i64, path: PathBuf, name: &str| CatalogAsset {
        id,
        path,
        rel_path: name.to_string(),
        file_name: name.to_string(),
        kind: AssetKind::Photo,
        thumb_256_path: Some(shared_thumb.to_string()),
        thumb_1024_path: Some(shared_thumb.to_string()),
        ..Default::default()
    };
    let catalog = LibraryCatalog {
        library_id: uv_core::LibraryId::new("lib-1"),
        name: "SharedThumbs".into(),
        roots: vec![root_a.clone(), root_b.clone()],
        paused: true,
        next_asset_id: 3,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets: vec![
            make_asset(1, root_a.join("one.png"), "one.png"),
            make_asset(2, root_b.join("two.png"), "two.png"),
        ],
        detached_assets: Vec::new(),
        tags: std::collections::HashMap::new(),
        people: std::collections::HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    };
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string_pretty(&catalog).expect("serialize catalog"),
    )
    .expect("write catalog");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");
    assert_eq!(service.snapshot().assets.len(), 2);

    service
        .send(AppCommand::RemoveRoot {
            library: lib_id,
            path: root_a,
            remove_assets: true,
        })
        .expect("remove root a");

    std::thread::sleep(Duration::from_millis(300));
    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 1);
    assert!(snap.assets[0].path.starts_with(&root_b));
    assert!(
        cache_dir.join(shared_thumb).is_file(),
        "thumbnail referenced by another asset must survive"
    );
}

#[test]
fn test_purge_unused_index_cache_removes_detached_and_orphans() {
    let ws = TempWorkspace::new("purge_cache");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    write_sample_png(&photos_dir.join("item1.png"), 100, 110, 120);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "TestPurgeCache".into(),
        })
        .expect("create");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("add root");

    let _ = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(100));
    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 1);
    let cache_dir = snap.cache_dir.clone().expect("cache_dir");
    let thumb = snap.assets[0].thumb_256_path.clone().unwrap();
    let thumb_file = cache_dir.join(&thumb);
    assert!(thumb_file.exists(), "Thumbnail file exists");

    // Remove root: asset moves to detached_assets, cache is now unused
    service
        .send(AppCommand::RemoveRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
            remove_assets: false,
        })
        .expect("remove root");

    std::thread::sleep(Duration::from_millis(200));
    let snap_detached = service.snapshot();
    assert_eq!(snap_detached.assets.len(), 0);
    assert_eq!(snap_detached.detached_asset_count, 1);
    assert!(snap_detached.unused_cache_bytes > 0);
    assert!(
        thumb_file.exists(),
        "Thumbnail file still preserved before purge"
    );

    // Purge unused index cache
    service
        .send(AppCommand::PurgeUnusedIndexCache {
            library: lib_id.clone(),
        })
        .expect("purge unused cache");

    std::thread::sleep(Duration::from_millis(200));
    let snap_purged = service.snapshot();
    assert_eq!(
        snap_purged.detached_asset_count, 0,
        "Detached assets cleared after purge"
    );
    assert_eq!(
        snap_purged.unused_cache_bytes, 0,
        "Unused cache bytes zeroed after purge"
    );
    assert!(
        !thumb_file.exists(),
        "Orphan thumbnail file deleted on disk after purge"
    );

    service.shutdown().expect("clean shutdown");
}

#[test]
fn test_automatic_watcher_triggers_indexing_on_new_media() {
    let ws = TempWorkspace::new("watcher_auto");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "TestWatcherAuto".into(),
        })
        .expect("create");
    let open_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = open_evs
        .iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library.clone()),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("add root");

    // Allow watcher to register
    std::thread::sleep(Duration::from_millis(500));

    // Write a new image file into the watched folder
    write_sample_png(&photos_dir.join("watched_photo.png"), 200, 100, 50);

    // Wait for the watcher to detect and trigger scan progress
    let _ = collect_events_until(&service, Duration::from_secs(10), |evs| {
        evs.iter().any(|e| {
            matches!(
                e,
                AppEvent::ScanProgress {
                    done: 1,
                    total: 1,
                    ..
                }
            )
        })
    });

    std::thread::sleep(Duration::from_millis(200));
    let snap = service.snapshot();
    assert_eq!(
        snap.assets.len(),
        1,
        "File created in watched folder must be automatically indexed without manual ScanNow"
    );
    assert!(
        snap.assets[0]
            .path
            .to_string_lossy()
            .contains("watched_photo")
    );

    service.shutdown().expect("clean shutdown");
}
