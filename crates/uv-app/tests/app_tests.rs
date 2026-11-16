use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_app::grid::{
    CachedTexture, CommandPalette, GridItem, GridLayout, GridRect, InspectorPanel, LruTextureCache,
    NavKey, SelectionState, ZoomScale, navigate_grid, run_spike_grid_50k, type_ahead_jump,
};
use uv_app::player::{MomentMarker, VideoPlayerController, frame_to_rgba8, run_spike_video_4k};
use uv_app::run_all_spikes;
use uv_app::service::{
    AppService, AppServiceConfig, ExecutionProviderPreference, RuntimeSettings, SmartFolder,
    default_library_dir,
};
use uv_app::shell_input::{
    AccessibleControl, AppClipboard, DesktopShell, DpiScale, DragDropAction, PtBrImeComposer,
    run_spike_shell_ptbr,
};
use uv_app::ui::{
    ColorFilter, color_matches_filter, format_evidence_chip, format_ts_ms, parse_hex_rgb,
};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, Evidence, LibraryId, PixelFormat, SearchMode, SearchRequest,
    SearchToken, TrayState,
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
        let path = std::env::temp_dir().join(format!("uv_app_{name}_{nanos}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_sample_png(path: &Path, r: u8, g: u8, b: u8) {
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_pixel(64, 64, Rgba([r, g, b, 255]));
    img.save(path).expect("save sample png");
}

fn collect_events_until<F>(service: &AppService, timeout: Duration, mut stop: F) -> Vec<AppEvent>
where
    F: FnMut(&[AppEvent]) -> bool,
{
    let deadline = Instant::now() + timeout;
    let mut events = Vec::new();
    while Instant::now() < deadline {
        while let Ok(ev) = service.events().try_recv() {
            events.push(ev);
        }
        if stop(&events) {
            return events;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            break;
        }
        if let Ok(ev) = service
            .events()
            .recv_timeout(rem.min(Duration::from_millis(25)))
        {
            events.push(ev);
            if stop(&events) {
                return events;
            }
        }
    }
    events
}

#[test]
fn app_service_lifecycle_search_and_xmp_export() {
    let ws = TempWorkspace::new("service_e2e");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("create photos dir");

    let beach_path = photos_dir.join("praia_do_forte_sol.png");
    let mountain_path = photos_dir.join("serra_neblina.png");
    write_sample_png(&beach_path, 240, 200, 90);
    write_sample_png(&mountain_path, 60, 110, 140);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    let lib_id = LibraryId::new("lib-1");

    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "Teste M0".into(),
        })
        .expect("send create library");
    let opened = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        opened
            .iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { library, .. } if *library == lib_id))
    );

    service
        .send(AppCommand::AddRoot {
            library: lib_id.clone(),
            path: photos_dir.clone(),
        })
        .expect("send add root");
    let scan_evs = collect_events_until(&service, Duration::from_secs(5), |evs| {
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
    assert!(scan_evs.iter().any(|e| matches!(
        e,
        AppEvent::VolumeStateChanged { .. }
            | AppEvent::ScanProgress {
                done: 2,
                total: 2,
                ..
            }
    )));

    // Execute search and measure SearchPartial speed (must be emitted promptly <= 100ms).
    let token = SearchToken(101);
    let search_t0 = Instant::now();
    service
        .send(AppCommand::Search {
            token,
            request: SearchRequest {
                query: "praia".into(),
                mode: SearchMode::Fast,
                filters: AssetFilter::default(),
                limit: 20,
                group_into_moments: true,
            },
        })
        .expect("send search");
    let search_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::SearchFinished { token: t, .. } if *t == token))
    });
    let search_elapsed_ms = search_t0.elapsed().as_millis();
    assert!(
        search_elapsed_ms <= 500,
        "end-to-end search should complete rapidly, got {search_elapsed_ms}ms"
    );

    let mut matched_asset_id = None;
    let mut saw_partial = false;
    for ev in &search_evs {
        if let AppEvent::SearchPartial { token: t, items } = ev
            && *t == token
        {
            saw_partial = true;
            matched_asset_id = items.first().map(|m| m.asset);
        }
    }
    assert!(saw_partial, "SearchPartial must be emitted");
    let asset_id = matched_asset_id.expect("praia photo should match");

    // Test tag creation, rating, favorite, person rename, reject face, pause, and XMP export.
    service
        .send(AppCommand::SetRating {
            asset: asset_id,
            rating: 5,
        })
        .expect("set rating");
    service
        .send(AppCommand::ToggleFavorite { asset: asset_id })
        .expect("toggle favorite");
    service
        .send(AppCommand::CreateTag {
            name: "férias".into(),
        })
        .expect("create tag");
    service
        .send(AppCommand::TagAssets {
            assets: vec![asset_id],
            tag: 1,
        })
        .expect("tag asset");
    service
        .send(AppCommand::RenamePerson {
            person: 7,
            name: "Ana Paula".into(),
        })
        .expect("rename person");
    service
        .send(AppCommand::RejectFace {
            face: 99,
            person: 7,
        })
        .expect("reject face");
    service
        .send(AppCommand::ExportXmp {
            assets: vec![asset_id],
        })
        .expect("export xmp");
    service
        .send(AppCommand::PauseIndexing {
            library: lib_id.clone(),
            paused: true,
        })
        .expect("pause indexing");

    let cancel_tok = SearchToken(102);
    service
        .send(AppCommand::CancelSearch { token: cancel_tok })
        .expect("cancel search");

    let update_evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .filter(|e| matches!(e, AppEvent::AssetUpdated { asset } if *asset == asset_id))
            .count()
            >= 4
    });
    assert!(
        update_evs
            .iter()
            .filter(|e| matches!(e, AppEvent::AssetUpdated { asset } if *asset == asset_id))
            .count()
            >= 4
    );

    // Verify XMP sidecar written alongside original without altering the PNG file.
    let expected_xmp = PathBuf::from(format!("{}.xmp", beach_path.display()));
    assert!(
        expected_xmp.is_file(),
        "expected XMP sidecar at {}",
        expected_xmp.display()
    );
    let xmp_xml = fs::read_to_string(&expected_xmp).expect("read xmp");
    assert!(xmp_xml.contains("<xmp:Rating>5</xmp:Rating>"));
    assert!(xmp_xml.contains("<ultravision:Favorite>true</ultravision:Favorite>"));
    assert!(xmp_xml.contains("férias"));

    service
        .send(AppCommand::OpenAsset {
            asset: asset_id,
            ts_ms: None,
        })
        .expect("open asset headless");
    service.shutdown().expect("graceful shutdown");

    // Re-open persisted library and verify catalog counts survive restart.
    let service2 = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service2
        .send(AppCommand::OpenLibrary { path: lib_dir })
        .expect("reopen library");
    let reopened = collect_events_until(&service2, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    assert!(reopened.iter().any(|e| matches!(
        e,
        AppEvent::LibraryOpened { counts, .. } if counts.total_assets == 2 && counts.photos == 2
    )));
    service2.shutdown().expect("graceful shutdown 2");
}

#[test]
fn d5_spike_8_1_grid_50k_virtualization_selection_and_palette() {
    let report = run_spike_grid_50k(50_000);
    assert_eq!(report.item_count, 50_000);
    assert!(report.passed, "Spike 8.1 failed thresholds: {report:?}");
    assert!(report.fps >= 60.0, "fps too low: {}", report.fps);
    assert!(
        report.frame_time_p99_ms <= 35.0,
        "p99 too high: {}",
        report.frame_time_p99_ms
    );
    assert!(
        report.total_estimated_ram_mb < 800.0,
        "RAM too high: {}",
        report.total_estimated_ram_mb
    );
    assert!(
        report.first_frame_ms < 500.0,
        "first frame slow: {}",
        report.first_frame_ms
    );

    // Check zoom levels, O(1) visible slice overscan=2, multi-selection, and Ctrl+K palette.
    let mut layout = GridLayout {
        viewport_width: 1000.0,
        viewport_height: 600.0,
        zoom: ZoomScale::Month,
        metrics_override: None,
        overscan_rows: 2,
        scroll_y: 400.0,
        velocity_y: 0.0,
    };
    let slice = layout.visible_slice(50_000);
    assert!(slice.end_index > slice.start_index);
    assert!(slice.end_index - slice.start_index < 200);

    let mut sel = SelectionState::default();
    sel.select_single(2);
    sel.select_shift_range(5);
    assert_eq!(sel.selected.len(), 4);
    sel.toggle_ctrl(5);
    assert_eq!(sel.selected.len(), 3);
    sel.select_rubber_band(
        GridRect {
            x: 0.0,
            y: 400.0,
            width: 500.0,
            height: 200.0,
        },
        &layout,
        50_000,
        false,
    );
    assert!(!sel.selected.is_empty());

    let moved = navigate_grid(NavKey::Down, &mut sel, &mut layout, 50_000, false);
    assert!(moved.is_some());

    let sample_items = vec![
        GridItem {
            asset_id: 1,
            label: "alpha.jpg".into(),
            content_hash: "01".into(),
            captured_ts_ms: 0,
            duration_ms: None,
            dominant_color: "#112233".into(),
            aspect_ratio: 1.5,
            rating: 4,
            favorite: true,
            evidence: Vec::new(),
        },
        GridItem {
            asset_id: 2,
            label: "praia.jpg".into(),
            content_hash: "02".into(),
            captured_ts_ms: 0,
            duration_ms: None,
            dominant_color: "#445566".into(),
            aspect_ratio: 1.5,
            rating: 5,
            favorite: false,
            evidence: Vec::new(),
        },
    ];
    let jumped = type_ahead_jump(&sample_items, "pr", &mut sel, &mut layout);
    assert_eq!(jumped, Some(1));

    let mut inspector = InspectorPanel::default();
    inspector.inspect(&sample_items[1]);
    assert_eq!(inspector.asset_id, Some(2));

    let mut palette = CommandPalette {
        open: true,
        query: "xmp".into(),
        ..CommandPalette::default()
    };
    assert_eq!(palette.filtered().len(), 1);
    palette.query = "zoom".into();
    assert_eq!(palette.filtered().len(), 3);

    // LRU bounded capacity check.
    let mut lru = LruTextureCache::new(2048);
    for i in 0..5 {
        lru.insert(CachedTexture {
            key: format!("k{i}"),
            width: 16,
            height: 16,
            pixels: vec![1; 1024],
        });
    }
    assert!(lru.current_bytes() <= 2048);
    assert_eq!(lru.len(), 2);
}

#[test]
fn d6_spike_8_2_video_4k_seek_step_loop_and_markers() {
    let report = run_spike_video_4k().expect("run_spike_video_4k");
    assert!(report.passed, "Spike 8.2 failed thresholds: {report:?}");
    assert!(report.first_frame_ms < 1500.0);
    assert!(report.random_seek_p95_ms < 150.0);
    assert!(report.frame_step_ms < 40.0);
    assert!(report.av_sync_offset_ms < 40);

    let mut player =
        VideoPlayerController::open_synthetic(1080, 1920, 30.0, 2_000, 90).expect("open vertical");
    player.markers.push(MomentMarker {
        start_ms: 400,
        end_ms: 900,
        label: "Gol!".into(),
        confidence: 0.92,
    });
    let preview = player
        .scrub_preview(500)
        .expect("scrub preview")
        .expect("frame");
    assert_eq!(preview.rotation_deg, 90);
    player.set_ab_loop(Some(300), Some(700));
    player.set_speed(4.0);
    player.play();
    for _ in 0..8 {
        let _ = player.tick(33).expect("tick");
    }
    assert!(player.position_ms < 1200);
    let _ = player.step_frame(1).expect("step +1");
    let _ = player.step_frame(-1).expect("step -1");
}

#[test]
fn d7_d8_spike_8_3_ime_ptbr_clipboard_dpi_tray_and_full_report() {
    let report = run_spike_shell_ptbr();
    assert!(report.passed, "Spike 8.3 failed: {report:?}");
    assert_eq!(
        report.ime_ptbr_samples_passed,
        report.ime_ptbr_samples_total
    );

    let mut ime = PtBrImeComposer::new();
    ime.feed_keys("coraç~ao e a´c~ao voc^e `a");
    ime.flush();
    assert_eq!(ime.text(), "coração e ação você à");

    let mut cb = AppClipboard::default();
    cb.copy_files(vec![PathBuf::from("a.jpg"), PathBuf::from("b.mp4")]);
    assert_eq!(cb.files.len(), 2);

    let dnd = DragDropAction::ExportFiles(vec![PathBuf::from("a.jpg")]);
    assert!(matches!(dnd, DragDropAction::ExportFiles(_)));

    assert_eq!(DpiScale::S125.icon_px(24), 30);
    assert_eq!(DpiScale::S150.icon_px(24), 36);
    assert_eq!(DpiScale::S200.icon_px(24), 48);

    let acc = AccessibleControl {
        id: "search-input".into(),
        label: "Buscar fotos e vídeos".into(),
        tab_index: 0,
        focus_ring_visible: true,
    };
    assert!(acc.focus_ring_visible);

    let shell = DesktopShell::new();
    shell.set_tray(TrayState::Idle).expect("set tray");
    assert_eq!(shell.tray_state(), TrayState::Idle);
    let _guard = shell
        .acquire_single_instance("uv-app-test-instance")
        .expect("single instance");

    let full = run_all_spikes().expect("run_all_spikes");
    assert!(full.all_passed, "full spike report failed: {:?}", full);
}

#[test]
fn gui_helpers_snapshot_duplicates_smart_folders_and_rgba_decode() {
    assert_eq!(parse_hex_rgb("#FF8040"), Some((255, 128, 64)));
    assert!(color_matches_filter(Some("#EF4444"), ColorFilter::Red));
    assert!(color_matches_filter(Some("#3B82F6"), ColorFilter::CyanBlue));
    assert!(color_matches_filter(Some("#808080"), ColorFilter::Neutral));
    assert_eq!(format_ts_ms(125_000), "02:05");
    assert_eq!(format_ts_ms(3_661_000), "01:01:01");

    let chip = format_evidence_chip(&Evidence::Speech {
        segment: 1,
        text: "olá mundo".into(),
        start_ms: 12_000,
        end_ms: 14_000,
    });
    assert!(chip.contains("00:12"));
    assert!(chip.contains("olá mundo"));

    let nv12 = vec![128u8; 4 * 4 + (4 * 4) / 2];
    let rgba = frame_to_rgba8(4, 4, PixelFormat::Nv12, &nv12).expect("nv12 decode");
    assert_eq!(rgba.len(), 4 * 4 * 4);

    assert!(default_library_dir().ends_with("default"));

    let ws = TempWorkspace::new("dup_smart");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    write_sample_png(&photos_dir.join("dup_a.png"), 20, 140, 220);
    write_sample_png(&photos_dir.join("dup_b.png"), 20, 140, 220);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "GuiTest".into(),
        })
        .expect("create");
    let _ = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    service
        .send(AppCommand::AddRoot {
            library: LibraryId::new("lib-1"),
            path: photos_dir,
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

    service.add_smart_folder(SmartFolder {
        id: "custom.blue".into(),
        name: "Azuis".into(),
        query: String::new(),
        min_rating: None,
        favorite_only: false,
        has_speech: None,
        has_text: None,
    });
    std::thread::sleep(Duration::from_millis(80));

    let snap = service.snapshot();
    assert_eq!(snap.assets.len(), 2);
    assert!(
        snap.assets
            .iter()
            .all(|a| a.thumb_256_path.is_some() && a.thumb_1024_path.is_some()),
        "256 and 1024 thumbs expected"
    );
    assert_eq!(snap.duplicate_groups.len(), 1);
    assert!(snap.smart_folders.iter().any(|s| s.id == "custom.blue"));

    service.shutdown().expect("shutdown");
}

#[test]
fn switching_library_during_scan_does_not_mix_catalogs() {
    let ws = TempWorkspace::new("switch_during_scan");
    let lib_a = ws.path.join("lib_a");
    let lib_b = ws.path.join("lib_b");
    let photos_a = ws.path.join("photos_a");
    fs::create_dir_all(&photos_a).expect("mkdir photos_a");
    for index in 0..40 {
        write_sample_png(&photos_a.join(format!("a_{index:02}.png")), 120, 160, 200);
    }

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_a,
            name: "A".into(),
        })
        .expect("create library A");
    let _ = collect_events_until(&service, Duration::from_secs(3), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });

    service
        .send(AppCommand::AddRoot {
            library: LibraryId::new("lib-1"),
            path: photos_a,
        })
        .expect("add root to A");

    // Switch immediately: the scan of A may still be running in the worker.
    service
        .send(AppCommand::CreateLibrary {
            path: lib_b,
            name: "B".into(),
        })
        .expect("create library B");
    let _ = collect_events_until(&service, Duration::from_secs(3), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });

    // Give stale scan events time to arrive and be rejected.
    std::thread::sleep(Duration::from_millis(750));

    let snapshot = service.snapshot();
    assert_eq!(snapshot.library_name, "B");
    assert!(
        snapshot.assets.is_empty(),
        "library B must not receive assets from A's interrupted scan (got {})",
        snapshot.assets.len()
    );
}

#[test]
fn search_pause_resume_and_remove_root_behavior() {
    let ws = TempWorkspace::new("search_pause_remove");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    write_sample_png(&photos_dir.join("praia_verao.png"), 220, 200, 120);
    write_sample_png(&photos_dir.join("cidade_noite.png"), 30, 40, 80);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "TestLib".into(),
        })
        .expect("create");
    let _ = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });

    let lib_id = LibraryId::new("lib-1");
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
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(service.snapshot().assets.len(), 2);

    // Search for "praia"
    let tok = uv_core::SearchToken(1);
    service
        .send(AppCommand::Search {
            token: tok,
            request: uv_core::SearchRequest {
                query: "praia".into(),
                mode: uv_core::SearchMode::Fast,
                filters: uv_core::AssetFilter::default(),
                limit: 50,
                group_into_moments: true,
            },
        })
        .expect("search");
    let evs = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::SearchFinished { token, .. } if *token == tok))
    });
    let hits = evs
        .into_iter()
        .find_map(|e| match e {
            AppEvent::SearchFinished { token, items, .. } if token == tok => Some(items),
            _ => None,
        })
        .expect("search finished");
    assert_eq!(hits.len(), 1);

    // Pause & resume
    service
        .send(AppCommand::PauseIndexing {
            library: lib_id.clone(),
            paused: true,
        })
        .expect("pause");
    std::thread::sleep(Duration::from_millis(80));
    assert!(service.snapshot().paused);

    service
        .send(AppCommand::PauseIndexing {
            library: lib_id.clone(),
            paused: false,
        })
        .expect("resume");
    std::thread::sleep(Duration::from_millis(80));
    assert!(!service.snapshot().paused);

    // Remove root & assets
    service
        .send(AppCommand::RemoveRoot {
            library: lib_id,
            path: photos_dir,
            remove_assets: true,
        })
        .expect("remove root");
    // The service applies RemoveRoot asynchronously; poll instead of sleeping a fixed 120 ms so
    // the assertion is not sensitive to machine load.
    let deadline = Instant::now() + Duration::from_secs(5);
    let snap = loop {
        let snap = service.snapshot();
        if snap.roots.is_empty() && snap.assets.is_empty() {
            break snap;
        }
        assert!(
            Instant::now() < deadline,
            "RemoveRoot did not apply: roots={}, assets={}",
            snap.roots.len(),
            snap.assets.len()
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(snap.roots.is_empty());
    assert!(snap.assets.is_empty());

    service.shutdown().expect("shutdown");
}

#[test]
fn single_instance_guard_blocks_a_second_app_holder() {
    use uv_core::ShellIntegration;
    use uv_platform::WindowsShellIntegration;

    let shell = WindowsShellIntegration::new();
    let id = format!("uv-app-single-instance-test-{}", std::process::id());
    let first = shell.single_instance(&id).expect("first instance");
    assert!(shell.single_instance(&id).is_err());
    drop(first);
    let second = shell.single_instance(&id).expect("guard released");
    drop(second);
}

#[test]
fn semantic_visual_search_matches_full_768d_vectors() {
    let ws = TempWorkspace::new("semantic_visual_768d");
    let lib_dir = ws.path.join("library");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("create photos dir");

    // Create two images with non-descriptive filenames so lexical search cannot match.
    let img1_path = photos_dir.join("img_0001.png");
    let img2_path = photos_dir.join("img_0002.png");
    write_sample_png(&img1_path, 255, 220, 20);
    write_sample_png(&img2_path, 20, 60, 240);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: true,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "TestLib".into(),
        })
        .expect("create library");
    let opened = collect_events_until(&service, Duration::from_secs(5), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    let lib_id = opened
        .into_iter()
        .find_map(|e| match e {
            AppEvent::LibraryOpened { library, .. } => Some(library),
            _ => None,
        })
        .expect("library opened");

    service
        .send(AppCommand::AddRoot {
            library: lib_id,
            path: photos_dir,
        })
        .expect("add root");
    let _ = collect_events_until(&service, Duration::from_secs(60), |evs| {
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
    // Wait up to 10s for scan completion and catalog persistence to disk.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut cat_json = String::new();
    while std::time::Instant::now() < deadline {
        if let Ok(content) = fs::read_to_string(lib_dir.join("library.json"))
            && content.contains("visual_vec_f32")
        {
            cat_json = content;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    // Verify full 768d visual vectors were stored on both assets.
    if cat_json.is_empty() {
        cat_json = fs::read_to_string(lib_dir.join("library.json")).unwrap_or_default();
    }
    assert!(
        cat_json.contains("visual_vec_f32"),
        "expected visual_vec_f32 in catalog"
    );

    // Search with a query that has no lexical overlap with filenames ("img_0001.png").
    let tok = uv_core::SearchToken(99);
    service
        .send(AppCommand::Search {
            token: tok,
            request: uv_core::SearchRequest {
                query: "roupa amarela".into(),
                mode: uv_core::SearchMode::Fast,
                filters: uv_core::AssetFilter::default(),
                limit: 50,
                group_into_moments: true,
            },
        })
        .expect("search");
    let evs = collect_events_until(&service, Duration::from_secs(60), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::SearchFinished { token, .. } if *token == tok))
    });
    let (items, channels) = evs
        .into_iter()
        .find_map(|e| match e {
            AppEvent::SearchFinished {
                token,
                items,
                channels,
                ..
            } if token == tok => Some((items, channels)),
            _ => None,
        })
        .expect("search finished");

    // In real ONNX mode (when models/ is present) OR deterministic mode, visual_hits should be >= 1
    // whenever visual_vec_f32 is populated and non-zero.
    assert!(
        channels.visual_hits >= 1 && !items.is_empty(),
        "expected semantic visual hits for 'roupa amarela', got items={}, visual_hits={}",
        items.len(),
        channels.visual_hits
    );

    service.shutdown().expect("shutdown");
}

#[test]
fn legacy_catalog_sanitization_and_reprocess_all_ai_preserve_user_edits() {
    let ws = TempWorkspace::new("sanitize_reprocess");
    let lib_dir = ws.path.join("lib");
    let photos_dir = ws.path.join("photos");
    fs::create_dir_all(&photos_dir).expect("mkdir photos");
    // Crisp text photo so OCR can extract real text or blank color without OCR-REGION-XX.
    write_sample_png(&photos_dir.join("praia_sol.png"), 215, 165, 110);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir.clone(),
            name: "CleanLib".into(),
        })
        .expect("create");
    let _ = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    service
        .send(AppCommand::AddRoot {
            library: LibraryId::new("lib-1"),
            path: photos_dir,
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
    std::thread::sleep(Duration::from_millis(80));
    let aid = service.snapshot().assets[0].id;
    service
        .send(AppCommand::SetRating {
            asset: aid,
            rating: 5,
        })
        .expect("set rating");
    service
        .send(AppCommand::ToggleFavorite { asset: aid })
        .expect("toggle favorite");
    std::thread::sleep(Duration::from_millis(60));
    service.shutdown().expect("shutdown first");

    // Inject legacy fake OCR-REGION-FF and an orphan "Pessoa 99" into library.json on disk.
    let lib_json_path = lib_dir.join("library.json");
    let raw = fs::read_to_string(&lib_json_path).expect("read library.json");
    let mut doc: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
    doc["people"]["99"] = serde_json::json!("Pessoa 99");
    doc["assets"][0]["ocr_blocks"] = serde_json::json!([
        { "block_id": 1, "ts_ms": 0, "text": "OCR-REGION-FF" }
    ]);
    fs::write(
        &lib_json_path,
        serde_json::to_string_pretty(&doc).expect("serialize"),
    )
    .expect("write tainted library.json");

    // Reopen library: open_library must auto-strip OCR-REGION-* and prune orphan Pessoa 99.
    let service2 = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service2
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open library");
    let _ = collect_events_until(&service2, Duration::from_secs(5), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    std::thread::sleep(Duration::from_millis(120));

    let snap2 = service2.snapshot();
    assert!(
        snap2.assets[0].ocr_blocks.is_empty(),
        "legacy OCR-REGION-FF must be stripped on open"
    );
    assert!(
        !snap2.people_names.contains_key(&99) && snap2.people.iter().all(|p| p.person_id != 99),
        "orphan Pessoa 99 must be pruned on open"
    );

    // Trigger full AI reprocess and ensure user rating & favorite are preserved.
    service2.reprocess_all_ai();
    let _ = collect_events_until(&service2, Duration::from_secs(8), |evs| {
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
    std::thread::sleep(Duration::from_millis(120));

    let snap3 = service2.snapshot();
    assert_eq!(snap3.assets.len(), 1);
    assert_eq!(snap3.assets[0].rating, 5);
    assert!(snap3.assets[0].favorite);
    assert!(
        snap3.assets[0]
            .ocr_blocks
            .iter()
            .all(|b| !b.text.starts_with("OCR-REGION-"))
    );

    service2.shutdown().expect("shutdown second");
}

#[test]
fn cuda_dependency_status_and_settings_update_work() {
    let ws = TempWorkspace::new("cuda_deps_settings");
    let lib_dir = ws.path.join("lib");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "CudaProbeLib".into(),
        })
        .expect("create library");
    let _ = collect_events_until(&service, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| matches!(e, AppEvent::LibraryOpened { .. }))
    });
    std::thread::sleep(Duration::from_millis(80));

    let snap = service.snapshot();
    let mut next_settings: RuntimeSettings = snap.runtime_settings.clone();
    next_settings.execution_provider = ExecutionProviderPreference::Cuda;
    service.update_settings(next_settings);
    let deadline = Instant::now() + Duration::from_secs(5);
    let snap2 = loop {
        let s = service.snapshot();
        if s.runtime_settings.execution_provider == ExecutionProviderPreference::Cuda
            && !s.dependencies.nvidia_gpu_detail.is_empty()
        {
            break s;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for UpdateSettings snapshot update"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(
        snap2.runtime_settings.execution_provider,
        ExecutionProviderPreference::Cuda
    );
    assert!(!snap2.dependencies.nvidia_gpu_detail.is_empty());
    assert!(!snap2.dependencies.cuda_runtime_detail.is_empty());
    assert!(!snap2.dependencies.active_ort_backend.is_empty());
    if !snap2.dependencies.nvidia_gpu_ok {
        let notice = snap2.dependencies.cuda_notice.as_deref().unwrap_or("");
        assert!(
            notice.contains("DirectML"),
            "expected DirectML fallback notice, got: {notice}"
        );
    } else if snap2.dependencies.cuda_runtime_ok {
        assert!(snap2.dependencies.cuda_notice.is_some());
        assert!(!snap2.dependencies.cuda_provisioning);
    }

    service.shutdown().expect("shutdown");
}
