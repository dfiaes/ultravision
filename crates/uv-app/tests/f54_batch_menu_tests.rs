//! F5.4 service coverage: the batch bar and the context menu dispatch real commands, and the
//! service applies them to **every** selected id. The UI-side command mapping is unit tested in
//! `ui::tests`; this file proves the commands actually persist.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_app::service::{AppService, AppServiceConfig};
use uv_core::{AppCommand, AppEvent, LibraryId, SearchToken};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv_f54_{name}_{nanos}"));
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
        }
    }
    events
}

fn wait_for_library(service: &AppService) {
    let events = collect_events_until(service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "library must open: {events:?}"
    );
}

fn wait_for_scan(service: &AppService, total: u64) {
    let events = collect_events_until(service, Duration::from_secs(15), |events| {
        events.iter().any(|event| {
            matches!(
                event,
                AppEvent::ScanProgress {
                    done,
                    total: scan_total,
                    ..
                } if *done == total && *scan_total == total
            )
        })
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::ScanProgress {
                done,
                total: scan_total,
                ..
            } if *done == total && *scan_total == total
        )),
        "scan of {total} files must finish: {events:?}"
    );
    // The actor publishes the final snapshot right after the progress event.
    std::thread::sleep(Duration::from_millis(120));
}

fn wait_for_updates(service: &AppService, expected: usize) {
    let _ = collect_events_until(service, Duration::from_secs(5), |events| {
        events
            .iter()
            .filter(|event| matches!(event, AppEvent::AssetUpdated { .. }))
            .count()
            >= expected
    });
    std::thread::sleep(Duration::from_millis(60));
}

fn asset_by_id(service: &AppService, id: i64) -> uv_app::service::CatalogAsset {
    service
        .snapshot()
        .assets
        .into_iter()
        .find(|asset| asset.id == id)
        .unwrap_or_else(|| panic!("asset {id} must be in the catalog"))
}

#[test]
fn batch_commands_apply_to_all_ids_and_untag_removes_only_the_target() {
    let ws = TempWorkspace::new("batch");
    let lib_dir = ws.path.join("lib");
    let photos = ws.path.join("photos");
    fs::create_dir_all(&photos).expect("mkdir photos");
    write_sample_png(&photos.join("a.png"), 210, 120, 60);
    write_sample_png(&photos.join("b.png"), 60, 120, 210);

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "F54".into(),
        })
        .expect("create library");
    wait_for_library(&service);
    service
        .send(AppCommand::AddRoot {
            library: LibraryId::new("lib-1"),
            path: photos.clone(),
        })
        .expect("add root");
    wait_for_scan(&service, 2);

    let ids: Vec<i64> = service
        .snapshot()
        .assets
        .iter()
        .take(2)
        .map(|asset| asset.id)
        .collect();
    assert_eq!(ids.len(), 2, "two assets must be indexed");

    // Rating: both ids, one command.
    service
        .send(AppCommand::SetRatingMany {
            assets: ids.clone(),
            rating: 4,
        })
        .expect("batch rating");
    wait_for_updates(&service, 2);
    for id in &ids {
        assert_eq!(asset_by_id(&service, *id).rating, 4, "asset {id}");
    }

    // Favorite: explicit state is idempotent, which is what the undo path needs.
    service
        .send(AppCommand::SetFavoriteMany {
            assets: ids.clone(),
            favorite: true,
        })
        .expect("batch favorite");
    wait_for_updates(&service, 2);
    for id in &ids {
        assert!(asset_by_id(&service, *id).favorite, "asset {id}");
    }
    service
        .send(AppCommand::SetFavoriteMany {
            assets: ids.clone(),
            favorite: false,
        })
        .expect("undo favorite");
    wait_for_updates(&service, 2);
    for id in &ids {
        assert!(!asset_by_id(&service, *id).favorite, "asset {id}");
    }

    // Tags: add to both, then remove from only one (the tag undo path).
    service
        .send(AppCommand::CreateTag {
            name: "viagem".into(),
        })
        .expect("create tag");
    std::thread::sleep(Duration::from_millis(120));
    let tag = service
        .snapshot()
        .tags
        .iter()
        .find(|(_, name)| name.as_str() == "viagem")
        .map(|(id, _)| *id)
        .expect("tag id");
    service
        .send(AppCommand::TagAssets {
            assets: ids.clone(),
            tag,
        })
        .expect("batch tag");
    wait_for_updates(&service, 2);
    for id in &ids {
        assert!(
            asset_by_id(&service, *id).tags.contains(&tag),
            "asset {id} must carry the tag"
        );
    }
    service
        .send(AppCommand::UntagAssets {
            assets: vec![ids[0]],
            tag,
        })
        .expect("untag one");
    wait_for_updates(&service, 1);
    assert!(!asset_by_id(&service, ids[0]).tags.contains(&tag));
    assert!(asset_by_id(&service, ids[1]).tags.contains(&tag));

    // Remove from catalog: the file stays on disk, the entry becomes detached.
    service
        .send(AppCommand::RemoveAssets {
            assets: vec![ids[1]],
        })
        .expect("remove from catalog");
    wait_for_updates(&service, 1);
    let snapshot = service.snapshot();
    assert!(
        !snapshot.assets.iter().any(|asset| asset.id == ids[1]),
        "removed asset must leave the visible catalog"
    );
    assert!(
        snapshot.detached_asset_count >= 1,
        "removed asset must be detached, not deleted: {snapshot:?}"
    );
    assert!(
        photos.join("b.png").is_file(),
        "the original file must never be deleted"
    );

    // "Buscar similares" must terminate even without visual vectors.
    service
        .send(AppCommand::SearchSimilar {
            asset: ids[0],
            token: SearchToken(77),
            limit: 10,
        })
        .expect("similar search");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchFinished { token, .. } if *token == SearchToken(77)))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchFinished { token, .. } if *token == SearchToken(77))),
        "similar search must finish: {events:?}"
    );

    service.shutdown().expect("shutdown");
}
