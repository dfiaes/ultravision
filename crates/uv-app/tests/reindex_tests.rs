//! F3.10: batch quality reindex of the AI artifacts of a DB library.
//!
//! The tests drive the real `AppService` + real `uv-ingest` orchestrator against a temporary
//! `library.db`, with tiny generated PNGs (no fixtures, no network, no model weights: the headless
//! profile uses the deterministic fallback).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_app::service::{AppService, AppServiceConfig, CatalogDbStore, LibraryCatalog};
use uv_core::{AppCommand, AppEvent, AssetId, LibraryId, VectorIndex};
use uv_db::AssetRepo;
use uv_index::SqliteVecIndex;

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
            "uv_reindex_{name}_{}_{}",
            std::process::id(),
            nanos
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

/// Writes a small, deterministic, non-uniform RGBA PNG so hashing/thumbnails have real content.
fn write_png(path: &Path, seed: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ((seed.wrapping_mul(37) + x * 7) & 0xff) as u8;
        let g = ((seed.wrapping_mul(73) + y * 11) & 0xff) as u8;
        let b = (((seed ^ (x * y)) + 29) & 0xff) as u8;
        *px = Rgba([r, g, b, 255]);
    }
    img.save(path).expect("save png");
}

fn empty_catalog(root: &Path) -> LibraryCatalog {
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Biblioteca Reindex".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: false,
        next_asset_id: 1,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets: Vec::new(),
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

fn spawn_service() -> AppService {
    AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    })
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

fn wait_until(timeout: Duration, what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if condition() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("timed out waiting for {what}");
}

fn open_library(service: &AppService, lib_dir: &Path) {
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.to_path_buf(),
        })
        .expect("send open library");
    let events = collect_events_until(service, Duration::from_secs(10), |events| {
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

fn db_counts(db_path: &Path) -> uv_core::LibraryCounts {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    AssetRepo::counts(&conn).expect("asset counts")
}

/// Creates a DB library whose root is empty and opens it (the open-time scan finds nothing).
fn open_empty_db_library(workspace: &TempWorkspace) -> (AppService, PathBuf, PathBuf) {
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    CatalogDbStore::new(lib_dir.join("library.db"))
        .expect("spawn db writer")
        .save(&empty_catalog(&root))
        .expect("save catalog to library.db");

    let service = spawn_service();
    open_library(&service, &lib_dir);
    let _ = collect_events_until(&service, Duration::from_secs(20), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    (service, root, lib_dir)
}

/// Runs `ScanNow` and waits for the queue to drain, then for the catalog reload.
fn scan(service: &AppService, db_path: &Path, expected_assets: u64) {
    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    wait_until(Duration::from_secs(60), "the scan to drain", || {
        let counts = db_counts(db_path);
        counts.total_assets == expected_assets && counts.pending_jobs == 0
    });
    let _ = collect_events_until(service, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    wait_until(Duration::from_secs(10), "the catalog reload", || {
        service.snapshot().assets.len() == expected_assets as usize
    });
}

/// Sends a quality reindex and waits for its final summary line.
fn run_reindex(
    service: &AppService,
    only_legacy: bool,
    limit: Option<usize>,
) -> uv_core::ReindexReport {
    service.drain_events();
    service
        .send(AppCommand::ReindexLibraryQuality {
            library: LibraryId::new("lib-1"),
            only_legacy,
            limit,
        })
        .expect("send reindex");
    let events = collect_events_until(service, Duration::from_secs(120), |events| {
        events.iter().any(|event| {
            matches!(
                event,
                AppEvent::ScanProgress { current: Some(text), .. }
                    if text.starts_with("Reindexação IA:")
            )
        })
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::ScanProgress { current: Some(text), .. }
                if text.starts_with("Reindexação IA:")
        )),
        "the reindex must publish a summary: {events:?}"
    );
    wait_until(Duration::from_secs(30), "the reindex report", || {
        service.snapshot().reindex_report.is_some()
    });
    service.snapshot().reindex_report.expect("reindex report")
}

/// Inserts a manual tag row through the DB and returns its id.
fn manual_tag(db_path: &Path, name: &str) -> i64 {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    uv_db::TagAlbumRepo::create_tag(&conn, name, "manual", None, uv_db::now_unix_ms())
        .expect("create manual tag")
}

fn link_manual_tag(db_path: &Path, asset_id: AssetId, tag_id: i64) {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    conn.execute(
        "INSERT OR IGNORE INTO asset_tags (asset_id, tag_id, source, confidence, created_at)
         VALUES (?1, ?2, 'manual', NULL, ?3)",
        uv_db::rusqlite::params![asset_id, tag_id, uv_db::now_unix_ms()],
    )
    .expect("link manual tag");
}

/// F3.10: an asset with a manual tag, a rating and a `legacy_unverified` artifact is reprocessed,
/// the artifact is replaced, and the user data survives.
#[test]
fn quality_reindex_replaces_legacy_artifacts_and_preserves_user_edits() {
    let workspace = TempWorkspace::new("legacy");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("praia.png"), 71);
    scan(&service, &db_path, 1);
    let asset_id = service.snapshot().assets[0].id;

    // 1. User data the reindex must never touch.
    service
        .send(AppCommand::SetRating {
            asset: asset_id,
            rating: 4,
        })
        .expect("set rating");
    wait_until(Duration::from_secs(10), "the rating to persist", || {
        service
            .snapshot()
            .assets
            .iter()
            .any(|asset| asset.id == asset_id && asset.rating == 4)
    });
    let tag_id = manual_tag(&db_path, "viagem");
    link_manual_tag(&db_path, asset_id, tag_id);

    // 2. Simulate the legacy state: the artifact is gone and the stage is unverified.
    SqliteVecIndex::open(&db_path)
        .expect("open vec index")
        .delete_asset(asset_id)
        .expect("drop the asset vectors");
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        conn.execute(
            "UPDATE asset_stage_status
             SET status = 'legacy_unverified', model_id = NULL, provider = NULL, mode = NULL
             WHERE asset_id = ?1 AND stage = 'visual_embedding'",
            uv_db::rusqlite::params![asset_id],
        )
        .expect("mark the stage legacy");
    }

    let report = run_reindex(&service, true, None);
    assert!(report.only_legacy);
    assert_eq!(report.assets_total, 1);
    assert_eq!(report.assets_selected, 1);
    assert_eq!(
        report.assets_reprocessed, 1,
        "the legacy asset must be reprocessed: {report:?}"
    );
    assert_eq!(report.assets_failed, 0, "no failure expected: {report:?}");
    assert!(!report.cancelled);
    assert!(
        !report.model_ids.is_empty(),
        "the report must name the models used: {report:?}"
    );
    let visual = report
        .stages
        .iter()
        .find(|stage| stage.stage == "visual_embedding")
        .expect("visual_embedding coverage");
    assert!(visual.done >= 1, "the stage must be done again: {report:?}");
    assert!(
        !visual.model_ids.is_empty(),
        "a done stage must name its model"
    );

    // 3. The report file exists and counts the same thing.
    let raw = fs::read_to_string(lib_dir.join("reindex-report.json")).expect("report file");
    let written: serde_json::Value = serde_json::from_str(&raw).expect("report json");
    assert_eq!(written["assets_reprocessed"].as_u64(), Some(1));
    assert_eq!(written["only_legacy"].as_bool(), Some(true));

    // 4. The artifact was replaced and the user data survived.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let (rating, favorite): (i64, i64) = conn
            .query_row(
                "SELECT rating, favorite FROM assets WHERE id = ?1",
                uv_db::rusqlite::params![asset_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("asset row");
        assert_eq!(rating, 4, "the reindex must not reset the rating");
        assert_eq!(favorite, 0);
        let (status, model_id): (String, Option<String>) = conn
            .query_row(
                "SELECT status, model_id FROM asset_stage_status
                 WHERE asset_id = ?1 AND stage = 'visual_embedding'",
                uv_db::rusqlite::params![asset_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("stage row");
        assert_eq!(status, "done", "the legacy stage must be replaced");
        assert!(
            model_id.is_some_and(|model| !model.is_empty()),
            "the replaced stage must carry provenance"
        );
        let tags: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM asset_tags WHERE asset_id = ?1 AND tag_id = ?2 AND source = 'manual'",
                uv_db::rusqlite::params![asset_id, tag_id],
                |row| row.get(0),
            )
            .expect("count manual tags");
        assert_eq!(tags, 1, "the manual tag must survive the reindex");
        let vectors = SqliteVecIndex::open(&db_path)
            .expect("open vec index")
            .stats()
            .expect("vec stats");
        assert!(
            vectors.visual_count >= 1,
            "the visual vector must be regenerated"
        );
    }

    // 5. `only_legacy` selects nothing once every stage is done/skipped.
    let second = run_reindex(&service, true, None);
    assert_eq!(
        second.assets_selected, 0,
        "a done asset must not be selected by only_legacy: {second:?}"
    );
    assert_eq!(second.assets_reprocessed, 0);

    service.shutdown().expect("shutdown");
}

/// F3.10: one broken asset must not abort the batch; the report lists the failure.
#[test]
fn a_failing_asset_does_not_abort_the_reindex_batch() {
    let workspace = TempWorkspace::new("failure");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("boa.png"), 81);
    write_png(&root.join("quebrada.png"), 82);
    scan(&service, &db_path, 2);

    // Corrupt one file in place: the row still exists, but probing/thumbnailing it fails.
    fs::write(root.join("quebrada.png"), b"not an image at all").expect("corrupt the file");

    let report = run_reindex(&service, false, None);
    assert_eq!(report.assets_total, 2);
    assert_eq!(report.assets_selected, 2);
    assert!(
        report.assets_failed >= 1,
        "the broken asset must be reported as failed: {report:?}"
    );
    assert!(
        !report.failures.is_empty(),
        "the report must carry the failure detail: {report:?}"
    );
    assert!(
        report.assets_reprocessed >= 1,
        "the healthy asset must still be reprocessed: {report:?}"
    );
    assert!(
        !report.cancelled,
        "a single failure must not cancel the batch"
    );

    let raw = fs::read_to_string(lib_dir.join("reindex-report.json")).expect("report file");
    let written: serde_json::Value = serde_json::from_str(&raw).expect("report json");
    assert!(
        written["assets_failed"].as_u64().unwrap_or(0) >= 1,
        "the written report must count the failure: {written}"
    );

    service.shutdown().expect("shutdown");
}

/// F3.10: running the reindex twice does not duplicate tags, stages, assets or job rows.
#[test]
fn reindex_is_idempotent() {
    let workspace = TempWorkspace::new("idempotent");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("unica.png"), 91);
    scan(&service, &db_path, 1);
    let asset_id = service.snapshot().assets[0].id;
    let tag_id = manual_tag(&db_path, "manual");
    link_manual_tag(&db_path, asset_id, tag_id);

    let first = run_reindex(&service, false, None);
    assert_eq!(first.assets_reprocessed, 1);
    let second = run_reindex(&service, false, None);
    assert_eq!(second.assets_reprocessed, 1);

    let conn = uv_db::open_rw(&db_path).expect("open library.db");
    let assets: i64 = conn
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .expect("count assets");
    assert_eq!(assets, 1, "a reindex must never duplicate the asset");
    let tag_rows: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM asset_tags WHERE asset_id = ?1 AND tag_id = ?2",
            uv_db::rusqlite::params![asset_id, tag_id],
            |row| row.get(0),
        )
        .expect("count tag rows");
    assert_eq!(tag_rows, 1, "manual tags must not be duplicated");
    let stage_rows: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM asset_stage_status WHERE asset_id = ?1 AND stage = 'visual_embedding'",
            uv_db::rusqlite::params![asset_id],
            |row| row.get(0),
        )
        .expect("count stage rows");
    assert_eq!(stage_rows, 1, "stage rows must not be duplicated");
    let jobs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1",
            uv_db::rusqlite::params![asset_id],
            |row| row.get(0),
        )
        .expect("count jobs");
    let distinct_jobs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM (SELECT DISTINCT kind, input_key FROM jobs WHERE asset_id = ?1)",
            uv_db::rusqlite::params![asset_id],
            |row| row.get(0),
        )
        .expect("count distinct jobs");
    assert_eq!(
        jobs, distinct_jobs,
        "(kind, input_key) must stay unique across reindex runs"
    );
    let open_jobs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1 AND state IN ('queued', 'running')",
            uv_db::rusqlite::params![asset_id],
            |row| row.get(0),
        )
        .expect("count open jobs");
    assert_eq!(open_jobs, 0, "the batch must drain its queue");
    let total_assets: i64 = conn
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .expect("count assets");
    assert_eq!(total_assets, 1);

    service.shutdown().expect("shutdown");
}

/// F3.10: the quality reindex is DB-only; a JSON library gets a clear error instead of a silent
/// no-op.
#[test]
fn quality_reindex_on_a_json_library_reports_a_clear_error() {
    let workspace = TempWorkspace::new("json");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    let service = spawn_service();
    service
        .send(AppCommand::CreateLibrary {
            path: lib_dir,
            name: "JSON".to_owned(),
        })
        .expect("create library");
    let _ = collect_events_until(&service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    service.drain_events();
    service
        .send(AppCommand::ReindexLibraryQuality {
            library: LibraryId::new("lib-1"),
            only_legacy: false,
            limit: None,
        })
        .expect("send reindex");
    let events = collect_events_until(&service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::Error { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::Error { message } if message.contains("library.db")
        )),
        "a JSON library must get a clear error: {events:?}"
    );
    service.shutdown().expect("shutdown");
}
