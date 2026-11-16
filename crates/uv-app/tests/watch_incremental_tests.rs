//! F4.5: the filesystem watcher applies changes **per path**, with debounce.
//!
//! Every test drives the real `AppService` against a real `library.db` and a real `notify` watcher
//! in a temporary directory. The files are tiny generated PNGs, so the pipeline exercises real
//! hashing, probing, thumbnails and embeddings without fixtures or model weights.
//!
//! Nothing here waits on a fixed sleep: the tests block on service events (`ScanProgress` with the
//! `Monitor:` summary emitted by the incremental batch) or on `library.db` counters with a timeout.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_app::service::{AppService, AppServiceConfig, CatalogDbStore, LibraryCatalog};
use uv_core::{AppCommand, AppEvent, LibraryCounts, LibraryId};
use uv_db::AssetRepo;

/// Prefix of the progress line the actor emits when an incremental batch finishes.
const BATCH_PREFIX: &str = "Monitor:";

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("uv_watch_{name}_{}_{}", std::process::id(), nanos));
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
        name: "Biblioteca Watch".to_owned(),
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
        }
    }
    events
}

/// Polls `condition` until it holds or panics after `timeout` (no fixed sleeps in assertions).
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
    let events = collect_events_until(service, Duration::from_secs(15), |events| {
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

fn db_counts(db_path: &Path) -> LibraryCounts {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    AssetRepo::counts(&conn).expect("asset counts")
}

/// `(id, rel_path, status)` of the row at `rel_path`, if any.
fn asset_row(db_path: &Path, rel_path: &str) -> Option<(i64, String, String)> {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    conn.query_row(
        "SELECT id, rel_path, status FROM assets WHERE rel_path = ?1",
        [rel_path],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )
    .ok()
}

/// Number of `jobs` rows ever created for `asset_id` (any state).
fn job_count(db_path: &Path, asset_id: i64) -> i64 {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    conn.query_row(
        "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1",
        [asset_id],
        |row| row.get(0),
    )
    .expect("count jobs")
}

fn batch_reports(events: &[AppEvent]) -> Vec<(u64, u64)> {
    events
        .iter()
        .filter_map(|event| match event {
            AppEvent::ScanProgress {
                done,
                total,
                current: Some(text),
                ..
            } if text.starts_with(BATCH_PREFIX) => Some((*done, *total)),
            _ => None,
        })
        .collect()
}

/// Seeds a `library.db` whose root holds `files`, opens it and waits for the open-time scan.
fn open_db_library_with_photos(
    workspace: &TempWorkspace,
    files: &[(&str, u32)],
) -> (AppService, PathBuf, PathBuf) {
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    for (name, seed) in files {
        write_png(&root.join(name), *seed);
    }
    CatalogDbStore::new(lib_dir.join("library.db"))
        .expect("spawn db writer")
        .save(&empty_catalog(&root))
        .expect("seed library.db");

    let db_path = lib_dir.join("library.db");
    let service = spawn_service();
    open_library(&service, &lib_dir);
    let expected = files.len() as u64;
    wait_until(Duration::from_secs(90), "the open-time scan", || {
        let counts = db_counts(&db_path);
        counts.total_assets == expected && counts.pending_jobs == 0
    });
    (service, root, lib_dir)
}

/// Waits for the next incremental batch report and returns every event collected meanwhile.
fn wait_for_batch(service: &AppService, timeout: Duration) -> Vec<AppEvent> {
    let events = collect_events_until(service, timeout, |events| !batch_reports(events).is_empty());
    assert!(
        !batch_reports(&events).is_empty(),
        "no incremental watcher batch was applied: {events:?}"
    );
    events
}

/// F4.5: a new file is ingested by itself; the two existing assets are not touched and no full
/// library scan runs (`ScanProgress` never reports the library size).
#[test]
fn db_watcher_indexes_only_the_created_path() {
    let workspace = TempWorkspace::new("create");
    let (service, root, lib_dir) =
        open_db_library_with_photos(&workspace, &[("a.png", 11), ("b.png", 12)]);
    let db_path = lib_dir.join("library.db");

    let originals: HashMap<String, (i64, i64)> = ["a.png", "b.png"]
        .into_iter()
        .map(|rel| {
            let (id, _, _) = asset_row(&db_path, rel).expect("seeded asset");
            (rel.to_owned(), (id, job_count(&db_path, id)))
        })
        .collect();

    // Drop the open-time scan events so only the watcher batch is inspected.
    service.drain_events();

    write_png(&root.join("c.png"), 13);
    let events = wait_for_batch(&service, Duration::from_secs(30));

    let batches = batch_reports(&events);
    assert_eq!(batches.len(), 1, "one debounced batch expected: {events:?}");
    assert_eq!(
        batches[0],
        (1, 1),
        "only the created path may be processed: {events:?}"
    );
    assert!(
        !events.iter().any(|event| matches!(
            event,
            AppEvent::ScanProgress { total, .. } if *total > 1
        )),
        "a full-library rescan must not run: {events:?}"
    );

    wait_until(
        Duration::from_secs(30),
        "three assets in library.db",
        || {
            let counts = db_counts(&db_path);
            counts.total_assets == 3 && counts.pending_jobs == 0
        },
    );

    for (rel, (id, jobs)) in originals {
        assert_eq!(
            asset_row(&db_path, &rel),
            Some((id, rel.clone(), "ready".to_owned())),
            "the untouched asset must keep its id, path and status"
        );
        assert_eq!(
            job_count(&db_path, id),
            jobs,
            "the untouched asset must not get new jobs"
        );
    }
    assert!(
        asset_row(&db_path, "c.png").is_some(),
        "the created file must be indexed"
    );

    service.shutdown().expect("clean shutdown");
}

/// F4.5: renaming a file relocates the row (`AssetRepo::update_location`): same asset id, new
/// `rel_path`, and no new content jobs.
#[test]
fn db_watcher_rename_keeps_the_asset_id_and_skips_reindexing() {
    let workspace = TempWorkspace::new("rename");
    let (service, root, lib_dir) =
        open_db_library_with_photos(&workspace, &[("a.png", 21), ("b.png", 22)]);
    let db_path = lib_dir.join("library.db");

    let (renamed_id, _, _) = asset_row(&db_path, "a.png").expect("seeded asset a");
    let jobs_before = job_count(&db_path, renamed_id);
    let (other_id, _, _) = asset_row(&db_path, "b.png").expect("seeded asset b");
    let other_jobs_before = job_count(&db_path, other_id);
    service.drain_events();

    fs::rename(root.join("a.png"), root.join("renamed.png")).expect("rename file");
    let events = wait_for_batch(&service, Duration::from_secs(30));

    let batches = batch_reports(&events);
    assert_eq!(batches.len(), 1, "one debounced batch expected: {events:?}");
    assert_eq!(
        batches[0],
        (1, 1),
        "a rename is one processed path: {events:?}"
    );

    wait_until(Duration::from_secs(30), "the renamed row", || {
        asset_row(&db_path, "renamed.png").is_some() && asset_row(&db_path, "a.png").is_none()
    });
    assert_eq!(
        asset_row(&db_path, "renamed.png"),
        Some((renamed_id, "renamed.png".to_owned(), "ready".to_owned())),
        "the rename must keep the same asset id and mark it ready"
    );
    assert_eq!(
        job_count(&db_path, renamed_id),
        jobs_before,
        "a rename must not enqueue content jobs"
    );
    assert_eq!(
        db_counts(&db_path).total_assets,
        2,
        "a rename must not add or remove assets"
    );
    assert_eq!(
        asset_row(&db_path, "b.png"),
        Some((other_id, "b.png".to_owned(), "ready".to_owned())),
        "the other asset must stay untouched"
    );
    assert_eq!(job_count(&db_path, other_id), other_jobs_before);

    service.shutdown().expect("clean shutdown");
}

/// F4.5: deleting a file marks the row `Missing` (user metadata is preserved) and does not reindex
/// anything else.
#[test]
fn db_watcher_delete_marks_missing_without_reindexing() {
    let workspace = TempWorkspace::new("delete");
    let (service, root, lib_dir) =
        open_db_library_with_photos(&workspace, &[("a.png", 31), ("b.png", 32)]);
    let db_path = lib_dir.join("library.db");

    let (deleted_id, _, _) = asset_row(&db_path, "a.png").expect("seeded asset a");
    let (kept_id, _, _) = asset_row(&db_path, "b.png").expect("seeded asset b");
    let deleted_jobs_before = job_count(&db_path, deleted_id);
    let kept_jobs_before = job_count(&db_path, kept_id);
    service.drain_events();

    fs::remove_file(root.join("a.png")).expect("delete file");
    let events = wait_for_batch(&service, Duration::from_secs(30));

    let batches = batch_reports(&events);
    assert_eq!(batches.len(), 1, "one debounced batch expected: {events:?}");
    assert_eq!(
        batches[0],
        (1, 1),
        "a deletion is one processed path: {events:?}"
    );

    wait_until(Duration::from_secs(30), "the missing row", || {
        asset_row(&db_path, "a.png").is_some_and(|(_, _, status)| status == "missing")
    });
    assert_eq!(
        asset_row(&db_path, "a.png"),
        Some((deleted_id, "a.png".to_owned(), "missing".to_owned())),
        "the deleted asset must stay in the catalog as missing"
    );
    assert_eq!(
        job_count(&db_path, deleted_id),
        deleted_jobs_before,
        "a deletion must not enqueue jobs"
    );
    assert_eq!(
        asset_row(&db_path, "b.png"),
        Some((kept_id, "b.png".to_owned(), "ready".to_owned())),
        "the other asset must stay ready"
    );
    assert_eq!(job_count(&db_path, kept_id), kept_jobs_before);
    assert_eq!(db_counts(&db_path).total_assets, 2);

    service.shutdown().expect("clean shutdown");
}

/// F4.5: create + modify inside the debounce window are coalesced into one path and one batch.
#[test]
fn db_watcher_debounces_create_plus_modify_into_one_processing() {
    let workspace = TempWorkspace::new("debounce");
    let (service, root, lib_dir) =
        open_db_library_with_photos(&workspace, &[("a.png", 41), ("b.png", 42)]);
    let db_path = lib_dir.join("library.db");
    service.drain_events();

    // Two writes back to back: `notify` reports create + modify (and often several modifies).
    write_png(&root.join("fresh.png"), 43);
    write_png(&root.join("fresh.png"), 44);

    let events = wait_for_batch(&service, Duration::from_secs(30));
    let batches = batch_reports(&events);
    assert_eq!(
        batches,
        vec![(1, 1)],
        "create+modify must coalesce into a single path: {events:?}"
    );

    wait_until(Duration::from_secs(30), "the new asset", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 3 && counts.pending_jobs == 0
    });
    assert_eq!(
        db_counts(&db_path).total_assets,
        3,
        "the debounced create must be indexed exactly once"
    );
    let (id, _, status) = asset_row(&db_path, "fresh.png").expect("new asset");
    assert_eq!(status, "ready");
    assert!(job_count(&db_path, id) > 0);

    service.shutdown().expect("clean shutdown");
}

/// F4.5: events that arrive while a scan runs are buffered and applied afterwards — the file is
/// indexed exactly once and nothing already indexed is lost.
#[test]
fn db_watcher_events_during_a_scan_are_applied_afterwards() {
    let workspace = TempWorkspace::new("during_scan");
    let (service, root, lib_dir) =
        open_db_library_with_photos(&workspace, &[("a.png", 61), ("b.png", 62)]);
    let db_path = lib_dir.join("library.db");
    service.drain_events();

    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    // Written while the scan is walking the root: either the scan sees it or the buffered watcher
    // batch applies it afterwards. Both are fine; indexing it twice is not.
    write_png(&root.join("during.png"), 63);

    wait_until(Duration::from_secs(90), "the file indexed once", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 3 && counts.pending_jobs == 0
    });

    let rel_paths: Vec<String> = {
        let conn = uv_db::open_ro(&db_path).expect("open library.db read-only");
        let mut stmt = conn
            .prepare("SELECT rel_path FROM assets ORDER BY rel_path")
            .expect("prepare rel_path query");
        stmt.query_map([], |row| row.get::<_, String>(0))
            .expect("query rel_paths")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect rel_paths")
    };
    assert_eq!(
        rel_paths,
        vec![
            "a.png".to_owned(),
            "b.png".to_owned(),
            "during.png".to_owned()
        ],
        "the file must be indexed exactly once, with no duplicated rows"
    );

    service.shutdown().expect("clean shutdown");
}

/// F4.5: switching libraries discards the buffered batch of the library being left behind.
#[test]
fn db_watcher_does_not_apply_events_from_the_previous_library() {
    let workspace = TempWorkspace::new("switch");
    let (service, root_a, lib_dir_a) = open_db_library_with_photos(&workspace, &[("a.png", 51)]);
    let db_a = lib_dir_a.join("library.db");

    // Second library, still empty.
    let root_b = workspace.path.join("fotos_b");
    let lib_dir_b = workspace.path.join("lib_b");
    fs::create_dir_all(&root_b).expect("create root b");
    fs::create_dir_all(&lib_dir_b).expect("create library dir b");
    CatalogDbStore::new(lib_dir_b.join("library.db"))
        .expect("spawn db writer b")
        .save(&empty_catalog(&root_b))
        .expect("seed library.db b");
    let db_b = lib_dir_b.join("library.db");

    service.drain_events();
    // The event is buffered, but the switch below is handled long before the 500 ms debounce.
    write_png(&root_a.join("late.png"), 52);
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir_b.clone(),
        })
        .expect("send open library b");
    let events = collect_events_until(&service, Duration::from_secs(20), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "the second library must open: {events:?}"
    );

    // Synchronize on the *new* library's watcher: a file created under B is ingested by B, which
    // proves the watcher moved and that more than one debounce window elapsed.
    write_png(&root_b.join("only_b.png"), 53);
    let b_events = wait_for_batch(&service, Duration::from_secs(30));
    assert_eq!(batch_reports(&b_events), vec![(1, 1)]);
    wait_until(Duration::from_secs(30), "library b asset", || {
        asset_row(&db_b, "only_b.png").is_some()
    });

    assert!(
        asset_row(&db_a, "late.png").is_none(),
        "events buffered for the previous library must never be applied"
    );
    assert_eq!(
        db_counts(&db_a).total_assets,
        1,
        "the previous library must keep only its original asset"
    );

    service.shutdown().expect("clean shutdown");
}
