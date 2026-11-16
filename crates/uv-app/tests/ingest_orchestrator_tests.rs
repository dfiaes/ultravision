//! F2.8: DB-backed libraries ingest through `uv-ingest` (`scan -> jobs -> leases -> drain`).
//!
//! Every test drives the real `AppService` against a real `library.db` in a temporary directory.
//! The files on disk are tiny PNGs generated here (same helper shape as `uv-ingest/tests`), so the
//! pipeline exercises real hashing, probing, thumbnails and embeddings without any fixture data.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_app::service::{AppService, AppServiceConfig, CatalogDbStore, LibraryCatalog, StageStatus};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, LibraryId, SearchMode, SearchRequest, SearchToken,
    VectorIndex,
};
use uv_db::{AssetRepo, StageStatusRepo, now_unix_ms};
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
            "uv_ingest_orch_{name}_{}_{}",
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

fn empty_catalog(root: &Path, paused: bool) -> LibraryCatalog {
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Biblioteca Ingest".to_owned(),
        roots: vec![root.to_path_buf()],
        paused,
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

/// Waits until `condition` holds or panics with `what` after `timeout`.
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

fn db_counts(db_path: &Path) -> uv_core::LibraryCounts {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    AssetRepo::counts(&conn).expect("asset counts")
}

/// Runs one search and drains events until its `SearchFinished` (F2.6).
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

/// Creates a DB library whose root is empty, opens it (the open-time scan finds nothing) and then
/// returns the service plus the paths the tests need.
fn open_empty_db_library(workspace: &TempWorkspace) -> (AppService, PathBuf, PathBuf) {
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = empty_catalog(&root, false);
    CatalogDbStore::new(lib_dir.join("library.db"))
        .expect("spawn db writer")
        .save(&catalog)
        .expect("save catalog to library.db");

    let service = spawn_service();
    open_library(&service, &lib_dir);

    // The automatic open-time scan walks the still-empty root and completes with nothing to do.
    let _ = collect_events_until(&service, Duration::from_secs(20), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    (service, root, lib_dir)
}

/// F2.8: `ScanNow` on a DB library ingests through the orchestrator, drains the `jobs` queue and
/// republishes the catalog/pages that were written to the database.
#[test]
fn db_scan_now_ingests_assets_through_the_orchestrator() {
    let workspace = TempWorkspace::new("scan");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    assert!(
        service.snapshot().assets.is_empty(),
        "the empty root must not produce assets"
    );

    write_png(&root.join("praia.png"), 11);
    write_png(&root.join("cidade.png"), 12);

    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");

    let events = collect_events_until(&service, Duration::from_secs(60), |events| {
        events.iter().any(|event| {
            matches!(
                event,
                AppEvent::ScanProgress {
                    done: 2,
                    total: 2,
                    ..
                }
            )
        })
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::ScanProgress {
                done: 2,
                total: 2,
                ..
            }
        )),
        "the scan must report progress for both files: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, AppEvent::JobFailed { .. })),
        "a healthy scan must not report failures: {events:?}"
    );

    wait_until(Duration::from_secs(30), "the queue to drain", || {
        db_counts(&db_path).pending_jobs == 0
    });
    // The completion reloads the catalog + first page from the DB, which emits `AssetPageLoaded`.
    let _ = collect_events_until(&service, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });

    // 1. The database holds the assets, all jobs reached a final state.
    let counts = db_counts(&db_path);
    assert_eq!(counts.total_assets, 2, "both files must be in library.db");
    assert_eq!(counts.photos, 2);
    assert_eq!(counts.pending_jobs, 0, "the queue must be drained");
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let ready: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM assets WHERE status = 'ready'",
                [],
                |row| row.get(0),
            )
            .expect("count ready assets");
        assert_eq!(ready, 2, "every asset must be finalized as ready");
        let open_jobs: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')",
                [],
                |row| row.get(0),
            )
            .expect("count open jobs");
        assert_eq!(open_jobs, 0, "no job may stay queued/running");
        let thumbs: i64 = conn
            .query_row(
                "SELECT COUNT(DISTINCT asset_id) FROM derivatives WHERE kind = 'thumb256'",
                [],
                |row| row.get(0),
            )
            .expect("count thumbnails");
        assert_eq!(thumbs, 2, "the orchestrator must write thumbnails");
    }

    // 2. The vectors written by the orchestrator are in the index.
    let vec_stats = SqliteVecIndex::open(&db_path)
        .expect("open vec index")
        .stats()
        .expect("vec stats");
    assert!(
        vec_stats.visual_count >= 2,
        "the orchestrator must write one visual vector per photo (got {})",
        vec_stats.visual_count
    );

    // 3. The UI-facing snapshot reflects what the orchestrator wrote (reloaded from the DB).
    wait_until(
        Duration::from_secs(10),
        "the snapshot to publish both assets",
        || service.snapshot().assets.len() == 2,
    );
    let snapshot = service.snapshot();
    let mut names: Vec<String> = snapshot
        .assets
        .iter()
        .map(|asset| asset.file_name.clone())
        .collect();
    names.sort();
    assert_eq!(names, vec!["cidade.png".to_owned(), "praia.png".to_owned()]);
    assert_eq!(snapshot.counts.total_assets, 2);
    assert!(
        snapshot
            .assets
            .iter()
            .all(|asset| asset.thumb_256_path.is_some()),
        "the grid needs the thumbnails the scan wrote"
    );
    assert!(snapshot.paging_active, "DB libraries page the grid");
    assert_eq!(
        snapshot.paged_assets.len(),
        2,
        "the first page must be reloaded after the scan"
    );

    service.shutdown().expect("shutdown service");
}

/// F2.8: a content change re-runs the pipeline for that asset but must keep the edits the user
/// owns (rating/favorite), which the `assets` upsert would otherwise reset.
#[test]
fn db_rescan_of_a_modified_file_preserves_user_edits() {
    let workspace = TempWorkspace::new("user_edits");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    let file = root.join("editada.png");
    write_png(&file, 41);
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    wait_until(Duration::from_secs(30), "the first scan to drain", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 1 && counts.pending_jobs == 0
    });
    let _ = collect_events_until(&service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    wait_until(Duration::from_secs(10), "the asset in the snapshot", || {
        service.snapshot().assets.len() == 1
    });
    let asset_id = service.snapshot().assets[0].id;

    service
        .send(AppCommand::SetRating {
            asset: asset_id,
            rating: 5,
        })
        .expect("set rating");
    service
        .send(AppCommand::ToggleFavorite { asset: asset_id })
        .expect("toggle favorite");
    wait_until(Duration::from_secs(10), "the user edits to persist", || {
        let snapshot = service.snapshot();
        snapshot
            .assets
            .iter()
            .any(|asset| asset.id == asset_id && asset.rating == 5 && asset.favorite)
    });

    // Rewrite the file: same path, new bytes -> the orchestrator re-ingests the asset.
    write_png(&file, 42);
    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    let _ = collect_events_until(&service, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    wait_until(Duration::from_secs(30), "the re-scan to drain", || {
        db_counts(&db_path).pending_jobs == 0
    });

    let counts = db_counts(&db_path);
    assert_eq!(counts.total_assets, 1, "a modified file keeps its row");
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let (rating, favorite): (i64, i64) = conn
            .query_row("SELECT rating, favorite FROM assets", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .expect("asset row");
        assert_eq!(rating, 5, "a re-ingest must not reset the rating");
        assert_eq!(favorite, 1, "a re-ingest must not reset the favorite");
    }

    wait_until(
        Duration::from_secs(10),
        "the edited rating in the snapshot",
        || {
            service
                .snapshot()
                .assets
                .iter()
                .any(|asset| asset.id == asset_id && asset.rating == 5 && asset.favorite)
        },
    );

    service.shutdown().expect("shutdown service");
}

/// F2.8: a second `ScanNow` must be idempotent — unchanged files are skipped, no asset is created
/// twice and no job is left behind.
#[test]
fn db_scan_now_is_idempotent() {
    let workspace = TempWorkspace::new("idempotent");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("a.png"), 21);
    write_png(&root.join("b.png"), 22);

    for round in 0..2 {
        service.drain_events();
        service
            .send(AppCommand::ScanNow {
                library: LibraryId::new("lib-1"),
            })
            .expect("send scan now");
        wait_until(
            Duration::from_secs(30),
            &format!("round {round} to drain the queue"),
            || {
                let counts = db_counts(&db_path);
                counts.total_assets == 2 && counts.pending_jobs == 0
            },
        );
        // Give the completion reload a chance to publish the page before the next round.
        let _ = collect_events_until(&service, Duration::from_secs(10), |events| {
            events
                .iter()
                .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
        });
    }

    let conn = uv_db::open_rw(&db_path).expect("open library.db");
    let counts = AssetRepo::counts(&conn).expect("counts");
    assert_eq!(counts.total_assets, 2, "a rescan must not duplicate assets");
    assert_eq!(counts.pending_jobs, 0);
    let max_id: i64 = conn
        .query_row("SELECT COALESCE(MAX(id), 0) FROM assets", [], |row| {
            row.get(0)
        })
        .expect("max asset id");
    assert_eq!(max_id, 2, "only two rows may ever be created");
    let assets: i64 = conn
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .expect("count assets");
    assert_eq!(assets, 2);

    let snapshot = service.snapshot();
    assert_eq!(snapshot.assets.len(), 2);
    assert_eq!(
        snapshot
            .assets
            .iter()
            .map(|asset| asset.file_name.clone())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        2,
        "no file may appear twice in the snapshot"
    );

    service.shutdown().expect("shutdown service");
}

/// F2.8 resume: reopening a DB library recovers an expired lease and drains the job in the
/// background, without duplicating the assets and without blocking the open.
#[test]
fn reopening_a_db_library_recovers_an_expired_lease() {
    let workspace = TempWorkspace::new("lease");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("a.png"), 31);
    write_png(&root.join("b.png"), 32);
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    wait_until(Duration::from_secs(30), "the initial scan to drain", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 2 && counts.pending_jobs == 0
    });
    let _ = collect_events_until(&service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    service.shutdown().expect("shutdown service");

    // Simulate a worker that died mid-job: `running` with a lease in the past.
    let (asset_id, volume_id) = {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        conn.query_row(
            "SELECT id, volume_id FROM assets ORDER BY id LIMIT 1",
            [],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        )
        .expect("first asset")
    };
    assert!(
        volume_id.starts_with("root:"),
        "F2.8 must address assets by the store's root volume id, got {volume_id}"
    );
    let now = now_unix_ms();
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        conn.execute(
            "INSERT INTO jobs (
                kind, asset_id, volume_id, priority, state, attempts, max_attempts, input_key,
                payload_json, created_at, worker, lease_until, started_at
             ) VALUES ('probe', ?1, ?2, 0, 'running', 0, 4, 'f28-lease-recovery', '{}', ?3,
                       'dead-worker', ?4, ?3)",
            uv_db::rusqlite::params![asset_id, volume_id, now, now - 60_000],
        )
        .expect("insert an expired running job");
    }

    let reopened = spawn_service();
    open_library(&reopened, &lib_dir);
    // The open must resume (not rescan) because the queue has pending work.
    let events = collect_events_until(&reopened, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, AppEvent::JobFailed { .. })),
        "the resume must not report failures: {events:?}"
    );

    wait_until(
        Duration::from_secs(30),
        "the resumed queue to drain",
        || db_counts(&db_path).pending_jobs == 0,
    );

    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let (state, attempts, worker, lease_until): (String, i64, Option<String>, Option<i64>) =
            conn.query_row(
                "SELECT state, attempts, worker, lease_until FROM jobs
                 WHERE input_key = 'f28-lease-recovery'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .expect("recovered job row");
        assert_eq!(state, "done", "the resumed job must run to completion");
        assert_eq!(
            attempts, 1,
            "recover_expired_leases must count the recovery attempt"
        );
        assert_eq!(
            worker.as_deref(),
            Some("uv-ingest-worker-1"),
            "the recovered job must be re-leased by the orchestrator worker, not the dead one"
        );
        assert_eq!(lease_until, None, "the finished job must release its lease");
        let counts = AssetRepo::counts(&conn).expect("counts");
        assert_eq!(
            counts.total_assets, 2,
            "the resume must not duplicate assets"
        );
        assert_eq!(counts.pending_jobs, 0);
    }

    let snapshot = reopened.snapshot();
    assert_eq!(
        snapshot.assets.len(),
        2,
        "the completion reload must publish the DB assets"
    );
    assert_eq!(snapshot.counts.total_assets, 2);

    reopened.shutdown().expect("shutdown reopened service");
}

/// F2.16: a DB scan writes `asset_stage_status` provenance, so the completion reload sees
/// `visual_embedding` as `Done` and gets the visual vector back into the in-memory catalog. The
/// F2.6 DB search must keep working against the same rows.
#[test]
fn db_scan_persists_stage_provenance_and_reloads_the_visual_vector() {
    let workspace = TempWorkspace::new("provenance");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("praia.png"), 61);
    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    wait_until(Duration::from_secs(30), "the queue to drain", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 1 && counts.pending_jobs == 0
    });
    let _ = collect_events_until(&service, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });

    // 1. The DB holds real evidence: no stage may stay `pending` after the scan.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let asset_id: i64 = conn
            .query_row("SELECT id FROM assets LIMIT 1", [], |row| row.get(0))
            .expect("asset row id");
        let stages = StageStatusRepo::list_for_asset(&conn, asset_id).expect("list stages");
        assert!(
            !stages.is_empty(),
            "the orchestrator must write asset_stage_status rows"
        );

        let visual = stages
            .iter()
            .find(|record| record.stage == "visual_embedding")
            .expect("visual_embedding stage must exist");
        assert_eq!(visual.status, "done");
        assert!(
            visual.model_id.as_deref().is_some_and(|id| !id.is_empty()),
            "a done stage must name the model that produced it"
        );
        assert!(
            matches!(
                visual.provider.as_deref(),
                Some("cuda" | "directml" | "cpu" | "deterministic-offline")
            ),
            "provider must be the real execution backend, got {:?}",
            visual.provider
        );
        assert_eq!(visual.mode.as_deref(), Some("local"));
        assert!(visual.updated_at > 0);

        // The headless test profile is M0: photo faces/OCR are skipped, with the reason kept.
        for key in ["faces", "ocr"] {
            let record = stages
                .iter()
                .find(|record| record.stage == key)
                .unwrap_or_else(|| panic!("{key} stage must be recorded"));
            assert_eq!(record.status, "skipped");
            assert_eq!(record.error.as_deref(), Some("not_implemented_m0"));
        }

        // Jobs without a stage must not invent one.
        for unmapped in ["probe", "thumb", "vad", "embed_audio"] {
            assert!(
                !stages.iter().any(|record| record.stage == unmapped),
                "{unmapped} must not be persisted as a stage"
            );
        }
    }

    // 2. The reload reconstructs the stage and the vector from the DB.
    wait_until(
        Duration::from_secs(10),
        "the reloaded visual vector and stage",
        || {
            service.snapshot().assets.iter().any(|asset| {
                asset.file_name == "praia.png"
                    && asset.stages.visual_embedding.status == StageStatus::Done
                    && asset
                        .visual_vec_f32
                        .as_ref()
                        .is_some_and(|vector| !vector.is_empty())
            })
        },
    );
    let snapshot = service.snapshot();
    let photo = snapshot
        .assets
        .iter()
        .find(|asset| asset.file_name == "praia.png")
        .expect("photo in the snapshot");
    assert_eq!(photo.stages.visual_embedding.status, StageStatus::Done);
    assert!(
        photo
            .visual_vec_f32
            .as_ref()
            .is_some_and(|vector| !vector.is_empty()),
        "the visual vector must survive the reload"
    );

    // 3. A load/save round-trip must preserve the vector now that the stage is `done` (the store
    //    only writes vectors backed by provenance and never deletes a proven one).
    {
        let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
        let catalog = store.load().expect("load catalog");
        store.save(&catalog).expect("save catalog back");
        let reloaded = store.load().expect("reload catalog");
        let photo = reloaded
            .assets
            .iter()
            .find(|asset| asset.file_name == "praia.png")
            .expect("photo after round-trip");
        assert_eq!(photo.stages.visual_embedding.status, StageStatus::Done);
        assert!(
            photo
                .visual_vec_f32
                .as_ref()
                .is_some_and(|vector| !vector.is_empty()),
            "a save must not drop the vector of a done stage"
        );
        let vec_stats = SqliteVecIndex::open(&db_path)
            .expect("open vec index")
            .stats()
            .expect("vec stats");
        assert!(
            vec_stats.visual_count >= 1,
            "the save must keep the visual vector in the index"
        );
    }

    // 4. F2.6 search still works against the DB after provenance was persisted.
    let token = SearchToken(901);
    let events = run_search(&service, token, "praia");
    let items = events
        .iter()
        .find_map(|event| match event {
            AppEvent::SearchFinished {
                token: t, items, ..
            } if *t == token => Some(items.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("SearchFinished must be forwarded: {events:?}"));
    assert_eq!(items.len(), 1, "the file name must match one asset");
    assert_eq!(
        items[0].asset, photo.id,
        "the search result must map back to the catalog asset"
    );

    service.shutdown().expect("shutdown service");
}

/// F4.2: the grid receives an asset as soon as its fast pass (probe + thumbnail + visual
/// embedding) finishes, while heavy jobs are still queued. The early page reload must not
/// duplicate entries and must not lose any asset.
#[test]
fn db_scan_publishes_ready_assets_to_the_grid_before_the_queue_drains() {
    let workspace = TempWorkspace::new("early_grid");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    for seed in 0..12u32 {
        write_png(&root.join(format!("foto_{seed:02}.png")), 120 + seed);
    }
    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");

    // Observe the grid while the queue still has work: a ready asset must already be published.
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut saw_early_asset = false;
    while Instant::now() < deadline {
        let counts = db_counts(&db_path);
        let visible = !service.snapshot().paged_assets.is_empty();
        if visible && counts.pending_jobs > 0 {
            saw_early_asset = true;
            break;
        }
        if counts.pending_jobs == 0 && counts.total_assets == 12 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        saw_early_asset,
        "the grid must receive a ready asset before the ingest queue drains"
    );

    wait_until(Duration::from_secs(90), "the scan to drain", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 12 && counts.pending_jobs == 0
    });
    let _ = collect_events_until(&service, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    wait_until(
        Duration::from_secs(30),
        "the snapshot to publish every asset",
        || service.snapshot().assets.len() == 12,
    );

    let snapshot = service.snapshot();
    assert_eq!(snapshot.assets.len(), 12, "no asset may be lost");
    assert_eq!(snapshot.counts.total_assets, 12);
    assert!(
        snapshot.progress.ready_assets > 0,
        "the fast pass must report ready assets, got {}",
        snapshot.progress.ready_assets
    );
    let paged_ids: HashSet<_> = snapshot.paged_assets.iter().map(|asset| asset.id).collect();
    assert_eq!(
        paged_ids.len(),
        snapshot.paged_assets.len(),
        "the early grid reload must not duplicate a page entry"
    );
    assert!(
        snapshot
            .paged_assets
            .iter()
            .all(|asset| asset.thumb_256_path.is_some()),
        "every published asset must carry the thumbnail the fast pass wrote"
    );

    service.shutdown().expect("shutdown service");
}

/// F4.7: a paused library never leases queued work; resuming continues from the same queue without
/// duplicating assets or artifacts.
#[test]
fn paused_library_does_not_lease_and_resume_continues_from_the_queue() {
    let workspace = TempWorkspace::new("paused");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("a.png"), 201);
    write_png(&root.join("b.png"), 202);
    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");
    wait_until(Duration::from_secs(60), "the initial scan to drain", || {
        let counts = db_counts(&db_path);
        counts.total_assets == 2 && counts.pending_jobs == 0
    });
    let _ = collect_events_until(&service, Duration::from_secs(30), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetPageLoaded { .. }))
    });
    service.shutdown().expect("shutdown service");

    // Leave pending work behind and persist the paused flag, as a session interrupted by the user
    // (or a crash right after pausing) would.
    let (asset_id, job_id) = {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let asset_id: i64 = conn
            .query_row("SELECT id FROM assets ORDER BY id LIMIT 1", [], |row| {
                row.get(0)
            })
            .expect("asset id");
        let job_id: i64 = conn
            .query_row(
                "SELECT id FROM jobs WHERE asset_id = ?1 AND kind = 'thumb'",
                uv_db::rusqlite::params![asset_id],
                |row| row.get(0),
            )
            .expect("thumb job id");
        (asset_id, job_id)
    };
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        conn.execute(
            "UPDATE jobs
             SET state = 'queued', attempts = 0, worker = NULL, lease_until = NULL,
                 started_at = NULL, finished_at = NULL, error = NULL
             WHERE id = ?1",
            uv_db::rusqlite::params![job_id],
        )
        .expect("requeue the thumb job");
        conn.execute(
            "DELETE FROM derivatives WHERE asset_id = ?1 AND kind IN ('thumb256', 'thumb1024')",
            uv_db::rusqlite::params![asset_id],
        )
        .expect("drop the thumbnail to be rebuilt");
    }
    {
        let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
        let mut catalog = store.load().expect("load catalog");
        catalog.paused = true;
        store.save(&catalog).expect("persist paused library");
    }

    let reopened = spawn_service();
    open_library(&reopened, &lib_dir);
    assert!(
        reopened.snapshot().paused,
        "the library must open in the paused state"
    );
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let (state, started_at): (String, Option<i64>) = conn
            .query_row(
                "SELECT state, started_at FROM jobs WHERE id = ?1",
                uv_db::rusqlite::params![job_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("job row");
        assert_eq!(state, "queued", "a paused library must not run the job");
        assert!(
            started_at.is_none(),
            "a paused library must never lease a job"
        );
        let running: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE state = 'running'",
                [],
                |row| row.get(0),
            )
            .expect("count running jobs");
        assert_eq!(running, 0);
    }

    // Resuming continues from the queue: the unchanged files are skipped and the pending thumbnail
    // job runs, without creating a second asset or a second derivative.
    reopened
        .send(AppCommand::PauseIndexing {
            library: LibraryId::new("lib-1"),
            paused: false,
        })
        .expect("resume indexing");
    wait_until(
        Duration::from_secs(60),
        "the resumed queue to drain",
        || {
            let counts = db_counts(&db_path);
            counts.total_assets == 2 && counts.pending_jobs == 0
        },
    );
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let assets: i64 = conn
            .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
            .expect("count assets");
        assert_eq!(assets, 2, "resuming must not duplicate assets");
        let thumbs: i64 = conn
            .query_row(
                "SELECT COUNT(DISTINCT asset_id) FROM derivatives WHERE kind = 'thumb256'",
                [],
                |row| row.get(0),
            )
            .expect("count thumbnails");
        assert_eq!(thumbs, 2, "the queued thumbnail job must finish");
        let (state, started_at): (String, Option<i64>) = conn
            .query_row(
                "SELECT state, started_at FROM jobs WHERE id = ?1",
                uv_db::rusqlite::params![job_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("job row");
        assert_eq!(state, "done");
        assert!(
            started_at.is_some(),
            "the resumed job must run exactly once"
        );
    }
    wait_until(
        Duration::from_secs(30),
        "the snapshot to publish both assets",
        || reopened.snapshot().assets.len() == 2,
    );

    reopened.shutdown().expect("shutdown reopened service");
}

/// F4.6: the progress line names the stage the pipeline is really running, propagates the measured
/// fields into `UiSnapshot::progress` and never leaves a frozen ETA after the scan completes.
#[test]
fn scan_progress_reports_stage_and_clears_eta_on_completion() {
    let workspace = TempWorkspace::new("progress");
    let (service, root, lib_dir) = open_empty_db_library(&workspace);
    let db_path = lib_dir.join("library.db");

    write_png(&root.join("um.png"), 31);
    write_png(&root.join("dois.png"), 32);
    service.drain_events();
    service
        .send(AppCommand::ScanNow {
            library: LibraryId::new("lib-1"),
        })
        .expect("send scan now");

    let events = collect_events_until(&service, Duration::from_secs(60), |events| {
        events.iter().any(|event| {
            matches!(
                event,
                AppEvent::ScanProgress {
                    done: 2,
                    total: 2,
                    ..
                }
            )
        })
    });

    // The stage is the pipeline's own `JobStarted` class/kind, never a fixed UI label.
    let stages: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            AppEvent::ScanProgress {
                stage: Some(stage), ..
            } => Some(stage.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        stages
            .iter()
            .any(|stage| stage.starts_with("Rápido: ") || stage.starts_with("Pesado: ")),
        "the scan must report the pipeline stage: {events:?}"
    );

    // A running tick carries the measured fields (rate/ETA stay `None` until a real sample exists).
    let running = events
        .iter()
        .find_map(|event| match event {
            AppEvent::ScanProgress {
                done,
                total,
                stage,
                elapsed_ms,
                ..
            } if done < total => Some((stage.clone(), *elapsed_ms)),
            _ => None,
        })
        .expect("a running tick");
    assert!(running.0.is_some(), "a running tick must name its stage");

    wait_until(Duration::from_secs(30), "the scan to finish", || {
        let progress = service.snapshot().progress;
        !progress.active && progress.done == 2
    });
    let snapshot = service.snapshot();
    assert_eq!(
        snapshot.progress.total, 2,
        "snapshot must mirror the totals"
    );
    assert_eq!(
        snapshot.progress.eta_ms, None,
        "a finished scan must not keep an ETA: {:?}",
        snapshot.progress
    );
    assert_eq!(snapshot.progress.rate_per_sec, None);
    assert!(!snapshot.progress.active);
    wait_until(Duration::from_secs(30), "the queue to drain", || {
        db_counts(&db_path).pending_jobs == 0
    });

    service.shutdown().expect("shutdown service");
}
