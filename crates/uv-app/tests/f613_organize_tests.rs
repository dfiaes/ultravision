//! F6.13 phase C: organize preview/execution/undo and duplicate cleanup through `AppService`.
//!
//! Every test uses a real `library.db` in a temporary directory and real files. The catalog is
//! seeded paused, so opening the library never starts a scan and the tests exercise only the move
//! planner/executor/journal paths.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, CatalogAsset, CatalogDbStore, FaceSnippet, LibraryCatalog,
    quarantine_move_spec,
};
use uv_core::{AppCommand, AppEvent, AssetKind, LibraryId, MovePlanSpec};
use uv_db::{AssetDuplicateRepo, AssetRepo, open_ro, open_rw};
use uv_media::{content_hash, hash_to_hex};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("uv_f613_{name}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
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
        }
    }
    events
}

fn wait_library_opened(service: &AppService, lib_dir: &Path) {
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.to_path_buf(),
        })
        .expect("open library");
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

fn write_asset(path: &Path, bytes: &[u8]) -> String {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(path, bytes).expect("write asset");
    hash_to_hex(&content_hash(path).expect("hash"))
}

fn catalog_asset(
    id: i64,
    path: &Path,
    content_hash: &str,
    people: Vec<i64>,
    captured_at_ms: i64,
) -> CatalogAsset {
    CatalogAsset {
        id,
        path: path.to_path_buf(),
        rel_path: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        file_name: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        kind: AssetKind::Photo,
        file_size_bytes: fs::metadata(path).map(|meta| meta.len()).unwrap_or(0),
        modified_at_ms: 0,
        captured_at_ms: Some(captured_at_ms),
        content_hash: content_hash.to_owned(),
        face_entries: people
            .iter()
            .enumerate()
            .map(|(index, person)| FaceSnippet {
                face_id: index as i64 + 1,
                person_id: Some(*person),
                bbox: [0.1, 0.1, 0.4, 0.4],
                confidence: 0.9,
                ..FaceSnippet::default()
            })
            .collect(),
        people,
        ..CatalogAsset::default()
    }
}

fn seed_library(
    workspace: &TempWorkspace,
    root: &Path,
    assets: Vec<CatalogAsset>,
    people: &[(i64, &str)],
) -> (PathBuf, PathBuf) {
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&lib_dir).expect("lib dir");
    let catalog = LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "F613".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: assets.iter().map(|asset| asset.id).max().unwrap_or(0) + 1,
        next_tag_id: 1,
        next_person_id: people.iter().map(|(id, _)| *id).max().unwrap_or(0) + 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: people
            .iter()
            .map(|(id, name)| (*id, (*name).to_owned()))
            .collect(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    };
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(db_path.clone()).expect("db store");
    store.save(&catalog).expect("seed catalog");
    store.db().shutdown().expect("shutdown seed writer");
    drop(store);
    (lib_dir, db_path)
}

fn spawn_service() -> AppService {
    AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    })
}

fn spec(destination: &Path, ids: Vec<i64>) -> MovePlanSpec {
    MovePlanSpec {
        destination_root: destination.to_path_buf(),
        template: vec!["person".to_owned(), "kind".to_owned()],
        copy_instead_of_move: false,
        asset_ids: ids,
        query: None,
        similar_group: None,
    }
}

#[test]
fn preview_execute_and_undo_preserve_the_asset_id() {
    let workspace = TempWorkspace::new("move");
    let root = workspace.path.join("origem");
    let destination = workspace.path.join("organizado");
    let first = root.join("a.png");
    let second = root.join("b.png");
    let first_hash = write_asset(&first, b"foto-com-rosto");
    let second_hash = write_asset(&second, b"foto-sem-rosto");
    let assets = vec![
        catalog_asset(1, &first, &first_hash, vec![1], 1_772_150_400_000),
        catalog_asset(2, &second, &second_hash, Vec::new(), 1_772_150_400_000),
    ];
    let (lib_dir, db_path) = seed_library(&workspace, &root, assets, &[(1, "Ana")]);
    let db_before = {
        let conn = open_ro(&db_path).expect("read db");
        let row = AssetRepo::get_by_path(
            &conn,
            &format!("root:{}", root.display().to_string().replace('\\', "/")),
            "a.png",
        )
        .expect("query")
        .expect("asset");
        row.id
    };

    let service = spawn_service();
    wait_library_opened(&service, &lib_dir);
    let library = service.snapshot().library_id.expect("library id");
    service.drain_events();

    service
        .preview_move_plan(library.clone(), spec(&destination, vec![1, 2]))
        .expect("preview");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::MovePlanPreview { .. }))
    });
    let preview = events
        .iter()
        .find_map(|event| match event {
            AppEvent::MovePlanPreview {
                moves,
                skipped,
                sample,
                ..
            } => Some((*moves, *skipped, sample.clone())),
            _ => None,
        })
        .expect("preview event");
    assert_eq!(
        preview.0, 1,
        "only the asset with a face is planned: {events:?}"
    );
    assert_eq!(preview.1, 1, "the no-face asset is listed as skipped");
    assert!(preview.2[0].contains("Ana"), "{:?}", preview.2);

    service
        .execute_move_plan(library.clone(), spec(&destination, vec![1, 2]))
        .expect("execute");
    let events = collect_events_until(&service, Duration::from_secs(15), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::MovePlanExecuted { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::MovePlanExecuted {
                moved: 1,
                failed: 0,
                ..
            }
        )),
        "move must finish: {events:?}"
    );
    assert!(!first.exists(), "source must be gone");
    let moved = destination.join("Ana").join("Fotos").join("a.png");
    assert!(moved.is_file(), "target must exist at {}", moved.display());
    assert!(second.is_file(), "the skipped asset must stay untouched");

    {
        let conn = open_ro(&db_path).expect("read db");
        let row = AssetRepo::get_by_id(&conn, db_before)
            .expect("query")
            .expect("asset");
        assert_eq!(row.rel_path, "Ana/Fotos/a.png");
        assert_eq!(row.file_name, "a.png");
        assert_eq!(
            row.volume_id,
            format!(
                "root:{}",
                destination.display().to_string().replace('\\', "/")
            )
        );
    }
    let journal = lib_dir.join("move_journal.jsonl");
    assert!(journal.is_file(), "journal must be written");
    let journal_text = fs::read_to_string(&journal).expect("journal");
    assert!(
        journal_text.contains("\"status\":\"done\""),
        "{journal_text}"
    );

    service.undo_moves(library).expect("undo");
    let events = collect_events_until(&service, Duration::from_secs(15), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::MovesUndone { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::MovesUndone {
                undone: 1,
                failed: 0,
                ..
            }
        )),
        "undo must finish: {events:?}"
    );
    assert!(first.is_file(), "source must be restored");
    assert!(!moved.exists(), "moved target must be gone");
    let conn = open_ro(&db_path).expect("read db");
    let row = AssetRepo::get_by_id(&conn, db_before)
        .expect("query")
        .expect("asset");
    assert_eq!(row.rel_path, "a.png");
    assert_eq!(row.file_name, "a.png");

    service.shutdown().expect("shutdown");
}

#[test]
fn quarantine_moves_the_duplicate_to_the_group_folder() {
    let workspace = TempWorkspace::new("quarantine");
    let root = workspace.path.join("origem");
    let destination = workspace.path.join("quarentena");
    let canonical = root.join("canonical.png");
    let duplicate = root.join("copy.png");
    let hash = write_asset(&canonical, b"mesmo-conteudo");
    let _ = write_asset(&duplicate, b"mesmo-conteudo");
    let assets = vec![
        catalog_asset(1, &canonical, &hash, Vec::new(), 1_772_150_400_000),
        catalog_asset(2, &duplicate, &hash, Vec::new(), 1_772_150_400_000),
    ];
    let (lib_dir, db_path) = seed_library(&workspace, &root, assets, &[]);
    {
        let conn = open_rw(&db_path).expect("rw db");
        let canonical_db: i64 = conn
            .query_row(
                "SELECT id FROM assets WHERE file_name = 'canonical.png'",
                [],
                |row| row.get(0),
            )
            .expect("canonical id");
        let duplicate_db: i64 = conn
            .query_row(
                "SELECT id FROM assets WHERE file_name = 'copy.png'",
                [],
                |row| row.get(0),
            )
            .expect("duplicate id");
        AssetDuplicateRepo::set(&conn, duplicate_db, canonical_db, 1).expect("link");
    }

    let service = spawn_service();
    wait_library_opened(&service, &lib_dir);
    let snapshot = service.snapshot();
    let canonical_catalog = snapshot
        .assets
        .iter()
        .find(|asset| asset.file_name == "canonical.png")
        .expect("canonical")
        .id;
    let duplicate_catalog = snapshot
        .assets
        .iter()
        .find(|asset| asset.file_name == "copy.png")
        .expect("duplicate")
        .id;
    let library = snapshot.library_id.clone().expect("library id");
    let spec = quarantine_move_spec(
        destination.clone(),
        "dup-exact-1",
        Some(canonical_catalog),
        &[canonical_catalog, duplicate_catalog],
    )
    .expect("quarantine spec");
    service
        .execute_move_plan(library, spec)
        .expect("execute quarantine");
    let events = collect_events_until(&service, Duration::from_secs(15), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::MovePlanExecuted { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::MovePlanExecuted {
                moved: 1,
                failed: 0,
                ..
            }
        )),
        "quarantine must finish: {events:?}"
    );
    let quarantined = destination
        .join("_Duplicatas")
        .join("dup-exact-1")
        .join("copy.png");
    assert!(
        quarantined.is_file(),
        "duplicate must be at {}",
        quarantined.display()
    );
    assert!(!duplicate.exists(), "original duplicate path must be gone");
    assert!(canonical.is_file(), "canonical must stay");

    let conn = open_ro(&db_path).expect("read db");
    let row = conn
        .query_row(
            "SELECT rel_path, volume_id FROM assets WHERE file_name = 'copy.png'",
            [],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
        )
        .expect("duplicate row");
    assert_eq!(row.0, "_Duplicatas/dup-exact-1/copy.png");
    assert!(row.1.contains("quarentena"), "{row:?}");

    service.shutdown().expect("shutdown");
}

#[test]
fn snapshot_exposes_the_duplicate_map_and_blocks_canonical_deletion() {
    let workspace = TempWorkspace::new("duplicates");
    let root = workspace.path.join("origem");
    let canonical = root.join("canonical.png");
    let duplicate = root.join("copy.png");
    let hash = write_asset(&canonical, b"mesmo-conteudo");
    let _ = write_asset(&duplicate, b"mesmo-conteudo");
    let assets = vec![
        catalog_asset(1, &canonical, &hash, Vec::new(), 1_772_150_400_000),
        catalog_asset(2, &duplicate, &hash, Vec::new(), 1_772_150_400_000),
    ];
    let (lib_dir, db_path) = seed_library(&workspace, &root, assets, &[]);
    {
        let conn = open_rw(&db_path).expect("rw db");
        let canonical_db: i64 = conn
            .query_row(
                "SELECT id FROM assets WHERE file_name = 'canonical.png'",
                [],
                |row| row.get(0),
            )
            .expect("canonical id");
        let duplicate_db: i64 = conn
            .query_row(
                "SELECT id FROM assets WHERE file_name = 'copy.png'",
                [],
                |row| row.get(0),
            )
            .expect("duplicate id");
        AssetDuplicateRepo::set(&conn, duplicate_db, canonical_db, 1).expect("link");
    }

    let service = spawn_service();
    wait_library_opened(&service, &lib_dir);
    let snapshot = service.snapshot();
    let canonical_catalog = snapshot
        .assets
        .iter()
        .find(|asset| asset.file_name == "canonical.png")
        .expect("canonical")
        .id;
    let duplicate_catalog = snapshot
        .assets
        .iter()
        .find(|asset| asset.file_name == "copy.png")
        .expect("duplicate")
        .id;
    assert_eq!(
        snapshot.duplicates.get(&duplicate_catalog),
        Some(&canonical_catalog),
        "snapshot must expose the duplicate -> canonical map"
    );

    let library = snapshot.library_id.clone().expect("library id");
    service
        .delete_assets(library.clone(), vec![canonical_catalog])
        .expect("send delete canonical");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::Error { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::Error { message } if message.contains("canônica")
        )),
        "canonical deletion must be blocked with a clear message: {events:?}"
    );
    assert!(
        canonical.is_file(),
        "blocked delete must not remove the file"
    );

    service
        .delete_assets(library.clone(), vec![duplicate_catalog])
        .expect("send delete duplicate");
    let events = collect_events_until(&service, Duration::from_secs(15), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetsDeleted { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::AssetsDeleted {
                deleted: 1,
                failed: 0,
                ..
            }
        )),
        "duplicate delete must finish: {events:?}"
    );
    assert!(!duplicate.is_file(), "duplicate file must be deleted");
    assert!(canonical.is_file(), "canonical file must stay");

    // The duplicate link is gone, so the canonical can be deleted now.
    service
        .delete_assets(library, vec![canonical_catalog])
        .expect("send delete canonical after duplicate");
    let events = collect_events_until(&service, Duration::from_secs(15), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetsDeleted { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::AssetsDeleted {
                deleted: 1,
                failed: 0,
                ..
            }
        )),
        "canonical delete after removing duplicates: {events:?}"
    );
    assert!(!canonical.is_file());

    service.shutdown().expect("shutdown");
}
