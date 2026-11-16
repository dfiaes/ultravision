//! F5.12: people inline naming, duplicate keep-best/ignore and smart folder edit/remove.
//!
//! The duplicate decisions are stored in `<library>/duplicate_choices.json` because the display
//! `group_id` is regenerated on every duplicate pass; these tests reopen the library to prove the
//! decision survives a restart.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, FaceSnippet, LibraryCatalog,
    StageProvenance, duplicate_group_signature,
};
use uv_core::{AppCommand, AppEvent, AssetKind, DuplicateGroupAction, LibraryId};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv_f512_{name}_{nanos}"));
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

fn open_json_library(workspace: &TempWorkspace, catalog: &LibraryCatalog) -> (AppService, PathBuf) {
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string_pretty(catalog).expect("serialize catalog"),
    )
    .expect("write library.json");
    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open library");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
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
    std::thread::sleep(Duration::from_millis(80));
    (service, lib_dir)
}

fn catalog_with(assets: Vec<CatalogAsset>, people: Vec<(i64, &str)>) -> LibraryCatalog {
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "F512".to_owned(),
        roots: Vec::new(),
        paused: true,
        next_asset_id: assets.iter().map(|asset| asset.id).max().unwrap_or(0) + 1,
        next_tag_id: 1,
        next_person_id: people.iter().map(|(pid, _)| *pid).max().unwrap_or(0) + 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: people
            .into_iter()
            .map(|(pid, name)| (pid, name.to_owned()))
            .collect(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

fn duplicate_asset(id: i64, width: u32, height: u32, rating: i32) -> CatalogAsset {
    CatalogAsset {
        id,
        path: PathBuf::from(format!("photo-{id}.jpg")),
        rel_path: format!("photo-{id}.jpg"),
        file_name: format!("photo-{id}.jpg"),
        kind: AssetKind::Photo,
        width: Some(width),
        height: Some(height),
        content_hash: "same-hash".to_owned(),
        rating,
        duplicate_group: Some("dup-exact-1".to_owned()),
        ..Default::default()
    }
}

fn wait_for_asset_updates(service: &AppService, expected: usize) {
    let events = collect_events_until(service, Duration::from_secs(5), |events| {
        events
            .iter()
            .filter(|event| matches!(event, AppEvent::AssetUpdated { .. }))
            .count()
            >= expected
    });
    assert!(
        events
            .iter()
            .filter(|event| matches!(event, AppEvent::AssetUpdated { .. }))
            .count()
            >= expected,
        "expected {expected} AssetUpdated events: {events:?}"
    );
    std::thread::sleep(Duration::from_millis(50));
}

fn group(service: &AppService) -> uv_app::service::DuplicateGroupView {
    service
        .snapshot()
        .duplicate_groups
        .into_iter()
        .find(|group| group.signature == "10-11-12")
        .expect("duplicate group must be published")
}

fn asset_flag(service: &AppService, id: i64) -> bool {
    service
        .snapshot()
        .assets
        .iter()
        .find(|asset| asset.id == id)
        .unwrap_or_else(|| panic!("asset {id}"))
        .is_best_shot
}

#[test]
fn keep_best_marks_the_others_and_ignore_persists() {
    let workspace = TempWorkspace::new("dups");
    let catalog = catalog_with(
        vec![
            duplicate_asset(10, 4000, 3000, 5),
            duplicate_asset(11, 1920, 1080, 0),
            duplicate_asset(12, 800, 600, 0),
        ],
        Vec::new(),
    );
    assert_eq!(
        duplicate_group_signature(&[12, 10, 11]),
        "10-11-12",
        "signature must not depend on asset order"
    );
    let (service, lib_dir) = open_json_library(&workspace, &catalog);

    let published = group(&service);
    assert_eq!(published.signature, "10-11-12");
    assert_eq!(published.asset_ids.len(), 3);
    assert!(!published.ignored);

    service
        .send(AppCommand::ResolveDuplicateGroup {
            library: LibraryId::new("lib-1"),
            signature: published.signature.clone(),
            action: DuplicateGroupAction::KeepBest,
        })
        .expect("keep best");
    wait_for_asset_updates(&service, 3);
    let published = group(&service);
    assert_eq!(
        published.best_asset_id,
        Some(10),
        "the largest/highest quality asset must be kept"
    );
    assert!(asset_flag(&service, 10));
    assert!(!asset_flag(&service, 11));
    assert!(!asset_flag(&service, 12));

    service
        .send(AppCommand::ResolveDuplicateGroup {
            library: LibraryId::new("lib-1"),
            signature: published.signature.clone(),
            action: DuplicateGroupAction::Ignore,
        })
        .expect("ignore group");
    wait_for_asset_updates(&service, 3);
    assert!(group(&service).ignored);

    let choices_file = lib_dir.join("duplicate_choices.json");
    let raw = fs::read_to_string(&choices_file).expect("choices file must exist");
    assert!(raw.contains("\"signature\": \"10-11-12\""), "{raw}");
    assert!(raw.contains("\"ignored\": true"), "{raw}");

    service.shutdown().expect("shutdown");

    // Reopen: the ignored decision and the kept asset survive the restart.
    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("reopen library");
    let _ = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    std::thread::sleep(Duration::from_millis(80));
    let published = group(&service);
    assert!(published.ignored, "ignore must be persisted");
    assert_eq!(published.best_asset_id, Some(10));

    service
        .send(AppCommand::ResolveDuplicateGroup {
            library: LibraryId::new("lib-1"),
            signature: published.signature,
            action: DuplicateGroupAction::Restore,
        })
        .expect("restore group");
    wait_for_asset_updates(&service, 3);
    assert!(!group(&service).ignored);
    let raw = fs::read_to_string(&choices_file).expect("choices file must exist");
    assert!(!raw.contains("\"ignored\": true"), "{raw}");

    service.shutdown().expect("shutdown");
}

fn face(face_id: i64, person_id: i64) -> FaceSnippet {
    FaceSnippet {
        face_id,
        person_id: Some(person_id),
        bbox: [0.1, 0.1, 0.2, 0.2],
        confidence: 0.95,
        embedding: vec![0.1, 0.2, 0.3],
        locked_person: true,
    }
}

fn person_asset(id: i64, face: FaceSnippet) -> CatalogAsset {
    let person = face.person_id.unwrap_or(0);
    CatalogAsset {
        id,
        path: PathBuf::from(format!("person-{id}.jpg")),
        rel_path: format!("person-{id}.jpg"),
        file_name: format!("person-{id}.jpg"),
        kind: AssetKind::Photo,
        width: Some(1024),
        height: Some(1024),
        content_hash: format!("hash-{id}"),
        people: vec![person],
        faces: vec![face.face_id],
        face_entries: vec![face],
        stages: AssetStages {
            faces: StageProvenance::done(),
            ..AssetStages::default()
        },
        ..Default::default()
    }
}

#[test]
fn rename_inline_and_merge_with_undo_are_service_backed() {
    let workspace = TempWorkspace::new("people");
    let catalog = catalog_with(
        vec![person_asset(1, face(11, 1)), person_asset(2, face(22, 2))],
        vec![(1, "Pessoa 1"), (2, "Pessoa 2")],
    );
    let (service, _lib_dir) = open_json_library(&workspace, &catalog);

    // Inline naming dispatches RenamePerson; the snapshot must show the new name.
    service
        .send(AppCommand::RenamePerson {
            person: 1,
            name: "Ana".to_owned(),
        })
        .expect("rename person");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events.iter().any(|event| {
            matches!(
                event,
                AppEvent::AssetUpdated { .. } | AppEvent::Error { .. }
            )
        })
    });
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, AppEvent::Error { .. })),
        "rename must not fail: {events:?}"
    );
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(
        service.snapshot().people_names.get(&1).map(String::as_str),
        Some("Ana")
    );

    // Suggestion merge (confirmed by the UI) records an undoable merge.
    service
        .send(AppCommand::MergePeople {
            target: 1,
            sources: vec![2],
        })
        .expect("merge people");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::PersonMerged { .. }))
    });
    let merge_ids = events
        .iter()
        .find_map(|event| match event {
            AppEvent::PersonMerged { merge_ids, .. } => Some(merge_ids.clone()),
            _ => None,
        })
        .expect("PersonMerged event");
    assert!(!merge_ids.is_empty());

    service
        .send(AppCommand::UndoMerge {
            library: LibraryId::new("lib-1"),
            merge_id: merge_ids[0],
        })
        .expect("undo merge");
    std::thread::sleep(Duration::from_millis(120));
    assert!(
        service
            .snapshot()
            .people
            .iter()
            .any(|person| person.name == "Pessoa 2"),
        "undo must bring the source person back"
    );

    service.shutdown().expect("shutdown");
}

#[test]
fn smart_folder_edit_and_remove_persist() {
    let workspace = TempWorkspace::new("folders");
    let catalog = catalog_with(Vec::new(), Vec::new());
    let (service, lib_dir) = open_json_library(&workspace, &catalog);

    let original = service
        .snapshot()
        .smart_folders
        .iter()
        .find(|folder| folder.id == "smart.favorites")
        .cloned()
        .expect("default smart folder");

    // Editing reuses the same id, so the service replaces the saved query.
    service.add_smart_folder(uv_app::service::SmartFolder {
        id: original.id.clone(),
        name: "Favoritos renomeados".to_owned(),
        query: "tag:praia".to_owned(),
        ..original.clone()
    });
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SmartFoldersChanged { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SmartFoldersChanged { .. })),
        "edit must publish SmartFoldersChanged: {events:?}"
    );
    std::thread::sleep(Duration::from_millis(80));
    let edited = service
        .snapshot()
        .smart_folders
        .into_iter()
        .find(|folder| folder.id == "smart.favorites")
        .expect("edited folder");
    assert_eq!(edited.name, "Favoritos renomeados");
    assert_eq!(edited.query, "tag:praia");

    // Removal keeps the other folders.
    service.remove_smart_folder("smart.favorites");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SmartFoldersChanged { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SmartFoldersChanged { .. })),
        "remove must publish SmartFoldersChanged: {events:?}"
    );
    std::thread::sleep(Duration::from_millis(80));
    let snapshot = service.snapshot();
    assert!(
        !snapshot
            .smart_folders
            .iter()
            .any(|folder| folder.id == "smart.favorites")
    );
    assert!(!snapshot.smart_folders.is_empty(), "other folders stay");

    service.shutdown().expect("shutdown");
    let raw = fs::read_to_string(lib_dir.join("library.json")).expect("read library.json");
    let reloaded: LibraryCatalog = serde_json::from_str(&raw).expect("parse library.json");
    assert!(
        !reloaded
            .smart_folders
            .iter()
            .any(|folder| folder.id == "smart.favorites"),
        "removal must be persisted"
    );
}
