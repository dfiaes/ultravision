//! F3.9: batch face reclustering with a quality gate, higher merge-suggestion threshold and the
//! `MergePeople` undo log.
//!
//! Every test drives the real `AppService` against a JSON library (the path that has no
//! `library.db`), which is also the documented "JSON keeps working" case: the merge log lives in
//! memory for the session and reclustering only needs the in-memory catalog.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, FaceSnippet, LibraryCatalog,
    PersonClusterView, StageProvenance,
};
use uv_core::{
    AppCommand, AppEvent, AssetKind, FACE_CLUSTER_GROUPING_THRESHOLD, FACE_CLUSTER_MIN_BBOX_SIDE,
    FACE_CLUSTER_MIN_QUALITY, FACE_CLUSTER_SUGGESTION_THRESHOLD, LibraryId,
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
        let path = std::env::temp_dir().join(format!(
            "uv_face_recluster_{name}_{}_{}",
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

fn spawn_service() -> AppService {
    AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    })
}

/// Creates an empty library, writes `catalog` as its `library.json` and opens it.
fn open_json_library(workspace: &TempWorkspace, catalog: &LibraryCatalog) -> (AppService, PathBuf) {
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string_pretty(catalog).expect("serialize catalog"),
    )
    .expect("write library.json");
    let service = spawn_service();
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let events = collect_events_until(&service, Duration::from_secs(10), |events| {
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
    (service, lib_dir)
}

fn face(
    face_id: i64,
    person_id: Option<i64>,
    bbox: [f32; 4],
    confidence: f32,
    embedding: Vec<f32>,
    locked_person: bool,
) -> FaceSnippet {
    FaceSnippet {
        face_id,
        person_id,
        bbox,
        confidence,
        embedding,
        locked_person,
    }
}

fn asset_with_faces(root: &Path, id: i64, name: &str, faces: Vec<FaceSnippet>) -> CatalogAsset {
    let people: Vec<i64> =
        faces
            .iter()
            .filter_map(|face| face.person_id)
            .fold(Vec::new(), |mut acc, pid| {
                if !acc.contains(&pid) {
                    acc.push(pid);
                }
                acc
            });
    let face_ids: Vec<i64> = faces.iter().map(|face| face.face_id).collect();
    let stages = AssetStages {
        faces: StageProvenance::done(),
        ..AssetStages::default()
    };
    CatalogAsset {
        id,
        path: root.join(name),
        rel_path: name.to_owned(),
        file_name: name.to_owned(),
        kind: AssetKind::Photo,
        file_size_bytes: 2048,
        modified_at_ms: 1_700_000_000_000,
        width: Some(1024),
        height: Some(1024),
        content_hash: format!("hash-{id}"),
        faces: face_ids,
        people,
        face_entries: faces,
        stages,
        ..Default::default()
    }
}

fn catalog(root: &Path, assets: Vec<CatalogAsset>, people: Vec<(i64, &str)>) -> LibraryCatalog {
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Rostos".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: assets.iter().map(|asset| asset.id).max().unwrap_or(0) + 1,
        next_tag_id: 1,
        next_person_id: people.iter().map(|(pid, _)| *pid).max().unwrap_or(0) + 1,
        next_face_id: assets
            .iter()
            .flat_map(|asset| asset.face_entries.iter())
            .map(|face| face.face_id)
            .max()
            .unwrap_or(0)
            + 1,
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

fn person(people: &[PersonClusterView], id: i64) -> &PersonClusterView {
    people
        .iter()
        .find(|person| person.person_id == id)
        .unwrap_or_else(|| panic!("person {id} must be in the snapshot"))
}

/// F3.9: merging A->B records the merge, and undoing it puts the faces back into a re-created A
/// while B keeps its own faces.
#[test]
fn undo_merge_restores_faces_and_recreates_the_source_person() {
    let workspace = TempWorkspace::new("undo");
    let root = workspace.path.join("fotos");
    fs::create_dir_all(&root).expect("create root");
    let catalog = catalog(
        &root,
        vec![
            asset_with_faces(
                &root,
                1,
                "carlos.png",
                vec![face(
                    101,
                    Some(1),
                    [0.1, 0.1, 0.2, 0.2],
                    0.9,
                    vec![1.0, 0.0, 0.0],
                    false,
                )],
            ),
            asset_with_faces(
                &root,
                2,
                "carlao.png",
                vec![face(
                    102,
                    Some(2),
                    [0.3, 0.3, 0.2, 0.2],
                    0.9,
                    vec![0.6, 0.8, 0.0],
                    false,
                )],
            ),
        ],
        vec![(1, "Carlos"), (2, "Carlão")],
    );
    let (service, _lib_dir) = open_json_library(&workspace, &catalog);
    let library = LibraryId::new("lib-1");

    service
        .send(AppCommand::MergePeople {
            target: 1,
            sources: vec![2],
        })
        .expect("send merge");
    wait_until(Duration::from_secs(10), "the merge to apply", || {
        let snapshot = service.snapshot();
        !snapshot.person_merges.is_empty()
            && snapshot
                .assets
                .iter()
                .all(|asset| !asset.people.contains(&2))
    });

    let merged = service.snapshot();
    assert_eq!(
        merged.people.len(),
        1,
        "the source person must be gone after the merge"
    );
    let record = merged.person_merges.first().cloned().expect("merge record");
    assert_eq!(record.target_person_id, 1);
    assert_eq!(record.source_person_id, 2);
    assert_eq!(record.source_name, "Carlão");
    assert_eq!(
        record.faces.len(),
        1,
        "the merge log must record the moved face"
    );
    assert_eq!(record.faces[0].face_id, 102);
    assert!(!record.is_undone());
    let carlao_asset = merged
        .assets
        .iter()
        .find(|asset| asset.id == 2)
        .expect("asset 2");
    assert_eq!(carlao_asset.face_entries[0].person_id, Some(1));
    assert!(
        carlao_asset.face_entries[0].locked_person,
        "a merge pins the moved faces"
    );

    service
        .send(AppCommand::UndoMerge {
            library: library.clone(),
            merge_id: record.id,
        })
        .expect("send undo merge");
    wait_until(Duration::from_secs(10), "the merge to be undone", || {
        service
            .snapshot()
            .person_merges
            .first()
            .is_some_and(|record| record.is_undone())
    });

    let undone = service.snapshot();
    let restored = undone
        .assets
        .iter()
        .find(|asset| asset.id == 2)
        .expect("asset 2");
    let restored_person = restored.face_entries[0]
        .person_id
        .expect("the moved face must have a person again");
    assert_ne!(restored_person, 1, "the face must leave the target person");
    assert!(
        !restored.face_entries[0].locked_person,
        "the undo must restore the previous pin state"
    );
    let carlos = undone
        .assets
        .iter()
        .find(|asset| asset.id == 1)
        .expect("asset 1");
    assert_eq!(
        carlos.face_entries[0].person_id,
        Some(1),
        "the target keeps its own faces"
    );
    assert_eq!(
        undone
            .people_names
            .get(&restored_person)
            .map(String::as_str),
        Some("Carlão"),
        "the source person must be re-created with its old name"
    );
    assert_eq!(
        undone.people_names.get(&1).map(String::as_str),
        Some("Carlos")
    );
    assert_eq!(undone.people.len(), 2);

    // Undoing twice is a clear error, never a silent data change.
    service.drain_events();
    service
        .send(AppCommand::UndoMerge {
            library,
            merge_id: record.id,
        })
        .expect("send second undo");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::Error { .. }))
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::Error { message } if message.contains("já foi desfeita")
        )),
        "a second undo must report a clear error: {events:?}"
    );

    service.shutdown().expect("shutdown");
}

/// F3.9: the batch reclustering filters low-quality faces (confidence/bbox), keeps pinned faces
/// and user-given names, and reports what it did.
#[test]
fn batch_recluster_filters_low_quality_faces_and_keeps_pins() {
    let workspace = TempWorkspace::new("recluster");
    let root = workspace.path.join("fotos");
    fs::create_dir_all(&root).expect("create root");
    let faces = vec![
        face(
            1,
            None,
            [0.10, 0.10, 0.20, 0.20],
            0.95,
            vec![1.0, 0.0, 0.0],
            false,
        ),
        face(
            2,
            None,
            [0.50, 0.10, 0.20, 0.20],
            0.93,
            vec![1.0, 0.0, 0.0],
            false,
        ),
        // Low detector confidence: no reliable identity.
        face(
            3,
            None,
            [0.10, 0.50, 0.20, 0.20],
            0.30,
            vec![0.0, 1.0, 0.0],
            false,
        ),
        // Tiny bbox: below the minimum side.
        face(
            4,
            None,
            [0.90, 0.90, 0.01, 0.01],
            0.99,
            vec![0.0, 0.0, 1.0],
            false,
        ),
        // Pinned by the user: never filtered, never reassigned.
        face(
            5,
            Some(1),
            [0.30, 0.30, 0.05, 0.05],
            0.10,
            vec![0.2, 0.2, 0.96],
            true,
        ),
    ];
    let catalog = catalog(
        &root,
        vec![asset_with_faces(&root, 1, "grupo.png", faces)],
        vec![(1, "Ana")],
    );
    let (service, _lib_dir) = open_json_library(&workspace, &catalog);
    let library = LibraryId::new("lib-1");

    service
        .send(AppCommand::ReclusterFaces {
            library: library.clone(),
            min_quality: None,
        })
        .expect("send recluster");
    wait_until(Duration::from_secs(10), "the recluster report", || {
        service.snapshot().face_recluster_report.is_some()
    });

    let snapshot = service.snapshot();
    let report = snapshot
        .face_recluster_report
        .clone()
        .expect("recluster report");
    assert_eq!(report.faces_total, 5);
    assert_eq!(report.faces_filtered, 2, "confidence and bbox filters");
    assert_eq!(report.faces_eligible, 3);
    assert_eq!(report.faces_clustered, 3);
    assert_eq!(report.min_quality, FACE_CLUSTER_MIN_QUALITY);
    assert_eq!(report.min_bbox_side, FACE_CLUSTER_MIN_BBOX_SIDE);
    assert_eq!(report.grouping_threshold, FACE_CLUSTER_GROUPING_THRESHOLD);
    assert_eq!(
        report.suggestion_threshold,
        FACE_CLUSTER_SUGGESTION_THRESHOLD
    );
    assert_eq!(report.people_before, 1);

    let asset = &snapshot.assets[0];
    let by_id = |face_id: i64| {
        asset
            .face_entries
            .iter()
            .find(|face| face.face_id == face_id)
            .unwrap_or_else(|| panic!("face {face_id} must exist"))
    };
    let first = by_id(1)
        .person_id
        .expect("a high-quality face must be clustered");
    assert_eq!(
        by_id(2).person_id,
        Some(first),
        "identical embeddings must share a person"
    );
    assert_eq!(
        by_id(3).person_id,
        None,
        "a low-confidence face must stay unassigned"
    );
    assert_eq!(by_id(4).person_id, None, "a tiny face must stay unassigned");
    assert_eq!(
        by_id(5).person_id,
        Some(1),
        "a pinned face must keep its person"
    );
    assert!(by_id(5).locked_person);
    assert_eq!(
        snapshot.people_names.get(&1).map(String::as_str),
        Some("Ana"),
        "a user-given name must survive the batch"
    );

    // The final progress line carries the summary for the existing UI.
    service.drain_events();
    service
        .send(AppCommand::ReclusterFaces {
            library,
            min_quality: Some(0.99),
        })
        .expect("send strict recluster");
    let events = collect_events_until(&service, Duration::from_secs(10), |events| {
        events.iter().any(|event| {
            matches!(
                event,
                AppEvent::ScanProgress { current: Some(text), .. } if text.starts_with("Rostos:")
            )
        })
    });
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::ScanProgress { current: Some(text), .. } if text.starts_with("Rostos:")
        )),
        "the batch must publish a summary line: {events:?}"
    );
    assert_eq!(
        service
            .snapshot()
            .face_recluster_report
            .expect("strict report")
            .min_quality,
        0.99,
        "an explicit min_quality must override the default"
    );

    service.shutdown().expect("shutdown");
}

/// F3.9: the suggestion threshold is strictly higher than the grouping threshold, and a pair of
/// people at ~0.6 cosine is *not* suggested while a ~0.8 pair is.
#[test]
fn merge_suggestions_require_a_higher_score_than_grouping() {
    let grouping = FACE_CLUSTER_GROUPING_THRESHOLD;
    let suggestion = FACE_CLUSTER_SUGGESTION_THRESHOLD;
    assert!(
        suggestion > grouping,
        "suggesting a destructive merge must be stricter than grouping"
    );

    let workspace = TempWorkspace::new("suggestions");
    let root = workspace.path.join("fotos");
    fs::create_dir_all(&root).expect("create root");
    let faces = vec![
        face(
            1,
            Some(1),
            [0.1, 0.1, 0.2, 0.2],
            0.9,
            vec![1.0, 0.0, 0.0],
            false,
        ),
        // cos(Ana, Bia) = 0.6: above grouping, below the suggestion bar.
        face(
            2,
            Some(2),
            [0.3, 0.1, 0.2, 0.2],
            0.9,
            vec![0.6, 0.8, 0.0],
            false,
        ),
        // cos(Ana, Caio) = 0.8: suggested.
        face(
            3,
            Some(3),
            [0.5, 0.1, 0.2, 0.2],
            0.9,
            vec![0.8, 0.6, 0.0],
            false,
        ),
    ];
    let catalog = catalog(
        &root,
        vec![asset_with_faces(&root, 1, "pessoas.png", faces)],
        vec![(1, "Ana"), (2, "Bia"), (3, "Caio")],
    );
    let (service, _lib_dir) = open_json_library(&workspace, &catalog);

    let snapshot = service.snapshot();
    let ana = person(&snapshot.people, 1);
    assert!(
        !ana.suggested_merges
            .iter()
            .any(|suggestion| suggestion.person_id == 2),
        "0.6 cosine must not suggest a merge: {:?}",
        ana.suggested_merges
    );
    let caio = ana
        .suggested_merges
        .iter()
        .find(|suggestion| suggestion.person_id == 3)
        .expect("0.8 cosine must suggest a merge");
    assert!(
        (caio.similarity - 0.8).abs() < 1e-3,
        "similarity must be the real cosine, got {}",
        caio.similarity
    );
    assert_eq!(
        snapshot.people.len(),
        3,
        "suggestions must never merge people by themselves"
    );

    service.shutdown().expect("shutdown");
}
