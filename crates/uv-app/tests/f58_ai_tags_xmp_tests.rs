//! F5.8: AI tag editing (remove/correct/promote) and XMP sidecar export.
//!
//! The tag tests run against a real `library.db` because the requirement is that the edit reaches
//! `asset_tags` with the right `source` and the FTS index. The XMP tests run on a JSON library so
//! the sidecar file is the only artifact under test.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, CatalogDbStore, LibraryCatalog,
    StageProvenance, StageStatus, XmpSidecarOutcome, render_xmp_sidecar, write_xmp_sidecar,
};
use uv_core::{AppCommand, AppEvent, AssetKind, LibraryId, model_ids};
use uv_db::SearchRepo;

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv_f58_{name}_{nanos}"));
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

fn pending_stage() -> StageProvenance {
    StageProvenance::default()
}

fn sample_asset(root: &Path) -> CatalogAsset {
    CatalogAsset {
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
        thumb_256_path: None,
        thumb_1024_path: None,
        preview_unavailable: true,
        adult_score: None,
        adult_score_model: None,
        ai_caption: Some("uma praia ao pôr do sol".to_owned()),
        ai_tags: vec![
            "praia".to_owned(),
            "oceano".to_owned(),
            "por do sol".to_owned(),
        ],
        rating: 4,
        favorite: true,
        tags: vec![1],
        people: vec![3],
        faces: Vec::new(),
        transcript_segments: Vec::new(),
        ocr_blocks: Vec::new(),
        scenes: Vec::new(),
        face_entries: Vec::new(),
        duplicate_group: None,
        best_shot_score: 0.0,
        is_best_shot: false,
        text_blob: String::new(),
        visual_vec_f32: None,
        xmp_exported: false,
        vlm_done: true,
        ocr_done: false,
        faces_done: false,
        asr_done: false,
        scenes_done: false,
        stages: AssetStages {
            visual_embedding: pending_stage(),
            caption: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
            tags: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
            ocr: pending_stage(),
            faces: pending_stage(),
            asr: pending_stage(),
            scenes: pending_stage(),
        },
    }
}

fn sample_catalog(root: &Path) -> LibraryCatalog {
    let mut tags = std::collections::HashMap::new();
    tags.insert(1, "viagem".to_owned());
    let mut people = std::collections::HashMap::new();
    people.insert(3, "Ana".to_owned());
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "F58".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: 2,
        next_tag_id: 2,
        next_person_id: 4,
        next_face_id: 1,
        assets: vec![sample_asset(root)],
        detached_assets: Vec::new(),
        tags,
        people,
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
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
    std::thread::sleep(Duration::from_millis(80));
}

fn wait_for_asset_update(service: &AppService) {
    let events = collect_events_until(service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { .. })),
        "edit must publish AssetUpdated: {events:?}"
    );
    std::thread::sleep(Duration::from_millis(40));
}

fn asset_ai_tags(service: &AppService) -> Vec<String> {
    let mut tags = service
        .snapshot()
        .assets
        .iter()
        .find(|asset| asset.id == 1)
        .expect("asset 1")
        .ai_tags
        .clone();
    // The DB loads tags ordered by name; sort so the assertions do not depend on that order.
    tags.sort();
    tags
}

/// `(tag name, source, model id)` rows of the sample asset, ordered by tag name.
fn db_tag_rows(db_path: &Path) -> Vec<(String, String, Option<String>)> {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    let mut stmt = conn
        .prepare(
            "SELECT t.name, at.source, at.model_id
             FROM asset_tags at
             JOIN tags t ON t.id = at.tag_id
             JOIN assets a ON a.id = at.asset_id
             WHERE a.file_name = 'praia.jpg'
             ORDER BY t.name",
        )
        .expect("prepare tag query");
    stmt.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
        ))
    })
    .expect("query tag rows")
    .collect::<Result<Vec<_>, _>>()
    .expect("collect tag rows")
}

fn fts_file_names(db_path: &Path, query: &str) -> Vec<String> {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    SearchRepo::search_asset_fts(&conn, query, 10)
        .expect("fts query")
        .into_iter()
        .map(|hit| hit.file_name)
        .collect()
}

/// The `tags` column of the sample asset's FTS row.
fn fts_tags(db_path: &Path) -> String {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    conn.query_row(
        "SELECT af.tags FROM asset_fts af JOIN assets a ON a.id = af.rowid WHERE a.file_name = 'praia.jpg'",
        [],
        |row| row.get::<_, String>(0),
    )
    .expect("read fts tags")
}

#[test]
fn ai_tag_edits_persist_with_source_and_update_fts() {
    let workspace = TempWorkspace::new("tags");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");
    fs::write(root.join("praia.jpg"), b"not really a jpeg").expect("write media file");

    let catalog = sample_catalog(&root);
    let db_path = lib_dir.join("library.db");
    {
        let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
        store.save(&catalog).expect("seed library.db");
    }

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open library");
    wait_for_library(&service);

    assert_eq!(asset_ai_tags(&service).len(), 3);
    assert_eq!(
        asset_ai_tags(&service),
        vec![
            "oceano".to_owned(),
            "por do sol".to_owned(),
            "praia".to_owned()
        ]
    );
    let rows = db_tag_rows(&db_path);
    assert_eq!(
        rows.iter().map(|row| row.0.as_str()).collect::<Vec<_>>(),
        vec!["oceano", "por do sol", "praia", "viagem"]
    );
    assert!(
        rows.iter()
            .any(|row| row.0 == "viagem" && row.1 == "manual"),
        "manual tag must be user-owned: {rows:?}"
    );

    // Remove one AI tag: only that row disappears and FTS stops matching it.
    service
        .send(AppCommand::RemoveAiTag {
            asset: 1,
            tag: "oceano".to_owned(),
        })
        .expect("remove ai tag");
    wait_for_asset_update(&service);
    assert_eq!(
        asset_ai_tags(&service),
        vec!["por do sol".to_owned(), "praia".to_owned()]
    );
    assert!(fts_file_names(&db_path, "oceano").is_empty());
    assert_eq!(fts_file_names(&db_path, "praia"), vec!["praia.jpg"]);
    let rows = db_tag_rows(&db_path);
    assert!(!rows.iter().any(|row| row.0 == "oceano"), "{rows:?}");

    // Correct one AI tag: the other evidence keeps its row and its model provenance.
    let before: Vec<(String, String, Option<String>)> = rows
        .iter()
        .filter(|row| row.0 == "por do sol")
        .cloned()
        .collect();
    service
        .send(AppCommand::RenameAiTag {
            asset: 1,
            from: "praia".to_owned(),
            to: "litoral".to_owned(),
        })
        .expect("rename ai tag");
    wait_for_asset_update(&service);
    assert_eq!(
        asset_ai_tags(&service),
        vec!["litoral".to_owned(), "por do sol".to_owned()]
    );
    let rows = db_tag_rows(&db_path);
    assert!(!rows.iter().any(|row| row.0 == "praia"), "{rows:?}");
    assert!(rows.iter().any(|row| row.0 == "litoral" && row.1 == "ai"));
    assert_eq!(
        rows.iter()
            .filter(|row| row.0 == "por do sol")
            .cloned()
            .collect::<Vec<_>>(),
        before,
        "correcting one AI tag must not rewrite the evidence of the others"
    );
    assert_eq!(fts_file_names(&db_path, "litoral"), vec!["praia.jpg"]);
    let tags_fts = fts_tags(&db_path);
    assert!(tags_fts.contains("litoral"), "{tags_fts}");
    assert!(
        !tags_fts.contains("praia"),
        "the corrected tag must leave the FTS row: {tags_fts}"
    );

    // Promote to manual: user-owned source, removed from the AI list.
    service
        .send(AppCommand::PromoteAiTag {
            asset: 1,
            tag: "por do sol".to_owned(),
        })
        .expect("promote ai tag");
    wait_for_asset_update(&service);
    assert_eq!(asset_ai_tags(&service), vec!["litoral".to_owned()]);
    let snapshot = service.snapshot();
    let asset = snapshot
        .assets
        .iter()
        .find(|asset| asset.id == 1)
        .expect("asset 1");
    let promoted_id = asset
        .tags
        .iter()
        .copied()
        .find(|id| {
            snapshot
                .tags
                .get(id)
                .is_some_and(|name| name == "por do sol")
        })
        .expect("promoted manual tag id");
    assert!(asset.tags.contains(&promoted_id));
    let rows = db_tag_rows(&db_path);
    assert!(
        rows.iter()
            .any(|row| row.0 == "por do sol" && row.1 == "manual"),
        "promoted tag must be manual: {rows:?}"
    );

    service.shutdown().expect("shutdown");
}

#[test]
fn xmp_sidecar_holds_real_fields_is_idempotent_and_preserves_foreign_files() {
    let workspace = TempWorkspace::new("xmp");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");
    fs::write(root.join("praia.jpg"), b"not really a jpeg").expect("write media file");

    let catalog = sample_catalog(&root);
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string(&catalog).expect("serialize catalog"),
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
    wait_for_library(&service);

    let sidecar = root.join("praia.jpg.xmp");
    service
        .send(AppCommand::ExportXmp { assets: vec![1] })
        .expect("export xmp");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::XmpExported { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::XmpExported { written: 1, .. })),
        "one sidecar must be written: {events:?}"
    );
    let first = fs::read_to_string(&sidecar).expect("read xmp");

    assert!(first.contains("<xmp:Rating>4</xmp:Rating>"));
    assert!(first.contains("<ultravision:Favorite>true</ultravision:Favorite>"));
    assert!(first.contains("<rdf:li>viagem</rdf:li>"), "manual tag");
    assert!(first.contains("<rdf:li>praia</rdf:li>"), "AI tag");
    assert!(first.contains("<dc:description>"), "real caption");
    assert!(first.contains("uma praia ao pôr do sol"));
    assert!(first.contains("<Iptc4xmpExt:PersonInImage>"));
    assert!(first.contains("<rdf:li>Ana</rdf:li>"));
    assert!(first.contains("<exif:GPSLatitude>-23.500000</exif:GPSLatitude>"));
    assert!(
        !first.contains("<dc:title>"),
        "the file name must never be exported as a caption"
    );
    assert!(
        !first.contains(">praia.jpg</rdf:li>"),
        "the file name must never be invented as a title"
    );

    // Re-export is idempotent: same bytes, no temporary file left behind.
    service
        .send(AppCommand::ExportXmp { assets: vec![1] })
        .expect("re-export xmp");
    let _ = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::XmpExported { .. }))
    });
    assert_eq!(fs::read_to_string(&sidecar).expect("read xmp again"), first);
    assert!(!root.join("praia.jpg.xmp.tmp").exists());

    // A sidecar owned by another tool is preserved untouched.
    fs::write(&sidecar, "<?xpacket?><foreign>lightroom</foreign>").expect("write foreign xmp");
    service
        .send(AppCommand::ExportXmp { assets: vec![1] })
        .expect("export over foreign xmp");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::XmpExported { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::XmpExported { preserved: 1, .. })),
        "foreign sidecar must be reported as preserved: {events:?}"
    );
    assert_eq!(
        fs::read_to_string(&sidecar).expect("read foreign xmp"),
        "<?xpacket?><foreign>lightroom</foreign>"
    );
    assert!(
        !service
            .snapshot()
            .assets
            .iter()
            .find(|asset| asset.id == 1)
            .expect("asset 1")
            .xmp_exported,
        "a preserved foreign sidecar must not be marked as exported by us"
    );

    service.shutdown().expect("shutdown");
}

#[test]
fn xmp_writer_updates_our_own_sidecar_and_reports_unchanged() {
    let workspace = TempWorkspace::new("xmp_writer");
    let sidecar = workspace.path.join("photo.jpg.xmp");
    let xml = render_xmp_sidecar(
        &sample_asset(&workspace.path),
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(
        write_xmp_sidecar(&sidecar, &xml).expect("first write"),
        XmpSidecarOutcome::Written
    );
    assert_eq!(
        write_xmp_sidecar(&sidecar, &xml).expect("idempotent write"),
        XmpSidecarOutcome::Unchanged
    );
    let updated = xml.replace("<xmp:Rating>4</xmp:Rating>", "<xmp:Rating>2</xmp:Rating>");
    assert_eq!(
        write_xmp_sidecar(&sidecar, &updated).expect("update write"),
        XmpSidecarOutcome::Written
    );
    let written = fs::read_to_string(&sidecar).expect("read updated sidecar");
    assert!(written.contains("<xmp:Rating>2</xmp:Rating>"));
}

#[test]
fn unverified_caption_is_not_exported() {
    let workspace = TempWorkspace::new("xmp_caption");
    let mut asset = sample_asset(&workspace.path);
    asset.stages.caption = pending_stage();
    let xml = render_xmp_sidecar(
        &asset,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert!(!xml.contains("<dc:description>"));
    assert!(!xml.contains("uma praia ao pôr do sol"));
}
