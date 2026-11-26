//! F2.4: `library.db` is the durable source of truth for the app catalog.
//!
//! These tests exercise the real store and the real `AppService`: a catalog is written to a
//! temporary DB, read back, and then opened by the service **without any `library.json`**.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_app::service::{
    AppService, AppServiceConfig, AssetStages, CatalogAsset, CatalogDbStore, CustomTag,
    DbWriterDiagnostics, FaceSnippet, LibraryCatalog, OcrSnippet, SceneSnippet, StageProvenance,
    StageStatus, TranscriptSnippet, backfill_adult_scores,
};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetKind, CancelToken, EvalFeedbackUpdate,
    EvalFeedbackVerdict, LibraryId, Moment, SearchMode, SearchRequest, SearchToken, TextRole,
    VolumeKind, VolumeState, dequantize_i8, model_ids,
};
use uv_db::{
    AssetRepo, EvalFeedbackRepo, StageStatusRecord, StageStatusRepo, TagAlbumRepo, VolumeRecord,
    VolumeRepo,
};
use uv_ml::{EmbeddingGemma2Embedder, ModelLoadPolicy, ModelManagerConfig, OrtModelManager};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv_db_catalog_{name}_{nanos}"));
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

fn skipped_stage() -> StageProvenance {
    StageProvenance::skipped("desabilitado")
}

fn sample_catalog(root: &Path) -> LibraryCatalog {
    let mut stages = AssetStages {
        visual_embedding: done_stage(model_ids::EMBED_GEMMA2_VISION.as_str()),
        caption: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
        tags: done_stage(model_ids::VLM_FLORENCE2_BASE.as_str()),
        faces: done_stage(model_ids::FACE_SCRFD_2_5G.as_str()),
        ocr: skipped_stage(),
        asr: skipped_stage(),
        scenes: skipped_stage(),
    };
    stages.ocr.provider = Some("cpu".to_owned());

    let photo = CatalogAsset {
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
        thumb_256_path: Some("thumbs/aa/256.jpg".to_owned()),
        thumb_1024_path: Some("thumbs/aa/1024.jpg".to_owned()),
        preview_unavailable: true,
        adult_score: Some(0.87),
        adult_score_model: Some("siglip2-base-224@1.1@fp16#adult-score@1.0".to_owned()),
        ai_caption: Some("uma praia ao pôr do sol".to_owned()),
        ai_tags: vec!["oceano".to_owned(), "pôr do sol".to_owned()],
        rating: 4,
        favorite: true,
        tags: vec![7],
        people: vec![3],
        faces: vec![11],
        transcript_segments: Vec::new(),
        ocr_blocks: Vec::new(),
        scenes: Vec::new(),
        face_entries: vec![FaceSnippet {
            face_id: 11,
            person_id: Some(3),
            bbox: [0.10, 0.20, 0.30, 0.40],
            confidence: 0.97,
            embedding: vec![0.10, 0.20, 0.30],
            locked_person: true,
        }],
        duplicate_group: None,
        best_shot_score: 0.0,
        is_best_shot: false,
        text_blob: String::new(),
        visual_vec_f32: Some(vec![0.5, 0.25, -0.125, 1.0]),
        xmp_exported: false,
        vlm_done: true,
        ocr_done: false,
        faces_done: true,
        asr_done: false,
        scenes_done: false,
        stages,
    };

    let video = CatalogAsset {
        id: 2,
        path: root.join("sub").join("viagem.mp4"),
        rel_path: "sub/viagem.mp4".to_owned(),
        file_name: "viagem.mp4".to_owned(),
        kind: AssetKind::Video,
        file_size_bytes: 8192,
        modified_at_ms: 1_700_100_000_000,
        width: Some(1920),
        height: Some(1080),
        duration_ms: Some(15_000),
        captured_at_ms: Some(1_699_100_000_000),
        content_hash: String::new(),
        thumb_256_path: Some("thumbs/bb/256.jpg".to_owned()),
        thumb_1024_path: None,
        rating: 0,
        favorite: false,
        stages: AssetStages {
            visual_embedding: skipped_stage(),
            caption: skipped_stage(),
            tags: skipped_stage(),
            ocr: skipped_stage(),
            faces: skipped_stage(),
            asr: skipped_stage(),
            scenes: skipped_stage(),
        },
        ..CatalogAsset::default()
    };

    let mut tags = HashMap::new();
    tags.insert(7, "viagem".to_owned());
    let mut people = HashMap::new();
    people.insert(3, "Ana".to_owned());

    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Biblioteca DB".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: 3,
        next_tag_id: 8,
        next_person_id: 4,
        next_face_id: 12,
        assets: vec![photo, video],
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
            if stop(&events) {
                return events;
            }
        }
    }
    events
}

#[test]
fn extended_length_roots_round_trip_to_plain_windows_paths() {
    let workspace = TempWorkspace::new("extended_paths");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    // Folder pickers return `\\?\E:\...`; the DB stores `root:<path>` and the round-trip used to
    // hand back `//?/E:/...`, which `image::open`/Explorer rejected.
    let extended = std::path::PathBuf::from(format!(r"\\?\{}", root.display()));
    let catalog = sample_catalog(&extended);
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog");
    let loaded = store.load().expect("load catalog");

    assert_eq!(loaded.roots, vec![root.clone()]);
    for asset in &loaded.assets {
        assert!(
            asset.path.starts_with(&root),
            "path must be normalized, got {}",
            asset.path.display()
        );
        assert!(
            !asset.path.to_string_lossy().contains(r"\\?\"),
            "extended prefix leaked into {}",
            asset.path.display()
        );
    }
}

#[test]
fn removed_roots_are_not_resurrected_from_stale_volume_rows() {
    let workspace = TempWorkspace::new("stale_root_volume");
    let root = workspace.path.join("pt1");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");

    let catalog = sample_catalog(&root);
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog");

    // Simulate a parent folder registered by an older build/scan: a `root:` volume with no assets.
    {
        let conn = uv_db::open_rw(&db_path).expect("open db");
        VolumeRepo::upsert(
            &conn,
            &VolumeRecord {
                id: "root:E:/download".to_owned(),
                label: "download".to_owned(),
                kind: VolumeKind::Fixed,
                serial: None,
                mount_path: Some("E:/download".to_owned()),
                fs: None,
                total_bytes: None,
                free_bytes: None,
                last_seen_at: None,
                state: VolumeState::Online,
            },
        )
        .expect("insert stale root volume");
    }

    let loaded = store.load().expect("load catalog");
    assert_eq!(
        loaded.roots,
        vec![root.clone()],
        "only the roots in catalog metadata may be loaded"
    );

    // A full save prunes the stale `root:` volume because no asset references it.
    store.save(&loaded).expect("save catalog again");
    let conn = uv_db::open_rw(&db_path).expect("open db");
    assert!(
        VolumeRepo::get(&conn, "root:E:/download")
            .expect("read volume")
            .is_none(),
        "stale root volume must be deleted"
    );
}

#[test]
fn catalog_round_trips_through_library_db() {
    let workspace = TempWorkspace::new("round_trip");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = sample_catalog(&root);
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog to library.db");
    assert!(db_path.is_file(), "library.db must exist after save");

    let loaded = store.load().expect("load catalog from library.db");

    // Counts and identity.
    assert_eq!(loaded.assets.len(), 2);
    assert!(loaded.detached_assets.is_empty());
    assert_eq!(loaded.roots, vec![root.clone()]);
    assert_eq!(loaded.name, "Biblioteca DB");
    assert_eq!(loaded.library_id, LibraryId::new("lib-1"));
    assert!(loaded.paused);
    assert_eq!(
        loaded
            .assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![1, 2],
        "catalog asset ids must survive the round trip"
    );
    assert_eq!(loaded.next_asset_id, 3);
    assert_eq!(loaded.next_face_id, 12);

    let photo = loaded
        .assets
        .iter()
        .find(|asset| asset.id == 1)
        .expect("photo");
    assert_eq!(photo.rating, 4);
    assert!(photo.favorite);
    assert_eq!(photo.width, Some(4000));
    assert_eq!(photo.height, Some(3000));
    assert_eq!(photo.content_hash, "0123456789abcdef");
    assert_eq!(photo.camera_model.as_deref(), Some("X-T5"));
    assert_eq!(photo.dominant_color.as_deref(), Some("#3366aa"));
    assert_eq!(photo.thumb_256_path.as_deref(), Some("thumbs/aa/256.jpg"));
    assert_eq!(photo.thumb_1024_path.as_deref(), Some("thumbs/aa/1024.jpg"));
    assert_eq!(photo.path, root.join("praia.jpg"));
    assert_eq!(photo.rel_path, "praia.jpg");

    // Manual + AI tags.
    assert_eq!(photo.tags.len(), 1);
    let manual_tag_name = loaded.tags.get(&photo.tags[0]).expect("manual tag name");
    assert_eq!(manual_tag_name, "viagem");
    assert_eq!(photo.ai_tags, vec!["oceano", "pôr do sol"]);
    assert!(
        photo.preview_unavailable,
        "the F0.9 'sem preview' marker must survive the round trip"
    );

    // People and faces.
    assert_eq!(loaded.people.len(), 1);
    let (ana_id, ana_name) = loaded.people.iter().next().expect("person");
    assert_eq!(ana_name, "Ana");
    assert_eq!(photo.people, vec![*ana_id]);
    assert_eq!(photo.face_entries.len(), 1);
    let face = &photo.face_entries[0];
    assert_eq!(face.person_id, Some(*ana_id));
    assert_eq!(face.bbox, [0.10, 0.20, 0.30, 0.40]);
    assert_eq!(face.embedding, vec![0.10, 0.20, 0.30]);
    assert!((face.confidence - 0.97).abs() < 1e-6);
    assert!(
        face.locked_person,
        "the pinned identity must survive the round trip"
    );

    // The DB row keeps corners, not the `[x1, y1, largura, altura]` pair the app uses.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db for verification");
        let (x1, y1, x2, y2): (f64, f64, f64, f64) = conn
            .query_row(
                "SELECT f.x1, f.y1, f.x2, f.y2
                 FROM faces f JOIN assets a ON a.id = f.asset_id
                 WHERE a.rel_path = 'praia.jpg'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .expect("read face bbox");
        assert!((x1 - 0.1).abs() < 1e-6);
        assert!((y1 - 0.2).abs() < 1e-6);
        assert!(
            (x2 - 0.4).abs() < 1e-6,
            "x2 must be x1 + largura (0.1 + 0.3)"
        );
        assert!(
            (y2 - 0.6).abs() < 1e-6,
            "y2 must be y1 + altura (0.2 + 0.4)"
        );
        let locked: i64 = conn
            .query_row(
                "SELECT f.locked_person
                 FROM faces f JOIN assets a ON a.id = f.asset_id
                 WHERE a.rel_path = 'praia.jpg'",
                [],
                |row| row.get(0),
            )
            .expect("read locked_person");
        assert_eq!(locked, 1);
        let report = uv_db::db_check(&conn).expect("db_check");
        assert_eq!(report.schema_version, 10);
    }

    // Stage provenance and artifacts.
    assert_eq!(photo.stages.visual_embedding.status, StageStatus::Done);
    assert_eq!(
        photo.stages.visual_embedding.model_id.as_deref(),
        Some(model_ids::EMBED_GEMMA2_VISION.as_str())
    );
    assert_eq!(photo.stages.caption.status, StageStatus::Done);
    assert_eq!(photo.stages.ocr.status, StageStatus::Skipped);
    assert_eq!(photo.ai_caption.as_deref(), Some("uma praia ao pôr do sol"));
    assert_eq!(photo.visual_vec_f32, Some(vec![0.5, 0.25, -0.125, 1.0]));
    assert_eq!(
        photo.adult_score_model.as_deref(),
        Some("siglip2-base-224@1.1@fp16#adult-score@1.0")
    );
    let adult_score = photo.adult_score.expect("adult score must round trip");
    assert!((adult_score - 0.87).abs() < 1e-6);
    assert!(photo.vlm_done);
    assert!(!photo.ocr_done);

    let video = loaded
        .assets
        .iter()
        .find(|asset| asset.id == 2)
        .expect("video");
    assert_eq!(video.kind, AssetKind::Video);
    assert_eq!(video.duration_ms, Some(15_000));
    assert_eq!(video.thumb_256_path.as_deref(), Some("thumbs/bb/256.jpg"));
    assert!(video.thumb_1024_path.is_none());
    assert!(
        video.visual_vec_f32.is_none(),
        "skipped stage keeps no vector"
    );
    assert_eq!(video.rating, 0);
    assert!(!video.favorite);

    // Saving the loaded catalog again must be idempotent.
    store.save(&loaded).expect("re-save loaded catalog");
    let reloaded = store.load().expect("reload catalog");
    assert_eq!(reloaded.assets.len(), 2);
    assert_eq!(reloaded.tags.len(), 1);
    assert_eq!(reloaded.people.len(), 1);
    assert_eq!(
        reloaded
            .assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
}

/// One video with two scenes, two OCR blocks and two transcript segments, all with `done` stage
/// provenance (F2.14).
fn media_catalog(root: &Path) -> LibraryCatalog {
    let asset = CatalogAsset {
        id: 1,
        path: root.join("clipe.mp4"),
        rel_path: "clipe.mp4".to_owned(),
        file_name: "clipe.mp4".to_owned(),
        kind: AssetKind::Video,
        file_size_bytes: 4096,
        modified_at_ms: 1_700_000_000_000,
        duration_ms: Some(6_000),
        scenes: vec![
            SceneSnippet {
                start_ms: 0,
                end_ms: 3_000,
                rep_ts_ms: Some(1_500),
                visual_vec_f32: Vec::new(),
                caption: None,
            },
            SceneSnippet {
                start_ms: 3_000,
                end_ms: 6_000,
                rep_ts_ms: Some(4_500),
                visual_vec_f32: Vec::new(),
                caption: None,
            },
        ],
        ocr_blocks: vec![
            OcrSnippet {
                block_id: 1,
                ts_ms: 500,
                text: "PRAIA CENTRAL".to_owned(),
                bbox: [0.1, 0.2, 0.3, 0.4],
                confidence: Some(0.87),
                lang: Some("pt".to_owned()),
            },
            OcrSnippet {
                block_id: 2,
                ts_ms: 3_500,
                text: "SAIDA".to_owned(),
                // No geometry reported: the documented whole-frame default.
                ..OcrSnippet::default()
            },
        ],
        transcript_segments: vec![
            TranscriptSnippet {
                segment_id: 1,
                start_ms: 0,
                end_ms: 2_000,
                text: "bom dia".to_owned(),
                lang: Some("pt".to_owned()),
                model_id: Some("asr.parakeet".to_owned()),
            },
            TranscriptSnippet {
                segment_id: 2,
                start_ms: 3_000,
                end_ms: 5_000,
                text: "até logo".to_owned(),
                ..TranscriptSnippet::default()
            },
        ],
        stages: AssetStages {
            scenes: done_stage("ffmpeg_scdet"),
            ocr: done_stage(model_ids::OCR_PPOCRV6_SMALL.as_str()),
            asr: done_stage(model_ids::ASR_PARAKEET_V3.as_str()),
            ..AssetStages::default()
        },
        ..CatalogAsset::default()
    };

    LibraryCatalog {
        library_id: LibraryId::new("lib-media"),
        name: "Mídia".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: 2,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets: vec![asset],
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

fn media_row_counts(db_path: &Path) -> (i64, i64, i64, i64, i64) {
    let conn = uv_db::open_rw(db_path).expect("open library.db");
    let count = |table: &str| -> i64 {
        conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
            row.get(0)
        })
        .expect("count rows")
    };
    (
        count("scenes"),
        count("ocr_blocks"),
        count("transcript_segments"),
        count("ocr_fts"),
        count("transcript_fts"),
    )
}

#[test]
fn scenes_ocr_and_transcript_round_trip_through_library_db() {
    let workspace = TempWorkspace::new("media_round_trip");
    let root = workspace.path.join("fotos");
    fs::create_dir_all(&root).expect("create root");

    let catalog = media_catalog(&root);
    let db_path = workspace.path.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save media catalog");

    // F2.14: every artifact reached its table (and the FTS index, since the stages are `done`).
    assert_eq!(media_row_counts(&db_path), (2, 2, 2, 2, 2));

    let loaded = store.load().expect("load media catalog");
    let asset = loaded.assets.first().expect("loaded video");
    assert_eq!(asset.scenes.len(), 2);
    assert_eq!(
        (asset.scenes[0].start_ms, asset.scenes[0].end_ms),
        (0, 3_000)
    );
    assert_eq!(asset.scenes[0].rep_ts_ms, Some(1_500));
    assert!(
        asset.scenes[0].visual_vec_f32.is_empty(),
        "scene vectors have no column and must not be invented"
    );
    assert_eq!(
        (asset.scenes[1].start_ms, asset.scenes[1].end_ms),
        (3_000, 6_000)
    );
    assert_eq!(asset.scenes[1].rep_ts_ms, Some(4_500));

    let ocr_texts: Vec<&str> = asset
        .ocr_blocks
        .iter()
        .map(|block| block.text.as_str())
        .collect();
    assert_eq!(ocr_texts, vec!["PRAIA CENTRAL", "SAIDA"]);
    assert_eq!(
        asset
            .ocr_blocks
            .iter()
            .map(|block| block.ts_ms)
            .collect::<Vec<_>>(),
        vec![500, 3_500]
    );
    // F2.20: the real geometry/confidence/language survive the round trip.
    assert_eq!(asset.ocr_blocks[0].bbox, [0.1, 0.2, 0.3, 0.4]);
    assert_eq!(asset.ocr_blocks[0].confidence, Some(0.87));
    assert_eq!(asset.ocr_blocks[0].lang.as_deref(), Some("pt"));
    // The block without geometry keeps the documented whole-frame default.
    assert_eq!(asset.ocr_blocks[1].bbox, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(asset.ocr_blocks[1].confidence, None);
    assert_eq!(asset.ocr_blocks[1].lang, None);

    let segments: Vec<(&str, i64, i64)> = asset
        .transcript_segments
        .iter()
        .map(|segment| (segment.text.as_str(), segment.start_ms, segment.end_ms))
        .collect();
    assert_eq!(
        segments,
        vec![("bom dia", 0, 2_000), ("até logo", 3_000, 5_000)]
    );
    assert_eq!(asset.transcript_segments[0].lang.as_deref(), Some("pt"));
    assert_eq!(
        asset.transcript_segments[0].model_id.as_deref(),
        Some("asr.parakeet")
    );
    assert_eq!(asset.transcript_segments[1].lang, None);
    // The second segment had no model id, so it round-trips the stage model id.
    assert_eq!(
        asset.transcript_segments[1].model_id.as_deref(),
        Some(model_ids::ASR_PARAKEET_V3.as_str())
    );

    // The documented conversion: `rep_ts_ms` -> `keyframe_ts_ms`, snippet index -> `seq`, the
    // stage model id -> `detector`, and the OCR bbox straight from the snippet.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db for verification");
        let (seq, keyframe, detector): (i64, i64, String) = conn
            .query_row(
                "SELECT seq, keyframe_ts_ms, detector FROM scenes ORDER BY seq",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .expect("read scene row");
        assert_eq!((seq, keyframe), (0, 1_500));
        assert_eq!(detector, "ffmpeg_scdet");
        let (x1, y1, x2, y2): (f64, f64, f64, f64) = conn
            .query_row(
                "SELECT x1, y1, x2, y2 FROM ocr_blocks WHERE text = 'PRAIA CENTRAL'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .expect("read OCR bbox");
        assert!((x1 - 0.1).abs() < 1e-6);
        assert!((y1 - 0.2).abs() < 1e-6);
        assert!((x2 - 0.3).abs() < 1e-6);
        assert!((y2 - 0.4).abs() < 1e-6);
        let (confidence, lang): (Option<f64>, Option<String>) = conn
            .query_row(
                "SELECT confidence, lang FROM ocr_blocks WHERE text = 'PRAIA CENTRAL'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("read OCR metadata");
        assert!((confidence.expect("confidence") - 0.87).abs() < 1e-6);
        assert_eq!(lang.as_deref(), Some("pt"));
        assert!(
            !uv_db::SearchRepo::search_ocr_fts(&conn, "praia", 10)
                .expect("search OCR")
                .is_empty(),
            "a `done` OCR stage must be searchable"
        );
        assert!(
            !uv_db::SearchRepo::search_transcript_fts(&conn, "logo", 10)
                .expect("search transcript")
                .is_empty(),
            "a `done` ASR stage must be searchable"
        );
    }

    // A second full save replaces the rows instead of appending them.
    store.save(&loaded).expect("re-save loaded catalog");
    assert_eq!(media_row_counts(&db_path), (2, 2, 2, 2, 2));

    // F2.20: a rating edit goes through `save_assets` and must not degrade the OCR evidence.
    let mut edited = loaded.clone();
    edited.assets[0].rating = 5;
    store
        .save_assets(&edited, &[1])
        .expect("incremental save of the video");
    assert_eq!(media_row_counts(&db_path), (2, 2, 2, 2, 2));
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db after the rating edit");
        let (rating, x1, y1, x2, y2, confidence, lang): (
            i64,
            f64,
            f64,
            f64,
            f64,
            Option<f64>,
            Option<String>,
        ) = conn
            .query_row(
                "SELECT a.rating, o.x1, o.y1, o.x2, o.y2, o.confidence, o.lang
                 FROM ocr_blocks o JOIN assets a ON a.id = o.asset_id
                 WHERE o.text = 'PRAIA CENTRAL'",
                [],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                    ))
                },
            )
            .expect("read OCR metadata after the rating edit");
        assert_eq!(rating, 5, "the rating edit must be persisted");
        assert!((x1 - 0.1).abs() < 1e-6);
        assert!((y1 - 0.2).abs() < 1e-6);
        assert!((x2 - 0.3).abs() < 1e-6);
        assert!((y2 - 0.4).abs() < 1e-6);
        assert!((confidence.expect("confidence") - 0.87).abs() < 1e-6);
        assert_eq!(lang.as_deref(), Some("pt"));
    }

    let reloaded = store.load().expect("reload after incremental save");
    let asset = reloaded.assets.first().expect("reloaded video");
    assert_eq!(asset.rating, 5);
    assert_eq!(asset.scenes.len(), 2);
    assert_eq!(asset.ocr_blocks[0].bbox, [0.1, 0.2, 0.3, 0.4]);
    assert_eq!(asset.ocr_blocks[0].confidence, Some(0.87));
    assert_eq!(asset.ocr_blocks[0].lang.as_deref(), Some("pt"));
    assert_eq!(
        asset
            .ocr_blocks
            .iter()
            .map(|block| block.text.as_str())
            .collect::<Vec<_>>(),
        vec!["PRAIA CENTRAL", "SAIDA"]
    );
    assert_eq!(
        asset
            .transcript_segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>(),
        vec!["bom dia", "até logo"]
    );
    assert_eq!(asset.transcript_segments[0].lang.as_deref(), Some("pt"));
}

#[test]
fn app_service_opens_a_database_backed_library_without_json() {
    let workspace = TempWorkspace::new("service_open");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = sample_catalog(&root);
    let store = CatalogDbStore::new(lib_dir.join("library.db")).expect("spawn db writer");
    store.save(&catalog).expect("save catalog to library.db");

    // The cut is immediate (D23): no `library.json` exists at open time.
    assert!(
        !lib_dir.join("library.json").is_file(),
        "the test must not depend on library.json"
    );

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { counts, .. } if counts.total_assets == 2)),
        "LibraryOpened must report both assets: {events:?}"
    );

    let snapshot = service.snapshot();
    assert_eq!(snapshot.library_name, "Biblioteca DB");
    assert_eq!(snapshot.assets.len(), 2);
    assert_eq!(snapshot.counts.total_assets, 2);
    assert_eq!(snapshot.counts.photos, 1);
    assert_eq!(snapshot.counts.videos, 1);
    assert_eq!(snapshot.roots, vec![root.clone()]);
    assert!(
        snapshot
            .assets
            .iter()
            .any(|asset| asset.id == 1 && asset.rating == 4 && asset.favorite),
        "snapshot must expose the DB-backed metadata"
    );
    assert!(
        snapshot
            .assets
            .iter()
            .any(|asset| asset.file_name == "viagem.mp4"),
        "snapshot must expose the video from the DB"
    );

    service.shutdown().expect("shutdown service");

    // The DB stays the source of truth; the JSON is only an export written after the save.
    assert!(lib_dir.join("library.db").is_file());
    assert!(
        lib_dir.join("library.json").is_file(),
        "the DB save must still export the JSON backup"
    );

    // Reopening from scratch must read the DB again (the JSON backup must not win).
    let reopened = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    reopened
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send reopen library");
    let _ = collect_events_until(&reopened, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    let snapshot = reopened.snapshot();
    assert_eq!(snapshot.assets.len(), 2);
    assert_eq!(
        snapshot
            .assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![1, 2],
        "asset ids must survive service restarts"
    );
    assert!(snapshot.assets.iter().any(
        |asset| asset.file_name == "praia.jpg" && asset.ai_tags == vec!["oceano", "pôr do sol"]
    ));
    reopened.shutdown().expect("shutdown reopened service");
}

/// Runs one search and drains events until its `SearchFinished`.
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

/// F2.6: with `library.db` present the app search must run through the `SearchOrchestrator`
/// (DB FTS5) instead of the in-memory BM25/text blob pipeline.
#[test]
fn app_search_runs_through_the_db_orchestrator() {
    let workspace = TempWorkspace::new("search_orchestrator");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = sample_catalog(&root);
    // Catalog ids deliberately differ from the DB row ids, exactly like an F2.3 `library.json`
    // import: search runs in the DB, so the app must map results back to catalog ids.
    catalog.assets[0].id = 101;
    catalog.assets[1].id = 202;
    catalog.next_asset_id = 203;
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog to library.db");
    assert!(
        !lib_dir.join("library.json").is_file(),
        "the search test must not depend on library.json"
    );

    // A note lives only in `library.db`: `CatalogAsset` has no note field and `text_blob` is
    // rebuilt without it. Finding this word therefore proves the result came from the DB FTS
    // and not from the in-memory blob/BM25 fallback.
    let photo_db_id: i64 = {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        let photo_id = conn
            .query_row(
                "SELECT id FROM assets WHERE rel_path = 'praia.jpg'",
                [],
                |row| row.get(0),
            )
            .expect("photo row id");
        uv_db::AssetRepo::set_note(
            &conn,
            photo_id,
            Some("girassol dourado no campo"),
            uv_db::now_unix_ms(),
        )
        .expect("write note");
        photo_id
    };
    assert_ne!(
        photo_db_id, 101,
        "the DB row id must differ from the catalog id for the remap to be exercised"
    );

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        // The DB orchestrator embeds with the deterministic offline fallback; no real model needed.
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let opened = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        opened
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "library must open from the DB: {opened:?}"
    );

    // 1. A word from the verified caption ("uma praia ao pôr do sol") must match asset 1.
    let token = SearchToken(301);
    let events = run_search(&service, token, "praia");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchStarted { token: t } if *t == token)),
        "SearchStarted must be forwarded: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchPartial { token: t, .. } if *t == token)),
        "SearchPartial must be forwarded: {events:?}"
    );
    let finished = events
        .iter()
        .find_map(|event| match event {
            AppEvent::SearchFinished {
                token: t,
                items,
                channels,
                ..
            } if *t == token => Some((items.clone(), *channels)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("SearchFinished must be forwarded: {events:?}"));
    assert_eq!(finished.0.len(), 1, "caption word must match one asset");
    assert_eq!(
        finished.0[0].asset, 101,
        "caption match must be the photo, remapped to its catalog id"
    );
    assert_eq!(finished.0[0].kind, AssetKind::Photo);
    assert!(
        finished.1.fts_hits >= 1,
        "the FTS5 channel must be the source of the hit: {:?}",
        finished.1
    );

    // 2. A query with no correspondence must come back empty.
    let token = SearchToken(302);
    let events = run_search(&service, token, "zebra hipopotamo quasar");
    let empty = events.iter().find_map(|event| match event {
        AppEvent::SearchFinished {
            token: t, items, ..
        } if *t == token => Some(items.clone()),
        _ => None,
    });
    assert_eq!(
        empty.as_deref(),
        Some(&[][..]),
        "a query without matches must finish with an empty list"
    );

    // 3. The note-only word proves the orchestrator path (the in-memory blob never saw it).
    let token = SearchToken(303);
    let events = run_search(&service, token, "girassol");
    let note_hit = events.iter().find_map(|event| match event {
        AppEvent::SearchFinished {
            token: t, items, ..
        } if *t == token => Some(items.clone()),
        _ => None,
    });
    let note_hit = note_hit.unwrap_or_else(|| panic!("SearchFinished missing: {events:?}"));
    assert_eq!(
        note_hit.len(),
        1,
        "DB note word must match exactly one asset"
    );
    assert_eq!(
        note_hit[0].asset, 101,
        "DB row id {photo_db_id} must be mapped back to the catalog id 101"
    );

    // The orchestrator also records local search telemetry, which the in-memory path never does.
    {
        let conn = uv_db::open_rw(&db_path).expect("open library.db for telemetry");
        let logged: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM search_events WHERE query = 'girassol'",
                [],
                |row| row.get(0),
            )
            .expect("read search_events");
        assert_eq!(logged, 1, "the orchestrator must log the search event");
    }

    // A stray cancel must not disturb the actor: the next search still works.
    service
        .send(AppCommand::CancelSearch {
            token: SearchToken(999),
        })
        .expect("cancel unknown token");
    let token = SearchToken(304);
    let events = run_search(&service, token, "praia");
    assert!(
        events.iter().any(|event| matches!(
            event,
            AppEvent::SearchFinished { token: t, items, .. } if *t == token && items.len() == 1
        )),
        "the service must stay healthy after a stray cancel: {events:?}"
    );
    let snapshot = service.snapshot();
    assert_eq!(snapshot.assets.len(), 2);

    service.shutdown().expect("shutdown service");
}

/// F2.5: the DB-backed grid is served by keyset pages; `LoadAssetPage` appends without duplicating.
#[test]
fn service_pages_the_grid_and_appends_keyset_pages() {
    let workspace = TempWorkspace::new("paging");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    // Five photos with distinct capture dates, cloned from the round-trip template.
    let mut catalog = sample_catalog(&root);
    let template = catalog.assets[0].clone();
    let mut assets = Vec::new();
    for index in 0..5_i64 {
        let mut asset = template.clone();
        asset.id = 10 + index;
        asset.file_name = format!("page_{index}.jpg");
        asset.rel_path = asset.file_name.clone();
        asset.path = root.join(&asset.file_name);
        // Oldest to newest: page order must be 14, 13, 12, 11, 10.
        asset.captured_at_ms = Some(1_600_000_000_000 + index * 1_000);
        asset.content_hash = String::new();
        assets.push(asset);
    }
    catalog.assets = assets;
    catalog.next_asset_id = 20;

    let store = CatalogDbStore::new(lib_dir.join("library.db")).expect("spawn db writer");
    store.save(&catalog).expect("save catalog to library.db");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("send open library");
    let _ = collect_events_until(&service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });

    // Opening a DB library loads the first page and activates paging.
    let snapshot = service.snapshot();
    assert!(snapshot.paging_active, "DB libraries must page the grid");
    assert_eq!(
        snapshot.paged_assets.len(),
        5,
        "the default page covers the whole (small) library"
    );
    assert!(!snapshot.page_has_more);
    assert!(snapshot.page_cursor.is_none());
    assert_eq!(
        snapshot.assets.len(),
        5,
        "the full catalog stays available while F1.2/F1.3 are pending"
    );

    let library = snapshot.library_id.clone().expect("library id");

    // Restart paging with an explicit small limit: 2 + 2 + 1.
    service
        .send(AppCommand::LoadAssetPage {
            library: library.clone(),
            filter: AssetFilter::default(),
            cursor: None,
            limit: 2,
        })
        .expect("load first page");
    wait_for_paged_assets(&service, 2);
    let snapshot = service.snapshot();
    assert_eq!(
        snapshot
            .paged_assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![14, 13],
        "the first page must be the newest capture first"
    );
    assert!(snapshot.page_has_more);
    let cursor = snapshot.page_cursor.expect("cursor of the second page");

    service
        .send(AppCommand::LoadAssetPage {
            library: library.clone(),
            filter: AssetFilter::default(),
            cursor: Some(cursor),
            limit: 2,
        })
        .expect("load second page");
    wait_for_paged_assets(&service, 4);
    let snapshot = service.snapshot();
    assert_eq!(
        snapshot
            .paged_assets
            .iter()
            .map(|asset| asset.id)
            .collect::<Vec<_>>(),
        vec![14, 13, 12, 11],
        "the second page must be appended in keyset order"
    );
    assert!(snapshot.page_has_more);
    let cursor = snapshot.page_cursor.expect("cursor of the third page");

    service
        .send(AppCommand::LoadAssetPage {
            library,
            filter: AssetFilter::default(),
            cursor: Some(cursor),
            limit: 2,
        })
        .expect("load third page");
    wait_for_paged_assets(&service, 5);
    let snapshot = service.snapshot();
    let ids: Vec<i64> = snapshot.paged_assets.iter().map(|asset| asset.id).collect();
    assert_eq!(ids, vec![14, 13, 12, 11, 10]);
    assert!(
        !snapshot.page_has_more,
        "the last page must clear `has_more`"
    );
    assert!(snapshot.page_cursor.is_none());
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), 5, "no asset may repeat across pages");
    // The paged assets keep the metadata the grid needs (thumbnail + rating).
    assert!(
        snapshot
            .paged_assets
            .iter()
            .all(|asset| asset.thumb_256_path.is_some() && asset.rating == 4 && asset.favorite)
    );

    // Each page emits `AssetPageLoaded` and the last one reports no more pages.
    let events: Vec<AppEvent> = std::iter::from_fn(|| service.events().try_recv().ok()).collect();
    let page_events: Vec<(usize, bool)> = events
        .iter()
        .filter_map(|event| match event {
            AppEvent::AssetPageLoaded {
                count, has_more, ..
            } => Some((*count, *has_more)),
            _ => None,
        })
        .collect();
    assert_eq!(
        page_events,
        vec![(2, true), (2, true), (1, false)],
        "every load must emit its page size and whether more pages exist: {events:?}"
    );

    service.shutdown().expect("shutdown service");
}

/// Waits until the snapshot publishes exactly `expected` paged assets.
fn wait_for_paged_assets(service: &AppService, expected: usize) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if service.snapshot().paged_assets.len() == expected {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!(
        "timed out waiting for {expected} paged assets (got {})",
        service.snapshot().paged_assets.len()
    );
}

#[test]
fn saving_a_pruned_catalog_removes_rows_from_the_database() {
    let workspace = TempWorkspace::new("prune");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = sample_catalog(&root);
    let store = CatalogDbStore::new(lib_dir.join("library.db")).expect("spawn db writer");
    store.save(&catalog).expect("initial save");

    catalog.assets.retain(|asset| asset.id == 2);
    catalog.people.clear();
    catalog.tags.clear();
    store.save(&catalog).expect("save pruned catalog");

    let loaded = store.load().expect("load pruned catalog");
    assert_eq!(loaded.assets.len(), 1);
    assert_eq!(loaded.assets[0].id, 2);
    assert!(loaded.people.is_empty());
    assert!(loaded.tags.is_empty());
}

// -------------------------------------------------------------------------------------------------
// F2.12: incremental writes through the shared writer actor
// -------------------------------------------------------------------------------------------------

/// Builds a catalog with `count` photos under `root` (ids `1..=count`), all tagged with `viagem`.
fn catalog_with_assets(root: &Path, count: i64) -> LibraryCatalog {
    let mut assets = Vec::new();
    for id in 1..=count {
        let file_name = format!("a{id:03}.jpg");
        assets.push(CatalogAsset {
            id,
            path: root.join(&file_name),
            rel_path: file_name.clone(),
            file_name,
            kind: AssetKind::Photo,
            file_size_bytes: 1024 + id as u64,
            modified_at_ms: 1_700_000_000_000 + id,
            width: Some(800),
            height: Some(600),
            captured_at_ms: Some(1_699_000_000_000 + id),
            content_hash: format!("{id:016x}"),
            rating: 0,
            favorite: false,
            tags: vec![7],
            ..CatalogAsset::default()
        });
    }

    let mut tags = HashMap::new();
    tags.insert(7, "viagem".to_owned());

    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Biblioteca incremental".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: count + 1,
        next_tag_id: 8,
        next_person_id: 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags,
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

/// `rel_path -> (rating, indexed_at, favorite)` of every asset row in `library.db`.
fn asset_db_rows(db_path: &Path) -> HashMap<String, (i64, i64, i64)> {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    let mut stmt = conn
        .prepare("SELECT rel_path, rating, indexed_at, favorite FROM assets")
        .expect("prepare asset rows");
    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
            ))
        })
        .expect("query asset rows")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect asset rows");
    rows.into_iter()
        .map(|(rel_path, rating, indexed_at, favorite)| (rel_path, (rating, indexed_at, favorite)))
        .collect()
}

/// Number of manual `asset_tags` links of one asset.
fn manual_tag_links(db_path: &Path, rel_path: &str) -> i64 {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    conn.query_row(
        "SELECT COUNT(*) FROM asset_tags t JOIN assets a ON a.id = t.asset_id
         WHERE a.rel_path = ?1 AND t.source = 'manual'",
        [rel_path],
        |row| row.get(0),
    )
    .expect("count manual tag links")
}

fn tag_exists(db_path: &Path, name: &str) -> bool {
    let conn = uv_db::open_ro(db_path).expect("open library.db read-only");
    conn.query_row("SELECT COUNT(*) FROM tags WHERE name = ?1", [name], |row| {
        row.get::<_, i64>(0)
    })
    .expect("count tags")
        > 0
}

/// F2.12: editing one asset writes only that asset, leaving the other 49 rows untouched.
#[test]
fn incremental_save_writes_only_the_touched_asset() {
    let workspace = TempWorkspace::new("incremental_rating");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = catalog_with_assets(&root, 50);
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");

    store.save(&catalog).expect("full save");
    let full = store.last_save_stats();
    assert_eq!(full.assets_written, 50, "a full save rewrites every asset");
    assert_eq!(full.assets_deleted, 0);

    let before = asset_db_rows(&db_path);
    assert_eq!(before.len(), 50);

    // Let the millisecond clock move: a rewritten row would get a new `indexed_at`.
    std::thread::sleep(Duration::from_millis(5));

    let target = catalog
        .assets
        .iter_mut()
        .find(|asset| asset.id == 7)
        .expect("asset 7");
    target.rating = 5;

    let stats = store
        .save_assets(&catalog, &[7])
        .expect("incremental rating save");
    assert_eq!(stats.assets_written, 1, "only the edited asset is written");
    assert_eq!(stats.assets_deleted, 0);
    assert_eq!(
        store.last_save_stats(),
        stats,
        "the store must remember the incremental counters"
    );

    let after = asset_db_rows(&db_path);
    assert_eq!(after.len(), 50);
    assert_eq!(after["a007.jpg"].0, 5, "the edited rating reaches the DB");
    for (rel_path, (rating, indexed_at, favorite)) in &before {
        if rel_path == "a007.jpg" {
            continue;
        }
        let (new_rating, new_indexed_at, new_favorite) =
            after.get(rel_path).expect("untouched asset kept");
        assert_eq!(new_rating, rating, "{rel_path} rating must stay untouched");
        assert_eq!(
            new_indexed_at, indexed_at,
            "{rel_path} must not be rewritten by an edit of another asset"
        );
        assert_eq!(new_favorite, favorite, "{rel_path} favorite must stay");
    }

    // A reload must see the new rating and keep every other asset intact.
    let reloaded = store.load().expect("reload after the incremental save");
    assert_eq!(reloaded.assets.len(), 50);
    let edited = reloaded
        .assets
        .iter()
        .find(|asset| asset.id == 7)
        .expect("asset 7 after reload");
    assert_eq!(edited.rating, 5);
    assert!(
        reloaded
            .assets
            .iter()
            .filter(|asset| asset.id != 7)
            .all(|asset| asset.rating == 0)
    );
}

/// F2.12: removing a tag from one asset unlinks only that asset; the orphan tag row is pruned by
/// the full save, never by the incremental path.
#[test]
fn incremental_tag_removal_unlinks_one_asset_and_keeps_the_tag_row() {
    let workspace = TempWorkspace::new("incremental_tags");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = catalog_with_assets(&root, 3);
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("full save");
    assert_eq!(manual_tag_links(&db_path, "a001.jpg"), 1);
    assert_eq!(manual_tag_links(&db_path, "a002.jpg"), 1);

    catalog.assets[0].tags.clear();
    let stats = store
        .save_assets(&catalog, &[1])
        .expect("incremental tag removal");
    assert_eq!(stats.assets_written, 1);
    assert_eq!(stats.tags_linked, 0, "the edited asset keeps no tag link");
    assert_eq!(manual_tag_links(&db_path, "a001.jpg"), 0);
    assert_eq!(
        manual_tag_links(&db_path, "a002.jpg"),
        1,
        "the other assets must keep their links"
    );
    assert!(
        tag_exists(&db_path, "viagem"),
        "orphan tags are pruned only by the full save"
    );

    // Dropping the tag everywhere and running the full save prunes the orphan tag row.
    for asset in &mut catalog.assets {
        asset.tags.clear();
    }
    catalog.tags.clear();
    store
        .save(&catalog)
        .expect("full save prunes the orphan tag");
    assert!(
        !tag_exists(&db_path, "viagem"),
        "delete_unused_tags must run on the full save"
    );
}

/// Waits until the service published diagnostics that include the ingest pipeline writer.
fn wait_for_writer_diagnostics(service: &AppService, timeout: Duration) -> DbWriterDiagnostics {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(diag) = service.db_writer_diagnostics()
            && diag.ingest_writer_id.is_some()
        {
            return diag;
        }
        assert!(
            Instant::now() < deadline,
            "the service never published the DB writer diagnostics"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// F2.12: `SetRating`/`ToggleFavorite` persist through the same writer the ingest pipeline uses and
/// report a single written asset.
#[test]
fn app_service_persists_edits_incrementally_through_the_shared_writer() {
    let workspace = TempWorkspace::new("service_incremental");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = catalog_with_assets(&root, 3);
    let db_path = lib_dir.join("library.db");
    {
        // Seed the DB with a standalone writer, then drop it before the service opens the library.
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
        .expect("send open library");
    let opened = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        opened
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "the DB library must open: {opened:?}"
    );

    // Opening is structural: it saves the whole catalog.
    let open_stats = service
        .last_db_save_stats()
        .expect("the open must save through the DB writer");
    assert_eq!(open_stats.assets_written, 3);

    // The catalog store and the ingest pipeline must share one writer actor.
    let diag = wait_for_writer_diagnostics(&service, Duration::from_secs(5));
    assert_eq!(
        diag.ingest_writer_id,
        Some(diag.writer_id),
        "the catalog store and the ingest pipeline must share one DbWriterActor"
    );

    service.drain_events();
    service
        .send(AppCommand::SetRating {
            asset: 1,
            rating: 5,
        })
        .expect("send set rating");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 1))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 1)),
        "SetRating must emit AssetUpdated: {events:?}"
    );
    let rating_stats = service
        .last_db_save_stats()
        .expect("SetRating must record its DB counters");
    assert_eq!(
        rating_stats.assets_written, 1,
        "a rating edit must write exactly one asset"
    );
    assert_eq!(asset_db_rows(&db_path)["a001.jpg"].0, 5);
    assert_eq!(asset_db_rows(&db_path)["a002.jpg"].0, 0);

    service.drain_events();
    service
        .send(AppCommand::ToggleFavorite { asset: 2 })
        .expect("send toggle favorite");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 2))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 2)),
        "ToggleFavorite must emit AssetUpdated: {events:?}"
    );
    let favorite_stats = service
        .last_db_save_stats()
        .expect("ToggleFavorite must record its DB counters");
    assert_eq!(
        favorite_stats.assets_written, 1,
        "a favorite edit must write exactly one asset"
    );
    assert_eq!(asset_db_rows(&db_path)["a002.jpg"].2, 1);

    // The writer is still the same actor after the edits.
    let after = service
        .db_writer_diagnostics()
        .expect("diagnostics after the edits");
    assert_eq!(after.writer_id, diag.writer_id);
    assert_eq!(after.ingest_writer_id, Some(diag.writer_id));

    service.shutdown().expect("shutdown service");
}

// -------------------------------------------------------------------------------------------------
// F2.18: the library.json backup is debounced on incremental saves
// -------------------------------------------------------------------------------------------------

/// `rel_path -> rating` of the `library.json` backup on disk.
fn json_ratings(path: &Path) -> HashMap<String, i32> {
    let raw = fs::read_to_string(path).expect("read library.json");
    let catalog: LibraryCatalog = serde_json::from_str(&raw).expect("parse library.json");
    catalog
        .assets
        .iter()
        .map(|asset| (asset.rel_path.clone(), asset.rating))
        .collect()
}

/// Seeds a 2-asset `library.db` and opens it through a headless service.
fn open_db_library(workspace: &TempWorkspace) -> (AppService, PathBuf, PathBuf) {
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let catalog = catalog_with_assets(&root, 2);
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
        .expect("send open library");
    let opened = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        opened
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "the DB library must open: {opened:?}"
    );
    (service, lib_dir, db_path)
}

/// F2.18: `SetRating` writes only the DB; the whole-catalog JSON export waits for the flush.
#[test]
fn incremental_edit_defers_the_json_backup_until_flush() {
    let workspace = TempWorkspace::new("deferred_backup");
    let (service, lib_dir, db_path) = open_db_library(&workspace);
    let json_path = lib_dir.join("library.json");

    // Opening is structural: it saves the catalog and exports the JSON backup.
    assert!(
        json_path.is_file(),
        "opening a DB library must export the JSON backup"
    );
    let after_open = fs::read_to_string(&json_path).expect("read backup after open");
    assert_eq!(json_ratings(&json_path)["a001.jpg"], 0);

    service.drain_events();
    service
        .send(AppCommand::SetRating {
            asset: 1,
            rating: 5,
        })
        .expect("send set rating");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 1))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 1)),
        "SetRating must emit AssetUpdated: {events:?}"
    );

    // The DB is durable and reports a single written asset.
    let stats = service
        .last_db_save_stats()
        .expect("SetRating must record its DB counters");
    assert_eq!(
        stats.assets_written, 1,
        "a rating edit must write exactly one asset"
    );
    assert_eq!(asset_db_rows(&db_path)["a001.jpg"].0, 5);

    // The JSON backup is untouched: no whole-catalog rewrite on the click.
    let after_edit = fs::read_to_string(&json_path).expect("read backup after the edit");
    assert_eq!(
        after_edit, after_open,
        "an incremental save must not rewrite library.json"
    );
    assert_eq!(json_ratings(&json_path)["a001.jpg"], 0);

    // An explicit flush exports the pending backup.
    service
        .flush_json_backup()
        .expect("flush the deferred backup");
    assert_eq!(
        json_ratings(&json_path)["a001.jpg"],
        5,
        "flush_json_backup must export the pending rating"
    );
    assert_eq!(json_ratings(&json_path)["a002.jpg"], 0);

    service.shutdown().expect("shutdown service");
}

/// F2.18: `Shutdown` flushes a pending debounced backup before releasing the library.
#[test]
fn shutdown_flushes_a_pending_json_backup() {
    let workspace = TempWorkspace::new("shutdown_backup");
    let (service, lib_dir, db_path) = open_db_library(&workspace);
    let json_path = lib_dir.join("library.json");
    let after_open = fs::read_to_string(&json_path).expect("read backup after open");

    service.drain_events();
    service
        .send(AppCommand::SetRating {
            asset: 1,
            rating: 3,
        })
        .expect("send set rating");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 1))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::AssetUpdated { asset } if *asset == 1)),
        "SetRating must emit AssetUpdated: {events:?}"
    );
    assert_eq!(asset_db_rows(&db_path)["a001.jpg"].0, 3);
    assert_eq!(
        fs::read_to_string(&json_path).expect("read backup after the edit"),
        after_open,
        "the edit must not have rewritten library.json before shutdown"
    );

    service.shutdown().expect("shutdown service");

    assert_eq!(
        json_ratings(&json_path)["a001.jpg"],
        3,
        "shutdown must flush the pending JSON backup"
    );
}

/// Deterministic EmbeddingGemma 2 query vectors used by the F3.4 tests.
///
/// The service and these tests run headless with `DeterministicFallback`, so both produce the same
/// vectors for the same text without downloading model weights.
fn deterministic_text_vectors(text: &str) -> (Vec<f32>, Vec<f32>) {
    // Mirror the service's `IngestToolbox` exactly (models dir + manifest) so both sides load the
    // same ONNX variant (int8/fp16). Using `models_dir: None` could resolve a different variant
    // and make the cosine assertions meaningless.
    let models_dir = uv_ml::default_models_dir();
    let manifest = std::fs::read_to_string(models_dir.join("manifest.json"))
        .ok()
        .and_then(|raw| uv_ml::ModelManifest::parse_str(&raw).ok());
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig {
        load_policy: ModelLoadPolicy::DeterministicFallback,
        models_dir: Some(models_dir),
        manifest,
        ..ModelManagerConfig::default()
    }));
    let embedder = EmbeddingGemma2Embedder::new(manager);
    let mat = embedder
        .embed_text_with_title(text, TextRole::Query, None)
        .expect("deterministic text embedding");
    let full = mat.full_f32.to_f32_vec().expect("full f32 vector");
    let search = dequantize_i8(
        &mat.search_i8.to_i8_vec().expect("i8 search vector"),
        mat.scale_i8,
    );
    (full, search)
}

/// Builds a `768d` visual vector whose first `EMBEDDING_SEARCH_DIM` components have exactly the
/// requested cosine with `query_search`; the remaining components are zero so the DB fallback
/// (which truncates to the query's `256d`) and the JSON path (same window) agree.
fn visual_vector_at_cosine(query_search: &[f32], cosine: f32) -> Vec<f32> {
    let dim = uv_core::EMBEDDING_SEARCH_DIM;
    let query = &query_search[..dim];
    let norm = query.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 0.0, "query vector must be non-zero");
    let query_unit: Vec<f32> = query.iter().map(|v| v / norm).collect();

    let mut orthogonal = vec![0.0_f32; dim];
    orthogonal[0] = 1.0;
    let dot: f32 = orthogonal.iter().zip(&query_unit).map(|(a, b)| a * b).sum();
    for (value, q) in orthogonal.iter_mut().zip(&query_unit) {
        *value -= dot * q;
    }
    let orthogonal_norm = orthogonal.iter().map(|v| v * v).sum::<f32>().sqrt();
    for value in &mut orthogonal {
        *value /= orthogonal_norm;
    }

    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let mut vector = vec![0.0_f32; uv_core::EMBEDDING_FULL_DIM];
    for index in 0..dim {
        vector[index] = cosine * query_unit[index] + sine * orthogonal[index];
    }
    vector
}

/// Catalog whose visual vectors sit at the requested cosines with the tag query (F3.4).
///
/// `None` leaves the asset without a verified visual vector, so the test can check `vector_count`
/// and the "no vectors" path. No manual/AI tags are created: `asset_tags` must stay empty.
fn custom_tag_catalog(
    root: &Path,
    query_search: &[f32],
    cosines: &[Option<f32>],
) -> LibraryCatalog {
    let mut assets = Vec::new();
    for (index, cosine) in cosines.iter().enumerate() {
        let id = 10 + index as i64;
        let mut stages = AssetStages::default();
        let visual_vec_f32 = match cosine {
            Some(cosine) => {
                stages.visual_embedding = done_stage(model_ids::EMBED_GEMMA2_VISION.as_str());
                Some(visual_vector_at_cosine(query_search, *cosine))
            }
            None => {
                stages.visual_embedding = skipped_stage();
                None
            }
        };
        assets.push(CatalogAsset {
            id,
            path: root.join(format!("custom_{index}.jpg")),
            rel_path: format!("custom_{index}.jpg"),
            file_name: format!("custom_{index}.jpg"),
            kind: AssetKind::Photo,
            visual_vec_f32,
            stages,
            ..CatalogAsset::default()
        });
    }
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Custom tags".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: 10 + cosines.len() as i64,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

/// Runs `ScoreCustomTag` and returns `(items, total, vector_count, threshold, model_id)`.
fn run_custom_tag(
    service: &AppService,
    tag: &str,
    threshold: Option<f32>,
    limit: usize,
) -> (Vec<Moment>, usize, usize, f32, String) {
    let library = service.snapshot().library_id.expect("open library");
    service
        .send(AppCommand::ScoreCustomTag {
            library,
            tag: tag.to_owned(),
            threshold,
            limit,
        })
        .expect("send custom tag score");
    let events = collect_events_until(service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::CustomTagScored { .. }))
    });
    events
        .iter()
        .find_map(|event| match event {
            AppEvent::CustomTagScored {
                items,
                total,
                vector_count,
                threshold,
                model_id,
                ..
            } => Some((
                items.clone(),
                *total,
                *vector_count,
                *threshold,
                model_id.clone(),
            )),
            _ => None,
        })
        .unwrap_or_else(|| panic!("CustomTagScored must be emitted: {events:?}"))
}

/// F3.4: custom tags round-trip through `library.db` metadata and through `library.json`.
#[test]
fn custom_tags_round_trip_through_library_db_and_json() {
    let workspace = TempWorkspace::new("custom_tag_round_trip");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");

    let mut catalog = sample_catalog(&root);
    catalog.custom_tags = vec![CustomTag {
        id: "ctag.gotica".to_owned(),
        name: "gótica".to_owned(),
        threshold: 0.42,
        created_at_ms: 1_700_000_000_123,
    }];
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog");

    let loaded = store.load().expect("load catalog");
    assert_eq!(loaded.custom_tags, catalog.custom_tags);

    // Incremental metadata save (the custom-tag create/remove path).
    let mut updated = loaded;
    updated.custom_tags[0].threshold = 0.55;
    store.save_meta(&updated).expect("save metadata only");
    let reloaded = store.load().expect("reload catalog");
    assert_eq!(reloaded.custom_tags[0].threshold, 0.55);
    assert_eq!(
        reloaded.assets.len(),
        2,
        "metadata save must not touch assets"
    );

    // JSON-only library: create, reopen, remove, reopen.
    let json_dir = workspace.path.join("json_lib");
    fs::create_dir_all(&json_dir).expect("create json lib dir");
    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::CreateLibrary {
            path: json_dir.clone(),
            name: "JSON custom tags".to_owned(),
        })
        .expect("create json library");
    collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    service
        .save_custom_tag(CustomTag {
            id: String::new(),
            name: "surfista de camisa azul".to_owned(),
            threshold: 0.31,
            created_at_ms: 0,
        })
        .expect("save custom tag");
    let saved = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::CustomTagSaved { .. }))
    });
    let saved_tag = saved
        .iter()
        .find_map(|event| match event {
            AppEvent::CustomTagSaved { tag, .. } => Some(tag.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("CustomTagSaved must be emitted: {saved:?}"));
    assert_eq!(saved_tag.id, "ctag.surfista-de-camisa-azul");
    assert_eq!(saved_tag.threshold, 0.31);
    assert!(saved_tag.created_at_ms > 0);
    service.shutdown().expect("shutdown json service");

    let reopened = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    reopened
        .send(AppCommand::OpenLibrary {
            path: json_dir.clone(),
        })
        .expect("reopen json library");
    collect_events_until(&reopened, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    let snapshot = reopened.snapshot();
    assert_eq!(snapshot.custom_tags, vec![saved_tag.clone()]);
    reopened
        .remove_custom_tag(saved_tag.id.clone())
        .expect("remove custom tag");
    collect_events_until(&reopened, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::CustomTagRemoved { .. }))
    });
    reopened.shutdown().expect("shutdown reopened json service");

    let reopened_again = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    reopened_again
        .send(AppCommand::OpenLibrary { path: json_dir })
        .expect("reopen json library after removal");
    collect_events_until(&reopened_again, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        reopened_again.snapshot().custom_tags.is_empty(),
        "removed custom tag must not come back from library.json"
    );
    reopened_again.shutdown().expect("shutdown service");
}

/// F3.4: scoring uses the DB visual vectors, remaps row ids to catalog ids, honors the threshold
/// and never writes `asset_tags`.
#[test]
fn score_custom_tag_uses_visual_vectors_and_never_writes_asset_tags() {
    let workspace = TempWorkspace::new("custom_tag_score_db");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");

    let tag = "surfista de camisa azul";
    let (_, query_search) = deterministic_text_vectors(tag);
    let catalog = custom_tag_catalog(
        &root,
        &query_search,
        &[Some(0.95), Some(0.60), Some(0.10), None],
    );
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog");

    let asset_tags_before: i64 = {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        conn.query_row("SELECT COUNT(*) FROM asset_tags", [], |row| row.get(0))
            .expect("count asset_tags")
    };
    assert_eq!(asset_tags_before, 0, "fixture must start without tags");

    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.clone(),
        })
        .expect("open db library");
    collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });

    // 0.5 keeps the 0.95 and 0.60 assets, ordered by descending score.
    let (items, total, vector_count, threshold, model_id) =
        run_custom_tag(&service, tag, Some(0.5), 100);
    assert_eq!(threshold, 0.5);
    assert_eq!(model_id, model_ids::EMBED_GEMMA2_VISION.as_str());
    assert_eq!(vector_count, 3, "three assets carry a visual vector");
    assert_eq!(total, 2);
    assert_eq!(
        items.iter().map(|moment| moment.asset).collect::<Vec<_>>(),
        vec![10, 11],
        "hits must be ordered by visual similarity"
    );
    assert!(
        (items[0].score - 0.95).abs() < 1e-3,
        "got {}",
        items[0].score
    );
    assert!(
        (items[1].score - 0.60).abs() < 1e-3,
        "got {}",
        items[1].score
    );

    // A higher threshold shrinks the set.
    let (items, total, _, _, _) = run_custom_tag(&service, tag, Some(0.9), 100);
    assert_eq!(total, 1);
    assert_eq!(
        items.iter().map(|moment| moment.asset).collect::<Vec<_>>(),
        vec![10]
    );

    let (items, total, vector_count, _, _) = run_custom_tag(&service, tag, Some(0.99), 100);
    assert!(items.is_empty(), "0.99 must exclude the 0.95 asset");
    assert_eq!(total, 0);
    assert_eq!(vector_count, 3, "vectors still exist even without hits");

    // Scoring is a saved query: no tag row and no asset_tags link was created.
    assert!(
        !tag_exists(&db_path, tag),
        "custom tags must never be persisted as real tags"
    );
    let asset_tags_after: i64 = {
        let conn = uv_db::open_rw(&db_path).expect("open library.db");
        conn.query_row("SELECT COUNT(*) FROM asset_tags", [], |row| row.get(0))
            .expect("count asset_tags")
    };
    assert_eq!(asset_tags_after, asset_tags_before);
    service.shutdown().expect("shutdown service");
}

/// F3.4: JSON-only libraries score the in-memory `visual_vec_f32` vectors with the same threshold.
#[test]
fn score_custom_tag_json_mode_uses_in_memory_vectors() {
    let workspace = TempWorkspace::new("custom_tag_score_json");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");

    let tag = "gótica";
    let (_, query_search) = deterministic_text_vectors(tag);
    let catalog = custom_tag_catalog(&root, &query_search, &[Some(0.90), Some(0.60), Some(-0.20)]);
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string(&catalog).expect("serialize json catalog"),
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
        .expect("open json library");
    collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });

    let (items, total, vector_count, _, _) = run_custom_tag(&service, tag, Some(0.5), 100);
    assert_eq!(vector_count, 3);
    assert_eq!(total, 2);
    assert_eq!(
        items.iter().map(|moment| moment.asset).collect::<Vec<_>>(),
        vec![10, 11]
    );
    assert!(
        (items[0].score - 0.90).abs() < 1e-3,
        "got {}",
        items[0].score
    );

    let (items, total, _, _, _) = run_custom_tag(&service, tag, Some(0.95), 100);
    assert!(items.is_empty());
    assert_eq!(total, 0);

    // The JSON library has no `library.db`, so nothing could have written `asset_tags`.
    assert!(!lib_dir.join("library.db").is_file());
    service.shutdown().expect("shutdown service");
}

/// `768d` unit vector at an exact cosine with the source `[1, 0, …]` (F5.9).
fn similar_vector(cosine: f32) -> Vec<f32> {
    let mut vector = vec![0.0_f32; uv_core::EMBEDDING_FULL_DIM];
    let theta = cosine.clamp(-1.0, 1.0).acos();
    vector[0] = theta.cos();
    vector[1] = theta.sin();
    vector
}

/// Catalog for "buscar similares": asset 10 is the source, the rest sit at known cosines with it.
///
/// `None` leaves the asset without a verified visual vector so the test can exercise the
/// "no vector" warning.
fn similar_catalog(root: &Path, cosines: &[Option<f32>]) -> LibraryCatalog {
    let mut assets = Vec::new();
    for (index, cosine) in cosines.iter().enumerate() {
        let id = 10 + index as i64;
        let mut stages = AssetStages::default();
        let visual_vec_f32 = match cosine {
            Some(cosine) => {
                stages.visual_embedding = done_stage(model_ids::EMBED_GEMMA2_VISION.as_str());
                Some(similar_vector(*cosine))
            }
            None => {
                stages.visual_embedding = skipped_stage();
                None
            }
        };
        assets.push(CatalogAsset {
            id,
            path: root.join(format!("similar_{index}.jpg")),
            rel_path: format!("similar_{index}.jpg"),
            file_name: format!("similar_{index}.jpg"),
            kind: AssetKind::Photo,
            visual_vec_f32,
            stages,
            ..CatalogAsset::default()
        });
    }
    LibraryCatalog {
        library_id: LibraryId::new("lib-1"),
        name: "Similares".to_owned(),
        roots: vec![root.to_path_buf()],
        paused: true,
        next_asset_id: 10 + cosines.len() as i64,
        next_tag_id: 1,
        next_person_id: 1,
        next_face_id: 1,
        assets,
        detached_assets: Vec::new(),
        tags: HashMap::new(),
        people: HashMap::new(),
        smart_folders: Vec::new(),
        custom_tags: Vec::new(),
    }
}

/// Runs `SearchSimilar` and returns `(items, visual_hits, warnings)`.
fn run_similar(
    service: &AppService,
    asset: uv_core::AssetId,
    token: SearchToken,
    limit: usize,
) -> (Vec<Moment>, usize, Vec<String>) {
    service
        .send(AppCommand::SearchSimilar {
            asset,
            token,
            limit,
        })
        .expect("send similar search");
    let events = collect_events_until(service, Duration::from_secs(10), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchFinished { token: t, .. } if *t == token))
    });
    let (items, visual_hits) = events
        .iter()
        .find_map(|event| match event {
            AppEvent::SearchFinished {
                token: t,
                items,
                channels,
                ..
            } if *t == token => Some((items.clone(), channels.visual_hits)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("SearchFinished must be emitted: {events:?}"));
    let warnings = events
        .iter()
        .filter_map(|event| match event {
            AppEvent::Error { message } if message.starts_with("Buscar similares:") => {
                Some(message.clone())
            }
            _ => None,
        })
        .collect();
    (items, visual_hits, warnings)
}

fn open_library_for_test(lib_dir: &Path) -> AppService {
    let service = AppService::spawn_with_config(AppServiceConfig {
        headless: true,
        compute_embeddings: false,
    });
    service
        .send(AppCommand::OpenLibrary {
            path: lib_dir.to_path_buf(),
        })
        .expect("open library");
    collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    service
}

/// F5.9: DB mode runs real kNN, excludes the source asset, orders by similarity and honors limit.
#[test]
fn search_similar_db_uses_knn_excludes_source_and_respects_limit() {
    let workspace = TempWorkspace::new("similar_db");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");

    let catalog = similar_catalog(
        &root,
        &[Some(1.0), Some(0.90), Some(0.55), Some(0.05), None],
    );
    let db_path = lib_dir.join("library.db");
    let store = CatalogDbStore::new(&db_path).expect("spawn db writer");
    store.save(&catalog).expect("save catalog");

    let service = open_library_for_test(&lib_dir);
    let (items, visual_hits, warnings) = run_similar(&service, 10, SearchToken(91), 10);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(visual_hits, 3, "three other assets carry a verified vector");
    assert_eq!(
        items.iter().map(|moment| moment.asset).collect::<Vec<_>>(),
        vec![11, 12, 13],
        "kNN must order by similarity and exclude the source asset"
    );
    assert!(items.iter().all(|moment| moment.asset != 10));
    assert!(
        (items[0].score - 0.90).abs() < 1e-3,
        "got {}",
        items[0].score
    );
    assert!(
        (items[1].score - 0.55).abs() < 1e-3,
        "got {}",
        items[1].score
    );

    let (limited, _, _) = run_similar(&service, 10, SearchToken(92), 1);
    assert_eq!(limited.len(), 1, "limit must be respected");
    assert_eq!(limited[0].asset, 11);

    // Asset 14 has no verified visual vector: empty result plus a clear warning.
    let (empty, hits, warnings) = run_similar(&service, 14, SearchToken(93), 10);
    assert!(empty.is_empty());
    assert_eq!(hits, 0);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("embedding visual verificável"));

    service.shutdown().expect("shutdown service");
}

/// F5.9: JSON mode uses cosine over the in-memory verified vectors, with the same ordering.
#[test]
fn search_similar_json_uses_cosine_and_excludes_source() {
    let workspace = TempWorkspace::new("similar_json");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create lib dir");

    let catalog = similar_catalog(&root, &[Some(1.0), Some(0.85), Some(0.40), None]);
    fs::write(
        lib_dir.join("library.json"),
        serde_json::to_string(&catalog).expect("serialize json catalog"),
    )
    .expect("write library.json");
    assert!(!lib_dir.join("library.db").is_file());

    let service = open_library_for_test(&lib_dir);
    let (items, visual_hits, warnings) = run_similar(&service, 10, SearchToken(94), 2);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(visual_hits, 2);
    assert_eq!(
        items.iter().map(|moment| moment.asset).collect::<Vec<_>>(),
        vec![11, 12],
        "JSON cosine must order by similarity, exclude the source and honor the limit"
    );
    assert!(
        (items[0].score - 0.85).abs() < 1e-3,
        "got {}",
        items[0].score
    );
    assert!(
        (items[1].score - 0.40).abs() < 1e-3,
        "got {}",
        items[1].score
    );

    let (empty, hits, warnings) = run_similar(&service, 13, SearchToken(95), 10);
    assert!(empty.is_empty());
    assert_eq!(hits, 0);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("embedding visual verificável"));

    service.shutdown().expect("shutdown service");
}

/// F3.8: the DB ingestion pipeline (`uv-ingest`) persists calibrated AI tags but not the adult
/// score. The app-side backfill reconstructs it from `asset_tags.confidence`, keeps assets
/// without adult evidence at 0 and never re-scores an asset that already has a value.
#[test]
fn adult_score_backfill_uses_persisted_tag_confidence() {
    let workspace = TempWorkspace::new("adult_backfill");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");

    let mut catalog = sample_catalog(&root);
    for asset in &mut catalog.assets {
        asset.adult_score = None;
        asset.adult_score_model = None;
    }
    let store = CatalogDbStore::new(lib_dir.join("library.db")).expect("spawn db writer");
    store.save(&catalog).expect("save catalog");

    let db = store.db().clone();
    let cache_dir = lib_dir.join("cache");
    let now = uv_db::now_unix_ms();
    db.write_interactive(move |conn| {
        let records = AssetRepo::list_all(conn)?;
        let photo = records
            .iter()
            .find(|record| record.file_name == "praia.jpg")
            .expect("photo row");
        let video = records
            .iter()
            .find(|record| record.file_name == "viagem.mp4")
            .expect("video row");

        // Adult evidence for the photo, neutral evidence for the video.
        for (asset_id, tag, confidence) in [
            (photo.id, "lingerie", 0.9_f64),
            (video.id, "praia", 0.99_f64),
        ] {
            let tag_id = TagAlbumRepo::create_tag(conn, tag, "auto", None, now)?;
            TagAlbumRepo::tag_asset_ai(
                conn,
                asset_id,
                tag_id,
                Some(confidence),
                "siglip2-base-224@1.1@fp16",
                now,
            )?;
            StageStatusRepo::upsert(
                conn,
                &StageStatusRecord {
                    asset_id,
                    stage: "tags".to_owned(),
                    status: "done".to_owned(),
                    model_id: Some("siglip2-base-224@1.1@fp16".to_owned()),
                    provider: Some("cpu".to_owned()),
                    mode: Some("real".to_owned()),
                    error: None,
                    updated_at: now,
                },
            )?;
        }
        Ok(())
    })
    .expect("seed AI tags and tag stage");

    let count =
        backfill_adult_scores(&db, &cache_dir, &CancelToken::new()).expect("backfill adult scores");
    assert_eq!(count, 2, "both assets with a done tag stage are scored");

    {
        let conn = db.read_conn().expect("read conn");
        let records = AssetRepo::list_all(&conn).expect("list assets");
        let photo = records
            .iter()
            .find(|record| record.file_name == "praia.jpg")
            .expect("photo row");
        let photo_score = photo.adult_score.expect("adult score written");
        assert!(
            photo_score >= uv_core::ADULT_SCORE_THRESHOLD,
            "a strong adult tag must cross the documented threshold, got {photo_score}"
        );
        assert!(
            photo
                .adult_score_model
                .as_deref()
                .is_some_and(|model| model.contains("adult-score@1.0")),
            "the formula version must be recorded as provenance"
        );

        let video = records
            .iter()
            .find(|record| record.file_name == "viagem.mp4")
            .expect("video row");
        assert_eq!(
            video.adult_score,
            Some(0.0),
            "no adult tag means an exact 0, never an invented value"
        );
    }

    // Already-scored assets are left alone on the next pass.
    assert_eq!(
        backfill_adult_scores(&db, &cache_dir, &CancelToken::new()).expect("second backfill"),
        0
    );
}

/// F6.20: the service persists, reloads and deletes human feedback for the current query.
#[test]
fn app_service_persists_human_eval_feedback() {
    let workspace = TempWorkspace::new("service_eval_feedback");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    let catalog = catalog_with_assets(&root, 1);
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
        .expect("send open library");
    let opened = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    assert!(
        opened
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. })),
        "the DB library must open: {opened:?}"
    );
    service.drain_events();

    service
        .send(AppCommand::SetEvalFeedback {
            query: "praia".to_owned(),
            asset: 1,
            grade: Some(2),
            verdict: EvalFeedbackVerdict::Graded,
            terms: vec!["biquini".to_owned()],
            context: Some("não era piscina".to_owned()),
            mode: SearchMode::Fast,
        })
        .expect("send feedback");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackSaved { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackSaved { .. })),
        "SetEvalFeedback must emit EvalFeedbackSaved: {events:?}"
    );
    {
        let conn = uv_db::open_rw(&db_path).expect("open db");
        let row = EvalFeedbackRepo::get(&conn, "praia", 1)
            .expect("read feedback")
            .expect("feedback row");
        assert_eq!(row.grade, Some(2));
        assert_eq!(row.verdict, "graded");
        assert_eq!(row.source, "human");
        assert_eq!(row.terms_json.as_deref(), Some(r#"["biquini"]"#));
    }

    service.drain_events();
    service
        .send(AppCommand::LoadEvalFeedback {
            query: "praia".to_owned(),
        })
        .expect("send load feedback");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackLoaded { .. }))
    });
    let loaded = events
        .iter()
        .find_map(|event| match event {
            AppEvent::EvalFeedbackLoaded { items, .. } => Some(items),
            _ => None,
        })
        .expect("EvalFeedbackLoaded event");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].grade, Some(2));

    service.drain_events();
    service
        .send(AppCommand::DeleteEvalFeedback {
            query: "praia".to_owned(),
            asset: 1,
        })
        .expect("send delete feedback");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackDeleted { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackDeleted { .. })),
        "DeleteEvalFeedback must emit EvalFeedbackDeleted: {events:?}"
    );
    let conn = uv_db::open_rw(&db_path).expect("open db");
    assert!(
        EvalFeedbackRepo::get(&conn, "praia", 1)
            .expect("read feedback")
            .is_none()
    );
}

/// F6.20 phase 3: one batch command writes several judgments and a batch delete undoes them.
#[test]
fn app_service_batches_and_undoes_human_eval_feedback() {
    let workspace = TempWorkspace::new("service_eval_feedback_batch");
    let root = workspace.path.join("fotos");
    let lib_dir = workspace.path.join("lib");
    fs::create_dir_all(&root).expect("create root");
    fs::create_dir_all(&lib_dir).expect("create library dir");
    let catalog = catalog_with_assets(&root, 2);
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
        .expect("send open library");
    let _ = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::LibraryOpened { .. }))
    });
    service.drain_events();

    service
        .send(AppCommand::SetEvalFeedbackBatch {
            query: "praia".to_owned(),
            updates: vec![
                EvalFeedbackUpdate {
                    asset: 1,
                    grade: Some(0),
                    verdict: EvalFeedbackVerdict::Irrelevant,
                    terms: Vec::new(),
                    context: None,
                },
                EvalFeedbackUpdate {
                    asset: 2,
                    grade: Some(1),
                    verdict: EvalFeedbackVerdict::Relevant,
                    terms: vec!["biquini".to_owned()],
                    context: Some("praia".to_owned()),
                },
            ],
            mode: SearchMode::Fast,
        })
        .expect("send batch feedback");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackBatchSaved { .. }))
    });
    let saved = events
        .iter()
        .find_map(|event| match event {
            AppEvent::EvalFeedbackBatchSaved { items, .. } => Some(items),
            _ => None,
        })
        .expect("batch saved event");
    assert_eq!(saved.len(), 2);
    {
        let conn = uv_db::open_rw(&db_path).expect("open db");
        let rows = EvalFeedbackRepo::list_for_query(&conn, "praia").expect("list");
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows.iter()
                .find(|row| row.asset_id == 1)
                .expect("asset 1")
                .grade,
            Some(0)
        );
        assert_eq!(
            rows.iter()
                .find(|row| row.asset_id == 2)
                .expect("asset 2")
                .grade,
            Some(1)
        );
    }

    service.drain_events();
    service
        .send(AppCommand::DeleteEvalFeedbackBatch {
            query: "praia".to_owned(),
            assets: vec![1, 2],
        })
        .expect("send batch delete");
    let events = collect_events_until(&service, Duration::from_secs(5), |events| {
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackBatchDeleted { .. }))
    });
    assert!(
        events
            .iter()
            .any(|event| matches!(event, AppEvent::EvalFeedbackBatchDeleted { .. })),
        "batch delete must emit EvalFeedbackBatchDeleted: {events:?}"
    );
    let conn = uv_db::open_rw(&db_path).expect("open db");
    assert!(
        EvalFeedbackRepo::list_for_query(&conn, "praia")
            .expect("list")
            .is_empty()
    );
}
