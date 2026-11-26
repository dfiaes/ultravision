use rusqlite::params;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use uv_core::{
    AssetFilter, AssetKind, RefKind, SearchMode, Space, VolumeKind, VolumeState, model_ids,
};
use uv_db::{
    AssetRepo, AssetStatus, CapturedSrc, DbWriterActor, DerivativeKind, DerivativeRepo,
    FrameReason, FrameRepo, JobRepo, JobState, ModelRecord, ModelRepo, NewAsset, NewDerivative,
    NewFace, NewFrame, NewJob, NewOcrBlock, NewPlace, NewScene, NewSearchEvent,
    NewSearchImpression, NewTranscriptSegment, NewTranscriptWord, NewVectorEntry, PersonFaceRepo,
    SceneRepo, SearchRepo, StageStatusRecord, StageStatusRepo, TagAlbumRepo, VolumeRecord,
    VolumeRepo, WriterConfig, db_check, open_in_memory, open_ro, open_rw, run_migrations,
};

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_db_test_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn db_path(&self) -> PathBuf {
        self.dir.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn seed_volume(conn: &rusqlite::Connection, id: &str) {
    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: id.to_owned(),
            label: "Principal".to_owned(),
            kind: VolumeKind::Fixed,
            serial: Some("SER-001".to_owned()),
            mount_path: Some("E:\\".to_owned()),
            fs: Some("NTFS".to_owned()),
            total_bytes: Some(1_000_000_000),
            free_bytes: Some(500_000_000),
            last_seen_at: Some(1_700_000_000_000),
            state: VolumeState::Online,
        },
    )
    .unwrap();
}

fn make_new_asset(volume_id: &str, rel_path: &str, file_name: &str, kind: AssetKind) -> NewAsset {
    NewAsset {
        volume_id: volume_id.to_owned(),
        rel_path: rel_path.to_owned(),
        file_name: file_name.to_owned(),
        ext: Some("mp4".to_owned()),
        kind,
        mime: Some("video/mp4".to_owned()),
        size_bytes: 1_048_576,
        mtime_ns: 1_700_000_000_000_000_000,
        ctime_ns: None,
        content_hash: Some(vec![0xAB; 16]),
        quick_hash: Some(vec![0xCD; 16]),
        phash: Some(0x1234_5678_9ABC_DEF0_u64 as i64),
        dominant_color: Some("#1E88E5".to_owned()),
        aspect_ratio: Some(16.0 / 9.0),
        burst_group_id: Some("live-001".to_owned()),
        width: Some(3840),
        height: Some(2160),
        duration_ms: Some(12_000),
        orientation: Some(1),
        rotation: Some(0),
        has_audio: Some(true),
        captured_at: Some(1_700_000_000_000),
        captured_src: Some(CapturedSrc::Exif),
        gps_lat: Some(-27.5954),
        gps_lon: Some(-48.5480),
        gps_alt: Some(12.0),
        camera_make: Some("Sony".to_owned()),
        camera_model: Some("A7IV".to_owned()),
        lens: Some("35mm f/1.4".to_owned()),
        iso: Some(400),
        f_number: Some(2.8),
        exposure: Some("1/250".to_owned()),
        focal_len: Some(35.0),
        codec_video: Some("h264".to_owned()),
        codec_audio: Some("aac".to_owned()),
        fps: Some(59.94),
        bitrate_bps: Some(45_000_000),
        color_primaries: Some("bt709".to_owned()),
        hdr: Some(false),
        rating: 4,
        favorite: true,
        note: Some("Coração na praia de Florianópolis".to_owned()),
        status: AssetStatus::Ready,
        error: None,
        indexed_at: Some(1_700_000_001_000),
        now_ms: 1_700_000_001_000,
    }
}

#[test]
fn migrations_are_idempotent_and_db_check_passes_in_wal_mode() {
    let tmp = TempDbDir::new("wal_migrate");
    let db_path = tmp.db_path();

    let mut conn = open_rw(&db_path).expect("open_rw should create and migrate db");
    let report = db_check(&conn).expect("db_check should pass");
    assert!(report.integrity_ok);
    assert!(report.foreign_keys_ok);
    assert_eq!(report.schema_version, 10);
    assert_eq!(report.journal_mode.to_lowercase(), "wal");

    // Re-running migrations must be a safe idempotent no-op.
    let v = run_migrations(&mut conn).expect("idempotent re-migration should succeed");
    assert_eq!(v, 10);
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);

    // Read-only connection should read cleanly and reject writes.
    seed_volume(&conn, "vol-main");
    let ro = open_ro(&db_path).expect("open_ro should succeed");
    assert_eq!(VolumeRepo::list(&ro).unwrap().len(), 1);
    assert!(VolumeRepo::set_state(&ro, "vol-main", VolumeState::Offline, None).is_err());
}

#[test]
fn migration_v2_adds_stage_status_tag_model_and_caption_fts() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-v2");
    let asset = make_new_asset("vol-v2", "clips/v2.mp4", "v2.mp4", AssetKind::Video);
    let asset_id = AssetRepo::upsert(&conn, &asset).expect("insert asset");

    conn.execute(
        "INSERT INTO asset_stage_status
           (asset_id, stage, status, model_id, provider, mode, updated_at)
         VALUES (?1, 'caption', 'done', 'vlm.florence2', 'CUDA', 'real', 1)",
        [asset_id],
    )
    .expect("insert stage status");
    let stage: (String, String) = conn
        .query_row(
            "SELECT status, model_id FROM asset_stage_status
             WHERE asset_id = ?1 AND stage = 'caption'",
            [asset_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("read stage status");
    assert_eq!(stage.0, "done");
    assert_eq!(stage.1, "vlm.florence2");

    let has_model_id: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('asset_tags') WHERE name = 'model_id'",
            [],
            |row| row.get(0),
        )
        .expect("asset_tags has model_id");
    assert_eq!(has_model_id, 1);

    conn.execute(
        "INSERT INTO asset_fts(rowid, file_name, note, tags, people, place, caption)
         VALUES (?1, 'v2.mp4', '', '', '', '', 'um gato na praia')",
        [asset_id + 1_000_000],
    )
    .expect("insert fts caption");
    let caption: String = conn
        .query_row(
            "SELECT caption FROM asset_fts WHERE asset_fts MATCH 'gato'",
            [],
            |row| row.get(0),
        )
        .expect("query caption");
    assert!(caption.contains("gato"));
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
}

#[test]
fn migration_v4_adds_asset_preview_and_face_lock_flags() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-v4");
    let asset = make_new_asset("vol-v4", "clips/v4.mp4", "v4.mp4", AssetKind::Video);
    let asset_id = AssetRepo::upsert(&conn, &asset).expect("insert asset");

    // Defaults keep legacy rows readable.
    let record = AssetRepo::get_by_id(&conn, asset_id)
        .expect("get asset")
        .expect("asset exists");
    assert!(!record.preview_unavailable);

    AssetRepo::set_preview_unavailable(&conn, asset_id, true).expect("set preview flag");
    let record = AssetRepo::get_by_id(&conn, asset_id)
        .expect("get asset")
        .expect("asset exists");
    assert!(record.preview_unavailable);

    let face_id = PersonFaceRepo::insert_face(
        &conn,
        &NewFace {
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            x1: 0.1,
            y1: 0.2,
            x2: 0.4,
            y2: 0.6,
            det_confidence: Some(0.9),
            quality: None,
            blur_score: None,
            pose_yaw: None,
            pose_pitch: None,
            embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
            person_id: None,
            cluster_id: None,
            cluster_conf: None,
            created_at: 1,
        },
    )
    .expect("insert face");
    let faces = PersonFaceRepo::list_faces_for_asset(&conn, asset_id).expect("list faces");
    assert_eq!(faces.len(), 1);
    assert!(!faces[0].locked_person);

    PersonFaceRepo::set_face_locked(&conn, face_id, true).expect("set face lock");
    let faces = PersonFaceRepo::list_faces_for_asset(&conn, asset_id).expect("list faces");
    assert!(faces[0].locked_person);
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
}

#[test]
fn migration_v5_persists_local_adult_score_and_filters_it() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-v5");

    // 1. The migration adds both columns and defaults every existing row to NULL.
    for column in ["adult_score", "adult_score_model"] {
        let present: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('assets') WHERE name = ?1",
                [column],
                |row| row.get(0),
            )
            .expect("read assets column");
        assert_eq!(present, 1, "assets.{column} must exist after v5");
    }

    let adult = AssetRepo::upsert(
        &conn,
        &make_new_asset("vol-v5", "private/adult.jpg", "adult.jpg", AssetKind::Photo),
    )
    .expect("insert adult asset");
    let neutral = AssetRepo::upsert(
        &conn,
        &make_new_asset("vol-v5", "trip/beach.jpg", "beach.jpg", AssetKind::Photo),
    )
    .expect("insert neutral asset");
    let unscored = AssetRepo::upsert(
        &conn,
        &make_new_asset("vol-v5", "trip/old.jpg", "old.jpg", AssetKind::Photo),
    )
    .expect("insert unscored asset");

    let fresh = AssetRepo::get_by_id(&conn, unscored)
        .expect("get asset")
        .expect("asset exists");
    assert_eq!(fresh.adult_score, None, "legacy rows start unscored");
    assert_eq!(fresh.adult_score_model, None);

    // 2. Persisted score + provenance round trip through the record.
    AssetRepo::set_adult_score(
        &conn,
        adult,
        Some(0.87),
        Some("siglip2-base-224@1.1@fp16#adult-score@1.0"),
    )
    .expect("set adult score");
    AssetRepo::set_adult_score(
        &conn,
        neutral,
        Some(0.12),
        Some("siglip2-base-224@1.1@fp16"),
    )
    .expect("set neutral score");

    let record = AssetRepo::get_by_id(&conn, adult)
        .expect("get adult")
        .expect("adult exists");
    let score = record.adult_score.expect("adult score persisted");
    assert!((score - 0.87).abs() < 1e-6);
    assert_eq!(
        record.adult_score_model.as_deref(),
        Some("siglip2-base-224@1.1@fp16#adult-score@1.0")
    );

    // 3. Opt-in filter: `Some(true)` keeps only scored adult assets, `Some(false)` keeps the
    //    rest (including the unscored one) and `None` adds no constraint at all.
    let ids = |adult: Option<bool>| {
        let filter = AssetFilter {
            adult,
            ..Default::default()
        };
        AssetRepo::list_filtered(&conn, &filter, 50, 0)
            .expect("list filtered")
            .into_iter()
            .map(|record| record.id)
            .collect::<Vec<_>>()
    };

    assert_eq!(ids(Some(true)), vec![adult]);
    let mut not_adult = ids(Some(false));
    not_adult.sort_unstable();
    let mut expected = vec![neutral, unscored];
    expected.sort_unstable();
    assert_eq!(not_adult, expected);
    let mut all = ids(None);
    all.sort_unstable();
    let mut expected_all = vec![adult, neutral, unscored];
    expected_all.sort_unstable();
    assert_eq!(all, expected_all, "no adult filter must keep every asset");

    // 4. Invalid scores are rejected instead of being clamped silently.
    assert!(AssetRepo::set_adult_score(&conn, adult, Some(1.5), None).is_err());
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
}

#[test]
fn stage_status_tag_model_and_caption_are_persisted() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-v3");
    let asset = make_new_asset("vol-v3", "clips/v3.mp4", "v3.mp4", AssetKind::Video);
    let asset_id = AssetRepo::upsert(&conn, &asset).expect("insert asset");

    StageStatusRepo::upsert(
        &conn,
        &StageStatusRecord {
            asset_id,
            stage: "caption".to_owned(),
            status: "done".to_owned(),
            model_id: Some("vlm.florence2".to_owned()),
            provider: Some("CUDA".to_owned()),
            mode: Some("real".to_owned()),
            error: None,
            updated_at: 1,
        },
    )
    .expect("upsert stage status");
    let stage = StageStatusRepo::get(&conn, asset_id, "caption")
        .expect("read stage")
        .expect("stage exists");
    assert_eq!(stage.status, "done");
    assert_eq!(stage.model_id.as_deref(), Some("vlm.florence2"));
    assert_eq!(
        StageStatusRepo::list_for_asset(&conn, asset_id)
            .unwrap()
            .len(),
        1
    );

    let tag_id = TagAlbumRepo::create_tag(&conn, "praia", "auto", None, 1).expect("tag");
    TagAlbumRepo::tag_asset_with_model(
        &conn,
        asset_id,
        tag_id,
        "ai",
        Some(0.9),
        Some("siglip2"),
        1,
    )
    .expect("tag with model");
    let model: Option<String> = conn
        .query_row(
            "SELECT model_id FROM asset_tags WHERE asset_id = ?1 AND tag_id = ?2",
            params![asset_id, tag_id],
            |row| row.get(0),
        )
        .expect("read tag model");
    assert_eq!(model.as_deref(), Some("siglip2"));

    AssetRepo::set_ai_caption(&conn, asset_id, Some("um gato na praia")).expect("caption");
    let hits = SearchRepo::search_asset_fts(&conn, "gato", 10).expect("fts caption search");
    assert!(hits.iter().any(|hit| hit.asset_id == asset_id));
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
}

/// F3.3: AI tags are versioned by `model_id` and never overwrite a tag the user owns.
#[test]
fn ai_tagging_never_overwrites_manual_tags() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-ai-tags");
    let asset = make_new_asset(
        "vol-ai-tags",
        "fotos/praia.jpg",
        "praia.jpg",
        AssetKind::Photo,
    );
    let asset_id = AssetRepo::upsert(&conn, &asset).expect("insert asset");

    let manual_id =
        TagAlbumRepo::create_tag(&conn, "praia", "manual", None, 1).expect("manual tag");
    TagAlbumRepo::tag_asset(&conn, asset_id, manual_id, "manual", Some(1.0), 1)
        .expect("manual link");

    // The tagger tries to claim the same tag name: the manual row must survive untouched.
    let same_name = TagAlbumRepo::create_tag(&conn, "praia", "auto", None, 2).expect("same tag id");
    assert_eq!(
        same_name, manual_id,
        "tag names are unique (COLLATE NOCASE)"
    );
    let changed = TagAlbumRepo::tag_asset_ai(
        &conn,
        asset_id,
        manual_id,
        Some(0.81),
        "siglip2-base-224@1.1@fp16",
        2,
    )
    .expect("ai link on manual tag");
    assert!(!changed, "a manual tag must not be overwritten");
    let (source, model, confidence): (String, Option<String>, Option<f64>) = conn
        .query_row(
            "SELECT source, model_id, confidence FROM asset_tags
             WHERE asset_id = ?1 AND tag_id = ?2",
            params![asset_id, manual_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .expect("read manual link");
    assert_eq!(source, "manual");
    assert_eq!(model, None);
    assert_eq!(confidence, Some(1.0));

    // A brand-new AI tag is inserted with its versioned model id.
    let ai_id = TagAlbumRepo::create_tag(&conn, "céu azul", "auto", None, 3).expect("ai tag");
    assert!(
        TagAlbumRepo::tag_asset_ai(
            &conn,
            asset_id,
            ai_id,
            Some(0.77),
            "siglip2-base-224@1.1@fp16",
            3,
        )
        .expect("ai link")
    );
    let (source, model): (String, Option<String>) = conn
        .query_row(
            "SELECT source, model_id FROM asset_tags WHERE asset_id = ?1 AND tag_id = ?2",
            params![asset_id, ai_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("read ai link");
    assert_eq!(source, "ai");
    assert_eq!(model.as_deref(), Some("siglip2-base-224@1.1@fp16"));

    // Re-running the tagger refreshes the AI row (new calibration version) but keeps it AI.
    assert!(
        TagAlbumRepo::tag_asset_ai(
            &conn,
            asset_id,
            ai_id,
            Some(0.79),
            "siglip2-base-224@1.2@fp16",
            4,
        )
        .expect("ai refresh")
    );
    let (source, model, confidence): (String, Option<String>, Option<f64>) = conn
        .query_row(
            "SELECT source, model_id, confidence FROM asset_tags
             WHERE asset_id = ?1 AND tag_id = ?2",
            params![asset_id, ai_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .expect("read refreshed link");
    assert_eq!(source, "ai");
    assert_eq!(model.as_deref(), Some("siglip2-base-224@1.2@fp16"));
    assert_eq!(confidence, Some(0.79));
    assert_eq!(db_check(&conn).unwrap().schema_version, 10);
}

#[test]
fn all_repos_crud_fts5_ptbr_and_cascade_delete() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-1");
    assert_eq!(
        VolumeRepo::get(&conn, "vol-1").unwrap().unwrap().kind,
        VolumeKind::Fixed
    );

    // 1. AssetRepo CRUD + move/rename
    let asset_id = AssetRepo::upsert(
        &conn,
        &make_new_asset("vol-1", "2024/praia.mp4", "praia.mp4", AssetKind::Video),
    )
    .unwrap();
    let loaded = AssetRepo::get_by_id(&conn, asset_id).unwrap().unwrap();
    assert_eq!(loaded.dominant_color.as_deref(), Some("#1E88E5"));
    assert_eq!(loaded.burst_group_id.as_deref(), Some("live-001"));
    assert!(
        AssetRepo::get_by_path(&conn, "vol-1", "2024/praia.mp4")
            .unwrap()
            .is_some()
    );
    assert_eq!(
        AssetRepo::find_by_content_hash(&conn, &[0xAB; 16])
            .unwrap()
            .len(),
        1
    );

    AssetRepo::update_location(
        &conn,
        asset_id,
        "vol-1",
        "2024/ferias/praia_sol.mp4",
        "praia_sol.mp4",
        1_700_000_002_000,
    )
    .unwrap();
    assert!(
        AssetRepo::get_by_path(&conn, "vol-1", "2024/ferias/praia_sol.mp4")
            .unwrap()
            .is_some()
    );
    AssetRepo::set_rating(&conn, asset_id, 5, 1_700_000_003_000).unwrap();
    assert!(!AssetRepo::toggle_favorite(&conn, asset_id, 1_700_000_003_500).unwrap());
    assert!(AssetRepo::toggle_favorite(&conn, asset_id, 1_700_000_003_600).unwrap());

    // 2. Derivatives, Scenes, Frames
    let deriv_id = DerivativeRepo::upsert(
        &conn,
        &NewDerivative {
            asset_id,
            kind: DerivativeKind::Thumb256,
            variant: "default".to_owned(),
            rel_path: "thumbs/ab/cd/hash_256.webp".to_owned(),
            width: Some(256),
            height: Some(144),
            ts_ms: None,
            bytes: Some(4200),
            created_at: 1_700_000_004_000,
        },
    )
    .unwrap();
    assert!(deriv_id > 0);
    assert_eq!(
        DerivativeRepo::list_for_asset(&conn, asset_id)
            .unwrap()
            .len(),
        1
    );

    let scene_ids = SceneRepo::upsert_batch(
        &conn,
        asset_id,
        &[
            NewScene {
                seq: 0,
                start_ms: 0,
                end_ms: 5000,
                keyframe_ts_ms: 2500,
                detector: "ffmpeg-scene@1".to_owned(),
                threshold: Some(0.35),
                avg_motion: Some(0.2),
                quality: Some(0.9),
            },
            NewScene {
                seq: 1,
                start_ms: 5001,
                end_ms: 12_000,
                keyframe_ts_ms: 8000,
                detector: "ffmpeg-scene@1".to_owned(),
                threshold: Some(0.35),
                avg_motion: Some(0.4),
                quality: Some(0.85),
            },
        ],
    )
    .unwrap();
    assert_eq!(scene_ids.len(), 2);
    assert_eq!(
        SceneRepo::find_scene_at(&conn, asset_id, 6500).unwrap(),
        Some(scene_ids[1])
    );

    let frame_id = FrameRepo::upsert(
        &conn,
        &NewFrame {
            asset_id,
            scene_id: Some(scene_ids[0]),
            ts_ms: 2500,
            reason: FrameReason::Keyframe,
            thumb_path: Some("keyframes/ab/cd/2500.webp".to_owned()),
            phash: Some(0x0F0F_F0F0_1111_2222),
        },
    )
    .unwrap();
    assert_eq!(FrameRepo::list_for_asset(&conn, asset_id).unwrap().len(), 1);

    // 3. People & Faces (with scene_id FK) + Tags, Places, Albums, SmartFolders
    let person_id =
        PersonFaceRepo::create_person(&conn, "João da Silva", 1_700_000_005_000).unwrap();
    let face_id = PersonFaceRepo::insert_face(
        &conn,
        &NewFace {
            asset_id,
            scene_id: Some(scene_ids[0]),
            frame_id: Some(frame_id),
            ts_ms: Some(2500),
            x1: 0.1,
            y1: 0.2,
            x2: 0.3,
            y2: 0.4,
            det_confidence: Some(0.98),
            quality: Some(0.92),
            blur_score: Some(0.05),
            pose_yaw: Some(1.0),
            pose_pitch: Some(-2.0),
            embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
            person_id: Some(person_id),
            cluster_id: Some(10),
            cluster_conf: Some(0.88),
            created_at: 1_700_000_005_000,
        },
    )
    .unwrap();
    assert_eq!(
        PersonFaceRepo::list_faces_in_scene(&conn, scene_ids[0])
            .unwrap()
            .len(),
        1
    );

    let tag_id =
        TagAlbumRepo::create_tag(&conn, "Verão", "manual", Some("#FFB300"), 1_700_000_005_000)
            .unwrap();
    TagAlbumRepo::tag_asset(&conn, asset_id, tag_id, "manual", None, 1_700_000_005_000).unwrap();

    let place_id = TagAlbumRepo::create_place(
        &conn,
        &NewPlace {
            name: "São Paulo".to_owned(),
            lat: Some(-23.55),
            lon: Some(-46.63),
            radius_m: Some(500),
            kind: Some("manual".to_owned()),
            source: Some("user".to_owned()),
            created_at: 1_700_000_005_000,
        },
    )
    .unwrap();
    TagAlbumRepo::link_asset_place(&conn, asset_id, place_id, Some(1.0), Some("user")).unwrap();

    let album_id =
        TagAlbumRepo::create_album(&conn, "Viagem", "manual", Some(asset_id), 1_700_000_005_000)
            .unwrap();
    TagAlbumRepo::add_asset_to_album(&conn, album_id, asset_id, Some(0), 1_700_000_005_000)
        .unwrap();
    assert_eq!(
        TagAlbumRepo::list_album_assets(&conn, album_id).unwrap(),
        vec![asset_id]
    );

    let sf_id = TagAlbumRepo::create_smart_folder(
        &conn,
        "Favoritos",
        r#"{"favorite_only":true}"#,
        1_700_000_005_000,
    )
    .unwrap();
    assert!(sf_id > 0);
    assert_eq!(TagAlbumRepo::list_smart_folders(&conn).unwrap().len(), 1);

    // 4. Transcript + OCR + Vectors + vec_full_blobs + SearchEvents + Settings
    let seg_id = SearchRepo::insert_transcript_segment(
        &conn,
        &NewTranscriptSegment {
            asset_id,
            scene_id: Some(scene_ids[0]),
            start_ms: 100,
            end_ms: 2400,
            text: "Apresentação sobre inteligência artificial".to_owned(),
            lang: Some("pt".to_owned()),
            speaker_label: None,
            avg_logprob: Some(-0.12),
            no_speech_prob: Some(0.01),
            model_id: model_ids::ASR_PARAKEET_V3.to_string(),
            created_at: 1_700_000_006_000,
            words: vec![NewTranscriptWord {
                start_ms: 100,
                end_ms: 600,
                word: "Apresentação".to_owned(),
                prob: Some(0.99),
            }],
        },
    )
    .unwrap();
    assert!(seg_id > 0);

    let ocr_id = SearchRepo::insert_ocr_block(
        &conn,
        &NewOcrBlock {
            asset_id,
            scene_id: Some(scene_ids[1]),
            frame_id: Some(frame_id),
            ts_ms: 8000,
            x1: 0.1,
            y1: 0.1,
            x2: 0.8,
            y2: 0.2,
            text: "Atenção Promoção Especial".to_owned(),
            confidence: Some(0.95),
            lang: Some("pt".to_owned()),
            model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
            created_at: 1_700_000_006_000,
        },
    )
    .unwrap();
    assert!(ocr_id > 0);

    let vec_rowid = SearchRepo::insert_vector(
        &conn,
        &NewVectorEntry {
            space: Space::Visual,
            embedding: vec![42_u8; 256],
            ref_kind: RefKind::Scene,
            ref_id: Some(scene_ids[0]),
            asset_id,
            scene_id: Some(scene_ids[0]),
            frame_id: Some(frame_id),
            ts_ms: Some(2500),
            model_id: model_ids::EMBED_GEMMA2_VISION.to_string(),
            dim: 256,
            created_at: 1_700_000_006_000,
            full_blob_f16: Some(vec![0x3C_u8; 768 * 2]),
        },
    )
    .unwrap();
    assert_eq!(
        SearchRepo::load_vectors(
            &conn,
            Space::Visual,
            model_ids::EMBED_GEMMA2_VISION.as_str()
        )
        .unwrap()
        .len(),
        1
    );
    assert_eq!(
        SearchRepo::get_full_blob(&conn, Space::Visual, vec_rowid)
            .unwrap()
            .unwrap()
            .len(),
        768 * 2
    );

    // 5. FTS5 PT-BR accent-insensitive search + person rename sync
    assert_eq!(
        SearchRepo::search_asset_fts(&conn, "coracao florianopolis", 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        SearchRepo::search_asset_fts(&conn, "verao sao paulo joao", 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        SearchRepo::search_asset_fts(&conn, "São-Paulo (praia)!", 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        SearchRepo::search_transcript_fts(&conn, "apresentacao inteligencia", 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        SearchRepo::search_ocr_fts(&conn, "atencao promocao", 10)
            .unwrap()
            .len(),
        1
    );

    PersonFaceRepo::rename_person(&conn, person_id, "Ana Carolina", 1_700_000_007_000).unwrap();
    assert!(
        SearchRepo::search_asset_fts(&conn, "joao", 10)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        SearchRepo::search_asset_fts(&conn, "ana carolina", 10)
            .unwrap()
            .len(),
        1
    );

    PersonFaceRepo::reject_face(&conn, face_id, person_id, 1_700_000_007_500).unwrap();

    // Filtered listing + counts
    let filtered = AssetRepo::list_filtered(
        &conn,
        &AssetFilter {
            kinds: Some(vec![AssetKind::Video]),
            tags: vec![tag_id],
            places: vec![place_id],
            min_rating: Some(5),
            favorite_only: true,
            has_speech: Some(true),
            has_text: Some(true),
            ..Default::default()
        },
        50,
        0,
    )
    .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(AssetRepo::counts(&conn).unwrap().videos, 1);

    // 6. ModelRepo, JobRepo, Settings, SearchEvents
    ModelRepo::upsert(
        &conn,
        &ModelRecord {
            id: model_ids::EMBED_GEMMA2_TEXT.to_string(),
            role: "embed".to_owned(),
            name: "EmbeddingGemma 2 (text)".to_owned(),
            version: "1.0.0".to_owned(),
            dtype: Some("fp16".to_owned()),
            dim: Some(768),
            files_json: "[]".to_owned(),
            sha256: "abc".to_owned(),
            license: Some("Apache-2.0".to_owned()),
            size_bytes: Some(1234),
            state: "installed".to_owned(),
            installed_at: Some(1_700_000_000_000),
            meta_json: None,
        },
    )
    .unwrap();
    assert_eq!(ModelRepo::list(&conn).unwrap().len(), 1);

    let job_id = JobRepo::enqueue(
        &conn,
        &NewJob {
            kind: "embed_visual".to_owned(),
            asset_id: Some(asset_id),
            volume_id: Some("vol-1".to_owned()),
            priority: 100,
            max_attempts: 2,
            input_key: "key-1".to_owned(),
            payload_json: None,
            created_at: 1_700_000_000_000,
        },
    )
    .unwrap()
    .expect("first enqueue must insert");
    // Duplicate enqueue with same (kind, input_key) must be idempotent no-op.
    assert!(
        JobRepo::enqueue(
            &conn,
            &NewJob {
                kind: "embed_visual".to_owned(),
                asset_id: Some(asset_id),
                volume_id: Some("vol-1".to_owned()),
                priority: 100,
                max_attempts: 2,
                input_key: "key-1".to_owned(),
                payload_json: None,
                created_at: 1_700_000_000_000,
            },
        )
        .unwrap()
        .is_none()
    );

    let leased = JobRepo::lease_next(&conn, "w1", Some(&["embed_visual"]), 1000, 120_000)
        .unwrap()
        .unwrap();
    assert_eq!(leased.id, job_id);
    assert_eq!(leased.state, JobState::Running);
    assert!(JobRepo::renew_lease(&conn, job_id, "w1", 200_000).unwrap());

    // Recover expired lease on crash startup.
    assert_eq!(JobRepo::recover_expired_leases(&conn, 300_000).unwrap(), 1);
    let recovered = JobRepo::get(&conn, job_id).unwrap().unwrap();
    assert_eq!(recovered.state, JobState::Queued);
    assert_eq!(recovered.attempts, 1);

    let leased2 = JobRepo::lease_next(&conn, "w1", None, 301_000, 120_000)
        .unwrap()
        .unwrap();
    assert_eq!(
        JobRepo::mark_failed(&conn, leased2.id, "boom", 302_000).unwrap(),
        JobState::Failed
    );

    SearchRepo::set_setting(&conn, "theme", "dark").unwrap();
    assert_eq!(
        SearchRepo::get_setting(&conn, "theme").unwrap().as_deref(),
        Some("dark")
    );
    let ev_id = SearchRepo::log_search_event(
        &conn,
        &NewSearchEvent {
            query: "praia".to_owned(),
            filters_json: None,
            mode: SearchMode::Fast,
            planner: "deterministic".to_owned(),
            result_count: Some(1),
            latency_ms: Some(12),
            created_at: 1_700_000_008_000,
        },
    )
    .unwrap();
    SearchRepo::log_impression(
        &conn,
        &NewSearchImpression {
            event_id: ev_id,
            asset_id,
            ts_ms: Some(2500),
            rank: 0,
            score: Some(0.95),
            channel: Some("visual".to_owned()),
            clicked: true,
            dwell_ms: Some(1500),
            feedback: Some("up".to_owned()),
        },
    )
    .unwrap();

    // 7. Cascade delete of asset MUST remove derivatives, scenes, frames, vec_*, vec_map,
    // vec_full_blobs, transcript_segments/words/fts, ocr_blocks/fts, faces/feedback, and asset_fts.
    AssetRepo::delete(&conn, asset_id).unwrap();

    let count_sqls = [
        "SELECT COUNT(*) FROM assets",
        "SELECT COUNT(*) FROM derivatives",
        "SELECT COUNT(*) FROM scenes",
        "SELECT COUNT(*) FROM frames",
        "SELECT COUNT(*) FROM vec_visual",
        "SELECT COUNT(*) FROM vec_map",
        "SELECT COUNT(*) FROM vec_full_blobs",
        "SELECT COUNT(*) FROM transcript_segments",
        "SELECT COUNT(*) FROM transcript_words",
        "SELECT COUNT(*) FROM transcript_fts",
        "SELECT COUNT(*) FROM ocr_blocks",
        "SELECT COUNT(*) FROM ocr_fts",
        "SELECT COUNT(*) FROM faces",
        "SELECT COUNT(*) FROM face_feedback",
        "SELECT COUNT(*) FROM asset_tags",
        "SELECT COUNT(*) FROM asset_places",
        "SELECT COUNT(*) FROM album_assets",
        "SELECT COUNT(*) FROM jobs",
        "SELECT COUNT(*) FROM asset_fts",
    ];
    for sql in count_sqls {
        let count: i64 = conn.query_row(sql, params![], |r| r.get(0)).unwrap();
        assert_eq!(count, 0, "expected 0 rows for `{sql}` after cascade delete");
    }

    assert!(db_check(&conn).unwrap().foreign_keys_ok);
}

#[test]
fn asset_list_page_walks_keyset_pages_without_duplicates_or_gaps() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-page");

    // Five assets with distinct capture times; insert them out of order on purpose.
    let captured = [5_000_i64, 1_000, 4_000, 2_000, 3_000];
    let mut expected: Vec<(i64, i64)> = Vec::new();
    for (index, captured_at) in captured.iter().enumerate() {
        let mut row = make_new_asset(
            "vol-page",
            &format!("page/img_{index}.jpg"),
            &format!("img_{index}.jpg"),
            AssetKind::Photo,
        );
        row.captured_at = Some(*captured_at);
        let id = AssetRepo::upsert(&conn, &row).expect("insert asset");
        expected.push((*captured_at, id));
    }
    // Newest first, exactly like the page order.
    expected.sort_by(|a, b| b.cmp(a));

    let filter = AssetFilter::default();
    let mut cursor = None;
    let mut seen: Vec<(i64, i64)> = Vec::new();
    let mut pages: Vec<usize> = Vec::new();
    loop {
        let page = AssetRepo::list_page(&conn, &filter, cursor, 2).expect("list_page");
        pages.push(page.records.len());
        for record in &page.records {
            seen.push((record.captured_at.unwrap_or(record.created_at), record.id));
        }
        match page.next_cursor {
            Some(next) => cursor = Some(next),
            None => break,
        }
    }

    assert_eq!(pages, vec![2, 2, 1], "page sizes must be 2/2/1");
    assert_eq!(seen, expected, "keyset order must match capture time desc");
    let distinct: std::collections::HashSet<i64> = seen.iter().map(|(_, id)| *id).collect();
    assert_eq!(distinct.len(), 5, "no asset may be duplicated across pages");
}

#[test]
fn asset_list_page_applies_filters_and_handles_empty_results() {
    let conn = open_in_memory().expect("open_in_memory");
    seed_volume(&conn, "vol-page-filter");

    for index in 0..3_i32 {
        let mut row = make_new_asset(
            "vol-page-filter",
            &format!("f/img_{index}.jpg"),
            &format!("img_{index}.jpg"),
            AssetKind::Photo,
        );
        row.captured_at = Some(1_000 + i64::from(index));
        row.rating = index;
        AssetRepo::upsert(&conn, &row).expect("insert asset");
    }

    let filter = AssetFilter {
        min_rating: Some(1),
        ..Default::default()
    };
    let page = AssetRepo::list_page(&conn, &filter, None, 10).expect("filtered page");
    assert_eq!(page.records.len(), 2);
    assert!(page.records.iter().all(|record| record.rating >= 1));
    assert!(page.next_cursor.is_none(), "a short page is the last one");

    let empty = AssetRepo::list_page(
        &conn,
        &AssetFilter {
            min_rating: Some(5),
            ..Default::default()
        },
        None,
        10,
    )
    .expect("empty page");
    assert!(empty.records.is_empty());
    assert!(empty.next_cursor.is_none());
}

#[test]
fn db_writer_actor_prioritizes_interactive_over_bulk_and_allows_ro_reads() {
    let tmp = TempDbDir::new("actor");
    let handle = DbWriterActor::spawn(tmp.db_path(), WriterConfig::default()).unwrap();

    // F2.10: both queues are bounded, with the documented default capacities.
    let stats = handle.writer_queue_stats();
    assert_eq!(stats.interactive_capacity, 256);
    assert_eq!(stats.bulk_capacity, 1024);
    assert_eq!(stats.interactive_queued, 0);
    assert_eq!(stats.bulk_queued, 0);

    handle
        .write_interactive(|conn| {
            seed_volume(conn, "vol-actor");
            Ok(())
        })
        .unwrap();

    let mut asset_ids = Vec::new();
    for i in 0..20 {
        let id = handle
            .write_bulk(move |conn| {
                AssetRepo::upsert(
                    conn,
                    &make_new_asset(
                        "vol-actor",
                        &format!("photos/img_{i}.jpg"),
                        &format!("img_{i}.jpg"),
                        AssetKind::Photo,
                    ),
                )
            })
            .unwrap();
        asset_ids.push(id);
    }

    // High-priority interactive UI mutation.
    let target_id = asset_ids[0];
    handle
        .write_interactive(move |conn| AssetRepo::set_rating(conn, target_id, 5, 1_700_000_010_000))
        .unwrap();

    // Concurrent read-only connection sees committed state.
    let ro = handle.read_conn().unwrap();
    let counts = AssetRepo::counts(&ro).unwrap();
    assert_eq!(counts.photos, 20);
    assert_eq!(
        AssetRepo::get_by_id(&ro, target_id)
            .unwrap()
            .unwrap()
            .rating,
        5
    );
    drop(ro);

    // F2.10: a non-blocking enqueue works while the bounded queue has room, and `shutdown` drains
    // whatever is still queued.
    handle
        .try_enqueue_bulk(move |conn| AssetRepo::set_rating(conn, target_id, 3, 1_700_000_011_000))
        .unwrap();
    assert!(handle.writer_queue_stats().bulk_queued <= 1);

    handle.shutdown().unwrap();
    let stats = handle.writer_queue_stats();
    assert_eq!(stats.bulk_queued, 0, "shutdown must drain the bulk queue");
    assert_eq!(
        stats.interactive_queued, 0,
        "shutdown must drain the interactive queue"
    );
}

/// F2.14: the catalog store needs listing/deleting repos for scenes, OCR and transcript, and
/// quarantined inserts that never reach the FTS indexes.
#[test]
fn media_artifacts_list_delete_and_quarantine_from_fts() {
    let conn = open_in_memory().unwrap();
    seed_volume(&conn, "vol-1");
    let asset_id = AssetRepo::upsert(
        &conn,
        &make_new_asset("vol-1", "clipe.mp4", "clipe.mp4", AssetKind::Video),
    )
    .unwrap();

    let scene_ids = SceneRepo::upsert_batch(
        &conn,
        asset_id,
        &[
            NewScene {
                seq: 0,
                start_ms: 0,
                end_ms: 3_000,
                keyframe_ts_ms: 1_500,
                detector: "ffmpeg_scdet".to_owned(),
                threshold: None,
                avg_motion: None,
                quality: None,
            },
            NewScene {
                seq: 1,
                start_ms: 3_000,
                end_ms: 6_000,
                keyframe_ts_ms: 4_500,
                detector: "ffmpeg_scdet".to_owned(),
                threshold: None,
                avg_motion: None,
                quality: None,
            },
        ],
    )
    .unwrap();
    assert_eq!(scene_ids.len(), 2);

    // Insert out of order: the listing must sort by `ts_ms, id` / `start_ms, id`.
    SearchRepo::insert_ocr_block(
        &conn,
        &NewOcrBlock {
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: 3_500,
            x1: 0.0,
            y1: 0.0,
            x2: 1.0,
            y2: 1.0,
            text: "SAIDA".to_owned(),
            confidence: None,
            lang: None,
            model_id: "ocr.ppocrv6".to_owned(),
            created_at: 1_700_000_006_000,
        },
    )
    .unwrap();
    SearchRepo::insert_ocr_block_quarantined(
        &conn,
        &NewOcrBlock {
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: 500,
            x1: 0.0,
            y1: 0.0,
            x2: 1.0,
            y2: 1.0,
            text: "PRAIA CENTRAL".to_owned(),
            confidence: None,
            lang: None,
            model_id: "ocr.unknown".to_owned(),
            created_at: 1_700_000_006_000,
        },
    )
    .unwrap();

    let ocr = SearchRepo::list_ocr_blocks_for_asset(&conn, asset_id).unwrap();
    assert_eq!(
        ocr.iter()
            .map(|block| block.text.as_str())
            .collect::<Vec<_>>(),
        vec!["PRAIA CENTRAL", "SAIDA"]
    );
    assert_eq!(ocr[0].ts_ms, 500);
    assert_eq!(ocr[0].model_id, "ocr.unknown");
    assert!(
        SearchRepo::search_ocr_fts(&conn, "praia", 10)
            .unwrap()
            .is_empty(),
        "a quarantined block must not be searchable"
    );
    assert!(
        !SearchRepo::search_ocr_fts(&conn, "saida", 10)
            .unwrap()
            .is_empty()
    );

    SearchRepo::insert_transcript_segment(
        &conn,
        &NewTranscriptSegment {
            asset_id,
            scene_id: Some(scene_ids[0]),
            start_ms: 0,
            end_ms: 2_000,
            text: "bom dia".to_owned(),
            lang: None,
            speaker_label: None,
            avg_logprob: None,
            no_speech_prob: None,
            model_id: "asr.parakeet".to_owned(),
            created_at: 1_700_000_006_000,
            words: Vec::new(),
        },
    )
    .unwrap();
    SearchRepo::insert_transcript_segment_quarantined(
        &conn,
        &NewTranscriptSegment {
            asset_id,
            scene_id: None,
            start_ms: 3_000,
            end_ms: 5_000,
            text: "fala legada".to_owned(),
            lang: None,
            speaker_label: None,
            avg_logprob: None,
            no_speech_prob: None,
            model_id: "asr.unknown".to_owned(),
            created_at: 1_700_000_006_000,
            words: Vec::new(),
        },
    )
    .unwrap();

    let segments = SearchRepo::list_transcript_segments_for_asset(&conn, asset_id).unwrap();
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].start_ms, 0);
    assert_eq!(segments[1].model_id, "asr.unknown");
    assert!(
        SearchRepo::search_transcript_fts(&conn, "legada", 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        !SearchRepo::search_transcript_fts(&conn, "bom", 10)
            .unwrap()
            .is_empty()
    );

    // Replacing clears the old rows and their FTS entries (no orphan text, no duplicates).
    assert_eq!(
        SearchRepo::delete_ocr_blocks_for_asset(&conn, asset_id).unwrap(),
        2
    );
    assert_eq!(
        SearchRepo::delete_transcript_segments_for_asset(&conn, asset_id).unwrap(),
        2
    );
    assert_eq!(SceneRepo::delete_for_asset(&conn, asset_id).unwrap(), 2);
    assert!(
        SearchRepo::search_ocr_fts(&conn, "saida", 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        SearchRepo::search_transcript_fts(&conn, "bom", 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        SearchRepo::list_ocr_blocks_for_asset(&conn, asset_id)
            .unwrap()
            .is_empty()
    );
    assert!(
        SearchRepo::list_transcript_segments_for_asset(&conn, asset_id)
            .unwrap()
            .is_empty()
    );
    assert!(
        SceneRepo::list_for_asset(&conn, asset_id)
            .unwrap()
            .is_empty()
    );
}
