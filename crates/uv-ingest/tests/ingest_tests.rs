use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_core::{
    AssetKind, CancelToken, Embedding, ModelRole, ProgressSink, RefKind, Space, UvError,
    VectorIndex, VectorItem, VolumeKind, VolumeState, WatchEvent, WatchEventKind, model_ids,
    truncate_l2_normalize_and_quantize_i8,
};
use uv_db::{
    AssetDuplicateRepo, AssetRepo, AssetStatus, DbWriterActor, DerivativeKind, DerivativeRepo,
    FrameReason, FrameRepo, JobRepo, JobState, NewAsset, NewFace, NewFrame, NewJob, PersonFaceRepo,
    SceneRepo, SearchRepo, StageStatusRepo, VolumeRecord, VolumeRepo, WriterConfig, now_unix_ms,
};
use uv_index::SqliteVecIndex;
use uv_ingest::{
    BestShotOptions, DuplicateMatchKind, DuplicateOptions, FaceClusterOptions, IngestConfig,
    IngestOrchestrator, IngestProfile, JobPriority, JobQueue, KeyframePolicy, RetryDisposition,
    backoff_delay_ms, compute_input_key, job_kinds, plan_keyframe_timestamps,
};
use uv_media::phash_from_rgba;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("uv_ingest_{name}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_unique_png(path: &Path, seed: u32, variant: u8) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ((seed.wrapping_mul(37) + x * 7 + (variant as u32) * 53) & 0xff) as u8;
        let g = ((seed.wrapping_mul(73) + y * 11 + (variant as u32) * 97) & 0xff) as u8;
        let b = (((seed ^ (x * y)) + (variant as u32) * 29) & 0xff) as u8;
        *px = Rgba([r, g, b, 255]);
    }
    img.save(path).expect("save png");
}

fn write_pcm_wav_16k(path: &Path, sample_count: usize, freq_hz: f32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut pcm: Vec<i16> = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let t = (i as f32) / 16_000.0;
        let envelope = if (i / 4_000) % 2 == 0 { 0.7 } else { 0.05 };
        let sample = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * envelope;
        pcm.push((sample * 30_000.0) as i16);
    }
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36 + data_bytes;

    let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes()); // PCM header len
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM format = 1
    bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&16_000u32.to_le_bytes());
    bytes.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for s in pcm {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, &bytes).expect("write wav");
}

struct RecordingProgress {
    events: Mutex<Vec<(u64, u64, Option<String>)>>,
}

impl RecordingProgress {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }
}

impl ProgressSink for RecordingProgress {
    fn report(&self, done: u64, total: u64, message: Option<&str>) {
        self.events
            .lock()
            .expect("lock progress")
            .push((done, total, message.map(str::to_owned)));
    }
}

fn setup_orchestrator(
    temp: &TempDir,
    profile: IngestProfile,
) -> (IngestOrchestrator, uv_db::DbHandle, Arc<SqliteVecIndex>) {
    let db_path = temp.path.join("library.db");
    let cache_dir = temp.path.join("cache");
    let db = DbWriterActor::spawn(&db_path, WriterConfig::default()).expect("spawn db writer");
    let vec_index = Arc::new(SqliteVecIndex::open(&db_path).expect("open vec index"));
    let config = IngestConfig::with_profile(cache_dir, profile);
    let orch = IngestOrchestrator::new(db.clone(), Arc::clone(&vec_index), config);
    (orch, db, vec_index)
}

#[test]
fn d9_incremental_reindexing_160_photos_move_100_rename_50_modify_10() {
    let temp = TempDir::new("d9");
    let root = temp.path.join("library_photos");
    fs::create_dir_all(&root).expect("mkdir root");

    for i in 0..160u32 {
        write_unique_png(&root.join(format!("photo_{i:03}.png")), i, 0);
    }

    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default);
    let cancel = CancelToken::new();

    // Step 1: Initial full ingest of 160 photos.
    let initial = orch
        .ingest_root(&root, &cancel, None)
        .expect("initial ingest");
    assert_eq!(initial.scanned, 160);
    assert_eq!(initial.added, 160);
    assert_eq!(initial.embeddings_computed, 160);
    assert_eq!(initial.thumbs_generated, 160);

    let vec_stats = vec_index.stats().expect("vec stats");
    assert_eq!(vec_stats.visual_count, 160);

    {
        let conn = db.read_conn().expect("read conn");
        let counts = AssetRepo::counts(&conn).expect("counts");
        assert_eq!(counts.total_assets, 160);
        assert_eq!(counts.photos, 160);
        assert_eq!(counts.pending_jobs, 0);
        let ready_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM assets WHERE status = 'ready'",
                [],
                |r| r.get(0),
            )
            .expect("count ready");
        assert_eq!(ready_count, 160);

        // Verify M0 profile skips faces & ocr with `not_implemented_m0`.
        let skipped_m0: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE state = 'skipped' AND error = 'not_implemented_m0'",
                [],
                |r| r.get(0),
            )
            .expect("count skipped m0 jobs");
        assert_eq!(skipped_m0, 320); // 160 faces + 160 ocr
    }

    // Step 2: Re-run with no changes -> fast skip via size+mtime, zero AI work.
    let noop = orch.ingest_root(&root, &cancel, None).expect("noop ingest");
    assert_eq!(noop.scanned, 160);
    assert_eq!(noop.skipped_unchanged, 160);
    assert_eq!(noop.embeddings_computed, 0);
    assert_eq!(noop.thumbs_generated, 0);

    // Step 3: D9 mutations:
    // - Move 100 files into `moved_album/`
    // - Rename 50 files in place
    // - Modify bytes of 10 files
    let moved_dir = root.join("moved_album");
    fs::create_dir_all(&moved_dir).expect("mkdir moved");
    for i in 0..100u32 {
        let src = root.join(format!("photo_{i:03}.png"));
        let dst = moved_dir.join(format!("photo_{i:03}.png"));
        fs::rename(src, dst).expect("move photo");
    }
    for i in 100..150u32 {
        let src = root.join(format!("photo_{i:03}.png"));
        let dst = root.join(format!("renamed_{i:03}.png"));
        fs::rename(src, dst).expect("rename photo");
    }
    for i in 150..160u32 {
        let target = root.join(format!("photo_{i:03}.png"));
        write_unique_png(&target, i, 99);
    }

    // Step 4: Incremental re-index must re-embed ONLY the 10 modified files.
    let incr = orch
        .ingest_root(&root, &cancel, None)
        .expect("incremental ingest");
    assert_eq!(incr.scanned, 160);
    assert_eq!(incr.moved_or_renamed, 150);
    assert_eq!(incr.modified, 10);
    assert_eq!(incr.added, 0);
    assert_eq!(incr.missing_marked, 0);
    assert_eq!(incr.embeddings_computed, 10);
    assert_eq!(incr.thumbs_generated, 10);

    let vec_stats_after = vec_index.stats().expect("vec stats after");
    assert_eq!(vec_stats_after.visual_count, 160);

    {
        let conn = db.read_conn().expect("read conn");
        let counts = AssetRepo::counts(&conn).expect("counts");
        assert_eq!(counts.total_assets, 160);
        assert_eq!(counts.photos, 160);
        assert_eq!(counts.pending_jobs, 0);
        let ready_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM assets WHERE status = 'ready'",
                [],
                |r| r.get(0),
            )
            .expect("count ready");
        assert_eq!(ready_count, 160);

        let moved_hits = SearchRepo::search_asset_fts(&conn, "renamed_125", 10).expect("fts");
        assert!(!moved_hits.is_empty());

        let vol_id = orch.ensure_volume_for_root(&root).expect("vol");
        let moved_rec = AssetRepo::get_by_path(&conn, &vol_id, "moved_album/photo_042.png")
            .expect("get moved")
            .expect("moved record exists");
        assert_eq!(moved_rec.status, AssetStatus::Ready);
        let derivs = DerivativeRepo::list_for_asset(&conn, moved_rec.id).expect("derivs");
        assert!(derivs.iter().any(|d| d.kind == DerivativeKind::Thumb256));
        assert!(derivs.iter().any(|d| d.kind == DerivativeKind::Thumb1024));
    }

    db.shutdown().expect("shutdown db");
}

#[test]
fn job_queue_priorities_idempotency_backoff_and_lease_recovery() {
    let temp = TempDir::new("queue");
    let db_path = temp.path.join("queue.db");
    let db = DbWriterActor::spawn(&db_path, WriterConfig::default()).expect("spawn db");
    let base_now = now_unix_ms();

    db.write_bulk(move |conn| {
        VolumeRepo::upsert(
            conn,
            &VolumeRecord {
                id: "vol-q".to_owned(),
                label: "QueueVol".to_owned(),
                kind: VolumeKind::Fixed,
                serial: None,
                mount_path: Some("E:/".to_owned()),
                fs: Some("NTFS".to_owned()),
                total_bytes: None,
                free_bytes: None,
                last_seen_at: Some(base_now),
                state: VolumeState::Online,
            },
        )?;
        let asset_id = AssetRepo::upsert(
            conn,
            &NewAsset {
                volume_id: "vol-q".to_owned(),
                rel_path: "a.jpg".to_owned(),
                file_name: "a.jpg".to_owned(),
                ext: Some("jpg".to_owned()),
                kind: AssetKind::Photo,
                mime: None,
                size_bytes: 123,
                mtime_ns: 456,
                ctime_ns: None,
                content_hash: Some(vec![1u8; 16]),
                quick_hash: Some(vec![2u8; 16]),
                phash: None,
                dominant_color: None,
                aspect_ratio: None,
                burst_group_id: None,
                width: None,
                height: None,
                duration_ms: None,
                orientation: None,
                rotation: None,
                has_audio: None,
                captured_at: None,
                captured_src: None,
                gps_lat: None,
                gps_lon: None,
                gps_alt: None,
                camera_make: None,
                camera_model: None,
                lens: None,
                iso: None,
                f_number: None,
                exposure: None,
                focal_len: None,
                codec_video: None,
                codec_audio: None,
                fps: None,
                bitrate_bps: None,
                color_primaries: None,
                hdr: None,
                rating: 0,
                favorite: false,
                note: None,
                status: AssetStatus::Pending,
                error: None,
                indexed_at: None,
                now_ms: base_now,
            },
        )?;

        let key_bg = compute_input_key(job_kinds::PROBE, Some(asset_id), Some(&[1u8; 16]), "m0", "bg");
        let key_int = compute_input_key(job_kinds::OCR, Some(asset_id), Some(&[1u8; 16]), "m0", "int");
        let key_idle = compute_input_key(job_kinds::ASR, Some(asset_id), Some(&[1u8; 16]), "m0", "idle");

        let bg_id = JobQueue::enqueue(
            conn,
            &NewJob {
                kind: job_kinds::PROBE.to_owned(),
                asset_id: Some(asset_id),
                volume_id: Some("vol-q".to_owned()),
                priority: JobPriority::BACKGROUND,
                max_attempts: 4,
                input_key: key_bg.clone(),
                payload_json: None,
                created_at: base_now,
            },
        )?;
        assert!(bg_id.is_some());

        // Idempotent duplicate enqueue returns None.
        let dup = JobQueue::enqueue(
            conn,
            &NewJob {
                kind: job_kinds::PROBE.to_owned(),
                asset_id: Some(asset_id),
                volume_id: Some("vol-q".to_owned()),
                priority: JobPriority::BACKGROUND,
                max_attempts: 4,
                input_key: key_bg,
                payload_json: None,
                created_at: base_now,
            },
        )?;
        assert!(dup.is_none());

        JobQueue::enqueue(
            conn,
            &NewJob {
                kind: job_kinds::ASR.to_owned(),
                asset_id: Some(asset_id),
                volume_id: Some("vol-q".to_owned()),
                priority: JobPriority::IDLE,
                max_attempts: 4,
                input_key: key_idle,
                payload_json: None,
                created_at: base_now,
            },
        )?;
        JobQueue::enqueue(
            conn,
            &NewJob {
                kind: job_kinds::OCR.to_owned(),
                asset_id: Some(asset_id),
                volume_id: Some("vol-q".to_owned()),
                priority: JobPriority::INTERACTIVE,
                max_attempts: 4,
                input_key: key_int,
                payload_json: None,
                created_at: base_now,
            },
        )?;

        // Highest priority (INTERACTIVE = 0) is leased first.
        let first = JobQueue::lease_next(conn, "worker-a", None, base_now, 120_000)?
            .expect("lease interactive");
        assert_eq!(first.kind, job_kinds::OCR);
        assert_eq!(first.priority, JobPriority::INTERACTIVE);

        // Renew lease extends lease_until cleanly.
        assert!(JobQueue::renew_lease(conn, first.id, "worker-a", base_now + 30_000, 120_000)?);

        // Simulate crash -> lease expires at base_now + 150_001 -> recover_expired_leases increments attempts to 1 and requeues it.
        let recovered = JobQueue::recover_expired_leases(conn, base_now + 150_001)?;
        assert_eq!(recovered, 1);
        let after_recover = JobRepo::get(conn, first.id)?.expect("job exists");
        assert_eq!(after_recover.state, JobState::Queued);
        assert_eq!(after_recover.attempts, 1);

        // Backoff progression (5s, 30s, 2m, 10m) and exhaustion after max_attempts (4).
        assert_eq!(backoff_delay_ms(1, 0), 5_000);
        assert_eq!(backoff_delay_ms(2, 0), 30_000);
        assert_eq!(backoff_delay_ms(3, 0), 120_000);
        assert_eq!(backoff_delay_ms(4, 0), 600_000);

        for attempt in 2..=4 {
            let leased = JobQueue::lease_next(conn, "worker-b", None, base_now, 120_000)?
                .expect("lease for retry");
            assert_eq!(leased.id, first.id);
            let disp = JobQueue::mark_failed(conn, leased.id, "transient io", base_now, 0)?;
            if attempt < 4 {
                assert!(matches!(
                    disp,
                    RetryDisposition::Retrying {
                        attempts,
                        next_delay
                    } if attempts == attempt && next_delay == Duration::from_millis(backoff_delay_ms(attempt, 0))
                ));
            } else {
                assert_eq!(disp, RetryDisposition::Exhausted { attempts: 4 });
            }
        }
        assert_eq!(
            JobRepo::get(conn, first.id)?.expect("exhausted").state,
            JobState::Failed
        );

        // Remaining queued jobs (BACKGROUND before IDLE) cancel cleanly for asset.
        let cancelled = JobQueue::cancel_for_asset(conn, asset_id, base_now)?;
        assert_eq!(cancelled, 2);
        Ok(())
    })
    .expect("queue assertions");

    db.shutdown().expect("shutdown");
}

#[test]
fn missing_and_restored_asset_preserves_vectors_without_reembedding() {
    let temp = TempDir::new("missing");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    let p1 = root.join("keep.png");
    let p2 = root.join("vanish.png");
    write_unique_png(&p1, 1, 0);
    write_unique_png(&p2, 2, 0);

    let p2_bytes = fs::read(&p2).expect("read p2");
    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default);
    let cancel = CancelToken::new();

    let s1 = orch.ingest_root(&root, &cancel, None).expect("ingest 1");
    assert_eq!(s1.added, 2);
    assert_eq!(vec_index.stats().expect("stats").visual_count, 2);

    // Delete vanish.png -> marked missing, vectors preserved.
    fs::remove_file(&p2).expect("delete p2");
    let s2 = orch.ingest_root(&root, &cancel, None).expect("ingest 2");
    assert_eq!(s2.missing_marked, 1);
    assert_eq!(vec_index.stats().expect("stats missing").visual_count, 2);

    {
        let conn = db.read_conn().expect("conn");
        let vol = orch.ensure_volume_for_root(&root).expect("vol");
        let missing = AssetRepo::get_by_path(&conn, &vol, "vanish.png")
            .expect("get")
            .expect("exists");
        assert_eq!(missing.status, AssetStatus::Missing);
    }

    // Restore exact file bytes -> marked Ready with zero new embeddings.
    fs::write(&p2, p2_bytes).expect("restore p2");
    let s3 = orch.ingest_root(&root, &cancel, None).expect("ingest 3");
    assert_eq!(s3.restored, 1);
    assert_eq!(s3.embeddings_computed, 0);
    assert_eq!(s3.thumbs_generated, 0);

    {
        let conn = db.read_conn().expect("conn");
        let vol = orch.ensure_volume_for_root(&root).expect("vol");
        let restored = AssetRepo::get_by_path(&conn, &vol, "vanish.png")
            .expect("get")
            .expect("exists");
        assert_eq!(restored.status, AssetStatus::Ready);
    }

    db.shutdown().expect("shutdown");
}

#[test]
fn audio_wav_video_phash_ocr_dedup_progress_and_cancellation() {
    let temp = TempDir::new("multimodal");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");

    let wav_path = root.join("voice_note.wav");
    write_pcm_wav_16k(&wav_path, 16_000, 440.0);

    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default);
    let progress = RecordingProgress::new();
    let cancel = CancelToken::new();

    let audio_stats = orch
        .ingest_root(&root, &cancel, Some(&progress))
        .expect("ingest audio");
    assert_eq!(audio_stats.added, 1);
    assert_eq!(audio_stats.thumbs_generated, 1);
    assert!(audio_stats.embeddings_computed >= 1);
    assert!(!progress.events.lock().expect("lock").is_empty());

    let vec_stats = vec_index.stats().expect("vec stats");
    assert!(vec_stats.audio_count >= 1);

    // Cancel token stops ingestion cleanly.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let err = orch
        .ingest_root(&root, &cancelled, None)
        .expect_err("must cancel");
    assert!(matches!(err, UvError::Cancelled));

    // Verify pHash OCR deduplication on video keyframes (Hamming distance <= 4 skipped).
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let video_path = root.join("clip.mp4");
    fs::write(&video_path, b"synthetic-mp4-container").expect("write dummy mp4");

    let f0_rel = "test_kf/f0.png".to_owned();
    let f1_rel = "test_kf/f1.png".to_owned();
    let f2_rel = "test_kf/f2.png".to_owned();
    let cache = orch.config().cache_dir.clone();
    write_unique_png(&cache.join(&f0_rel), 10, 0);
    // Copy exact pixels for f1 so Hamming distance == 0 (<= 4 -> skipped).
    fs::copy(cache.join(&f0_rel), cache.join(&f1_rel)).expect("copy f1");
    // Distinct gradient pattern for f2 -> Hamming distance > 4 -> OCR runs.
    let mut distinct: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(32, 32);
    for (x, y, px) in distinct.enumerate_pixels_mut() {
        let v = if (x < 16) == (y < 16) { 255 } else { 0 };
        *px = Rgba([v, 255 - v, if y > 16 { 255 } else { 0 }, 255]);
    }
    distinct
        .save(cache.join(&f2_rel))
        .expect("save distinct f2");

    let img0 = image::open(cache.join(&f0_rel))
        .expect("open f0")
        .to_rgba8();
    let img2 = image::open(cache.join(&f2_rel))
        .expect("open f2")
        .to_rgba8();
    let h0 = phash_from_rgba(&uv_core::RgbaImage {
        width: img0.width(),
        height: img0.height(),
        data: img0.into_raw(),
    })
    .expect("phash 0");
    let h2 = phash_from_rgba(&uv_core::RgbaImage {
        width: img2.width(),
        height: img2.height(),
        data: img2.into_raw(),
    })
    .expect("phash 2");
    assert!(
        uv_media::hamming_distance(h0, h2) > 4,
        "f0 and f2 must differ visually by > 4 bits"
    );

    let now_ms = now_unix_ms();
    let video_asset_id = db
        .write_bulk(move |conn| {
            let aid = AssetRepo::upsert(
                conn,
                &NewAsset {
                    volume_id: vol.clone(),
                    rel_path: "clip.mp4".to_owned(),
                    file_name: "clip.mp4".to_owned(),
                    ext: Some("mp4".to_owned()),
                    kind: AssetKind::Video,
                    mime: None,
                    size_bytes: 23,
                    mtime_ns: 1,
                    ctime_ns: None,
                    content_hash: Some(vec![7u8; 16]),
                    quick_hash: Some(vec![7u8; 16]),
                    phash: None,
                    dominant_color: None,
                    aspect_ratio: None,
                    burst_group_id: None,
                    width: Some(32),
                    height: Some(32),
                    duration_ms: Some(3000),
                    orientation: None,
                    rotation: None,
                    has_audio: Some(false),
                    captured_at: None,
                    captured_src: None,
                    gps_lat: None,
                    gps_lon: None,
                    gps_alt: None,
                    camera_make: None,
                    camera_model: None,
                    lens: None,
                    iso: None,
                    f_number: None,
                    exposure: None,
                    focal_len: None,
                    codec_video: None,
                    codec_audio: None,
                    fps: None,
                    bitrate_bps: None,
                    color_primaries: None,
                    hdr: None,
                    rating: 0,
                    favorite: false,
                    note: None,
                    status: AssetStatus::Pending,
                    error: None,
                    indexed_at: None,
                    now_ms,
                },
            )?;
            for (ts_ms, rel) in [(0, f0_rel), (1000, f1_rel), (2000, f2_rel)] {
                FrameRepo::upsert(
                    conn,
                    &NewFrame {
                        asset_id: aid,
                        scene_id: None,
                        ts_ms,
                        reason: FrameReason::Keyframe,
                        thumb_path: Some(rel),
                        phash: None,
                    },
                )?;
            }
            JobQueue::enqueue(
                conn,
                &NewJob {
                    kind: job_kinds::OCR.to_owned(),
                    asset_id: Some(aid),
                    volume_id: Some(vol),
                    priority: JobPriority::INTERACTIVE,
                    max_attempts: 4,
                    input_key: compute_input_key(
                        job_kinds::OCR,
                        Some(aid),
                        Some(&[7u8; 16]),
                        "m0",
                        "v",
                    ),
                    payload_json: None,
                    created_at: now_ms,
                },
            )?;
            Ok(aid)
        })
        .expect("setup video ocr test");

    let mut path_map = std::collections::HashMap::new();
    path_map.insert(video_asset_id, video_path);
    let mut dedup_stats = uv_ingest::IngestStats::default();
    orch.drain_queue_for_root(&root, &path_map, &cancel, None, &mut dedup_stats)
        .expect("drain ocr dedup");
    assert_eq!(dedup_stats.ocr_frames_skipped_phash, 1);
    assert_eq!(dedup_stats.ocr_frames_processed, 2);

    // WatchEvent rename updates location without re-embedding.
    let new_wav = root.join("voice_renamed.wav");
    fs::rename(&wav_path, &new_wav).expect("rename wav");
    let watch_stats = orch
        .handle_watch_events(
            &root,
            &[WatchEvent {
                kind: WatchEventKind::Renamed,
                path: new_wav,
                old_path: Some(wav_path),
            }],
            &cancel,
            None,
        )
        .expect("watch rename");
    assert_eq!(watch_stats.moved_or_renamed, 1);
    assert_eq!(watch_stats.embeddings_computed, 0);

    db.shutdown().expect("shutdown");
}

#[test]
fn full_profile_is_default_and_executes_all_photo_stages() {
    let def = IngestConfig::default();
    assert_eq!(def.profile, IngestProfile::Full);
    assert!(def.enable_photo_ocr);
    assert!(def.enable_photo_faces);

    let temp = TempDir::new("full_profile");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_unique_png(&root.join("beach_receipt.png"), 10, 0);

    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::Full);
    let cancel = CancelToken::new();
    let stats = orch.ingest_root(&root, &cancel, None).expect("full ingest");
    assert_eq!(stats.added, 1);
    // visual + text embeddings computed for Full photo pipeline
    assert_eq!(stats.embeddings_computed, 2);
    assert_eq!(stats.thumbs_generated, 1);

    let vstats = vec_index.stats().expect("vec stats");
    assert_eq!(vstats.visual_count, 1);
    assert_eq!(vstats.text_count, 1);

    let conn = db.read_conn().expect("read");
    let skipped_m0: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE error = 'not_implemented_m0'",
            [],
            |r| r.get(0),
        )
        .expect("check no m0 skip");
    assert_eq!(skipped_m0, 0);

    let assets = AssetRepo::list_filtered(&conn, &Default::default(), 10, 0).expect("list");
    assert_eq!(assets.len(), 1);
    assert!(assets[0].dominant_color.is_some());
    assert!(assets[0].aspect_ratio.is_some());
    assert!(assets[0].phash.is_some());
    drop(conn);

    db.shutdown().expect("shutdown");
}

#[test]
fn cluster_faces_groups_by_arcface_cosine_and_preserves_named_people() {
    let temp = TempDir::new("cluster_faces");
    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::Full);
    let now_ms = now_unix_ms();

    let (ana_id, a1, f1, f2, f3) = db
        .write_bulk(move |conn| {
            VolumeRepo::upsert(
                conn,
                &VolumeRecord {
                    id: "vol-cf".to_owned(),
                    label: "cf".to_owned(),
                    kind: VolumeKind::Fixed,
                    serial: None,
                    mount_path: None,
                    fs: None,
                    total_bytes: None,
                    free_bytes: None,
                    last_seen_at: Some(now_ms),
                    state: VolumeState::Online,
                },
            )?;
            let make_asset = |name: &str| {
                AssetRepo::upsert(
                    conn,
                    &NewAsset {
                        volume_id: "vol-cf".to_owned(),
                        rel_path: name.to_owned(),
                        file_name: name.to_owned(),
                        ext: Some("jpg".to_owned()),
                        kind: AssetKind::Photo,
                        mime: None,
                        size_bytes: 100,
                        mtime_ns: 1,
                        ctime_ns: None,
                        content_hash: Some(name.as_bytes().to_vec()),
                        quick_hash: None,
                        phash: None,
                        dominant_color: None,
                        aspect_ratio: None,
                        burst_group_id: None,
                        width: Some(800),
                        height: Some(600),
                        duration_ms: None,
                        orientation: None,
                        rotation: None,
                        has_audio: None,
                        captured_at: Some(now_ms),
                        captured_src: None,
                        gps_lat: None,
                        gps_lon: None,
                        gps_alt: None,
                        camera_make: None,
                        camera_model: None,
                        lens: None,
                        iso: None,
                        f_number: None,
                        exposure: None,
                        focal_len: None,
                        codec_video: None,
                        codec_audio: None,
                        fps: None,
                        bitrate_bps: None,
                        color_primaries: None,
                        hdr: None,
                        rating: 0,
                        favorite: false,
                        note: None,
                        status: AssetStatus::Ready,
                        error: None,
                        indexed_at: Some(now_ms),
                        now_ms,
                    },
                )
            };
            let a1 = make_asset("ana1.jpg")?;
            let a2 = make_asset("ana2.jpg")?;
            let a3 = make_asset("other.jpg")?;

            let ana_id = PersonFaceRepo::create_person(conn, "Ana", now_ms)?;
            let mk_face = |asset_id: i64, pid: Option<i64>, q: f64| {
                PersonFaceRepo::insert_face(
                    conn,
                    &NewFace {
                        asset_id,
                        scene_id: None,
                        frame_id: None,
                        ts_ms: None,
                        x1: 10.0,
                        y1: 10.0,
                        x2: 90.0,
                        y2: 90.0,
                        det_confidence: Some(0.99),
                        quality: Some(q),
                        blur_score: Some(200.0),
                        pose_yaw: None,
                        pose_pitch: None,
                        embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                        person_id: pid,
                        cluster_id: None,
                        cluster_conf: None,
                        created_at: now_ms,
                    },
                )
            };
            let f1 = mk_face(a1, Some(ana_id), 0.7)?;
            let f2 = mk_face(a2, None, 0.9)?;
            let f3 = mk_face(a3, None, 0.8)?;
            Ok((ana_id, a1, f1, f2, f3))
        })
        .expect("seed faces");

    let mut v_ana = vec![0.0_f32; 512];
    v_ana[0] = 1.0;
    let mut v_ana_close = vec![0.0_f32; 512];
    v_ana_close[0] = 0.98;
    v_ana_close[1] = (1.0_f32 - 0.98 * 0.98).sqrt();
    let mut v_other = vec![0.0_f32; 512];
    v_other[10] = 1.0;

    let e1 = Embedding::from_f32(Space::Face, model_ids::FACE_ARCFACE_R100, &v_ana);
    let e2 = Embedding::from_f32(Space::Face, model_ids::FACE_ARCFACE_R100, &v_ana_close);
    let e3 = Embedding::from_f32(Space::Face, model_ids::FACE_ARCFACE_R100, &v_other);
    vec_index
        .upsert_with_full_blobs(&[
            (
                &VectorItem {
                    space: Space::Face,
                    model: e1.model,
                    dim: 512,
                    data: e1.data,
                    ref_kind: RefKind::Face,
                    ref_id: Some(f1),
                    asset: a1,
                    scene: None,
                    frame: None,
                    ts_ms: None,
                },
                None,
            ),
            (
                &VectorItem {
                    space: Space::Face,
                    model: e2.model,
                    dim: 512,
                    data: e2.data,
                    ref_kind: RefKind::Face,
                    ref_id: Some(f2),
                    asset: a1 + 1,
                    scene: None,
                    frame: None,
                    ts_ms: None,
                },
                None,
            ),
            (
                &VectorItem {
                    space: Space::Face,
                    model: e3.model,
                    dim: 512,
                    data: e3.data,
                    ref_kind: RefKind::Face,
                    ref_id: Some(f3),
                    asset: a1 + 2,
                    scene: None,
                    frame: None,
                    ts_ms: None,
                },
                None,
            ),
        ])
        .expect("upsert face vecs");

    let report = orch
        .cluster_faces(&FaceClusterOptions::default())
        .expect("cluster faces");
    assert_eq!(report.faces_evaluated, 3);
    assert_eq!(report.faces_assigned, 2);
    assert_eq!(report.people_created, 1);
    assert_eq!(report.clusters.len(), 2);

    let conn = db.read_conn().expect("read");
    let people = PersonFaceRepo::list_people_with_counts(&conn, false).expect("list people");
    assert_eq!(people.len(), 2);
    let ana = people.iter().find(|p| p.id == ana_id).expect("ana exists");
    assert_eq!(ana.name, "Ana");
    assert_eq!(ana.face_count, 2);
    assert_eq!(ana.asset_count, 2);

    let p1 = people.iter().find(|p| p.id != ana_id).expect("auto person");
    assert_eq!(p1.name, "Pessoa 1");
    assert_eq!(p1.cover_face_id, Some(f3));

    drop(conn);
    db.shutdown().expect("shutdown");
}

#[test]
fn find_duplicates_detects_exact_phash_and_visual_duplicates() {
    let temp = TempDir::new("duplicates");
    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::Full);
    let now_ms = now_unix_ms();

    let ids = db
        .write_bulk(move |conn| {
            VolumeRepo::upsert(
                conn,
                &VolumeRecord {
                    id: "vol-dup".to_owned(),
                    label: "dup".to_owned(),
                    kind: VolumeKind::Fixed,
                    serial: None,
                    mount_path: None,
                    fs: None,
                    total_bytes: None,
                    free_bytes: None,
                    last_seen_at: Some(now_ms),
                    state: VolumeState::Online,
                },
            )?;
            let ins = |name: &str, chash: Vec<u8>, phash: Option<i64>, w: i32, size: i64| {
                AssetRepo::upsert(
                    conn,
                    &NewAsset {
                        volume_id: "vol-dup".to_owned(),
                        rel_path: name.to_owned(),
                        file_name: name.to_owned(),
                        ext: Some("png".to_owned()),
                        kind: AssetKind::Photo,
                        mime: None,
                        size_bytes: size,
                        mtime_ns: 1,
                        ctime_ns: None,
                        content_hash: Some(chash),
                        quick_hash: None,
                        phash,
                        dominant_color: None,
                        aspect_ratio: Some(1.0),
                        burst_group_id: None,
                        width: Some(w),
                        height: Some(w),
                        duration_ms: None,
                        orientation: None,
                        rotation: None,
                        has_audio: None,
                        captured_at: Some(now_ms),
                        captured_src: None,
                        gps_lat: None,
                        gps_lon: None,
                        gps_alt: None,
                        camera_make: None,
                        camera_model: None,
                        lens: None,
                        iso: None,
                        f_number: None,
                        exposure: None,
                        focal_len: None,
                        codec_video: None,
                        codec_audio: None,
                        fps: None,
                        bitrate_bps: None,
                        color_primaries: None,
                        hdr: None,
                        rating: 0,
                        favorite: false,
                        note: None,
                        status: AssetStatus::Ready,
                        error: None,
                        indexed_at: Some(now_ms),
                        now_ms,
                    },
                )
            };
            // Pair 1: exact content_hash
            let a1 = ins(
                "exact_lo.png",
                vec![1; 32],
                Some(0x0000_0000_0000_0001),
                500,
                1000,
            )?;
            let a2 = ins(
                "exact_hi.png",
                vec![1; 32],
                Some(0x0000_0000_0000_0001),
                1000,
                2000,
            )?;
            // Pair 2: distinct content_hash, Hamming distance 3 (<= 6)
            let b1 = ins(
                "ph_1.png",
                vec![2; 32],
                Some(0x00FF_00FF_0000_0000u64 as i64),
                800,
                1500,
            )?;
            let b2 = ins(
                "ph_2.png",
                vec![3; 32],
                Some(0x00FF_00FF_0000_0007u64 as i64),
                1200,
                2500,
            )?;
            // Pair 3: distinct content_hash & far pHash, near-identical visual embedding
            let c1 = ins(
                "vis_1.png",
                vec![4; 32],
                Some(0x0F0F_0F0F_0F0F_0F0Fu64 as i64),
                800,
                1000,
            )?;
            let c2 = ins(
                "vis_2.png",
                vec![5; 32],
                Some(0x7070_7070_7070_7070u64 as i64),
                1600,
                3000,
            )?;
            // Distinct singleton
            let d1 = ins(
                "unique.png",
                vec![6; 32],
                Some(0x5555_AAAA_5555_AAAAu64 as i64),
                800,
                1000,
            )?;
            Ok(vec![a1, a2, b1, b2, c1, c2, d1])
        })
        .expect("seed dup assets");

    let mut v1 = vec![0.0_f32; 768];
    v1[0] = 1.0;
    let mut v2 = vec![0.0_f32; 768];
    v2[0] = 0.99;
    v2[1] = (1.0_f32 - 0.99 * 0.99).sqrt();
    let mut v_unique = vec![0.0_f32; 768];
    v_unique[100] = 1.0;

    let mk_item = |aid: i64, full: &[f32]| {
        let (q, _) = truncate_l2_normalize_and_quantize_i8(full, 256);
        let item = VectorItem {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            dim: 256,
            data: uv_core::i8_slice_to_bytes(&q),
            ref_kind: RefKind::Photo,
            ref_id: Some(aid),
            asset: aid,
            scene: None,
            frame: None,
            ts_ms: None,
        };
        (item, full.to_vec())
    };
    let (ic1, fc1) = mk_item(ids[4], &v1);
    let (ic2, fc2) = mk_item(ids[5], &v2);
    let (id1, fd1) = mk_item(ids[6], &v_unique);
    vec_index
        .upsert_with_full_blobs(&[
            (&ic1, Some(fc1.as_slice())),
            (&ic2, Some(fc2.as_slice())),
            (&id1, Some(fd1.as_slice())),
        ])
        .expect("upsert visual");

    let groups = orch
        .find_duplicates(&DuplicateOptions::default())
        .expect("find duplicates");
    assert_eq!(groups.len(), 3);
    assert!(
        groups
            .iter()
            .any(|g| g.match_kind == DuplicateMatchKind::ExactHash
                && g.recommended_keep_id == ids[1])
    );
    assert!(
        groups
            .iter()
            .any(|g| g.match_kind == DuplicateMatchKind::NearPhash
                && g.recommended_keep_id == ids[3])
    );
    assert!(
        groups
            .iter()
            .any(|g| g.match_kind == DuplicateMatchKind::NearVisual
                && g.recommended_keep_id == ids[5])
    );

    db.shutdown().expect("shutdown");
}

#[test]
fn select_best_shots_ranks_burst_by_sharpness_resolution_and_face_quality() {
    let temp = TempDir::new("best_shots");
    let (orch, db, _vec) = setup_orchestrator(&temp, IngestProfile::Full);
    let now_ms = now_unix_ms();

    // Create two burst thumbnails: blurry vs sharp checkerboard
    let blurry_rel = "b/blurry.png".to_owned();
    let sharp_rel = "b/sharp.png".to_owned();
    let blurry_path = temp.path.join("cache").join(&blurry_rel);
    let sharp_path = temp.path.join("cache").join(&sharp_rel);
    fs::create_dir_all(blurry_path.parent().unwrap()).expect("mkdir cache");
    ImageBuffer::from_fn(64, 64, |_, _| Rgba([120u8, 120, 120, 255]))
        .save(&blurry_path)
        .expect("save blurry");
    ImageBuffer::from_fn(64, 64, |x, y| {
        let v: u8 = if ((x / 2 + y / 2) % 2) == 0 { 240 } else { 15 };
        Rgba([v, v, v, 255])
    })
    .save(&sharp_path)
    .expect("save sharp");

    let (b1, b2) = db
        .write_bulk(move |conn| {
            VolumeRepo::upsert(
                conn,
                &VolumeRecord {
                    id: "vol-burst".to_owned(),
                    label: "burst".to_owned(),
                    kind: VolumeKind::Fixed,
                    serial: None,
                    mount_path: None,
                    fs: None,
                    total_bytes: None,
                    free_bytes: None,
                    last_seen_at: Some(now_ms),
                    state: VolumeState::Online,
                },
            )?;
            let ins = |name: &str, cap_ms: i64, w: i32| {
                AssetRepo::upsert(
                    conn,
                    &NewAsset {
                        volume_id: "vol-burst".to_owned(),
                        rel_path: name.to_owned(),
                        file_name: name.to_owned(),
                        ext: Some("png".to_owned()),
                        kind: AssetKind::Photo,
                        mime: None,
                        size_bytes: 1000,
                        mtime_ns: 1,
                        ctime_ns: None,
                        content_hash: Some(name.as_bytes().to_vec()),
                        quick_hash: None,
                        phash: Some(0x1111_2222_3333_4444),
                        dominant_color: None,
                        aspect_ratio: Some(1.0),
                        burst_group_id: None,
                        width: Some(w),
                        height: Some(w),
                        duration_ms: None,
                        orientation: None,
                        rotation: None,
                        has_audio: None,
                        captured_at: Some(cap_ms),
                        captured_src: None,
                        gps_lat: None,
                        gps_lon: None,
                        gps_alt: None,
                        camera_make: None,
                        camera_model: None,
                        lens: None,
                        iso: None,
                        f_number: None,
                        exposure: None,
                        focal_len: None,
                        codec_video: None,
                        codec_audio: None,
                        fps: None,
                        bitrate_bps: None,
                        color_primaries: None,
                        hdr: None,
                        rating: 0,
                        favorite: false,
                        note: None,
                        status: AssetStatus::Ready,
                        error: None,
                        indexed_at: Some(now_ms),
                        now_ms,
                    },
                )
            };
            let b1 = ins("burst_1.png", 1_700_000_000_000, 1000)?;
            let b2 = ins("burst_2.png", 1_700_000_001_500, 2000)?;
            let _isolated = ins("later.png", 1_700_000_500_000, 1000)?;

            DerivativeRepo::upsert(
                conn,
                &uv_db::NewDerivative {
                    asset_id: b1,
                    kind: DerivativeKind::Thumb1024,
                    variant: "1024".to_owned(),
                    rel_path: blurry_rel,
                    width: Some(64),
                    height: Some(64),
                    ts_ms: None,
                    bytes: Some(100),
                    created_at: now_ms,
                },
            )?;
            DerivativeRepo::upsert(
                conn,
                &uv_db::NewDerivative {
                    asset_id: b2,
                    kind: DerivativeKind::Thumb1024,
                    variant: "1024".to_owned(),
                    rel_path: sharp_rel,
                    width: Some(64),
                    height: Some(64),
                    ts_ms: None,
                    bytes: Some(100),
                    created_at: now_ms,
                },
            )?;
            Ok((b1, b2))
        })
        .expect("seed burst");

    let groups = orch
        .select_best_shots(&BestShotOptions::default())
        .expect("select best shots");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].best_asset_id, b2);
    assert_eq!(groups[0].candidates.len(), 2);
    assert!(
        groups[0]
            .candidates
            .iter()
            .find(|c| c.asset_id == b2)
            .unwrap()
            .is_best
    );
    assert!(
        !groups[0]
            .candidates
            .iter()
            .find(|c| c.asset_id == b1)
            .unwrap()
            .is_best
    );

    let conn = db.read_conn().expect("read");
    let rec2 = AssetRepo::get_by_id(&conn, b2)
        .expect("get")
        .expect("exists");
    assert_eq!(
        rec2.burst_group_id.as_deref(),
        Some(groups[0].burst_group_id.as_str())
    );
    drop(conn);

    db.shutdown().expect("shutdown");
}

/// F2.16: a `Full` photo ingest leaves per-stage evidence in `asset_stage_status`, with the real
/// model id, the execution provider and `mode = "local"`. Jobs without a stage must not invent one.
#[test]
fn stage_provenance_is_persisted_for_done_stages() {
    let temp = TempDir::new("stage_done");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_unique_png(&root.join("praia.png"), 7, 0);

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::Full);
    let cancel = CancelToken::new();
    let stats = orch.ingest_root(&root, &cancel, None).expect("full ingest");
    assert_eq!(stats.added, 1);

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "praia.png")
        .expect("get asset")
        .expect("asset exists");
    let stages = StageStatusRepo::list_for_asset(&conn, asset.id).expect("list stages");
    let find = |key: &str| stages.iter().find(|record| record.stage == key);

    let visual = find("visual_embedding").expect("visual_embedding stage must be recorded");
    assert_eq!(visual.status, "done");
    assert_eq!(
        visual.model_id.as_deref(),
        Some(model_ids::EMBED_GEMMA2_VISION.as_str()),
        "the stage must name the vision tower that produced the vector"
    );
    assert_eq!(visual.mode.as_deref(), Some("local"));
    assert!(
        matches!(
            visual.provider.as_deref(),
            Some("cuda" | "directml" | "cpu" | "deterministic-offline")
        ),
        "provider must be the real execution backend, got {:?}",
        visual.provider
    );

    let faces = find("faces").expect("faces stage must be recorded");
    assert_eq!(faces.status, "done");
    assert_eq!(
        faces.model_id.as_deref(),
        Some(model_ids::FACE_SCRFD_2_5G.as_str())
    );

    let ocr = find("ocr").expect("ocr stage must be recorded");
    assert_eq!(ocr.status, "done");
    assert_eq!(
        ocr.model_id.as_deref(),
        Some(model_ids::OCR_PPOCRV6_SMALL.as_str())
    );

    let tags = find("tags").expect("the tag job must stamp the tags stage");
    if tags.status == "done" {
        assert!(
            tags.model_id
                .as_deref()
                .is_some_and(|id| id.starts_with("siglip2-base-224@")),
            "the tag stage must name the calibrated SigLIP scorer, got {:?}",
            tags.model_id
        );
    } else {
        assert_eq!(tags.status, "skipped");
        assert!(
            matches!(
                tags.error.as_deref(),
                Some("tagger_model_unavailable" | "no_new_tags" | "no_representative_frame")
            ),
            "unexpected tag skip reason {:?}",
            tags.error
        );
        assert!(
            tags.model_id.is_none(),
            "a skipped stage carries no model evidence"
        );
    }

    // The caption stage only reports done with a real Florence-2 decoder.
    let caption = find("caption").expect("the caption job must stamp the caption stage");
    if caption.status == "done" {
        assert_eq!(
            caption.model_id.as_deref(),
            Some(model_ids::VLM_FLORENCE2_BASE.as_str())
        );
    } else {
        assert_eq!(caption.status, "skipped");
        assert!(
            matches!(
                caption.error.as_deref(),
                Some("caption_model_unavailable" | "no_representative_frame")
            ),
            "unexpected caption skip reason {:?}",
            caption.error
        );
        assert!(caption.model_id.is_none());
    }

    // No stage is invented for probe/thumb/vad/embed_audio/embed_text or the photo's absent scenes.
    for unmapped in ["probe", "thumb", "vad", "embed_audio", "scenes"] {
        assert!(
            find(unmapped).is_none(),
            "{unmapped} must not be written by this profile"
        );
    }
    drop(conn);

    db.shutdown().expect("shutdown");
}

/// F4.4: the provider stamped on `visual_embedding` is the provider the manager reports for the
/// vision model (same session, not a global guess), and that inventory entry carries its dtype.
#[test]
fn visual_embedding_provenance_matches_the_runtime_inventory() {
    let temp = TempDir::new("stage_provider_inventory");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_unique_png(&root.join("praia.png"), 17, 0);

    let manager = Arc::new(uv_ml::OrtModelManager::new(uv_ml::ModelManagerConfig {
        models_dir: Some(temp.path.join("missing-models")),
        manifest: None,
        load_policy: uv_ml::ModelLoadPolicy::DeterministicFallback,
        ..Default::default()
    }));
    let (orch, db, _vec_index) =
        orchestrator_with_manager(&temp, IngestProfile::Full, Arc::clone(&manager));
    let cancel = CancelToken::new();
    orch.ingest_root(&root, &cancel, None).expect("full ingest");

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "praia.png")
        .expect("get asset")
        .expect("asset exists");
    let stages = StageStatusRepo::list_for_asset(&conn, asset.id).expect("list stages");
    let visual = stages
        .iter()
        .find(|record| record.stage == "visual_embedding")
        .expect("visual_embedding stage must be recorded");

    let inventory = manager.runtime_inventory();
    let vision = inventory
        .iter()
        .find(|info| info.role == ModelRole::EmbedVision)
        .expect("the vision model must still be loaded after the stage ran");
    assert_eq!(vision.dtype, "deterministic");
    assert_eq!(
        visual.provider.as_deref(),
        Some(vision.provider.as_str()),
        "the stage provider must come from the vision session, got {:?}",
        visual.provider
    );
    assert_eq!(
        visual.model_id.as_deref(),
        Some(model_ids::EMBED_GEMMA2_VISION.as_str())
    );
    drop(conn);

    db.shutdown().expect("shutdown");
}

/// F2.16: an M0 photo ingest skips faces/OCR; the persisted stage must say `skipped` and keep the
/// reason instead of looking like success.
#[test]
fn stage_provenance_keeps_the_skip_reason() {
    let temp = TempDir::new("stage_skipped");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_unique_png(&root.join("retrato.png"), 8, 0);

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default);
    let cancel = CancelToken::new();
    orch.ingest_root(&root, &cancel, None).expect("m0 ingest");

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "retrato.png")
        .expect("get asset")
        .expect("asset exists");
    let stages = StageStatusRepo::list_for_asset(&conn, asset.id).expect("list stages");

    for key in ["faces", "ocr"] {
        let record = stages
            .iter()
            .find(|record| record.stage == key)
            .unwrap_or_else(|| panic!("{key} stage must be recorded"));
        assert_eq!(record.status, "skipped", "{key} must be skipped in M0");
        assert_eq!(
            record.error.as_deref(),
            Some("not_implemented_m0"),
            "{key} must keep the skip reason"
        );
        assert!(
            record.model_id.is_none(),
            "{key} skipped has no model evidence"
        );
    }

    let visual = stages
        .iter()
        .find(|record| record.stage == "visual_embedding")
        .expect("visual stage");
    assert_eq!(visual.status, "done");
    assert!(visual.model_id.is_some());

    drop(conn);
    db.shutdown().expect("shutdown");
}

/// F3.5/F3.3: without real models the `caption` job must skip honestly and the `tag` job must
/// skip for the missing tagger — no synthesized caption and no invented tags are written.
#[test]
fn caption_and_tag_jobs_skip_honestly_without_real_models() {
    let temp = TempDir::new("caption_tag_skip");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_unique_png(&root.join("praia.png"), 21, 0);

    let (orch, db, _vec_index) = orchestrator_without_models(&temp, IngestProfile::Full);
    let cancel = CancelToken::new();
    let stats = orch.ingest_root(&root, &cancel, None).expect("ingest");
    assert_eq!(stats.added, 1);
    assert_eq!(
        stats.captions_generated, 0,
        "no real decoder means no caption"
    );

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "praia.png")
        .expect("get asset")
        .expect("asset exists");

    assert!(
        asset.ai_caption.is_none(),
        "ai_caption must stay empty without a real caption, got {:?}",
        asset.ai_caption
    );

    let stages = StageStatusRepo::list_for_asset(&conn, asset.id).expect("list stages");
    let caption = stages
        .iter()
        .find(|record| record.stage == "caption")
        .expect("caption stage must be recorded");
    assert_eq!(caption.status, "skipped");
    assert_eq!(
        caption.error.as_deref(),
        Some("caption_model_unavailable"),
        "the skip reason must be honest"
    );
    assert!(caption.model_id.is_none());

    let tags = stages
        .iter()
        .find(|record| record.stage == "tags")
        .expect("tags stage must be recorded");
    assert_eq!(tags.status, "skipped");
    assert!(
        matches!(
            tags.error.as_deref(),
            Some("tagger_model_unavailable" | "no_new_tags")
        ),
        "unexpected tag skip reason {:?}",
        tags.error
    );

    let tag_rows: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM asset_tags WHERE asset_id = ?1",
            rusqlite::params![asset.id],
            |r| r.get(0),
        )
        .expect("count tags");
    assert_eq!(tag_rows, 0, "no tag may be written without real evidence");
    drop(conn);

    db.shutdown().expect("shutdown");
}

fn workspace_models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("models")
}

/// Spawns the DB/vector index for `temp` and wraps `manager` in an orchestrator.
fn orchestrator_with_manager(
    temp: &TempDir,
    profile: IngestProfile,
    manager: Arc<uv_ml::OrtModelManager>,
) -> (IngestOrchestrator, uv_db::DbHandle, Arc<SqliteVecIndex>) {
    let db_path = temp.path.join("library.db");
    let cache_dir = temp.path.join("cache");
    let db = DbWriterActor::spawn(&db_path, WriterConfig::default()).expect("spawn db writer");
    let vec_index = Arc::new(SqliteVecIndex::open(&db_path).expect("open vec index"));
    let config = IngestConfig::with_profile(cache_dir, profile);
    let orch =
        IngestOrchestrator::with_model_manager(db.clone(), Arc::clone(&vec_index), config, manager);
    (orch, db, vec_index)
}

/// Orchestrator whose model manager can never load weights: the deterministic offline backend.
///
/// `IngestOrchestrator::new` resolves `%LOCALAPPDATA%\UltraVision\models`, which may contain real
/// weights on a developer machine; this keeps the "no real model" contract tests hermetic.
fn orchestrator_without_models(
    temp: &TempDir,
    profile: IngestProfile,
) -> (IngestOrchestrator, uv_db::DbHandle, Arc<SqliteVecIndex>) {
    let manager = Arc::new(uv_ml::OrtModelManager::new(uv_ml::ModelManagerConfig {
        models_dir: Some(temp.path.join("missing-models")),
        manifest: None,
        load_policy: uv_ml::ModelLoadPolicy::DeterministicFallback,
        ..Default::default()
    }));
    orchestrator_with_manager(temp, profile, manager)
}

/// Builds an orchestrator over the workspace models with `StrictManifest`, or `None` when the
/// pinned weights are not installed (CI stays hermetic).
fn real_orchestrator(
    temp: &TempDir,
) -> Option<(IngestOrchestrator, uv_db::DbHandle, Arc<SqliteVecIndex>)> {
    let models_dir = workspace_models_dir();
    for file in [
        "manifest.json",
        "vision/model.onnx",
        "text/model.onnx",
        "vlm/vision_encoder_int8.onnx",
        "vlm/encoder_model_int8.onnx",
        "vlm/embed_tokens_int8.onnx",
        "vlm/decoder_model_merged_int8.onnx",
        "vlm/tokenizer.json",
    ] {
        if !models_dir.join(file).is_file() {
            return None;
        }
    }
    let manifest = uv_ml::ModelManifest::load(&models_dir.join("manifest.json")).ok()?;
    let manager = Arc::new(uv_ml::OrtModelManager::new(uv_ml::ModelManagerConfig {
        models_dir: Some(models_dir),
        manifest: Some(manifest),
        load_policy: uv_ml::ModelLoadPolicy::StrictManifest,
        ..Default::default()
    }));
    Some(orchestrator_with_manager(
        temp,
        IngestProfile::Full,
        manager,
    ))
}

/// F3.3/F3.5 end to end with the real weights: the `caption` job stores the decoder output (never
/// a synthesized sentence) and the `tag` job stores AI tags carrying the versioned scorer id.
#[test]
fn real_caption_and_tag_jobs_write_provenance() {
    let temp = TempDir::new("real_caption_tag");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_unique_png(&root.join("praia.png"), 31, 0);

    let Some((orch, db, _vec_index)) = real_orchestrator(&temp) else {
        return;
    };
    let cancel = CancelToken::new();
    let stats = orch.ingest_root(&root, &cancel, None).expect("real ingest");

    assert!(
        stats.captions_generated >= 1,
        "the real Florence-2 decoder must store a caption"
    );
    assert!(stats.tags_written >= 1, "the tagger must store AI tags");

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "praia.png")
        .expect("get asset")
        .expect("asset exists");

    let caption = asset
        .ai_caption
        .as_deref()
        .expect("a real caption must be stored");
    assert!(!caption.trim().is_empty());
    for synthesized in [
        "Fotografia apresentando",
        "Fotografia intimista",
        "Imagem capturada",
        "Cena detalhada",
        "Photograph featuring",
        "Intimate photograph",
        "Image captured with",
    ] {
        assert!(
            !caption.contains(synthesized),
            "a synthesized caption was persisted: {caption:?}"
        );
    }

    let stages = StageStatusRepo::list_for_asset(&conn, asset.id).expect("list stages");
    let caption_stage = stages
        .iter()
        .find(|record| record.stage == "caption")
        .expect("caption stage");
    assert_eq!(caption_stage.status, "done");
    assert_eq!(
        caption_stage.model_id.as_deref(),
        Some(model_ids::VLM_FLORENCE2_BASE.as_str())
    );
    let tag_stage = stages
        .iter()
        .find(|record| record.stage == "tags")
        .expect("tags stage");
    assert_eq!(tag_stage.status, "done");
    assert!(
        tag_stage
            .model_id
            .as_deref()
            .is_some_and(|id| id.starts_with("siglip2-base-224@")),
        "unexpected tag provenance {:?}",
        tag_stage.model_id
    );

    let mut stmt = conn
        .prepare(
            "SELECT t.name, at.source, at.model_id
             FROM asset_tags at JOIN tags t ON t.id = at.tag_id
             WHERE at.asset_id = ?1 ORDER BY t.name",
        )
        .expect("prepare tags");
    let rows: Vec<(String, String, Option<String>)> = stmt
        .query_map(rusqlite::params![asset.id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .expect("query tags")
        .collect::<Result<_, _>>()
        .expect("collect tags");
    assert!(!rows.is_empty(), "the tag job must write asset_tags");
    for (name, source, model_id) in &rows {
        assert_eq!(source, "ai", "tag {name:?} must be AI-sourced");
        let model_id = model_id.as_deref().unwrap_or_default();
        assert!(
            model_id.starts_with("siglip2-base-224@"),
            "tag {name:?} must carry the versioned scorer id, got {model_id:?}"
        );
    }
    drop(stmt);
    drop(conn);

    db.shutdown().expect("shutdown");
}

/// F2.16: `scene_detect`/`keyframes` share the app's `scenes` stage; a scene job that runs records
/// `done` with the ffmpeg detector id and the `ffmpeg` provider (no ONNX session exists).
#[test]
fn scene_detect_job_stamps_the_scenes_stage() {
    let temp = TempDir::new("stage_scenes");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    let video_path = root.join("clip.mp4");
    fs::write(&video_path, b"synthetic-mp4-container").expect("write dummy mp4");

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default);
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let now_ms = now_unix_ms();
    let asset_id = db
        .write_bulk(move |conn| {
            let aid = AssetRepo::upsert(
                conn,
                &NewAsset {
                    volume_id: vol.clone(),
                    rel_path: "clip.mp4".to_owned(),
                    file_name: "clip.mp4".to_owned(),
                    ext: Some("mp4".to_owned()),
                    kind: AssetKind::Video,
                    mime: None,
                    size_bytes: 23,
                    mtime_ns: 1,
                    ctime_ns: None,
                    content_hash: Some(vec![9u8; 16]),
                    quick_hash: Some(vec![9u8; 16]),
                    phash: None,
                    dominant_color: None,
                    aspect_ratio: None,
                    burst_group_id: None,
                    width: Some(32),
                    height: Some(32),
                    duration_ms: Some(3000),
                    orientation: None,
                    rotation: None,
                    has_audio: Some(false),
                    captured_at: None,
                    captured_src: None,
                    gps_lat: None,
                    gps_lon: None,
                    gps_alt: None,
                    camera_make: None,
                    camera_model: None,
                    lens: None,
                    iso: None,
                    f_number: None,
                    exposure: None,
                    focal_len: None,
                    codec_video: None,
                    codec_audio: None,
                    fps: None,
                    bitrate_bps: None,
                    color_primaries: None,
                    hdr: None,
                    rating: 0,
                    favorite: false,
                    note: None,
                    status: AssetStatus::Pending,
                    error: None,
                    indexed_at: None,
                    now_ms,
                },
            )?;
            JobQueue::enqueue(
                conn,
                &NewJob {
                    kind: job_kinds::SCENE_DETECT.to_owned(),
                    asset_id: Some(aid),
                    volume_id: Some(vol),
                    priority: JobPriority::INTERACTIVE,
                    max_attempts: 4,
                    input_key: compute_input_key(
                        job_kinds::SCENE_DETECT,
                        Some(aid),
                        Some(&[9u8; 16]),
                        "m0",
                        "v",
                    ),
                    payload_json: None,
                    created_at: now_ms,
                },
            )?;
            Ok(aid)
        })
        .expect("seed video asset");

    let mut path_map = std::collections::HashMap::new();
    path_map.insert(asset_id, video_path);
    let mut stats = uv_ingest::IngestStats::default();
    orch.drain_queue_for_root(&root, &path_map, &CancelToken::new(), None, &mut stats)
        .expect("drain scene job");
    assert_eq!(stats.jobs_executed, 1);

    let conn = db.read_conn().expect("read");
    let scenes = StageStatusRepo::get(&conn, asset_id, "scenes")
        .expect("get scenes stage")
        .expect("scenes stage must be recorded");
    assert_eq!(scenes.status, "done");
    assert_eq!(scenes.model_id.as_deref(), Some("ffmpeg.scene-detect"));
    assert_eq!(scenes.provider.as_deref(), Some("ffmpeg"));
    assert_eq!(scenes.mode.as_deref(), Some("local"));
    drop(conn);

    db.shutdown().expect("shutdown");
}

// ---------------------------------------------------------------------------
// F3.7 — video keyframes proportional to duration, pHash dedup, OCR/face coverage
// ---------------------------------------------------------------------------

/// `true` when an `ffmpeg` sidecar is on `PATH`; the video tests skip otherwise (hermetic CI).
fn ffmpeg_available() -> bool {
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

/// Still size used by the video fixtures.
///
/// Deliberately a realistic video size: d3d11va silently returns an uninitialized surface for very
/// small streams such as 32x32, which would make every decoded keyframe look identical and hide
/// real decoder regressions. The decoder-level fallback for that case is covered by
/// `uv-media`'s `small_stream_hardware_garbage_falls_back_to_software`.
const STILL_WIDTH: u32 = 320;
const STILL_HEIGHT: u32 = 240;

/// Writes a realistic-size still: seed-dependent background plus a warm, face-like center.
///
/// The center is skin-toned and symmetric enough for the deterministic face fallback, and the
/// seeded background keeps each still's pHash distinct.
fn write_portrait_png(path: &Path, seed: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(STILL_WIDTH, STILL_HEIGHT);
    // Coarse, seed-dependent blocks: the low frequencies that pHash actually compares differ
    // strongly between stills, unlike a per-pixel noise pattern.
    let cell = 40 + (seed % 3) * 20;
    let ox = (seed * 37) % 80;
    let oy = (seed * 61) % 60;
    for (x, y, px) in img.enumerate_pixels_mut() {
        let tone = (((x + ox) / cell) + ((y + oy) / cell) + seed) % 3;
        let bg = match tone {
            0 => [20, 30, 60],
            1 => [230, 120, 40],
            _ => [60, 180, 120],
        };
        *px = Rgba([bg[0], bg[1], bg[2], 255]);
    }
    let cx = STILL_WIDTH / 2;
    let cy = STILL_HEIGHT / 2;
    for y in (cy - 70)..(cy + 70) {
        for x in (cx - 55)..(cx + 55) {
            let dx = i64::from(x) - i64::from(cx);
            let dy = i64::from(y) - i64::from(cy);
            // Rounded head so the detector sees a face-like blob, plus eyes and a mouth.
            let in_head = (dx * dx * 4900 + dy * dy * 3025) <= 3025 * 4900;
            if !in_head {
                continue;
            }
            let is_eye = dy == -22 && ((dx + 24).abs() <= 7 || (dx - 24).abs() <= 7);
            let is_mouth = dy == 32 && dx.abs() <= 22;
            let px = if is_eye || is_mouth {
                [40, 28, 24, 255]
            } else {
                [212, 152, 116, 255]
            };
            img.put_pixel(x, y, Rgba(px));
        }
    }
    img.save(path).expect("save portrait png");
}

/// Writes a copy of `src` with every channel lifted by 3: visually almost identical.
fn write_near_identical_png(src: &Path, dst: &Path) {
    let img = image::open(src).expect("open still").to_rgba8();
    let mut out: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(img.width(), img.height());
    for (x, y, px) in img.enumerate_pixels() {
        out.put_pixel(
            x,
            y,
            Rgba([
                px[0].saturating_add(3),
                px[1].saturating_add(3),
                px[2].saturating_add(3),
                255,
            ]),
        );
    }
    out.save(dst).expect("save near-identical png");
}

fn png_phash(path: &Path) -> u64 {
    let img = image::open(path).expect("open png").to_rgba8();
    phash_from_rgba(&uv_core::RgbaImage {
        width: img.width(),
        height: img.height(),
        data: img.into_raw(),
    })
    .expect("phash")
}

/// Encodes `stills` (each shown for `hold_ms`) into an all-intra H.264 mp4.
///
/// All-intra (`-g 1`) keeps FFmpeg's fast input seek exact, so the decoder lands on the still that
/// covers the requested timestamp. Returns `None` when ffmpeg is missing or the encode fails.
fn write_synthetic_video(
    dir: &Path,
    name: &str,
    stills: &[PathBuf],
    hold_ms: u64,
    fps: u32,
) -> Option<PathBuf> {
    let last = stills.last()?;
    if !ffmpeg_available() {
        return None;
    }
    let list_path = dir.join(format!("{name}.concat.txt"));
    let mut list = String::new();
    for still in stills {
        list.push_str(&format!(
            "file '{}'\nduration {:.3}\n",
            still.to_string_lossy().replace('\\', "/"),
            hold_ms as f64 / 1000.0
        ));
    }
    // The concat demuxer only honors the last duration when the last file is listed twice.
    list.push_str(&format!(
        "file '{}'\n",
        last.to_string_lossy().replace('\\', "/")
    ));
    fs::write(&list_path, list).expect("write concat list");

    // The duplicated last entry makes the demuxer repeat its duration; `-t` cuts the output back
    // to the intended `stills * hold_ms` so the probed duration is exact.
    let total_secs = (hold_ms as f64 * stills.len() as f64) / 1000.0;
    let out = dir.join(name);
    let status = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path)
        .args(["-t", &format!("{total_secs:.3}")])
        .args([
            "-vf",
            &format!("fps={fps},format=yuv420p"),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "10",
            "-g",
            "1",
            "-keyint_min",
            "1",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&out)
        .output()
        .expect("run ffmpeg");
    if !status.status.success() {
        return None;
    }
    out.is_file().then_some(out)
}

/// Keyframes stored for `asset_id`, ordered by timestamp.
fn stored_frames(conn: &rusqlite::Connection, asset_id: i64) -> Vec<uv_db::FrameRecord> {
    FrameRepo::list_for_asset(conn, asset_id).expect("list frames")
}

#[test]
fn keyframe_policy_scales_with_duration_and_covers_scenes() {
    let policy = KeyframePolicy::default();
    assert_eq!(policy.interval_ms, 5_000);
    assert_eq!(policy.min_keyframes, 4);
    assert_eq!(policy.max_keyframes, 32);

    // Floor for short clips, proportional above it, absolute ceiling for long ones.
    assert_eq!(policy.target_count(0), 1);
    assert_eq!(policy.target_count(4_800), 4);
    assert_eq!(policy.target_count(38_400), 8);
    assert_eq!(policy.target_count(90_000), 18);
    assert_eq!(policy.target_count(3_600_000), 32);

    // Without scenes the slots are spread over the whole clip (never all at the start).
    let plan = plan_keyframe_timestamps(5_000, &[], policy);
    let ts: Vec<i64> = plan.iter().map(|(_, ts)| *ts).collect();
    assert_eq!(ts, vec![625, 1_875, 3_125, 4_375]);
    assert!(plan.iter().all(|(scene, _)| scene.is_none()));

    // Two 20 s scenes: 8 slots, 4 per scene, first and last far from the clip edges.
    let scenes = [(11_i64, 0_i64, 20_000_i64), (12, 20_000, 40_000)];
    let plan = plan_keyframe_timestamps(40_000, &scenes, policy);
    assert_eq!(plan.len(), 8);
    let per_scene = |id: i64| plan.iter().filter(|(scene, _)| *scene == Some(id)).count();
    assert_eq!(per_scene(11), 4);
    assert_eq!(per_scene(12), 4);
    assert!(plan.first().expect("first").1 < 5_000);
    assert!(plan.last().expect("last").1 > 35_000);

    // A tiny leading scene still gets a frame when every scene fits under the ceiling.
    let scenes = [(1_i64, 0_i64, 900_i64), (2, 900, 10_000)];
    let plan = plan_keyframe_timestamps(10_000, &scenes, policy);
    assert_eq!(plan.len(), 4);
    assert!(plan.iter().any(|(scene, _)| *scene == Some(1)));
    assert!(plan.iter().any(|(scene, _)| *scene == Some(2)));

    // More scenes than frames: the sampled scenes span the list from first to last.
    let many: Vec<(i64, i64, i64)> = (0..20).map(|i| (i, i * 2_000, (i + 1) * 2_000)).collect();
    let plan = plan_keyframe_timestamps(40_000, &many, policy);
    assert_eq!(plan.len(), 8);
    assert_eq!(plan.first().expect("first").0, Some(0));
    assert_eq!(plan.last().expect("last").0, Some(19));
}

#[test]
fn short_video_keyframes_cover_scenes_with_ocr_and_faces() {
    let temp = TempDir::new("video_short");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");

    let stills: Vec<PathBuf> = (0..4)
        .map(|i| {
            let path = temp.path.join(format!("still_short_{i}.png"));
            write_portrait_png(&path, 300 + i as u32);
            path
        })
        .collect();
    let hashes: Vec<u64> = stills.iter().map(|path| png_phash(path)).collect();
    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            assert!(
                uv_media::hamming_distance(hashes[i], hashes[j]) > 8,
                "stills {i}/{j} must be visually distinct"
            );
        }
    }
    let Some(_video) = write_synthetic_video(&root, "short.mp4", &stills, 1_200, 10) else {
        return; // no ffmpeg: hermetic skip
    };

    let (orch, db, _vec_index) = orchestrator_without_models(&temp, IngestProfile::Full);
    let stats = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("ingest short video");
    assert_eq!(stats.added, 1);
    assert_eq!(
        stats.keyframes_deduplicated, 0,
        "visually distinct stills must not be deduplicated"
    );
    assert_eq!(stats.video_frames_failed, 0);

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "short.mp4")
        .expect("get asset")
        .expect("asset exists");
    let duration_ms = asset.duration_ms.expect("probed duration");
    assert!(
        (4_000..=6_000).contains(&duration_ms),
        "unexpected short duration {duration_ms}"
    );

    let frames = stored_frames(&conn, asset.id);
    assert_eq!(
        frames.len(),
        4,
        "a 5 s clip must get the floor of 4 keyframes"
    );
    assert!(frames.iter().all(|f| f.reason == FrameReason::Keyframe));

    let scenes = SceneRepo::list_for_asset(&conn, asset.id).expect("scenes");
    assert!(
        !scenes.is_empty(),
        "scene detection must store at least one scene"
    );
    for scene in &scenes {
        assert!(
            frames.iter().any(|f| f.scene_id == Some(scene.id)),
            "scene {} has no keyframe",
            scene.seq
        );
    }
    let ts: Vec<i64> = frames.iter().map(|f| f.ts_ms).collect();
    assert!(ts.first().copied().unwrap_or(i64::MAX) < 2_000);
    assert!(ts.last().copied().unwrap_or(0) > 3_000);

    // OCR ran on every kept keyframe, none skipped as duplicate.
    assert_eq!(
        stats.ocr_frames_processed,
        frames.len(),
        "OCR must run on every kept keyframe"
    );
    assert_eq!(stats.ocr_frames_skipped_phash, 0);

    // Faces cover every kept keyframe and carry that frame's timestamp.
    let mut stmt = conn
        .prepare(
            "SELECT f.id, f.ts_ms, COUNT(fc.id)
             FROM frames f LEFT JOIN faces fc ON fc.frame_id = f.id AND fc.ts_ms = f.ts_ms
             WHERE f.asset_id = ?1 GROUP BY f.id ORDER BY f.ts_ms",
        )
        .expect("prepare face coverage");
    let rows: Vec<(i64, i64, i64)> = stmt
        .query_map(rusqlite::params![asset.id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .expect("query face coverage")
        .collect::<Result<_, _>>()
        .expect("collect face coverage");
    assert_eq!(rows.len(), frames.len());
    for (frame_id, frame_ts, faces) in rows {
        assert!(faces >= 1, "frame {frame_id} at {frame_ts} ms has no face");
    }
    drop(stmt);
    drop(conn);

    db.shutdown().expect("shutdown");
}

#[test]
fn long_video_keyframes_scale_proportionally_within_the_ceiling() {
    let temp = TempDir::new("video_long");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");

    let stills: Vec<PathBuf> = (0..8)
        .map(|i| {
            let path = temp.path.join(format!("still_long_{i}.png"));
            write_portrait_png(&path, 400 + i as u32);
            path
        })
        .collect();
    let hashes: Vec<u64> = stills.iter().map(|path| png_phash(path)).collect();
    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            assert!(
                uv_media::hamming_distance(hashes[i], hashes[j]) > 8,
                "stills {i}/{j} must be visually distinct"
            );
        }
    }
    let Some(_video) = write_synthetic_video(&root, "long.mp4", &stills, 4_800, 10) else {
        return; // no ffmpeg: hermetic skip
    };

    let (orch, db, _vec_index) = orchestrator_without_models(&temp, IngestProfile::M0Default);
    let stats = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("ingest long video");
    assert_eq!(stats.added, 1);
    assert_eq!(stats.keyframes_deduplicated, 0);
    assert_eq!(stats.video_frames_failed, 0);

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "long.mp4")
        .expect("get asset")
        .expect("asset exists");
    let duration_ms = asset.duration_ms.expect("probed duration");
    assert!(
        (36_000..=42_000).contains(&duration_ms),
        "unexpected long duration {duration_ms}"
    );

    let frames = stored_frames(&conn, asset.id);
    let ceiling = orch.config().max_keyframes_per_video;
    assert_eq!(frames.len(), 8, "~40 s must scale to 8 keyframes");
    assert!(
        frames.len() <= ceiling,
        "keyframes must respect the ceiling"
    );
    let ts: Vec<i64> = frames.iter().map(|f| f.ts_ms).collect();
    assert!(
        ts.first().copied().unwrap_or(i64::MAX) < duration_ms / 4,
        "first keyframe must not be pushed to the middle"
    );
    assert!(
        ts.last().copied().unwrap_or(0) > duration_ms * 3 / 4,
        "last keyframe must cover the end of the clip"
    );

    let scenes = SceneRepo::list_for_asset(&conn, asset.id).expect("scenes");
    if scenes.len() <= frames.len() {
        for scene in &scenes {
            assert!(
                frames.iter().any(|f| f.scene_id == Some(scene.id)),
                "scene {} has no keyframe",
                scene.seq
            );
        }
    }

    assert_eq!(stats.ocr_frames_processed, frames.len());
    assert_eq!(stats.ocr_frames_skipped_phash, 0);
    drop(conn);

    db.shutdown().expect("shutdown");
}

#[test]
fn near_identical_keyframes_are_deduplicated_before_ocr_and_faces() {
    let temp = TempDir::new("video_dedup");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");

    let base = temp.path.join("still_base.png");
    let variant = temp.path.join("still_variant.png");
    write_portrait_png(&base, 500);
    write_near_identical_png(&base, &variant);
    assert!(
        uv_media::hamming_distance(png_phash(&base), png_phash(&variant)) <= 4,
        "the two stills must be near-identical for this test"
    );
    let stills = vec![base, variant];
    let Some(_video) = write_synthetic_video(&root, "static.mp4", &stills, 4_800, 10) else {
        return; // no ffmpeg: hermetic skip
    };

    let (orch, db, _vec_index) = orchestrator_without_models(&temp, IngestProfile::Full);
    let stats = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("ingest near-static video");
    assert_eq!(stats.added, 1);
    assert_eq!(
        stats.keyframes_deduplicated, 3,
        "near-identical frames must collapse to a single representative"
    );

    let conn = db.read_conn().expect("read");
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let asset = AssetRepo::get_by_path(&conn, &vol, "static.mp4")
        .expect("get asset")
        .expect("asset exists");

    let frames = stored_frames(&conn, asset.id);
    assert_eq!(frames.len(), 1, "only the group representative is kept");
    assert_eq!(stats.ocr_frames_processed, 1);
    assert_eq!(stats.ocr_frames_skipped_phash, 0);

    let distinct_face_frames: i64 = conn
        .query_row(
            "SELECT COUNT(DISTINCT frame_id) FROM faces WHERE asset_id = ?1",
            rusqlite::params![asset.id],
            |r| r.get(0),
        )
        .expect("count face frames");
    assert_eq!(
        distinct_face_frames, 1,
        "faces must be detected only for the kept representative"
    );
    let face_ts: Option<i64> = conn
        .query_row(
            "SELECT MIN(ts_ms) FROM faces WHERE asset_id = ?1",
            rusqlite::params![asset.id],
            |r| r.get(0),
        )
        .expect("face ts");
    assert_eq!(face_ts, Some(frames[0].ts_ms));
    drop(conn);

    db.shutdown().expect("shutdown");
}

#[test]
fn video_ocr_writes_blocks_for_every_kept_keyframe() {
    let temp = TempDir::new("video_ocr_blocks");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    let video_path = root.join("slides.mp4");
    fs::write(&video_path, b"synthetic-mp4-container").expect("write dummy mp4");

    let (orch, db, _vec_index) = orchestrator_without_models(&temp, IngestProfile::M0Default);
    let vol = orch.ensure_volume_for_root(&root).expect("vol");
    let cache = orch.config().cache_dir.clone();

    let texts = ["ALFA 01", "BRAVO 02", "CARTAO 03", "DELTA 04"];
    let mut seeded: Vec<(i64, String, i64)> = Vec::new();
    let mut hashes: Vec<u64> = Vec::new();
    for (idx, text) in texts.iter().enumerate() {
        let rel = format!("seeded_kf/f{idx}.png");
        let out = cache.join(&rel);
        fs::create_dir_all(out.parent().expect("parent")).expect("mkdir frames");
        let rgba = uv_ml::render_ascii_text_rgba(text, 3);
        let phash = phash_from_rgba(&rgba).expect("phash rendered text");
        image::RgbaImage::from_raw(rgba.width, rgba.height, rgba.data)
            .expect("rgba buffer")
            .save(&out)
            .expect("save rendered text");
        hashes.push(phash);
        seeded.push(((idx as i64 + 1) * 1_500, rel, phash as i64));
    }
    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            assert!(
                uv_media::hamming_distance(hashes[i], hashes[j]) > 4,
                "rendered stills {i}/{j} must not be deduplicated by the OCR stage"
            );
        }
    }

    let now_ms = now_unix_ms();
    let (asset_id, frame_ids) = db
        .write_bulk(move |conn| {
            let asset_id = AssetRepo::upsert(
                conn,
                &NewAsset {
                    volume_id: vol.clone(),
                    rel_path: "slides.mp4".to_owned(),
                    file_name: "slides.mp4".to_owned(),
                    ext: Some("mp4".to_owned()),
                    kind: AssetKind::Video,
                    mime: None,
                    size_bytes: 23,
                    mtime_ns: 1,
                    ctime_ns: None,
                    content_hash: Some(vec![11u8; 16]),
                    quick_hash: Some(vec![11u8; 16]),
                    phash: None,
                    dominant_color: None,
                    aspect_ratio: None,
                    burst_group_id: None,
                    width: Some(32),
                    height: Some(32),
                    duration_ms: Some(8_000),
                    orientation: None,
                    rotation: None,
                    has_audio: Some(false),
                    captured_at: None,
                    captured_src: None,
                    gps_lat: None,
                    gps_lon: None,
                    gps_alt: None,
                    camera_make: None,
                    camera_model: None,
                    lens: None,
                    iso: None,
                    f_number: None,
                    exposure: None,
                    focal_len: None,
                    codec_video: None,
                    codec_audio: None,
                    fps: None,
                    bitrate_bps: None,
                    color_primaries: None,
                    hdr: None,
                    rating: 0,
                    favorite: false,
                    note: None,
                    status: AssetStatus::Pending,
                    error: None,
                    indexed_at: None,
                    now_ms,
                },
            )?;
            let mut frame_ids = Vec::with_capacity(seeded.len());
            for (ts_ms, rel, phash) in &seeded {
                let id = FrameRepo::upsert(
                    conn,
                    &NewFrame {
                        asset_id,
                        scene_id: None,
                        ts_ms: *ts_ms,
                        reason: FrameReason::Keyframe,
                        thumb_path: Some(rel.clone()),
                        phash: Some(*phash),
                    },
                )?;
                frame_ids.push((id, *ts_ms));
            }
            JobQueue::enqueue(
                conn,
                &NewJob {
                    kind: job_kinds::OCR.to_owned(),
                    asset_id: Some(asset_id),
                    volume_id: Some(vol),
                    priority: JobPriority::INTERACTIVE,
                    max_attempts: 4,
                    input_key: compute_input_key(
                        job_kinds::OCR,
                        Some(asset_id),
                        Some(&[11u8; 16]),
                        "m0",
                        "v",
                    ),
                    payload_json: None,
                    created_at: now_ms,
                },
            )?;
            Ok((asset_id, frame_ids))
        })
        .expect("seed video frames");

    let mut path_map = std::collections::HashMap::new();
    path_map.insert(asset_id, video_path);
    let mut stats = uv_ingest::IngestStats::default();
    orch.drain_queue_for_root(&root, &path_map, &CancelToken::new(), None, &mut stats)
        .expect("drain OCR job");
    assert_eq!(stats.ocr_frames_processed, 4);
    assert_eq!(stats.ocr_frames_skipped_phash, 0);
    assert_eq!(stats.video_frames_failed, 0);

    let conn = db.read_conn().expect("read");
    for (frame_id, frame_ts) in frame_ids {
        let blocks: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM ocr_blocks WHERE frame_id = ?1 AND ts_ms = ?2",
                rusqlite::params![frame_id, frame_ts],
                |r| r.get(0),
            )
            .expect("count ocr blocks");
        assert!(
            blocks >= 1,
            "keyframe {frame_id} at {frame_ts} ms has no OCR block"
        );
    }
    let orphan_blocks: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM ocr_blocks WHERE asset_id = ?1 AND frame_id IS NULL",
            rusqlite::params![asset_id],
            |r| r.get(0),
        )
        .expect("count orphan blocks");
    assert_eq!(orphan_blocks, 0, "video OCR must always reference a frame");
    drop(conn);

    db.shutdown().expect("shutdown");
}

#[test]
fn exact_duplicate_photo_reuses_artifacts_without_enqueuing_jobs() {
    let temp = TempDir::new("duplicate_fastpath");
    let root = temp.path.join("duplicates");
    fs::create_dir_all(&root).expect("mkdir root");
    let first = root.join("a.png");
    let second = root.join("b.png");
    write_unique_png(&first, 7, 0);

    let (orch, db, _) = orchestrator_without_models(&temp, IngestProfile::M0Default);
    let initial = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("ingest canonical");
    assert_eq!(initial.added, 1);

    fs::copy(&first, &second).expect("copy duplicate");
    let stats = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("ingest duplicate");
    assert_eq!(stats.added, 1);
    assert_eq!(stats.duplicates_reused, 1);
    assert_eq!(stats.moved_or_renamed, 0);

    let conn = db.read_conn().expect("read db");
    let assets: i64 = conn
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .expect("assets");
    assert_eq!(assets, 2);
    let duplicates: i64 = conn
        .query_row("SELECT COUNT(*) FROM asset_duplicates", [], |row| {
            row.get(0)
        })
        .expect("duplicates");
    assert_eq!(duplicates, 1);
    let duplicate_id: i64 = conn
        .query_row("SELECT asset_id FROM asset_duplicates", [], |row| {
            row.get(0)
        })
        .expect("duplicate id");
    let jobs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1",
            [duplicate_id],
            |row| row.get(0),
        )
        .expect("duplicate jobs");
    assert_eq!(jobs, 0, "the copy must not enqueue any model job");
    let vectors: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE asset_id = ?1 AND space = 'visual'",
            [duplicate_id],
            |row| row.get(0),
        )
        .expect("duplicate vectors");
    assert_eq!(vectors, 1, "the visual vector must be reused for search");
}

#[test]
fn exact_duplicate_video_reuses_artifacts_without_enqueuing_jobs() {
    let temp = TempDir::new("duplicate_video_fastpath");
    let root = temp.path.join("duplicate_videos");
    fs::create_dir_all(&root).expect("mkdir root");
    let (orch, db, _) = orchestrator_without_models(&temp, IngestProfile::M0Default);

    // Registers the volume row the seeded canonical will belong to.
    orch.ingest_root(&root, &CancelToken::new(), None)
        .expect("register volume");
    let volume_id = {
        let conn = db.read_conn().expect("read db");
        VolumeRepo::list(&conn)
            .expect("volumes")
            .into_iter()
            .next()
            .expect("volume")
            .id
    };

    let canonical_path = root.join("clip.mp4");
    fs::write(&canonical_path, b"synthetic-mp4-container").expect("write canonical");
    let size_bytes = i64::try_from(
        fs::metadata(&canonical_path)
            .expect("canonical metadata")
            .len(),
    )
    .expect("canonical size");
    let content_hash = uv_media::content_hash(&canonical_path)
        .expect("content hash")
        .to_vec();
    let now_ms = now_unix_ms();
    let canonical_id = db
        .write_bulk(move |conn| {
            AssetRepo::upsert(
                conn,
                &NewAsset {
                    volume_id,
                    rel_path: "clip.mp4".to_owned(),
                    file_name: "clip.mp4".to_owned(),
                    ext: Some("mp4".to_owned()),
                    kind: AssetKind::Video,
                    mime: Some("video/mp4".to_owned()),
                    size_bytes,
                    mtime_ns: 1,
                    ctime_ns: None,
                    content_hash: Some(content_hash),
                    quick_hash: None,
                    phash: None,
                    dominant_color: None,
                    aspect_ratio: None,
                    burst_group_id: None,
                    width: Some(1280),
                    height: Some(720),
                    duration_ms: Some(2400),
                    orientation: None,
                    rotation: None,
                    has_audio: Some(true),
                    captured_at: None,
                    captured_src: None,
                    gps_lat: None,
                    gps_lon: None,
                    gps_alt: None,
                    camera_make: None,
                    camera_model: None,
                    lens: None,
                    iso: None,
                    f_number: None,
                    exposure: None,
                    focal_len: None,
                    codec_video: Some("h264".to_owned()),
                    codec_audio: Some("aac".to_owned()),
                    fps: Some(30.0),
                    bitrate_bps: Some(1_000_000),
                    color_primaries: None,
                    hdr: None,
                    rating: 0,
                    favorite: false,
                    note: None,
                    status: AssetStatus::Ready,
                    error: None,
                    indexed_at: Some(now_ms),
                    now_ms,
                },
            )
        })
        .expect("seed canonical video");

    fs::copy(&canonical_path, root.join("copy.mp4")).expect("copy duplicate");
    let stats = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("ingest duplicate video");
    assert_eq!(stats.added, 1);
    assert_eq!(stats.duplicates_reused, 1);
    assert_eq!(stats.jobs_enqueued, 0);

    let conn = db.read_conn().expect("read db");
    let duplicate_id: i64 = conn
        .query_row("SELECT asset_id FROM asset_duplicates", [], |row| {
            row.get(0)
        })
        .expect("duplicate id");
    assert_ne!(duplicate_id, canonical_id);
    assert_eq!(
        AssetDuplicateRepo::canonical_of(&conn, duplicate_id).expect("canonical"),
        Some(canonical_id)
    );
    let duplicate = AssetRepo::get_by_id(&conn, duplicate_id)
        .expect("read duplicate")
        .expect("duplicate row");
    assert_eq!(duplicate.kind, AssetKind::Video);
    assert_eq!(duplicate.duration_ms, Some(2400));
    assert_eq!(duplicate.codec_video.as_deref(), Some("h264"));
    let jobs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1",
            [duplicate_id],
            |row| row.get(0),
        )
        .expect("duplicate jobs");
    assert_eq!(jobs, 0, "the video copy must not enqueue any model job");
}
