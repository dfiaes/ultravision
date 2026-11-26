//! Reindex writes can target a building vector generation without changing published search.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_core::{
    CancelToken, KnnQuery, Space, UvError, VectorIndex, VolumeKind, VolumeState, model_ids,
};
use uv_db::{
    AssetRepo, DbHandle, DbWriterActor, FrameReason, FrameRepo, NewFace, NewFrame, NewJob,
    NewOcrBlock, NewScene, NewTranscriptSegment, PersonFaceRepo, SceneRepo, SearchRepo,
    VolumeRecord, VolumeRepo, WriterConfig, now_unix_ms,
};
use uv_index::SqliteVecIndex;
use uv_ingest::{
    IngestConfig, IngestOrchestrator, IngestProfile, IngestStats, JobPriority, JobQueue,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "uv_ingest_gen_{name}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct TestLibrary {
    db: DbHandle,
    index: Arc<SqliteVecIndex>,
    manager: Arc<uv_ml::OrtModelManager>,
}

impl TestLibrary {
    fn open(temp: &TempDir) -> Self {
        let db_path = temp.path.join("library.db");
        let db = DbWriterActor::spawn(&db_path, WriterConfig::default()).expect("spawn db writer");
        let index = Arc::new(SqliteVecIndex::open(&db_path).expect("open vec index"));
        // Never load workspace weights: these tests exercise generation routing, not model quality.
        let manager = Arc::new(uv_ml::OrtModelManager::new(uv_ml::ModelManagerConfig {
            models_dir: Some(temp.path.join("missing-models")),
            manifest: None,
            load_policy: uv_ml::ModelLoadPolicy::DeterministicFallback,
            ..Default::default()
        }));
        Self { db, index, manager }
    }

    fn orchestrator(
        &self,
        temp: &TempDir,
        profile: IngestProfile,
        target_generation: Option<i64>,
    ) -> IngestOrchestrator {
        let mut config = IngestConfig::with_profile(temp.path.join("cache"), profile);
        // Keep SQLite contention out of these generation-routing assertions.
        config.max_inflight_jobs = 1;
        config.max_heavy_inflight = 1;
        let orchestrator = IngestOrchestrator::with_model_manager(
            self.db.clone(),
            Arc::clone(&self.index),
            config,
            Arc::clone(&self.manager),
        );
        match target_generation {
            Some(generation) => orchestrator.with_target_generation(Some(generation)),
            None => orchestrator,
        }
    }
}

fn register_root_volume(db: &DbHandle, root: &Path) -> String {
    let volume_id = format!("root:{}", root.display());
    let record = VolumeRecord {
        id: volume_id.clone(),
        label: "test-root".to_owned(),
        kind: VolumeKind::Fixed,
        serial: None,
        mount_path: Some(root.to_string_lossy().into_owned()),
        fs: None,
        total_bytes: None,
        free_bytes: None,
        last_seen_at: Some(now_unix_ms()),
        state: VolumeState::Online,
    };
    db.write_bulk(move |conn| VolumeRepo::upsert(conn, &record))
        .expect("register root volume");
    volume_id
}

fn write_png(path: &Path, seed: u32, variant: u8) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ((seed.wrapping_mul(37) + x * 7 + u32::from(variant) * 53) & 0xff) as u8;
        let g = ((seed.wrapping_mul(73) + y * 11 + u32::from(variant) * 97) & 0xff) as u8;
        let b = (((seed ^ (x * y)) + u32::from(variant) * 29) & 0xff) as u8;
        *px = Rgba([r, g, b, 255]);
    }
    img.save(path).expect("save png");
}

struct StoredVisual {
    rowid: i64,
    dim: usize,
    data: Vec<u8>,
}

fn visual_in_generation(db: &DbHandle, generation: i64) -> StoredVisual {
    let conn = db.read_conn().expect("read conn");
    let (rowid, model, dim, data): (i64, String, i64, Vec<u8>) = conn
        .query_row(
            "SELECT v.rowid, m.model_id, m.dim, v.embedding
             FROM vec_map m
             JOIN vec_visual v ON v.rowid = m.vec_rowid
             WHERE m.space = 'visual' AND m.generation = ?1
             ORDER BY m.vec_rowid DESC
             LIMIT 1",
            [generation],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .expect("visual vector in generation");
    assert_eq!(model, model_ids::EMBED_GEMMA2_VISION.as_str());
    StoredVisual {
        rowid,
        dim: usize::try_from(dim).expect("vector dim"),
        data,
    }
}

fn count_vectors(db: &DbHandle, space: &str, generation: i64) -> i64 {
    let conn = db.read_conn().expect("read conn");
    conn.query_row(
        "SELECT COUNT(*) FROM vec_map WHERE space = ?1 AND generation = ?2",
        rusqlite::params![space, generation],
        |row| row.get(0),
    )
    .expect("count vectors")
}

fn vector_counts(db: &DbHandle, generation: i64) -> [i64; 4] {
    [
        count_vectors(db, "visual", generation),
        count_vectors(db, "audio", generation),
        count_vectors(db, "text", generation),
        count_vectors(db, "face", generation),
    ]
}

#[derive(Debug, PartialEq, Eq)]
struct ArtifactSnapshot {
    scenes: i64,
    frames: i64,
    faces: i64,
    ocr_blocks: i64,
    transcript_segments: i64,
    derivatives: i64,
    ocr_fts: i64,
    transcript_fts: i64,
    asset_fts: i64,
}

fn artifact_snapshot(db: &DbHandle, asset_id: i64) -> ArtifactSnapshot {
    let conn = db.read_conn().expect("read conn");
    conn.query_row(
        "SELECT
           (SELECT COUNT(*) FROM scenes WHERE asset_id = ?1),
           (SELECT COUNT(*) FROM frames WHERE asset_id = ?1),
           (SELECT COUNT(*) FROM faces WHERE asset_id = ?1),
           (SELECT COUNT(*) FROM ocr_blocks WHERE asset_id = ?1),
           (SELECT COUNT(*) FROM transcript_segments WHERE asset_id = ?1),
           (SELECT COUNT(*) FROM derivatives WHERE asset_id = ?1),
           (SELECT COUNT(*) FROM ocr_fts),
           (SELECT COUNT(*) FROM transcript_fts),
            (SELECT COUNT(*) FROM asset_fts)",
        [asset_id],
        |row| {
            Ok(ArtifactSnapshot {
                scenes: row.get(0)?,
                frames: row.get(1)?,
                faces: row.get(2)?,
                ocr_blocks: row.get(3)?,
                transcript_segments: row.get(4)?,
                derivatives: row.get(5)?,
                ocr_fts: row.get(6)?,
                transcript_fts: row.get(7)?,
                asset_fts: row.get(8)?,
            })
        },
    )
    .expect("artifact snapshot")
}

struct ArtifactMarkers {
    asset_id: i64,
    scene_id: i64,
    frame_id: i64,
    face_id: i64,
    ocr_id: i64,
    transcript_id: i64,
}

fn seed_nonvector_artifacts(db: &DbHandle, asset_id: i64) -> ArtifactMarkers {
    let now = now_unix_ms();
    db.write_bulk(move |conn| {
        conn.execute(
            "UPDATE assets SET note = ?2, ai_caption = ?3 WHERE id = ?1",
            rusqlite::params![
                asset_id,
                "published note marker",
                "published caption marker"
            ],
        )
        .map_err(|e| UvError::Database(e.to_string()))?;
        AssetRepo::refresh_fts(conn, asset_id)?;
        let scene_id = SceneRepo::upsert_batch(
            conn,
            asset_id,
            &[NewScene {
                seq: 1,
                start_ms: 0,
                end_ms: 1_000,
                keyframe_ts_ms: 100,
                detector: "test.scene".to_owned(),
                threshold: None,
                avg_motion: None,
                quality: None,
            }],
        )?[0];
        let frame_id = FrameRepo::upsert(
            conn,
            &NewFrame {
                asset_id,
                scene_id: Some(scene_id),
                ts_ms: 100,
                reason: FrameReason::Keyframe,
                thumb_path: None,
                phash: None,
            },
        )?;
        let face_id = PersonFaceRepo::insert_face(
            conn,
            &NewFace {
                asset_id,
                scene_id: Some(scene_id),
                frame_id: Some(frame_id),
                ts_ms: Some(100),
                x1: 1.0,
                y1: 1.0,
                x2: 2.0,
                y2: 2.0,
                det_confidence: Some(0.99),
                quality: None,
                blur_score: None,
                pose_yaw: None,
                pose_pitch: None,
                embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                person_id: None,
                cluster_id: None,
                cluster_conf: None,
                created_at: now,
            },
        )?;
        let ocr_id = SearchRepo::insert_ocr_block(
            conn,
            &NewOcrBlock {
                asset_id,
                scene_id: Some(scene_id),
                frame_id: Some(frame_id),
                ts_ms: 100,
                x1: 1.0,
                y1: 1.0,
                x2: 2.0,
                y2: 2.0,
                text: "published OCR marker".to_owned(),
                confidence: Some(0.99),
                lang: Some("pt-BR".to_owned()),
                model_id: "test.ocr".to_owned(),
                created_at: now,
            },
        )?;
        let transcript_id = SearchRepo::insert_transcript_segment(
            conn,
            &NewTranscriptSegment {
                asset_id,
                scene_id: Some(scene_id),
                start_ms: 0,
                end_ms: 1_000,
                text: "published transcript marker".to_owned(),
                lang: Some("pt-BR".to_owned()),
                speaker_label: None,
                avg_logprob: None,
                no_speech_prob: None,
                model_id: "test.asr".to_owned(),
                created_at: now,
                words: Vec::new(),
            },
        )?;
        Ok(ArtifactMarkers {
            asset_id,
            scene_id,
            frame_id,
            face_id,
            ocr_id,
            transcript_id,
        })
    })
    .expect("seed non-vector artifacts")
}

fn assert_artifact_markers(db: &DbHandle, markers: &ArtifactMarkers) {
    let conn = db.read_conn().expect("read conn");
    for (table, id) in [
        ("scenes", markers.scene_id),
        ("frames", markers.frame_id),
        ("faces", markers.face_id),
    ] {
        let count: i64 = conn
            .query_row(
                &format!("SELECT COUNT(*) FROM {table} WHERE id = ?1"),
                [id],
                |row| row.get(0),
            )
            .expect("artifact marker");
        assert_eq!(count, 1, "{table} marker must survive");
    }
    let ocr: String = conn
        .query_row(
            "SELECT text FROM ocr_blocks WHERE id = ?1",
            [markers.ocr_id],
            |row| row.get(0),
        )
        .expect("OCR marker");
    let transcript: String = conn
        .query_row(
            "SELECT text FROM transcript_segments WHERE id = ?1",
            [markers.transcript_id],
            |row| row.get(0),
        )
        .expect("transcript marker");
    assert_eq!(ocr, "published OCR marker");
    assert_eq!(transcript, "published transcript marker");
    let ocr_fts: String = conn
        .query_row(
            "SELECT text FROM ocr_fts WHERE rowid = ?1",
            [markers.ocr_id],
            |row| row.get(0),
        )
        .expect("OCR FTS marker");
    let transcript_fts: String = conn
        .query_row(
            "SELECT text FROM transcript_fts WHERE rowid = ?1",
            [markers.transcript_id],
            |row| row.get(0),
        )
        .expect("transcript FTS marker");
    let (note, caption): (String, String) = conn
        .query_row(
            "SELECT note, caption FROM asset_fts WHERE rowid = ?1",
            [markers.asset_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("asset FTS marker");
    assert_eq!(ocr_fts, "published OCR marker");
    assert_eq!(transcript_fts, "published transcript marker");
    assert_eq!(note, "published note marker");
    assert_eq!(caption, "published caption marker");
}

#[derive(Debug, PartialEq, Eq)]
struct JobSnapshot {
    id: i64,
    kind: String,
    state: String,
    attempts: i32,
    error: Option<String>,
    result_json: Option<String>,
    worker: Option<String>,
    lease_until: Option<i64>,
    started_at: Option<i64>,
    finished_at: Option<i64>,
}

fn non_embedding_jobs(db: &DbHandle, asset_id: i64) -> Vec<JobSnapshot> {
    let conn = db.read_conn().expect("read conn");
    let mut stmt = conn
        .prepare(
            "SELECT id, kind, state, attempts, error, result_json, worker, lease_until,
                    started_at, finished_at
             FROM jobs
             WHERE asset_id = ?1
               AND kind NOT IN ('embed_visual', 'embed_audio', 'embed_text')
             ORDER BY id",
        )
        .expect("query non-embedding jobs");
    stmt.query_map([asset_id], |row| {
        Ok(JobSnapshot {
            id: row.get(0)?,
            kind: row.get(1)?,
            state: row.get(2)?,
            attempts: row.get(3)?,
            error: row.get(4)?,
            result_json: row.get(5)?,
            worker: row.get(6)?,
            lease_until: row.get(7)?,
            started_at: row.get(8)?,
            finished_at: row.get(9)?,
        })
    })
    .expect("non-embedding jobs")
    .collect::<Result<_, _>>()
    .expect("collect non-embedding jobs")
}

fn embedding_jobs(db: &DbHandle, asset_id: i64) -> Vec<JobSnapshot> {
    let conn = db.read_conn().expect("read conn");
    let mut stmt = conn
        .prepare(
            "SELECT id, kind, state, attempts, error, result_json, worker, lease_until,
                    started_at, finished_at
             FROM jobs
             WHERE asset_id = ?1
               AND kind IN ('embed_visual', 'embed_audio', 'embed_text')
             ORDER BY id",
        )
        .expect("query embedding jobs");
    stmt.query_map([asset_id], |row| {
        Ok(JobSnapshot {
            id: row.get(0)?,
            kind: row.get(1)?,
            state: row.get(2)?,
            attempts: row.get(3)?,
            error: row.get(4)?,
            result_json: row.get(5)?,
            worker: row.get(6)?,
            lease_until: row.get(7)?,
            started_at: row.get(8)?,
            finished_at: row.get(9)?,
        })
    })
    .expect("embedding jobs")
    .collect::<Result<_, _>>()
    .expect("collect embedding jobs")
}

fn embedding_job_states(db: &DbHandle, asset_id: i64) -> Vec<(i64, String)> {
    embedding_jobs(db, asset_id)
        .into_iter()
        .map(|job| (job.id, job.state))
        .collect()
}

fn job_count(db: &DbHandle, asset_id: i64) -> i64 {
    let conn = db.read_conn().expect("read conn");
    conn.query_row(
        "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1",
        [asset_id],
        |row| row.get(0),
    )
    .expect("job count")
}

fn pending_vector_jobs(db: &DbHandle, asset_id: i64) -> i64 {
    let conn = db.read_conn().expect("read conn");
    conn.query_row(
        "SELECT COUNT(*) FROM jobs
         WHERE asset_id = ?1
           AND kind IN ('embed_visual', 'embed_audio', 'embed_text')
           AND state IN ('queued', 'running')",
        [asset_id],
        |row| row.get(0),
    )
    .expect("pending vector jobs")
}

fn enqueue_test_job(
    db: &DbHandle,
    asset_id: Option<i64>,
    volume_id: Option<String>,
    kind: &str,
    input_key: &str,
) -> i64 {
    let job = NewJob {
        kind: kind.to_owned(),
        asset_id,
        volume_id,
        priority: JobPriority::MAINTENANCE,
        max_attempts: 4,
        input_key: input_key.to_owned(),
        payload_json: Some("{}".to_owned()),
        created_at: now_unix_ms(),
    };
    db.write_bulk(move |conn| JobQueue::enqueue(conn, &job))
        .expect("enqueue test job")
        .expect("new test job")
}

fn job_state(db: &DbHandle, job_id: i64) -> String {
    let conn = db.read_conn().expect("read conn");
    conn.query_row("SELECT state FROM jobs WHERE id = ?1", [job_id], |row| {
        row.get(0)
    })
    .expect("job state")
}

fn drain_asset(orchestrator: &IngestOrchestrator, asset_id: i64, abs_path: &Path) -> IngestStats {
    let known_paths = HashMap::from([(asset_id, abs_path.to_path_buf())]);
    let mut stats = IngestStats::default();
    orchestrator
        .drain_vector_queue_for_assets(
            Path::new(""),
            &known_paths,
            &[asset_id],
            &IngestOrchestrator::VECTOR_JOB_KINDS,
            &CancelToken::new(),
            None,
            &mut stats,
        )
        .expect("drain embedding jobs");
    stats
}

fn assert_published_search_uses(index: &SqliteVecIndex, expected: &StoredVisual) {
    let hits = index
        .knn_with_full_query(
            &KnnQuery {
                space: Space::Visual,
                model: model_ids::EMBED_GEMMA2_VISION,
                vector: &expected.data,
                dim: expected.dim,
                k: 10,
                filter: None,
            },
            None,
        )
        .expect("published search");
    assert_eq!(
        hits.first().map(|hit| hit.vec_rowid),
        Some(expected.rowid),
        "published search must keep returning the generation-1 row"
    );
}

#[test]
fn target_generation_two_reindexes_without_changing_published_search() {
    let temp = TempDir::new("target_2");
    let root = temp.path.join("media");
    write_png(&root.join("photo.png"), 7, 0);
    let library = TestLibrary::open(&temp);

    let published = library.orchestrator(&temp, IngestProfile::Full, None);
    assert_eq!(published.target_generation(), None);
    let volume_id = register_root_volume(&library.db, &root);
    let initial = published
        .ingest_root_on_volume(&root, &volume_id, &CancelToken::new(), None)
        .expect("published ingest");
    assert_eq!(initial.added, 1);
    assert_eq!(initial.embeddings_computed, 2, "visual + text");
    let generation_1 = visual_in_generation(&library.db, 1);
    assert_published_search_uses(&library.index, &generation_1);

    let build = library.index.start_build(None).expect("start generation 2");
    assert_eq!(build.generation(), 2);
    let target = library.orchestrator(&temp, IngestProfile::Full, Some(2));
    assert_eq!(target.target_generation(), Some(2));
    let assets = target
        .select_reindex_candidates(false, None)
        .expect("select assets");
    assert_eq!(assets.len(), 1);
    let asset = &assets[0];
    let markers = seed_nonvector_artifacts(&library.db, asset.id);
    let artifacts_before = artifact_snapshot(&library.db, asset.id);
    let unrelated_ocr = enqueue_test_job(
        &library.db,
        Some(asset.id),
        Some(asset.volume_id.clone()),
        "ocr",
        "target-generation-unrelated-ocr",
    );
    let non_embedding_before = non_embedding_jobs(&library.db, asset.id);
    assert_artifact_markers(&library.db, &markers);
    let assert_nonvector_preserved = || {
        assert_eq!(artifact_snapshot(&library.db, asset.id), artifacts_before);
        assert_artifact_markers(&library.db, &markers);
        assert_eq!(
            non_embedding_jobs(&library.db, asset.id),
            non_embedding_before
        );
        assert_eq!(job_state(&library.db, unrelated_ocr), "queued");
        assert_eq!(pending_vector_jobs(&library.db, asset.id), 0);
        target
            .verify_vector_scope_drained(&[asset.id], &IngestOrchestrator::VECTOR_JOB_KINDS)
            .expect("selected vector scope is drained");
    };
    let total = target.count_reindex_candidates().expect("count assets");
    let stats = target
        .reindex_assets(&assets, total, &CancelToken::new(), None)
        .expect("targeted reindex");
    let failed_jobs: Vec<(String, String)> = {
        let conn = library.db.read_conn().expect("read conn");
        let mut stmt = conn
            .prepare("SELECT kind, error FROM jobs WHERE state = 'failed' ORDER BY id")
            .expect("query failed jobs");
        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .expect("failed jobs")
            .collect::<Result<_, _>>()
            .expect("collect failed jobs")
    };
    assert!(
        stats.failures.is_empty(),
        "{stats:?}; failed jobs: {failed_jobs:?}"
    );
    assert_eq!(stats.assets_reprocessed, 1);
    assert_nonvector_preserved();

    // A retry clears only generation 2 before rewriting it; generation 1 and search stay intact.
    let retry = target
        .reindex_assets(&assets, total, &CancelToken::new(), None)
        .expect("targeted reindex retry");
    assert!(retry.failures.is_empty(), "{:?}", retry.failures);
    assert_eq!(retry.assets_reprocessed, 1);
    assert_nonvector_preserved();

    assert_eq!(library.index.published_generation().expect("published"), 1);
    let generation_2 = visual_in_generation(&library.db, 2);
    assert_ne!(generation_2.rowid, generation_1.rowid);
    for space in ["visual", "text"] {
        assert_eq!(count_vectors(&library.db, space, 1), 1, "{space} gen 1");
        assert_eq!(count_vectors(&library.db, space, 2), 1, "{space} gen 2");
    }
    assert_published_search_uses(&library.index, &generation_1);
    let published_stats = library.index.stats().expect("published stats");
    assert_eq!(published_stats.visual_count, 1);
    assert_eq!(published_stats.text_count, 1);

    // Ingest owns writes only: the caller's build remains building and unpublished.
    let conn = library.db.read_conn().expect("read conn");
    let (pointer, state): (i64, String) = conn
        .query_row(
            "SELECT g.id, g.state
             FROM index_state s
             JOIN index_generations g ON g.id = s.building_generation
             WHERE s.id = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("building generation");
    assert_eq!((pointer, state.as_str()), (2, "building"));
    drop(conn);

    library.db.shutdown().expect("shutdown db");
}

#[test]
fn none_keeps_reindex_vectors_in_the_published_generation() {
    let temp = TempDir::new("published_default");
    let root = temp.path.join("media");
    let photo = root.join("photo.png");
    write_png(&photo, 11, 0);
    let library = TestLibrary::open(&temp);
    let orchestrator = library.orchestrator(&temp, IngestProfile::M0Default, None);
    assert_eq!(orchestrator.target_generation(), None);

    orchestrator
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("initial ingest");
    let before = visual_in_generation(&library.db, 1);
    assert_published_search_uses(&library.index, &before);

    write_png(&photo, 11, 1);
    let stats = orchestrator
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("default reingest");
    assert_eq!(stats.modified, 1);
    assert_eq!(stats.embeddings_computed, 1);
    let after = visual_in_generation(&library.db, 1);
    assert_eq!(count_vectors(&library.db, "visual", 2), 0);
    assert_published_search_uses(&library.index, &after);
    assert_eq!(library.index.stats().expect("stats").visual_count, 1);

    library.db.shutdown().expect("shutdown db");
}

#[test]
fn embedding_only_requeue_preserves_nonvector_and_published_generation() {
    let temp = TempDir::new("embedding_only_requeue");
    let root = temp.path.join("media");
    let photo = root.join("photo.png");
    write_png(&photo, 17, 0);
    let library = TestLibrary::open(&temp);
    let volume_id = register_root_volume(&library.db, &root);
    let published = library.orchestrator(&temp, IngestProfile::Full, None);
    let initial = published
        .ingest_root_on_volume(&root, &volume_id, &CancelToken::new(), None)
        .expect("published ingest");
    assert_eq!(initial.embeddings_computed, 2, "visual + text");
    let asset = {
        let conn = library.db.read_conn().expect("read conn");
        AssetRepo::get_by_path(&conn, &volume_id, "photo.png")
            .expect("get asset")
            .expect("asset exists")
    };

    // Seed deterministic non-vector evidence before any targeted requeue.
    let markers = seed_nonvector_artifacts(&library.db, asset.id);
    let artifacts_before = artifact_snapshot(&library.db, asset.id);
    let published_vectors_before = vector_counts(&library.db, 1);
    let generation_1 = visual_in_generation(&library.db, 1);
    let non_embedding_before = non_embedding_jobs(&library.db, asset.id);
    let embedding_ids_before: Vec<i64> = embedding_job_states(&library.db, asset.id)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(embedding_ids_before.len(), 2);
    let total_jobs_before = job_count(&library.db, asset.id);

    let build = library.index.start_build(None).expect("start generation 2");
    assert_eq!(build.generation(), 2);
    let target = library.orchestrator(&temp, IngestProfile::Full, Some(2));
    assert_eq!(
        target
            .requeue_vector_artifacts(&asset)
            .expect("requeue embeddings"),
        2
    );
    let first_drain = drain_asset(&target, asset.id, &photo);
    assert_eq!(first_drain.jobs_executed, 2);
    assert!(
        first_drain.failed_jobs.is_empty(),
        "{:?}",
        first_drain.failed_jobs
    );
    assert_eq!(vector_counts(&library.db, 2), [1, 0, 1, 0]);
    assert_eq!(vector_counts(&library.db, 1), published_vectors_before);
    assert_eq!(artifact_snapshot(&library.db, asset.id), artifacts_before);
    assert_artifact_markers(&library.db, &markers);
    assert_eq!(
        non_embedding_jobs(&library.db, asset.id),
        non_embedding_before
    );
    assert_eq!(job_count(&library.db, asset.id), total_jobs_before);
    assert_eq!(
        embedding_job_states(&library.db, asset.id)
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        embedding_ids_before
    );

    for _ in 0..2 {
        assert_eq!(
            target
                .requeue_vector_artifacts(&asset)
                .expect("requeue embeddings"),
            2
        );
        // Only generation-2 embedding spaces are cleared; generation 1 and all evidence survive.
        assert_eq!(vector_counts(&library.db, 2), [0, 0, 0, 0]);
        assert_eq!(vector_counts(&library.db, 1), published_vectors_before);
        assert_eq!(artifact_snapshot(&library.db, asset.id), artifacts_before);
        assert_artifact_markers(&library.db, &markers);
        assert_eq!(
            non_embedding_jobs(&library.db, asset.id),
            non_embedding_before
        );
        assert_eq!(job_count(&library.db, asset.id), total_jobs_before);

        let queued = embedding_job_states(&library.db, asset.id);
        assert_eq!(
            queued.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            embedding_ids_before,
            "requeue must reset the existing embedding jobs in place"
        );
        assert!(queued.iter().all(|(_, state)| state == "queued"));

        let stats = drain_asset(&target, asset.id, &photo);
        assert_eq!(stats.jobs_executed, 2);
        assert!(stats.failed_jobs.is_empty(), "{:?}", stats.failed_jobs);
        assert_eq!(vector_counts(&library.db, 2), [1, 0, 1, 0]);
        assert_eq!(vector_counts(&library.db, 1), published_vectors_before);
        assert_eq!(artifact_snapshot(&library.db, asset.id), artifacts_before);
        assert_artifact_markers(&library.db, &markers);
        assert_eq!(
            non_embedding_jobs(&library.db, asset.id),
            non_embedding_before
        );
        assert_eq!(job_count(&library.db, asset.id), total_jobs_before);
        assert!(
            embedding_job_states(&library.db, asset.id)
                .iter()
                .all(|(_, state)| state == "done")
        );
    }

    assert_eq!(library.index.published_generation().expect("published"), 1);
    assert_published_search_uses(&library.index, &generation_1);
    library.db.shutdown().expect("shutdown db");
}

#[test]
fn vector_requeue_and_drain_recover_only_selected_orphans() {
    let temp = TempDir::new("vector_orphans");
    let root = temp.path.join("media");
    let photo_a = root.join("a.png");
    let photo_b = root.join("b.png");
    write_png(&photo_a, 23, 0);
    write_png(&photo_b, 29, 0);
    let library = TestLibrary::open(&temp);
    let volume_id = register_root_volume(&library.db, &root);
    let published = library.orchestrator(&temp, IngestProfile::Full, None);
    published
        .ingest_root_on_volume(&root, &volume_id, &CancelToken::new(), None)
        .expect("published ingest");
    let asset_a = {
        let conn = library.db.read_conn().expect("read conn");
        AssetRepo::get_by_path(&conn, &volume_id, "a.png")
            .expect("get asset a")
            .expect("asset a exists")
    };
    let asset_b = {
        let conn = library.db.read_conn().expect("read conn");
        AssetRepo::get_by_path(&conn, &volume_id, "b.png")
            .expect("get asset b")
            .expect("asset b exists")
    };
    let markers = seed_nonvector_artifacts(&library.db, asset_a.id);
    let artifacts_before = artifact_snapshot(&library.db, asset_a.id);
    let published_vectors_before = vector_counts(&library.db, 1);
    let generation_1 = visual_in_generation(&library.db, 1);

    let build = library.index.start_build(None).expect("start generation 2");
    assert_eq!(build.generation(), 2);
    let target = library.orchestrator(&temp, IngestProfile::Full, Some(2));

    // Simulate a crash with live-looking leases: selected vectors, a selected non-vector job, and
    // another asset's vector all remain `running`. Only the selected vector leases may restart.
    let now = now_unix_ms();
    library
        .db
        .write_bulk(move |conn| {
            conn.execute(
                "UPDATE jobs
                 SET state = 'running', worker = 'dead-worker', lease_until = ?2,
                     started_at = ?3, finished_at = NULL, attempts = 2
                 WHERE asset_id = ?1
                   AND kind IN ('embed_visual', 'embed_audio', 'embed_text')",
                rusqlite::params![asset_a.id, now + 600_000, now],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "UPDATE jobs
                 SET state = 'running', worker = 'dead-worker', lease_until = ?2,
                     started_at = ?3, finished_at = NULL
                 WHERE asset_id = ?1 AND kind = 'ocr'",
                rusqlite::params![asset_a.id, now + 600_000, now],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "UPDATE jobs
                 SET state = 'running', worker = 'dead-worker', lease_until = ?2,
                     started_at = ?3, finished_at = NULL
                 WHERE asset_id = ?1 AND kind = 'embed_visual'",
                rusqlite::params![asset_b.id, now + 600_000, now],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            Ok(())
        })
        .expect("simulate orphaned leases");
    let maintenance = enqueue_test_job(
        &library.db,
        None,
        None,
        "cluster_faces",
        "vector-orphans-maintenance",
    );
    let non_embedding_before = non_embedding_jobs(&library.db, asset_a.id);
    let other_asset_before = embedding_jobs(&library.db, asset_b.id);
    assert!(
        embedding_jobs(&library.db, asset_a.id)
            .iter()
            .all(|job| job.state == "running")
    );

    assert_eq!(
        target
            .requeue_vector_artifacts_for_assets(&[asset_a.id, asset_a.id])
            .expect("batch vector requeue"),
        2
    );
    let restarted = embedding_jobs(&library.db, asset_a.id);
    assert_eq!(restarted.len(), 2);
    for job in &restarted {
        assert_eq!(job.state, "queued");
        assert_eq!(job.attempts, 0);
        assert!(job.worker.is_none());
        assert!(job.lease_until.is_none());
        assert!(job.started_at.is_none());
        assert!(job.finished_at.is_none());
        assert!(job.error.is_none());
        assert!(job.result_json.is_none());
    }
    assert_eq!(
        non_embedding_jobs(&library.db, asset_a.id),
        non_embedding_before
    );
    assert_eq!(embedding_jobs(&library.db, asset_b.id), other_asset_before);
    assert_eq!(job_state(&library.db, maintenance), "queued");

    let known_paths = HashMap::from([(asset_a.id, photo_a.clone())]);
    let mut stats = IngestStats::default();
    target
        .drain_vector_queue_for_assets(
            Path::new(""),
            &known_paths,
            &[asset_a.id],
            &IngestOrchestrator::VECTOR_JOB_KINDS,
            &CancelToken::new(),
            None,
            &mut stats,
        )
        .expect("drain selected vector orphans");
    assert_eq!(stats.jobs_executed, 2);
    assert_eq!(stats.embeddings_computed, 2);
    assert!(stats.failed_jobs.is_empty(), "{:?}", stats.failed_jobs);
    assert_eq!(pending_vector_jobs(&library.db, asset_a.id), 0);
    target
        .verify_vector_scope_drained(&[asset_a.id], &IngestOrchestrator::VECTOR_JOB_KINDS)
        .expect("selected vector scope must be drained");
    assert!(
        embedding_jobs(&library.db, asset_a.id)
            .iter()
            .all(|job| job.state == "done")
    );
    assert_eq!(
        non_embedding_jobs(&library.db, asset_a.id),
        non_embedding_before
    );
    assert_eq!(embedding_jobs(&library.db, asset_b.id), other_asset_before);
    assert_eq!(job_state(&library.db, maintenance), "queued");
    assert_eq!(artifact_snapshot(&library.db, asset_a.id), artifacts_before);
    assert_artifact_markers(&library.db, &markers);
    assert_eq!(vector_counts(&library.db, 1), published_vectors_before);
    assert_eq!(vector_counts(&library.db, 2), [1, 0, 1, 0]);
    assert_published_search_uses(&library.index, &generation_1);

    let unselected = target
        .verify_vector_scope_drained(&[asset_b.id], &IngestOrchestrator::VECTOR_JOB_KINDS)
        .expect_err("an unselected orphan must remain visible to its own scope validation");
    assert!(matches!(&unselected, UvError::Database(_)), "{unselected}");
    let invalid_kind = target
        .drain_vector_queue_for_assets(
            Path::new(""),
            &known_paths,
            &[asset_a.id],
            &["ocr"],
            &CancelToken::new(),
            None,
            &mut IngestStats::default(),
        )
        .expect_err("non-vector kinds must be rejected");
    assert!(
        matches!(&invalid_kind, UvError::InvalidInput(_)),
        "{invalid_kind}"
    );

    library.db.shutdown().expect("shutdown db");
}

#[test]
fn non_building_target_cannot_delete_published_vectors() {
    let temp = TempDir::new("invalid_target");
    let root = temp.path.join("media");
    let photo = root.join("photo.png");
    write_png(&photo, 13, 0);
    let library = TestLibrary::open(&temp);
    let published = library.orchestrator(&temp, IngestProfile::M0Default, None);
    published
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("initial ingest");
    let before = visual_in_generation(&library.db, 1);

    write_png(&photo, 13, 1);
    let invalid = library.orchestrator(&temp, IngestProfile::M0Default, Some(1));
    let error = invalid
        .ingest_root(&root, &CancelToken::new(), None)
        .expect_err("published generation cannot be used as a build target");
    assert!(matches!(error, uv_core::UvError::Database(_)), "{error}");
    let after = visual_in_generation(&library.db, 1);
    assert_eq!(after.rowid, before.rowid);
    assert_published_search_uses(&library.index, &before);

    library.db.shutdown().expect("shutdown db");
}
