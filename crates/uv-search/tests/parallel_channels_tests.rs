//! UV2-37 — independent retrieval channels run in parallel without changing the result.
//!
//! The guarantees covered here:
//!
//! - a file-backed search with `channel_parallelism = 4` returns exactly the same moments, trace,
//!   per-channel stats and telemetry as the sequential (`1`) path;
//! - the parallel path really dispatches workers to scoped threads and hydrates through the
//!   read-only pool;
//! - a cancelled token returns the same [`UvError::Cancelled`] as the sequential path before and
//!   during the search, and never leaves a worker pending.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use uv_core::{
    AppEvent, AssetFilter, AssetId, CancelToken, ChannelStats, SearchRequest, SearchToken, Space,
    TextRole, UvError, VectorItem, model_ids,
};
use uv_db::{
    AssetRepo, NewFace, NewOcrBlock, NewTranscriptSegment, PersonFaceRepo, SearchRepo,
    SqliteResultExt,
};
use uv_index::SqliteVecIndex;
use uv_ml::EmbeddingGemma2Embedder;
use uv_search::{SearchOrchestrator, SearchOutput};

struct TempDbDir(PathBuf);

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("uv_search_parallel_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn db_path(&self) -> PathBuf {
        self.0.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn insert_volume(conn: &Connection) -> Result<(), UvError> {
    conn.execute(
        "INSERT OR IGNORE INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .map_db()?;
    Ok(())
}

fn insert_asset(conn: &Connection, rel_path: &str) -> Result<AssetId, UvError> {
    insert_volume(conn)?;
    conn.execute(
        "INSERT INTO assets
           (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
            created_at, updated_at)
         VALUES ('v1', ?1, ?1, 'photo', 1, 1, 'ready', 1, 1)",
        params![rel_path],
    )
    .map_db()?;
    Ok(conn.last_insert_rowid())
}

fn insert_face(
    conn: &Connection,
    asset: AssetId,
    person: i64,
    confidence: f64,
) -> Result<(), UvError> {
    PersonFaceRepo::insert_face(
        conn,
        &NewFace {
            asset_id: asset,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            x1: 0.1,
            y1: 0.1,
            x2: 0.5,
            y2: 0.5,
            det_confidence: Some(confidence),
            quality: Some(0.9),
            blur_score: None,
            pose_yaw: None,
            pose_pitch: None,
            embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
            person_id: Some(person),
            cluster_id: None,
            cluster_conf: None,
            created_at: 1000,
        },
    )?;
    Ok(())
}

/// Seeds a library that exercises every retrieval worker: dense visual, asset-field FTS, caption,
/// OCR, speech and face. All assets belong to one person so the request can filter by face.
fn seed_library(index: &SqliteVecIndex, embedder: &EmbeddingGemma2Embedder) -> Vec<AssetId> {
    let ids = index
        .with_conn(|conn| {
            let person = PersonFaceRepo::create_person(conn, "Ana", 1000)?;
            let mut ids = Vec::new();
            for (idx, name) in [
                "girassol_campo.jpg",
                "vaso_flores.jpg",
                "documento_girassol.jpg",
                "audio_girassol.jpg",
                "paisagem.jpg",
            ]
            .into_iter()
            .enumerate()
            {
                let asset = insert_asset(conn, name)?;
                insert_face(conn, asset, person, 0.9 - idx as f64 * 0.1)?;
                ids.push(asset);
            }
            Ok(ids)
        })
        .unwrap();

    index
        .with_conn(|conn| {
            AssetRepo::set_note(conn, ids[0], Some("girassol amarelo no campo"), 2000)?;
            AssetRepo::set_ai_caption(conn, ids[1], Some("girassol no vaso"))?;
            SearchRepo::insert_ocr_block(
                conn,
                &NewOcrBlock {
                    asset_id: ids[2],
                    scene_id: None,
                    frame_id: None,
                    ts_ms: 500,
                    x1: 0.0,
                    y1: 0.0,
                    x2: 0.5,
                    y2: 0.5,
                    text: "girassol placa".to_owned(),
                    confidence: Some(0.9),
                    lang: Some("pt".to_owned()),
                    model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
                    created_at: 1000,
                },
            )?;
            SearchRepo::insert_transcript_segment(
                conn,
                &NewTranscriptSegment {
                    asset_id: ids[3],
                    scene_id: None,
                    start_ms: 0,
                    end_ms: 1000,
                    text: "falamos de girassol".to_owned(),
                    lang: Some("pt".to_owned()),
                    speaker_label: None,
                    avg_logprob: None,
                    no_speech_prob: None,
                    model_id: model_ids::ASR_PARAKEET_V3.to_string(),
                    created_at: 1000,
                    words: Vec::new(),
                },
            )?;
            Ok(())
        })
        .unwrap();

    for (asset, text) in ids.iter().copied().zip([
        "girassol amarelo no campo",
        "vaso de flores",
        "documento",
        "audio",
        "paisagem",
    ]) {
        let mat = embedder
            .embed_text_with_title(text, TextRole::Query, None)
            .unwrap();
        let full = mat.full_f32.to_f32_vec().unwrap();
        let item = VectorItem {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            dim: mat.search_i8.dim,
            data: mat.search_i8.data,
            ref_kind: uv_core::RefKind::Photo,
            ref_id: Some(asset),
            asset,
            scene: None,
            frame: None,
            ts_ms: None,
        };
        index
            .upsert_with_full_blobs(&[(&item, Some(full.as_slice()))])
            .unwrap();
    }
    ids
}

fn request(person: i64) -> SearchRequest {
    SearchRequest {
        query: "girassol".to_owned(),
        filters: AssetFilter {
            people: vec![person],
            ..AssetFilter::default()
        },
        limit: 10,
        ..SearchRequest::default()
    }
}

fn person_of(index: &SqliteVecIndex) -> i64 {
    index
        .with_read_conn(|conn| {
            conn.query_row(
                "SELECT id FROM people WHERE name = 'Ana' LIMIT 1",
                [],
                |row| row.get(0),
            )
            .map_db()
        })
        .unwrap()
}

type Run = (SearchOutput, Vec<AppEvent>);

fn run_search(
    orchestrator: &SearchOrchestrator,
    request: &SearchRequest,
    token: SearchToken,
) -> Run {
    let mut events = Vec::new();
    let output = orchestrator
        .search(request, token, &CancelToken::new(), &mut |event| {
            events.push(event)
        })
        .expect("search must succeed");
    (output, events)
}

fn impressions(
    index: &SqliteVecIndex,
    event_id: i64,
) -> Vec<(AssetId, i32, Option<String>, Option<f64>)> {
    index
        .with_read_conn(|conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT asset_id, rank, channel, score FROM search_impressions \
                     WHERE event_id = ?1 ORDER BY rank, asset_id",
                )
                .map_db()?;
            let rows = stmt
                .query_map(params![event_id], |row| {
                    Ok((
                        row.get::<_, AssetId>(0)?,
                        row.get::<_, i32>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<f64>>(3)?,
                    ))
                })
                .map_db()?
                .collect::<Result<Vec<_>, _>>()
                .map_db()?;
            Ok(rows)
        })
        .unwrap()
}

fn result_count(index: &SqliteVecIndex, event_id: i64) -> i64 {
    index
        .with_read_conn(|conn| {
            conn.query_row(
                "SELECT result_count FROM search_events WHERE id = ?1",
                params![event_id],
                |row| row.get(0),
            )
            .map_db()
        })
        .unwrap()
}

fn finished_event(events: &[AppEvent]) -> (Vec<AssetId>, ChannelStats) {
    match events.last() {
        Some(AppEvent::SearchFinished {
            items, channels, ..
        }) => (items.iter().map(|moment| moment.asset).collect(), *channels),
        other => panic!("last event must be SearchFinished, got {other:?}"),
    }
}

/// UV2-37: parallelism is a scheduling choice, never a semantic one.
#[test]
fn parallel_channels_match_sequential_output() {
    let tmp = TempDbDir::new("parity");
    let index = Arc::new(SqliteVecIndex::open(tmp.db_path()).unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    seed_library(&index, &embedder);
    let person = person_of(&index);

    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    // Bypass the query cache so both runs actually execute every channel.
    orchestrator.set_query_cache_capacity(0);

    let request = request(person);
    let token = SearchToken(37);

    orchestrator.set_channel_parallelism(1);
    let spawned_before = orchestrator.channel_tasks_spawned();
    let pool_before = index.read_pool().unwrap().stats().checkouts;
    let (sequential, sequential_events) = run_search(&orchestrator, &request, token);
    assert_eq!(
        orchestrator.channel_tasks_spawned(),
        spawned_before,
        "the sequential path must not dispatch scoped workers"
    );

    orchestrator.set_channel_parallelism(4);
    let spawned_before = orchestrator.channel_tasks_spawned();
    let (parallel, parallel_events) = run_search(&orchestrator, &request, token);
    let spawned = orchestrator.channel_tasks_spawned() - spawned_before;
    assert!(
        spawned >= 2,
        "the parallel path must dispatch the enabled channels to scoped threads (spawned {spawned})"
    );
    assert!(
        index.read_pool().unwrap().stats().checkouts > pool_before,
        "the parallel channels must hydrate through the read-only pool"
    );

    assert_eq!(
        sequential.moments, parallel.moments,
        "moments (ids, scores and order) must not depend on channel parallelism"
    );
    assert_eq!(
        sequential.trace, parallel.trace,
        "the stage trace must not depend on channel parallelism"
    );
    assert_eq!(
        sequential.channels, parallel.channels,
        "per-channel hit counts must not depend on channel parallelism"
    );
    assert_eq!(sequential.effective_mode, parallel.effective_mode);
    assert_eq!(sequential.hydration, parallel.hydration);

    // Same event sequence, and the same partial/finished payloads.
    assert_eq!(sequential_events.len(), parallel_events.len());
    assert_eq!(sequential_events.first(), parallel_events.first());
    assert_eq!(
        finished_event(&sequential_events),
        finished_event(&parallel_events)
    );
    assert!(matches!(
        sequential_events.get(1),
        Some(AppEvent::SearchPartial { .. })
    ));
    assert_eq!(sequential_events.get(1), parallel_events.get(1));

    // Telemetry: one fresh event per search, identical result count and impressions.
    orchestrator.flush_telemetry();
    assert_ne!(sequential.search_event_id, parallel.search_event_id);
    assert_eq!(
        result_count(&index, sequential.search_event_id),
        result_count(&index, parallel.search_event_id)
    );
    assert_eq!(
        result_count(&index, sequential.search_event_id),
        sequential.moments.len() as i64
    );
    assert_eq!(
        impressions(&index, sequential.search_event_id),
        impressions(&index, parallel.search_event_id),
        "telemetry asset ids, ranks, channels and scores must match"
    );
    assert_eq!(
        impressions(&index, sequential.search_event_id).len(),
        sequential.moments.len()
    );
}

/// UV2-37: a cancelled token yields the same error before and during the run, sequentially and in
/// parallel, without leaving a worker pending.
#[test]
fn parallel_channels_propagate_cancellation() {
    let tmp = TempDbDir::new("cancel");
    let index = Arc::new(SqliteVecIndex::open(tmp.db_path()).unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    seed_library(&index, &embedder);
    let person = person_of(&index);

    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    orchestrator.set_query_cache_capacity(0);
    let request = request(person);

    for parallelism in [1, 4] {
        orchestrator.set_channel_parallelism(parallelism);

        // Cancelled before the search: no partial, no finished, no worker dispatched.
        let cancelled = CancelToken::new();
        cancelled.cancel();
        let spawned_before = orchestrator.channel_tasks_spawned();
        let mut events = Vec::new();
        let error = orchestrator
            .search(&request, SearchToken(38), &cancelled, &mut |event| {
                events.push(event)
            })
            .expect_err("a pre-cancelled search must fail");
        assert!(matches!(error, UvError::Cancelled), "{error}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AppEvent::SearchFinished { .. }))
        );
        assert_eq!(
            orchestrator.channel_tasks_spawned(),
            spawned_before,
            "a cancelled token must be checked before any channel worker starts"
        );

        // Cancelled while the search runs (from the partial sink): same error, and every channel
        // worker has already been joined by the time the error is returned.
        let during = CancelToken::new();
        let cancel_from_sink = during.clone();
        let spawned_before = orchestrator.channel_tasks_spawned();
        let mut events = Vec::new();
        let error = orchestrator
            .search(&request, SearchToken(39), &during, &mut |event| {
                if matches!(event, AppEvent::SearchPartial { .. }) {
                    cancel_from_sink.cancel();
                }
                events.push(event)
            })
            .expect_err("cancellation during the search must fail");
        assert!(matches!(error, UvError::Cancelled), "{error}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AppEvent::SearchFinished { .. }))
        );
        if parallelism > 1 {
            assert!(
                orchestrator.channel_tasks_spawned() > spawned_before,
                "the parallel run must have dispatched its workers before observing the cancel"
            );
        }
    }
}
