use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use uv_core::{
    AppEvent, AspectRatioFilter, AspectRatioKind, AssetFilter, AssetId, AssetKind, CancelToken,
    DateRange, Evidence, ModelId, PlannerContext, RefKind, Reranker, SceneId, SearchMode,
    SearchRequest, SearchToken, Space, TextRole, TsMs, UvError, VectorItem, model_ids,
};
use uv_db::{
    AssetRepo, AssetStatus, CapturedSrc, DerivativeKind, DerivativeRepo, NewAsset, NewDerivative,
    NewFace, NewOcrBlock, NewPlace, NewScene, NewTranscriptSegment, PersonFaceRepo, SceneRepo,
    SearchRepo, SqliteResultExt, TagAlbumRepo, VolumeRecord, VolumeRepo,
};
use uv_index::SqliteVecIndex;
use uv_ml::{BgeReranker, EmbeddingGemma2Embedder};
use uv_search::orchestrator::QueryCacheOutcome;
use uv_search::{
    DeterministicQueryPlanner, DuplicateMatchKind, DuplicateOptions, SearchOrchestrator,
    SearchTimings, days_from_civil, normalize_ptbr, tokenize_ptbr,
};

const MS_PER_DAY: i64 = 86_400_000;

fn seed_volume(conn: &rusqlite::Connection, vol_id: &str) {
    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: vol_id.to_owned(),
            label: "Test".to_owned(),
            kind: uv_core::VolumeKind::Fixed,
            serial: None,
            mount_path: None,
            fs: None,
            total_bytes: None,
            free_bytes: None,
            last_seen_at: None,
            state: uv_core::VolumeState::Online,
        },
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn seed_asset(
    conn: &rusqlite::Connection,
    vol_id: &str,
    rel_path: &str,
    kind: AssetKind,
    captured_at: i64,
    rating: i32,
    favorite: bool,
    duration_ms: Option<i64>,
) -> AssetId {
    seed_asset_with_phash(
        conn,
        vol_id,
        rel_path,
        kind,
        captured_at,
        rating,
        favorite,
        duration_ms,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn seed_asset_with_phash(
    conn: &rusqlite::Connection,
    vol_id: &str,
    rel_path: &str,
    kind: AssetKind,
    captured_at: i64,
    rating: i32,
    favorite: bool,
    duration_ms: Option<i64>,
    phash: Option<i64>,
) -> AssetId {
    seed_volume(conn, vol_id);
    AssetRepo::upsert(
        conn,
        &NewAsset {
            volume_id: vol_id.to_owned(),
            rel_path: rel_path.to_owned(),
            file_name: rel_path.to_owned(),
            ext: Some(match kind {
                AssetKind::Video => "mp4".to_owned(),
                AssetKind::Audio => "mp3".to_owned(),
                _ => "jpg".to_owned(),
            }),
            kind,
            mime: Some(match kind {
                AssetKind::Video => "video/mp4".to_owned(),
                AssetKind::Audio => "audio/mpeg".to_owned(),
                _ => "image/jpeg".to_owned(),
            }),
            size_bytes: 2048,
            mtime_ns: 1000,
            ctime_ns: None,
            content_hash: None,
            quick_hash: None,
            phash,
            dominant_color: None,
            aspect_ratio: None,
            burst_group_id: None,
            width: Some(1920),
            height: Some(1080),
            duration_ms,
            orientation: None,
            rotation: None,
            has_audio: Some(matches!(kind, AssetKind::Video | AssetKind::Audio)),
            captured_at: Some(captured_at),
            captured_src: Some(CapturedSrc::Exif),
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
            rating,
            favorite,
            note: None,
            status: AssetStatus::Ready,
            error: None,
            indexed_at: Some(1000),
            now_ms: 1000,
        },
    )
    .unwrap()
}

fn upsert_visual_vec(
    index: &SqliteVecIndex,
    embedder: &EmbeddingGemma2Embedder,
    asset_id: AssetId,
    scene_id: Option<SceneId>,
    ts_ms: Option<TsMs>,
    text_proxy: &str,
) {
    let mat = embedder
        .embed_text_with_title(text_proxy, TextRole::Query, None)
        .unwrap();
    let full = mat.full_f32.to_f32_vec().unwrap();
    let item = VectorItem {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        dim: mat.search_i8.dim,
        data: mat.search_i8.data,
        ref_kind: if scene_id.is_some() {
            RefKind::Scene
        } else {
            RefKind::Photo
        },
        ref_id: scene_id.or(Some(asset_id)),
        asset: asset_id,
        scene: scene_id,
        frame: None,
        ts_ms,
    };
    index
        .upsert_with_full_blobs(&[(&item, Some(full.as_slice()))])
        .unwrap();
}

#[test]
fn ptbr_normalizer_and_query_planner() {
    assert_eq!(
        normalize_ptbr("São Paulo — Ação! 2023"),
        "sao paulo — acao! 2023"
    );
    assert_eq!(
        tokenize_ptbr("São Paulo — Ação! 2023"),
        vec!["sao", "paulo", "acao", "2023"]
    );
    assert_eq!(
        tokenize_ptbr("Florianópolis, verão/2023!"),
        vec!["florianopolis", "verao", "2023"]
    );

    let mut people = HashMap::new();
    people.insert("Ana".to_owned(), 7);
    let mut places = HashMap::new();
    places.insert("Florianópolis".to_owned(), 11);
    let mut tags = HashMap::new();
    tags.insert("Férias".to_owned(), 3);

    let planner = DeterministicQueryPlanner::with_catalog_maps(people, places, tags);
    // 2025-05-15 12:00:00 UTC
    let now_ms = days_from_civil(2025, 5, 15) * MS_PER_DAY + 43_200_000;
    let ctx = PlannerContext {
        now_unix_ms: now_ms,
        known_people: vec!["Ana".to_owned()],
        known_places: vec!["Florianópolis".to_owned()],
        known_tags: vec!["Férias".to_owned()],
    };

    let fav_yesterday = planner.parse_detailed("fotos favoritas de ontem", &ctx);
    assert_eq!(
        fav_yesterday.plan.filters.kinds.as_deref(),
        Some([AssetKind::Photo].as_slice())
    );
    assert!(fav_yesterday.plan.filters.favorite_only);
    let expected_yesterday_start = days_from_civil(2025, 5, 14) * MS_PER_DAY;
    assert_eq!(
        fav_yesterday.plan.filters.date,
        Some(DateRange {
            start_ms: Some(expected_yesterday_start),
            end_ms: Some(expected_yesterday_start + MS_PER_DAY - 1),
        })
    );

    let videos_speech = planner.parse_detailed("vídeos com fala rating:4 ano passado", &ctx);
    assert_eq!(
        videos_speech.plan.filters.kinds.as_deref(),
        Some([AssetKind::Video].as_slice())
    );
    assert_eq!(videos_speech.plan.filters.has_speech, Some(true));
    assert_eq!(videos_speech.plan.filters.min_rating, Some(4));
    assert_eq!(
        videos_speech.plan.filters.date,
        Some(DateRange {
            start_ms: Some(days_from_civil(2024, 1, 1) * MS_PER_DAY),
            end_ms: Some(days_from_civil(2025, 1, 1) * MS_PER_DAY - 1),
        })
    );

    let this_month = planner.parse_detailed("este mês", &ctx);
    assert_eq!(
        this_month.plan.filters.date,
        Some(DateRange {
            start_ms: Some(days_from_civil(2025, 5, 1) * MS_PER_DAY),
            end_ms: Some(days_from_civil(2025, 6, 1) * MS_PER_DAY - 1),
        })
    );

    let composite = planner.parse_detailed("Ana surfando em Florianópolis em 2023", &ctx);
    assert_eq!(composite.plan.filters.people, vec![7]);
    assert_eq!(composite.plan.filters.places, vec![11]);
    assert_eq!(
        composite.plan.filters.date,
        Some(DateRange {
            start_ms: Some(days_from_civil(2023, 1, 1) * MS_PER_DAY),
            end_ms: Some(days_from_civil(2024, 1, 1) * MS_PER_DAY - 1),
        })
    );
    assert!(composite.plan.lexical_terms.iter().any(|t| t == "surfando"));
}

#[test]
fn visual_search_cachorro_na_praia_under_150ms() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let ts_2024 = days_from_civil(2024, 2, 10) * MS_PER_DAY;
    let mut dog_asset: AssetId = 0;
    let mut pending_vecs: Vec<(AssetId, &str)> = Vec::new();

    index
        .with_conn(|conn| {
            dog_asset = seed_asset(
                conn,
                "vol-1",
                "cachorro_na_praia.jpg",
                AssetKind::Photo,
                ts_2024,
                5,
                true,
                None,
            );
            pending_vecs.push((dog_asset, "cachorro na praia"));
            let distractors = [
                ("montanha_neve.jpg", "montanha coberta de neve inverno"),
                ("carro_vermelho.jpg", "carro esportivo estacionado na rua"),
                ("notebook_mesa.jpg", "notebook programacao escritorio"),
                ("jantar_massa.jpg", "prato de macarrao restaurante"),
                ("gato_sofa.jpg", "gato dormindo no sofa sala"),
                ("floresta_verde.jpg", "trilha na floresta arvores altas"),
                ("show_rock.jpg", "banda tocando guitarra palco"),
                ("ponte_noite.jpg", "ponte iluminada cidade noite"),
                ("cafe_manha.jpg", "xicara de cafe pao de queijo"),
                ("bicicleta_parque.jpg", "bicicleta no parque ciclovia"),
                ("livro_biblioteca.jpg", "estante de livros antigos"),
            ];

            for (idx, (name, desc)) in distractors.iter().enumerate() {
                let id = seed_asset(
                    conn,
                    "vol-1",
                    name,
                    AssetKind::Photo,
                    ts_2024 + idx as i64 * 1000,
                    0,
                    false,
                    None,
                );
                pending_vecs.push((id, desc));
            }
            Ok(())
        })
        .unwrap();

    for (asset_id, desc) in pending_vecs {
        upsert_visual_vec(&index, &embedder, asset_id, None, None, desc);
    }

    // Warm pass + measured pass
    let req = SearchRequest {
        query: "cachorro na praia".to_owned(),
        mode: SearchMode::Fast,
        filters: AssetFilter::default(),
        limit: 10,
        group_into_moments: true,
    };
    let _ = orchestrator.search_sync(&req).unwrap();

    let mut events = Vec::new();
    let cancel = CancelToken::new();
    let out = orchestrator
        .search(&req, SearchToken(42), &cancel, &mut |ev| events.push(ev))
        .unwrap();

    assert!(
        !out.moments.is_empty(),
        "expected moments for cachorro na praia"
    );
    assert_eq!(out.moments[0].asset, dog_asset);
    assert!(
        out.trace.channel_union.contains(&dog_asset),
        "channel union must include the dog asset"
    );
    assert!(!out.trace.fused.is_empty(), "RRF stage must not be empty");
    assert!(
        out.trace.post_rerank.contains(&dog_asset),
        "post-rerank stage must include the dog asset"
    );
    assert!(
        out.trace.aggregated.contains(&dog_asset),
        "aggregated stage must include the dog asset"
    );
    assert_eq!(out.trace.final_results.first(), Some(&dog_asset));
    assert!(
        out.took_ms < 150,
        "warm search should complete in <150ms, took {}ms",
        out.took_ms
    );

    assert!(matches!(
        events.first(),
        Some(AppEvent::SearchStarted { .. })
    ));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AppEvent::SearchPartial { .. })),
        "expected SearchPartial before SearchFinished"
    );
    assert!(matches!(
        events.last(),
        Some(AppEvent::SearchFinished { .. })
    ));

    // Cancellation path
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let mut cancel_events = Vec::new();
    let cancel_res = orchestrator.search(&req, SearchToken(43), &cancelled, &mut |ev| {
        cancel_events.push(ev)
    });
    assert!(matches!(cancel_res, Err(UvError::Cancelled)));
    assert!(
        !cancel_events
            .iter()
            .any(|e| matches!(e, AppEvent::SearchFinished { .. }))
    );
}

#[test]
fn composite_search_ana_surfando_florianopolis_2023() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let ts_2023_june = days_from_civil(2023, 6, 15) * MS_PER_DAY;
    let ts_2023_july = days_from_civil(2023, 7, 1) * MS_PER_DAY;
    let ts_2021_jan = days_from_civil(2021, 1, 10) * MS_PER_DAY;

    let mut ana_surf_asset: AssetId = 0;
    let mut pedro_surf_asset: AssetId = 0;
    let mut ana_2021_asset: AssetId = 0;
    let mut pending_vecs: Vec<(AssetId, Option<SceneId>, Option<TsMs>, &str)> = Vec::new();

    index
        .with_conn(|conn| {
            let ana_id = PersonFaceRepo::create_person(conn, "Ana", 1000).unwrap();
            let pedro_id = PersonFaceRepo::create_person(conn, "Pedro", 1000).unwrap();
            let floripa_id = TagAlbumRepo::create_place(
                conn,
                &NewPlace {
                    name: "Florianópolis".to_owned(),
                    lat: Some(-27.5954),
                    lon: Some(-48.5480),
                    radius_m: Some(15_000),
                    kind: Some("manual".to_owned()),
                    source: Some("manual".to_owned()),
                    created_at: 1000,
                },
            )
            .unwrap();

            // Video 1: Ana + surfing in Scene 1 (Florianópolis, 2023)
            ana_surf_asset = seed_asset(
                conn,
                "vol-1",
                "ferias_floripa_ana.mp4",
                AssetKind::Video,
                ts_2023_june,
                5,
                false,
                Some(20_000),
            );
            TagAlbumRepo::link_asset_place(
                conn,
                ana_surf_asset,
                floripa_id,
                Some(1.0),
                Some("manual"),
            )
            .unwrap();
            let ana_scenes = SceneRepo::upsert_batch(
                conn,
                ana_surf_asset,
                &[
                    NewScene {
                        seq: 0,
                        start_ms: 0,
                        end_ms: 4000,
                        keyframe_ts_ms: 1500,
                        detector: "pyscenedetect".to_owned(),
                        threshold: Some(0.3),
                        avg_motion: None,
                        quality: None,
                    },
                    NewScene {
                        seq: 1,
                        start_ms: 10_000,
                        end_ms: 14_500,
                        keyframe_ts_ms: 12_000,
                        detector: "pyscenedetect".to_owned(),
                        threshold: Some(0.3),
                        avg_motion: None,
                        quality: None,
                    },
                ],
            )
            .unwrap();
            DerivativeRepo::upsert(
                conn,
                &NewDerivative {
                    asset_id: ana_surf_asset,
                    kind: DerivativeKind::Thumb256,
                    variant: "default".to_owned(),
                    rel_path: "thumbs/ana_surf_12s.jpg".to_owned(),
                    width: Some(256),
                    height: Some(144),
                    ts_ms: Some(12_000),
                    bytes: Some(4096),
                    created_at: 1000,
                },
            )
            .unwrap();

            PersonFaceRepo::insert_face(
                conn,
                &NewFace {
                    asset_id: ana_surf_asset,
                    scene_id: Some(ana_scenes[1]),
                    frame_id: None,
                    ts_ms: Some(11_500),
                    x1: 0.2,
                    y1: 0.2,
                    x2: 0.4,
                    y2: 0.5,
                    det_confidence: Some(0.98),
                    quality: Some(0.9),
                    blur_score: None,
                    pose_yaw: None,
                    pose_pitch: None,
                    embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                    person_id: Some(ana_id),
                    cluster_id: None,
                    cluster_conf: None,
                    created_at: 1000,
                },
            )
            .unwrap();

            pending_vecs.push((
                ana_surf_asset,
                Some(ana_scenes[0]),
                Some(1500),
                "almoco no restaurante centro",
            ));
            pending_vecs.push((
                ana_surf_asset,
                Some(ana_scenes[1]),
                Some(12_000),
                "surfando",
            ));

            // Video 2: Pedro surfing in Florianópolis, 2023 (no Ana!)
            pedro_surf_asset = seed_asset(
                conn,
                "vol-1",
                "pedro_ondas_floripa.mp4",
                AssetKind::Video,
                ts_2023_july,
                5,
                true,
                Some(18_000),
            );
            TagAlbumRepo::link_asset_place(
                conn,
                pedro_surf_asset,
                floripa_id,
                Some(1.0),
                Some("manual"),
            )
            .unwrap();
            let pedro_scenes = SceneRepo::upsert_batch(
                conn,
                pedro_surf_asset,
                &[NewScene {
                    seq: 0,
                    start_ms: 5000,
                    end_ms: 9500,
                    keyframe_ts_ms: 7000,
                    detector: "pyscenedetect".to_owned(),
                    threshold: Some(0.3),
                    avg_motion: None,
                    quality: None,
                }],
            )
            .unwrap();
            PersonFaceRepo::insert_face(
                conn,
                &NewFace {
                    asset_id: pedro_surf_asset,
                    scene_id: Some(pedro_scenes[0]),
                    frame_id: None,
                    ts_ms: Some(7000),
                    x1: 0.3,
                    y1: 0.2,
                    x2: 0.5,
                    y2: 0.5,
                    det_confidence: Some(0.95),
                    quality: Some(0.9),
                    blur_score: None,
                    pose_yaw: None,
                    pose_pitch: None,
                    embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                    person_id: Some(pedro_id),
                    cluster_id: None,
                    cluster_conf: None,
                    created_at: 1000,
                },
            )
            .unwrap();
            pending_vecs.push((
                pedro_surf_asset,
                Some(pedro_scenes[0]),
                Some(7000),
                "surfando",
            ));

            // Video 3: Ana surfing in Florianópolis in 2021 (excluded by 2023 date filter)
            ana_2021_asset = seed_asset(
                conn,
                "vol-1",
                "ana_floripa_2021.mp4",
                AssetKind::Video,
                ts_2021_jan,
                5,
                true,
                Some(12_000),
            );
            TagAlbumRepo::link_asset_place(
                conn,
                ana_2021_asset,
                floripa_id,
                Some(1.0),
                Some("manual"),
            )
            .unwrap();
            let old_scenes = SceneRepo::upsert_batch(
                conn,
                ana_2021_asset,
                &[NewScene {
                    seq: 0,
                    start_ms: 1000,
                    end_ms: 4000,
                    keyframe_ts_ms: 2500,
                    detector: "pyscenedetect".to_owned(),
                    threshold: Some(0.3),
                    avg_motion: None,
                    quality: None,
                }],
            )
            .unwrap();
            PersonFaceRepo::insert_face(
                conn,
                &NewFace {
                    asset_id: ana_2021_asset,
                    scene_id: Some(old_scenes[0]),
                    frame_id: None,
                    ts_ms: Some(2500),
                    x1: 0.2,
                    y1: 0.2,
                    x2: 0.4,
                    y2: 0.5,
                    det_confidence: Some(0.99),
                    quality: Some(0.9),
                    blur_score: None,
                    pose_yaw: None,
                    pose_pitch: None,
                    embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                    person_id: Some(ana_id),
                    cluster_id: None,
                    cluster_conf: None,
                    created_at: 1000,
                },
            )
            .unwrap();
            pending_vecs.push((ana_2021_asset, Some(old_scenes[0]), Some(2500), "surfando"));

            Ok(())
        })
        .unwrap();

    for (asset_id, scene_id, ts_ms, text_proxy) in pending_vecs {
        upsert_visual_vec(&index, &embedder, asset_id, scene_id, ts_ms, text_proxy);
    }

    let req = SearchRequest {
        query: "Ana surfando em Florianópolis em 2023".to_owned(),
        mode: SearchMode::Fast,
        filters: AssetFilter::default(),
        limit: 10,
        group_into_moments: true,
    };
    let moments = orchestrator.search_sync(&req).unwrap();

    assert!(
        !moments.is_empty(),
        "composite search should return Ana's 2023 surfing moment"
    );
    assert!(
        moments.iter().all(|m| m.asset != ana_2021_asset),
        "2021 asset must be excluded by 2023 date filter"
    );
    assert_eq!(
        moments[0].asset, ana_surf_asset,
        "Ana surfing scene must outrank Pedro surfing without Ana"
    );
    assert!(
        moments[0].start_ms.unwrap_or(-1) >= 10_000
            && moments[0].end_ms.unwrap_or(i64::MAX) <= 14_500,
        "top moment should localize to Ana's surfing scene, got {:?}..{:?}",
        moments[0].start_ms,
        moments[0].end_ms
    );
    assert_eq!(
        moments[0].thumbnail.as_deref(),
        Some("thumbs/ana_surf_12s.jpg")
    );
    assert!(
        moments[0]
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Person { name, .. } if name == "Ana"))
    );
    assert!(
        moments[0]
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Place { name, .. } if name == "Florianópolis"))
    );
    assert!(
        moments[0]
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Visual { .. }))
    );

    if let Some(pedro_moment) = moments.iter().find(|m| m.asset == pedro_surf_asset) {
        assert!(moments[0].score > pedro_moment.score);
    }
}

#[test]
fn deep_mode_moment_grouping_and_search_logs() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let reranker = Arc::new(BgeReranker::default());
    let orchestrator =
        SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), Some(reranker));

    let ts = days_from_civil(2024, 9, 20) * MS_PER_DAY;
    let mut video_id: AssetId = 0;

    index
        .with_conn(|conn| {
            video_id = seed_asset(
                conn,
                "vol-1",
                "aula_receita_bolo.mp4",
                AssetKind::Video,
                ts,
                4,
                true,
                Some(40_000),
            );
            // Segment 1 at 1000..2000ms (merges with OCR at 3500ms into 0..5000ms window)
            SearchRepo::insert_transcript_segment(
                conn,
                &NewTranscriptSegment {
                    asset_id: video_id,
                    scene_id: None,
                    start_ms: 1000,
                    end_ms: 2000,
                    text: "hoje vamos preparar uma receita de bolo caseiro".to_owned(),
                    lang: Some("pt".to_owned()),
                    speaker_label: None,
                    avg_logprob: Some(-0.2),
                    no_speech_prob: Some(0.05),
                    model_id: model_ids::ASR_PARAKEET_V3.to_string(),
                    created_at: 1000,
                    words: Vec::new(),
                },
            )
            .unwrap();
            // Segment 2 at 25000..27000ms (separate 5s window)
            SearchRepo::insert_transcript_segment(
                conn,
                &NewTranscriptSegment {
                    asset_id: video_id,
                    scene_id: None,
                    start_ms: 25_000,
                    end_ms: 27_000,
                    text: "segunda parte da receita de bolo caseiro no forno".to_owned(),
                    lang: Some("pt".to_owned()),
                    speaker_label: None,
                    avg_logprob: Some(-0.2),
                    no_speech_prob: Some(0.05),
                    model_id: model_ids::ASR_PARAKEET_V3.to_string(),
                    created_at: 1000,
                    words: Vec::new(),
                },
            )
            .unwrap();
            // OCR block at 3500ms (within 5s of 1000..2000 -> merges into window 1!)
            SearchRepo::insert_ocr_block(
                conn,
                &NewOcrBlock {
                    asset_id: video_id,
                    scene_id: None,
                    frame_id: None,
                    ts_ms: 3500,
                    x1: 0.1,
                    y1: 0.1,
                    x2: 0.8,
                    y2: 0.2,
                    text: "RECEITA BOLO CASEIRO".to_owned(),
                    confidence: Some(0.95),
                    lang: Some("pt".to_owned()),
                    model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
                    created_at: 1000,
                },
            )
            .unwrap();
            Ok(())
        })
        .unwrap();

    let req = SearchRequest {
        query: "receita bolo caseiro".to_owned(),
        mode: SearchMode::Deep,
        filters: AssetFilter::default(),
        limit: 10,
        group_into_moments: true,
    };
    let cancel = CancelToken::new();
    let out = orchestrator
        .search(&req, SearchToken(99), &cancel, &mut |_| {})
        .unwrap();
    orchestrator.flush_telemetry();

    assert!(out.search_event_id > 0);
    assert!(
        out.trace.channel_union.contains(&video_id),
        "channel union must include the video"
    );
    assert!(!out.trace.fused.is_empty(), "RRF stage must not be empty");
    assert!(
        !out.trace.rerank_input.is_empty(),
        "deep trace must record the cross-encoder input"
    );
    assert!(
        out.trace.post_rerank.contains(&video_id),
        "post-rerank stage must include the video"
    );
    assert_eq!(out.trace.final_results.first(), Some(&video_id));
    assert_eq!(
        out.moments.len(),
        2,
        "1000..3500ms should merge into one 5s window and 25000..27000ms should remain separate, got {:?}",
        out.moments
    );
    let first_window = out
        .moments
        .iter()
        .find(|m| m.start_ms.unwrap_or(i64::MAX) <= 2000)
        .expect("expected first window moment");
    assert!(first_window.end_ms.unwrap_or(0) >= 3500);
    assert!(
        first_window
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Speech { .. }))
    );
    assert!(
        first_window
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Ocr { .. }))
    );

    let (ev_count, imp_count) = index
        .with_conn(|conn| {
            let ev: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM search_events WHERE id = ?1",
                    [out.search_event_id],
                    |r| r.get(0),
                )
                .unwrap();
            let imp: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM search_impressions WHERE event_id = ?1",
                    [out.search_event_id],
                    |r| r.get(0),
                )
                .unwrap();
            Ok((ev, imp))
        })
        .unwrap();

    assert_eq!(ev_count, 1);
    assert_eq!(imp_count, 2);
}

#[test]
fn color_aspect_ratio_smart_folders_people_and_duplicates_work_end_to_end() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    let ts = days_from_civil(2025, 3, 15) * MS_PER_DAY;

    let (blue_portrait, red_landscape, smart_id, person_id) = index
        .with_conn(|conn| {
            let a1 = seed_asset(
                conn,
                "vol-c",
                "mar_vertical.jpg",
                AssetKind::Photo,
                ts,
                5,
                true,
                None,
            );
            let a2 = seed_asset(
                conn,
                "vol-c",
                "carro_horizontal.jpg",
                AssetKind::Photo,
                ts + 1000,
                4,
                false,
                None,
            );
            let a3 = seed_asset(
                conn,
                "vol-c",
                "mar_vertical_copia.jpg",
                AssetKind::Photo,
                ts + 2000,
                3,
                false,
                None,
            );

            conn.execute(
                "UPDATE assets SET dominant_color = '#1E50DC', aspect_ratio = 0.75, width = 900, height = 1200, phash = 100, content_hash = X'AABB' WHERE id = ?1",
                [a1],
            )
            .unwrap();
            conn.execute(
                "UPDATE assets SET dominant_color = '#DC2820', aspect_ratio = 1.77, width = 1920, height = 1080, phash = 999999, content_hash = X'CCDD' WHERE id = ?1",
                [a2],
            )
            .unwrap();
            conn.execute(
                "UPDATE assets SET dominant_color = '#2458D4', aspect_ratio = 0.75, width = 600, height = 800, phash = 100, content_hash = X'AABB' WHERE id = ?1",
                [a3],
            )
            .unwrap();

            let pid = PersonFaceRepo::create_person(conn, "Carlos", 1000).unwrap();
            PersonFaceRepo::insert_face(
                conn,
                &NewFace {
                    asset_id: a1,
                    scene_id: None,
                    frame_id: None,
                    ts_ms: None,
                    x1: 0.1,
                    y1: 0.1,
                    x2: 0.5,
                    y2: 0.5,
                    det_confidence: Some(0.95),
                    quality: Some(0.9),
                    blur_score: Some(250.0),
                    pose_yaw: None,
                    pose_pitch: None,
                    embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                    person_id: Some(pid),
                    cluster_id: Some(1),
                    cluster_conf: Some(0.95),
                    created_at: 1000,
                },
            )
            .unwrap();

            let sf_json = serde_json::to_string(&SearchRequest {
                query: String::new(),
                mode: SearchMode::Fast,
                filters: AssetFilter {
                    dominant_color: Some("azul".to_owned()),
                    aspect_ratio: Some(AspectRatioFilter {
                        kind: Some(AspectRatioKind::Portrait),
                        ..Default::default()
                    }),
                    favorite_only: true,
                    ..Default::default()
                },
                limit: 50,
                group_into_moments: true,
            })
            .unwrap();
            let sf_id =
                TagAlbumRepo::create_smart_folder(conn, "Favoritas Azuis Verticais", &sf_json, 1000)
                    .unwrap();

            Ok((a1, a2, sf_id, pid))
        })
        .unwrap();

    // 1. PT-BR parser extracts dominant_color and aspect_ratio cleanly
    let planner = DeterministicQueryPlanner::new();
    let plan = planner.parse_detailed(
        "fotos cor:azul formato:verticais",
        &PlannerContext::default(),
    );
    assert_eq!(plan.plan.filters.dominant_color.as_deref(), Some("azul"));
    assert_eq!(
        plan.plan.filters.aspect_ratio.as_ref().and_then(|a| a.kind),
        Some(AspectRatioKind::Portrait)
    );
    assert!(plan.plan.semantic_text.is_none());

    // 2. Search using parsed color + aspect filter hits only the blue portrait assets
    let blue_hits = orchestrator
        .search_sync(&SearchRequest {
            query: "fotos cor:azul formato:vertical".to_owned(),
            ..Default::default()
        })
        .unwrap();
    let blue_ids: Vec<AssetId> = blue_hits.iter().map(|m| m.asset).collect();
    assert!(blue_ids.contains(&blue_portrait));
    assert!(!blue_ids.contains(&red_landscape));

    // 3. Smart folder evaluation runs saved query_json
    let cancel = CancelToken::new();
    let sf_out = orchestrator
        .eval_smart_folder(smart_id, SearchToken(77), &cancel, &mut |_| {})
        .unwrap();
    assert_eq!(sf_out.moments.len(), 1);
    assert_eq!(sf_out.moments[0].asset, blue_portrait);

    // 4. People summary listing
    let people = orchestrator.list_people(false).unwrap();
    assert_eq!(people.len(), 1);
    assert_eq!(people[0].id, person_id);
    assert_eq!(people[0].face_count, 1);
    assert_eq!(people[0].asset_count, 1);

    // 5. Duplicate group listing
    let dups = orchestrator
        .list_duplicate_groups(&DuplicateOptions::default())
        .unwrap();
    assert_eq!(dups.len(), 1);
    assert_eq!(dups[0].match_kind, DuplicateMatchKind::ExactHash);
    assert_eq!(dups[0].recommended_keep_id, blue_portrait);
}

#[test]
fn descriptive_words_preserved_without_filter_stripping_and_zero_censorship() {
    let mut tags = HashMap::new();
    tags.insert("paisagem".to_owned(), 101);
    tags.insert("sensual".to_owned(), 102);

    let mut people = HashMap::new();
    people.insert("Carlos".to_owned(), 201);

    let planner = DeterministicQueryPlanner::with_catalog_maps(people, HashMap::new(), tags);
    let ctx = PlannerContext::default();

    // 1. "linda paisagem" must NOT be stripped into aspect ratio landscape or tag 101
    let p1 = planner.parse_detailed("linda paisagem na praia", &ctx);
    assert!(p1.plan.filters.aspect_ratio.is_none());
    assert!(p1.plan.filters.tags.is_empty());
    let sem1 = p1.plan.semantic_text.expect("semantic_text should exist");
    assert!(
        sem1.contains("paisagem"),
        "paisagem must remain in semantic text: {sem1}"
    );
    assert!(
        sem1.contains("praia"),
        "praia must remain in semantic text: {sem1}"
    );

    // 2. Explicit "formato:paisagem" DOES set landscape aspect ratio
    let p2 = planner.parse_detailed("fotos formato:paisagem", &ctx);
    assert_eq!(
        p2.plan.filters.aspect_ratio.as_ref().and_then(|a| a.kind),
        Some(AspectRatioKind::Landscape)
    );

    // 3. Explicit "tag:paisagem" or "#paisagem" DOES set tag filter
    let p3 = planner.parse_detailed("tag:paisagem ano passado", &ctx);
    assert_eq!(p3.plan.filters.tags, vec![101]);

    // 4. Zero censorship: explicit/adult/NSFW queries are never blocked or censored
    let p4 = planner.parse_detailed("retrato sensual de lingerie na cama", &ctx);
    assert!(p4.plan.filters.aspect_ratio.is_none());
    assert!(p4.plan.filters.tags.is_empty());
    let sem4 = p4.plan.semantic_text.expect("semantic_text should exist");
    assert!(
        sem4.contains("retrato"),
        "retrato must remain in query: {sem4}"
    );
    assert!(
        sem4.contains("sensual"),
        "sensual must remain in query: {sem4}"
    );
    assert!(
        sem4.contains("lingerie"),
        "lingerie must remain in query: {sem4}"
    );

    // 5. Ambiguous filters require an explicit prefix.
    let bare_year = planner.parse_detailed("2023", &ctx);
    assert!(bare_year.plan.filters.date.is_none());
    let prefixed_year = planner.parse_detailed("ano:2023", &ctx);
    assert!(prefixed_year.plan.filters.date.is_some());

    let bare_tag = planner.parse_detailed("paisagem", &ctx);
    assert!(bare_tag.plan.filters.tags.is_empty());
    assert!(
        bare_tag
            .plan
            .semantic_text
            .as_deref()
            .is_some_and(|text| text.contains("paisagem"))
    );

    let implicit_person = planner.parse_detailed("Carlos", &ctx);
    assert_eq!(implicit_person.plan.filters.people, vec![201]);
    assert!(
        implicit_person
            .plan
            .lexical_terms
            .iter()
            .any(|term| term == "carlos")
    );

    let bare_deep = planner.parse_detailed("deep", &ctx);
    assert_eq!(bare_deep.plan.mode, SearchMode::Fast);
    let prefixed_deep = planner.parse_detailed("modo:deep", &ctx);
    assert_eq!(prefixed_deep.plan.mode, SearchMode::Deep);

    let bare_ocr = planner.parse_detailed("ocr", &ctx);
    assert!(bare_ocr.plan.filters.has_text.is_none());
    let prefixed_ocr = planner.parse_detailed("texto:ocr", &ctx);
    assert_eq!(prefixed_ocr.plan.filters.has_text, Some(true));

    let bare_vertical = planner.parse_detailed("vertical", &ctx);
    assert!(bare_vertical.plan.filters.aspect_ratio.is_none());
    let prefixed_vertical = planner.parse_detailed("formato:vertical", &ctx);
    assert!(prefixed_vertical.plan.filters.aspect_ratio.is_some());

    // 5. "tipo:video" or "kind:photo" sets kind filter
    let p5 = planner.parse_detailed("tipo:video cachorro correndo", &ctx);
    assert_eq!(
        p5.plan.filters.kinds.as_deref(),
        Some([AssetKind::Video].as_slice())
    );
    let sem5 = p5.plan.semantic_text.expect("semantic_text should exist");
    assert!(
        sem5.contains("cachorro"),
        "cachorro must remain in query: {sem5}"
    );
}

/// F3.6: OCR-only and transcript-only queries reach the fused result through their own channels.
#[test]
fn ocr_and_transcript_only_queries_reach_the_result_through_their_channels() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let ts = days_from_civil(2024, 5, 1) * MS_PER_DAY;
    let (photo, video) = index
        .with_conn(|conn| {
            let photo = seed_asset(
                conn,
                "vol-o",
                "quadro_sem_texto.jpg",
                AssetKind::Photo,
                ts,
                0,
                false,
                None,
            );
            SearchRepo::insert_ocr_block(
                conn,
                &NewOcrBlock {
                    asset_id: photo,
                    scene_id: None,
                    frame_id: None,
                    ts_ms: 0,
                    x1: 0.0,
                    y1: 0.0,
                    x2: 0.8,
                    y2: 0.2,
                    text: "MUSEU IMPERIAL".to_owned(),
                    confidence: Some(0.92),
                    lang: Some("pt".to_owned()),
                    model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
                    created_at: 1000,
                },
            )
            .unwrap();

            let video = seed_asset(
                conn,
                "vol-o",
                "clipe_sem_fala.mp4",
                AssetKind::Video,
                ts + 1000,
                0,
                false,
                Some(30_000),
            );
            SearchRepo::insert_transcript_segment(
                conn,
                &NewTranscriptSegment {
                    asset_id: video,
                    scene_id: None,
                    start_ms: 1000,
                    end_ms: 2000,
                    text: "conversamos sobre astronomia".to_owned(),
                    lang: Some("pt".to_owned()),
                    speaker_label: None,
                    avg_logprob: Some(-0.2),
                    no_speech_prob: Some(0.05),
                    model_id: model_ids::ASR_PARAKEET_V3.to_string(),
                    created_at: 1000,
                    words: Vec::new(),
                },
            )
            .unwrap();
            Ok((photo, video))
        })
        .unwrap();

    let ocr_out = orchestrator
        .search_sync(&SearchRequest {
            query: "imperial".to_owned(),
            ..SearchRequest::default()
        })
        .unwrap();
    assert_eq!(ocr_out.len(), 1, "only the OCR photo matches: {ocr_out:?}");
    assert_eq!(ocr_out[0].asset, photo);
    assert!(
        ocr_out[0]
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Ocr { text, .. } if text.contains("IMPERIAL"))),
        "OCR evidence must be attached: {:?}",
        ocr_out[0].evidence
    );
    assert!(
        ocr_out[0]
            .evidence
            .iter()
            .all(|e| !matches!(e, Evidence::Speech { .. })),
        "the OCR query must not borrow the speech channel"
    );

    let speech_out = orchestrator
        .search_sync(&SearchRequest {
            query: "astronomia".to_owned(),
            ..SearchRequest::default()
        })
        .unwrap();
    assert_eq!(
        speech_out.len(),
        1,
        "only the transcript video matches: {speech_out:?}"
    );
    assert_eq!(speech_out[0].asset, video);
    assert!(
        speech_out[0]
            .evidence
            .iter()
            .any(|e| matches!(e, Evidence::Speech { text, .. } if text.contains("astronomia"))),
        "speech evidence must be attached: {:?}",
        speech_out[0].evidence
    );
    assert!(
        speech_out[0]
            .evidence
            .iter()
            .all(|e| !matches!(e, Evidence::Ocr { .. })),
        "the speech query must not borrow the OCR channel"
    );
}

/// Reranker test double that records every document the orchestrator sends to the cross-encoder.
struct CapturingReranker {
    docs: Arc<Mutex<Vec<String>>>,
}

impl Reranker for CapturingReranker {
    fn model_id(&self) -> ModelId {
        ModelId("test-capturing-reranker")
    }

    fn rerank(
        &self,
        _query: &str,
        docs: &[&str],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>, UvError> {
        self.docs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(docs.iter().map(|doc| (*doc).to_owned()));
        Ok(docs
            .iter()
            .enumerate()
            .take(top_k)
            .map(|(idx, _)| (idx, 0.5))
            .collect())
    }
}

/// F3.6: the cross-encoder only receives candidates that carry textual evidence.
#[test]
fn reranker_only_receives_candidates_with_textual_evidence() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let captured = Arc::new(Mutex::new(Vec::new()));
    let reranker = Arc::new(CapturingReranker {
        docs: Arc::clone(&captured),
    });
    let orchestrator =
        SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), Some(reranker));

    let ts = days_from_civil(2024, 6, 1) * MS_PER_DAY;
    let (visual_only, textual) = index
        .with_conn(|conn| {
            let visual_only = seed_asset(
                conn,
                "vol-r",
                "visual_sem_texto.jpg",
                AssetKind::Photo,
                ts,
                0,
                false,
                None,
            );
            let textual = seed_asset(
                conn,
                "vol-r",
                "com_legenda.jpg",
                AssetKind::Photo,
                ts + 1000,
                0,
                false,
                None,
            );
            AssetRepo::set_ai_caption(conn, textual, Some("praia dourada ao amanhecer")).unwrap();
            Ok((visual_only, textual))
        })
        .unwrap();

    // Both assets have a visual vector, so the visual channel returns both.
    upsert_visual_vec(&index, &embedder, visual_only, None, None, "praia dourada");
    upsert_visual_vec(&index, &embedder, textual, None, None, "praia dourada");

    let out = orchestrator
        .search(
            &SearchRequest {
                query: "praia dourada".to_owned(),
                mode: SearchMode::Deep,
                ..SearchRequest::default()
            },
            SearchToken(7),
            &CancelToken::new(),
            &mut |_| {},
        )
        .unwrap();

    assert!(
        out.moments.iter().any(|m| m.asset == visual_only),
        "the purely visual candidate must still be fused into the result"
    );
    assert!(
        out.moments.iter().any(|m| m.asset == textual),
        "the caption candidate must be in the result"
    );

    let docs = captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(docs.len(), 1, "only one candidate has text: {docs:?}");
    assert!(
        docs[0].contains("com_legenda.jpg"),
        "the textual candidate must be reranked: {docs:?}"
    );
    assert!(
        docs.iter().all(|doc| !doc.contains("visual_sem_texto.jpg")),
        "a purely visual candidate must never reach the cross-encoder: {docs:?}"
    );
    assert_eq!(out.channels.reranked, 1);
}

/// F3.6: the face channel reports the stored detector confidence and never invents one.
#[test]
fn face_channel_reports_real_confidence() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let ts = days_from_civil(2024, 7, 1) * MS_PER_DAY;
    let (confident, unknown, ana) = index
        .with_conn(|conn| {
            let ana = PersonFaceRepo::create_person(conn, "Ana", 1000).unwrap();
            let confident = seed_asset(
                conn,
                "vol-f",
                "rosto_confiante.jpg",
                AssetKind::Photo,
                ts,
                0,
                false,
                None,
            );
            let unknown = seed_asset(
                conn,
                "vol-f",
                "rosto_sem_confianca.jpg",
                AssetKind::Photo,
                ts + 1000,
                0,
                false,
                None,
            );
            for (asset, det_confidence) in [(confident, Some(0.83)), (unknown, None)] {
                PersonFaceRepo::insert_face(
                    conn,
                    &NewFace {
                        asset_id: asset,
                        scene_id: None,
                        frame_id: None,
                        ts_ms: None,
                        x1: 0.1,
                        y1: 0.1,
                        x2: 0.4,
                        y2: 0.5,
                        det_confidence,
                        quality: Some(0.9),
                        blur_score: None,
                        pose_yaw: None,
                        pose_pitch: None,
                        embedding_model: model_ids::FACE_ARCFACE_R100.to_string(),
                        person_id: Some(ana),
                        cluster_id: None,
                        cluster_conf: None,
                        created_at: 1000,
                    },
                )
                .unwrap();
            }
            Ok((confident, unknown, ana))
        })
        .unwrap();

    let out = orchestrator
        .search(
            &SearchRequest {
                filters: AssetFilter {
                    people: vec![ana],
                    ..AssetFilter::default()
                },
                ..SearchRequest::default()
            },
            SearchToken(8),
            &CancelToken::new(),
            &mut |_| {},
        )
        .unwrap();

    assert_eq!(out.channels.face_hits, 2);
    let score_of = |asset: AssetId| {
        out.moments
            .iter()
            .find(|m| m.asset == asset)
            .and_then(|m| {
                m.evidence.iter().find_map(|e| match e {
                    Evidence::Person { score, .. } => Some(*score),
                    _ => None,
                })
            })
            .unwrap_or_else(|| panic!("missing person evidence for asset {asset}"))
    };
    assert!((score_of(confident) - 0.83).abs() < 1e-6);
    assert_eq!(
        score_of(unknown),
        0.0,
        "a face without a stored confidence must not be given a fabricated score"
    );
}

/// F3.8: the parser turns `adulto:` into `AssetFilter.adult` and the orchestrator applies it
/// against the persisted score. The default (no token, `adult == None`) keeps everything.
#[test]
fn adult_filter_is_opt_in_and_applies_to_persisted_scores() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    let ts = days_from_civil(2025, 6, 1) * MS_PER_DAY;

    let (adult, neutral, unscored) = index
        .with_conn(|conn| {
            let adult = seed_asset(
                conn,
                "vol-adult",
                "private/one.jpg",
                AssetKind::Photo,
                ts,
                0,
                false,
                None,
            );
            let neutral = seed_asset(
                conn,
                "vol-adult",
                "trip/two.jpg",
                AssetKind::Photo,
                ts + 1000,
                0,
                false,
                None,
            );
            let unscored = seed_asset(
                conn,
                "vol-adult",
                "trip/three.jpg",
                AssetKind::Photo,
                ts + 2000,
                0,
                false,
                None,
            );
            AssetRepo::set_adult_score(
                conn,
                adult,
                Some(0.91),
                Some("siglip2-base-224@1.1@fp16#adult-score@1.0"),
            )?;
            AssetRepo::set_adult_score(conn, neutral, Some(0.08), None)?;
            Ok((adult, neutral, unscored))
        })
        .unwrap();

    let run = |query: &str| {
        let out = orchestrator
            .search_sync(&SearchRequest {
                query: query.to_owned(),
                ..SearchRequest::default()
            })
            .expect("search");
        let mut ids: Vec<AssetId> = out.iter().map(|m| m.asset).collect();
        ids.sort_unstable();
        ids
    };

    let mut all = vec![adult, neutral, unscored];
    all.sort_unstable();
    // No adult constraint: `None` adds no clause, so a filter-only browse keeps every asset.
    let unfiltered = orchestrator
        .search_sync(&SearchRequest {
            filters: AssetFilter {
                min_rating: Some(0),
                ..AssetFilter::default()
            },
            ..SearchRequest::default()
        })
        .expect("filter-only browse");
    let mut unfiltered_ids: Vec<AssetId> = unfiltered.iter().map(|m| m.asset).collect();
    unfiltered_ids.sort_unstable();
    assert_eq!(unfiltered_ids, all, "no adult filter must keep every asset");
    assert_eq!(run("adulto:sim"), vec![adult]);
    let mut not_adult = vec![neutral, unscored];
    not_adult.sort_unstable();
    assert_eq!(run("adulto:não"), not_adult);
    assert_eq!(run("adult:yes"), vec![adult]);
    assert_eq!(run("adult:no"), not_adult);

    // The explicit filter also wins over a request-level default of `Some(false)`.
    let out = orchestrator
        .search_sync(&SearchRequest {
            query: "adulto:sim".to_owned(),
            filters: AssetFilter {
                adult: Some(false),
                ..AssetFilter::default()
            },
            ..SearchRequest::default()
        })
        .expect("search with explicit override");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].asset, adult);
}

/// UV2-35: a cache hit replays plan/moments/channels/trace but always creates a new search event
/// and fresh impressions.
#[test]
fn query_cache_hit_regenerates_telemetry_with_a_new_event_id() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let asset = index
        .with_conn(|conn| {
            let asset = seed_asset(
                conn,
                "vol-cache",
                "girassol.jpg",
                AssetKind::Photo,
                1000,
                0,
                false,
                None,
            );
            AssetRepo::set_note(conn, asset, Some("girassol amarelo"), 2000)?;
            Ok(asset)
        })
        .unwrap();

    let req = SearchRequest {
        query: "girassol".to_owned(),
        ..SearchRequest::default()
    };
    let cancel = CancelToken::new();

    let mut first_events = Vec::new();
    let first = orchestrator
        .search(&req, SearchToken(1), &cancel, &mut |event| {
            first_events.push(event)
        })
        .expect("first search");

    let mut hit_events = Vec::new();
    let second = orchestrator
        .search(&req, SearchToken(2), &cancel, &mut |event| {
            hit_events.push(event)
        })
        .expect("cached search");

    assert_eq!(
        orchestrator.last_query_cache_outcome(),
        Some(QueryCacheOutcome::Hit)
    );
    assert_ne!(
        first.search_event_id, second.search_event_id,
        "a cache hit must not reuse the event id"
    );
    assert_eq!(first.moments, second.moments);
    assert_eq!(first.plan, second.plan);
    assert_eq!(first.channels, second.channels);
    assert_eq!(first.trace.channel_union, second.trace.channel_union);
    assert_eq!(first.trace.fused, second.trace.fused);
    assert_eq!(first.trace.rerank_input, second.trace.rerank_input);
    assert_eq!(first.trace.post_rerank, second.trace.post_rerank);
    assert_eq!(first.trace.aggregated, second.trace.aggregated);
    assert_eq!(first.trace.final_results, second.trace.final_results);
    assert_eq!(
        second.moments.first().map(|moment| moment.asset),
        Some(asset)
    );

    assert!(matches!(
        hit_events.first(),
        Some(AppEvent::SearchStarted { .. })
    ));
    assert!(
        hit_events
            .iter()
            .any(|event| matches!(event, AppEvent::SearchPartial { .. })),
        "a cache hit must still emit SearchPartial"
    );
    assert!(matches!(
        hit_events.last(),
        Some(AppEvent::SearchFinished { .. })
    ));

    orchestrator.flush_telemetry();
    let (events, impressions, asset_impressions) = index
        .with_conn(|conn| {
            Ok((
                conn.query_row("SELECT COUNT(*) FROM search_events", [], |row| {
                    row.get::<_, i64>(0)
                })
                .map_db()?,
                conn.query_row("SELECT COUNT(*) FROM search_impressions", [], |row| {
                    row.get::<_, i64>(0)
                })
                .map_db()?,
                conn.query_row(
                    "SELECT COUNT(*) FROM search_impressions WHERE asset_id = ?1",
                    [asset],
                    |row| row.get::<_, i64>(0),
                )
                .map_db()?,
            ))
        })
        .unwrap();
    assert_eq!(events, 2, "both searches must be logged");
    assert_eq!(impressions, 2 * first.moments.len() as i64);
    assert_eq!(asset_impressions, 2);
    assert!(!first_events.is_empty());
}

/// UV2-35: publishing a new index generation invalidates every cached search.
#[test]
fn query_cache_invalidates_on_published_generation_change() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    index
        .with_conn(|conn| {
            let asset = seed_asset(
                conn,
                "vol-gen",
                "girassol.jpg",
                AssetKind::Photo,
                1000,
                0,
                false,
                None,
            );
            AssetRepo::set_note(conn, asset, Some("girassol amarelo"), 2000)
        })
        .unwrap();

    let req = SearchRequest {
        query: "girassol".to_owned(),
        ..SearchRequest::default()
    };
    orchestrator.search_sync(&req).expect("first search");
    orchestrator.search_sync(&req).expect("cached search");
    assert_eq!(orchestrator.query_cache_stats().hits, 1);

    index
        .with_conn(|conn| {
            conn.execute(
                "UPDATE index_generations SET state = 'retired' WHERE id = 1",
                [],
            )
            .map_db()?;
            conn.execute(
                "INSERT INTO index_generations (id, created_at_ms, state, asset_count, vector_count)
                 VALUES (2, 0, 'published', 0, 0)",
                [],
            )
            .map_db()?;
            conn.execute(
                "UPDATE index_state SET published_generation = 2 WHERE id = 1",
                [],
            )
            .map_db()?;
            Ok(())
        })
        .unwrap();

    orchestrator
        .search_sync(&req)
        .expect("search after publish");
    let stats = orchestrator.query_cache_stats();
    assert_eq!(stats.invalidations, 1, "{stats:?}");
    assert_eq!(
        orchestrator.last_query_cache_outcome(),
        Some(QueryCacheOutcome::Miss)
    );
}

/// UV2-35: enabling the cache must not change a single ranked result.
#[test]
fn query_cache_on_and_off_return_identical_results() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());

    index
        .with_conn(|conn| {
            for (name, note) in [
                ("girassol.jpg", "girassol amarelo"),
                ("tulipa.jpg", "tulipa vermelha"),
                ("margarida.jpg", "margarida branca"),
            ] {
                let asset = seed_asset(
                    conn,
                    "vol-equiv",
                    name,
                    AssetKind::Photo,
                    1000,
                    0,
                    false,
                    None,
                );
                AssetRepo::set_note(conn, asset, Some(note), 2000)?;
            }
            Ok(())
        })
        .unwrap();

    let cached = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    let mut uncached = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    uncached.set_query_cache_capacity(0);
    assert_eq!(uncached.query_cache_stats().capacity, 0);

    let req = SearchRequest {
        query: "girassol".to_owned(),
        filters: AssetFilter::default(),
        ..SearchRequest::default()
    };
    let cancel = CancelToken::new();

    let first = cached
        .search(&req, SearchToken(11), &cancel, &mut |_| {})
        .expect("cached miss");
    assert_eq!(
        cached.last_query_cache_outcome(),
        Some(QueryCacheOutcome::Miss)
    );
    let hit = cached
        .search(&req, SearchToken(12), &cancel, &mut |_| {})
        .expect("cached hit");
    assert_eq!(
        cached.last_query_cache_outcome(),
        Some(QueryCacheOutcome::Hit)
    );
    let reference = uncached
        .search(&req, SearchToken(13), &cancel, &mut |_| {})
        .expect("uncached search");

    let assert_same = |output: &uv_search::SearchOutput, reference: &uv_search::SearchOutput| {
        assert_eq!(output.plan, reference.plan);
        assert_eq!(output.moments, reference.moments);
        assert_eq!(output.channels, reference.channels);
        assert_eq!(output.effective_mode, reference.effective_mode);
        assert_eq!(output.trace.channel_union, reference.trace.channel_union);
        assert_eq!(output.trace.fused, reference.trace.fused);
        assert_eq!(output.trace.rerank_input, reference.trace.rerank_input);
        assert_eq!(output.trace.post_rerank, reference.trace.post_rerank);
        assert_eq!(output.trace.aggregated, reference.trace.aggregated);
        assert_eq!(output.trace.final_results, reference.trace.final_results);
    };
    assert_same(&first, &reference);
    assert_same(&hit, &reference);
}

/// Test double for UV2-38a: fails when the orchestrator calls `rerank` before it emitted a
/// `SearchPartial`, and records which thread both sides ran on.
struct PartialCheckingReranker {
    events: Arc<Mutex<Vec<AppEvent>>>,
    partial_seen: Arc<AtomicBool>,
    rerank_thread: Arc<Mutex<Option<std::thread::ThreadId>>>,
}

impl Reranker for PartialCheckingReranker {
    fn model_id(&self) -> ModelId {
        ModelId("test-partial-checking-reranker")
    }

    fn rerank(
        &self,
        _query: &str,
        docs: &[&str],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>, UvError> {
        if let Ok(mut thread) = self.rerank_thread.lock() {
            *thread = Some(std::thread::current().id());
        }
        let partial_seen = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|event| matches!(event, AppEvent::SearchPartial { .. }));
        if !partial_seen {
            return Err(UvError::Other(
                "reranker ran before SearchPartial was emitted".to_owned(),
            ));
        }
        self.partial_seen.store(true, AtomicOrdering::Relaxed);
        Ok(docs
            .iter()
            .enumerate()
            .take(top_k)
            .map(|(idx, _)| (idx, 0.5))
            .collect())
    }
}

fn seed_textual_assets(count: usize, volume: &str) -> Arc<SqliteVecIndex> {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    index
        .with_conn(|conn| {
            for idx in 0..count {
                let asset = seed_asset(
                    conn,
                    volume,
                    &format!("girassol_{idx}.jpg"),
                    AssetKind::Photo,
                    1000 + idx as i64,
                    0,
                    false,
                    None,
                );
                AssetRepo::set_note(conn, asset, Some(&format!("girassol amarelo {idx}")), 2000)?;
            }
            Ok(())
        })
        .unwrap();
    index
}

/// UV2-38a: the first partial must reach the event sink before the cross-encoder runs, on the same
/// thread that drives the search.
#[test]
fn partial_is_emitted_before_rerank() {
    let index = seed_textual_assets(3, "vol-partial-order");
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink_threads = Arc::new(Mutex::new(Vec::new()));
    let partial_seen = Arc::new(AtomicBool::new(false));
    let rerank_thread = Arc::new(Mutex::new(None));
    let reranker = Arc::new(PartialCheckingReranker {
        events: Arc::clone(&events),
        partial_seen: Arc::clone(&partial_seen),
        rerank_thread: Arc::clone(&rerank_thread),
    });
    let orchestrator =
        SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), Some(reranker));

    let out = orchestrator
        .search(
            &SearchRequest {
                query: "girassol".to_owned(),
                mode: SearchMode::Deep,
                ..SearchRequest::default()
            },
            SearchToken(38),
            &CancelToken::new(),
            &mut |event| {
                if let Ok(mut threads) = sink_threads.lock() {
                    threads.push(std::thread::current().id());
                }
                if let Ok(mut events) = events.lock() {
                    events.push(event);
                }
            },
        )
        .expect("deep search must succeed: a rerank-before-partial call returns Err");

    assert!(
        partial_seen.load(AtomicOrdering::Relaxed),
        "the reranker must have observed SearchPartial before scoring"
    );
    assert!(
        out.channels.reranked > 0,
        "the test needs the cross-encoder to actually run"
    );
    assert!(out.first_partial_ms.is_some());

    let events = events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let partial_at = events
        .iter()
        .position(|event| matches!(event, AppEvent::SearchPartial { .. }))
        .expect("SearchPartial must be emitted");
    let finished_at = events
        .iter()
        .position(|event| matches!(event, AppEvent::SearchFinished { .. }))
        .expect("SearchFinished must be emitted");
    assert!(
        partial_at < finished_at,
        "partial must precede finished: {events:?}"
    );

    let main_thread = std::thread::current().id();
    let sink_threads = sink_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        sink_threads.iter().all(|thread| *thread == main_thread),
        "events must stay on the calling thread: {sink_threads:?}"
    );
    assert_eq!(
        *rerank_thread
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        Some(main_thread),
        "the reranker must run on the same thread as the event sink"
    );
}

/// UV2-38a: the partial is bounded by the requested limit even when the fused candidate set is
/// larger and diversity is enabled.
#[test]
fn partial_has_at_most_limit_moments() {
    let index = seed_textual_assets(8, "vol-partial-limit");
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let limit = 2;
    let mut partial_items = None;
    let out = orchestrator
        .search(
            &SearchRequest {
                query: "girassol".to_owned(),
                limit,
                group_into_moments: true,
                ..SearchRequest::default()
            },
            SearchToken(39),
            &CancelToken::new(),
            &mut |event| {
                if let AppEvent::SearchPartial { items, .. } = event {
                    partial_items = Some(items);
                }
            },
        )
        .expect("search");

    let partial = partial_items.expect("SearchPartial must be emitted");
    assert!(
        !partial.is_empty(),
        "partial should carry the fused candidates"
    );
    assert!(
        partial.len() <= limit,
        "partial must respect the limit: got {} for limit {limit}",
        partial.len()
    );
    assert!(
        out.moments.len() <= limit,
        "final results must also respect the limit"
    );
}

/// UV2-38a: `first_partial_ms` is recorded for both a miss and a cache hit, and it is never larger
/// than the total `took_ms`.
#[test]
fn first_partial_ms_is_recorded_and_before_finished() {
    let index = seed_textual_assets(3, "vol-partial-timing");
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    let req = SearchRequest {
        query: "girassol".to_owned(),
        ..SearchRequest::default()
    };
    let cancel = CancelToken::new();

    for (token, expected_outcome) in [(40, QueryCacheOutcome::Miss), (41, QueryCacheOutcome::Hit)] {
        let mut events = Vec::new();
        let out = orchestrator
            .search(&req, SearchToken(token), &cancel, &mut |event| {
                events.push(event)
            })
            .expect("search");
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(expected_outcome)
        );

        let first_partial_ms = out
            .first_partial_ms
            .unwrap_or_else(|| panic!("first_partial_ms missing for {expected_outcome:?}"));
        assert!(
            first_partial_ms <= out.took_ms,
            "first partial ({first_partial_ms}ms) must be measured before finished ({}ms)",
            out.took_ms
        );

        let partial_at = events
            .iter()
            .position(|event| matches!(event, AppEvent::SearchPartial { .. }))
            .expect("SearchPartial must be emitted");
        let finished_at = events
            .iter()
            .position(|event| matches!(event, AppEvent::SearchFinished { .. }))
            .expect("SearchFinished must be emitted");
        assert!(partial_at < finished_at);
        assert!(matches!(
            events.first(),
            Some(AppEvent::SearchStarted { .. })
        ));
        assert!(matches!(
            events.last(),
            Some(AppEvent::SearchFinished { .. })
        ));
    }
}

/// Seeds `count` photos that all share one person/face confidence.
///
/// The face channel is not truncated by the requested limit, so this gives a deterministic
/// candidate pool larger than the page size without needing dense vectors.
fn seed_face_candidates(
    count: usize,
    volume: &str,
    confidence: f64,
) -> (Arc<SqliteVecIndex>, Vec<AssetId>, i64) {
    seed_face_candidates_with_phash(count, volume, confidence, |_| None)
}

/// Same as [`seed_face_candidates`], with a per-asset `assets.phash` for diversity tests.
fn seed_face_candidates_with_phash(
    count: usize,
    volume: &str,
    confidence: f64,
    phash: impl Fn(usize) -> Option<i64>,
) -> (Arc<SqliteVecIndex>, Vec<AssetId>, i64) {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let mut ids = Vec::with_capacity(count);
    let person = index
        .with_conn(|conn| {
            let person = PersonFaceRepo::create_person(conn, "Ana", 1000).unwrap();
            for idx in 0..count {
                let asset = seed_asset_with_phash(
                    conn,
                    volume,
                    &format!("rosto_{idx:02}.jpg"),
                    AssetKind::Photo,
                    1000 + idx as i64,
                    0,
                    false,
                    None,
                    phash(idx),
                );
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
                )
                .unwrap();
                ids.push(asset);
            }
            Ok(person)
        })
        .unwrap();
    (index, ids, person)
}

fn face_only_request(person: i64, limit: usize) -> SearchRequest {
    SearchRequest {
        query: String::new(),
        mode: SearchMode::Fast,
        filters: AssetFilter {
            people: vec![person],
            ..AssetFilter::default()
        },
        limit,
        group_into_moments: true,
    }
}

/// UV2-38b: the head-first partial is the coherent head of the final page and never exceeds the
/// requested limit, even when the fused candidate set is much larger.
#[test]
fn head_first_partial_matches_final_head() {
    let count = 60;
    let limit = 5;
    let (index, expected_ids, person) = seed_face_candidates(count, "vol-head-first", 0.95);
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let mut partial_items = None;
    let out = orchestrator
        .search(
            &face_only_request(person, limit),
            SearchToken(60),
            &CancelToken::new(),
            &mut |event| {
                if let AppEvent::SearchPartial { items, .. } = event {
                    partial_items = Some(items);
                }
            },
        )
        .expect("head-first search");

    let partial = partial_items.expect("SearchPartial must be emitted");
    assert!(!partial.is_empty(), "partial must paint the first page");
    assert!(
        partial.len() <= limit,
        "partial must respect the limit: got {} for limit {limit}",
        partial.len()
    );
    assert_eq!(out.moments.len(), limit);
    assert_eq!(
        partial
            .iter()
            .map(|moment| moment.asset)
            .collect::<Vec<_>>(),
        out.moments
            .iter()
            .take(partial.len())
            .map(|moment| moment.asset)
            .collect::<Vec<_>>(),
        "the partial must be the head of the final page in the same order"
    );
    assert_eq!(
        out.moments
            .iter()
            .map(|moment| moment.asset)
            .collect::<Vec<_>>(),
        expected_ids[..limit].to_vec(),
        "equal face confidences must keep the id-ascending order"
    );
}

/// UV2-38b: head-first hydration must not change the final result, its scores or its trace.
///
/// The reference is derived in-test from the deterministic face-only candidate pool: equal
/// confidence means the face channel ranks by `asset_id`, and RRF scores are
/// `face_weight / (k + rank + 1)` because no other channel/boost applies.
#[test]
fn head_first_does_not_change_final_results() {
    let count = 60;
    let limit = 7;
    let (index, expected_ids, person) = seed_face_candidates(count, "vol-head-reference", 0.95);
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    orchestrator.set_diversity_config(uv_index::SearchDiversityConfig {
        enabled: false,
        ..Default::default()
    });
    let mut pipeline = *orchestrator.pipeline_config();
    pipeline.personalization = false;
    orchestrator.set_pipeline_config(pipeline);

    let out = orchestrator
        .search(
            &face_only_request(person, limit),
            SearchToken(61),
            &CancelToken::new(),
            &mut |_| {},
        )
        .expect("reference search");

    let cfg = orchestrator.rrf_config();
    let expected: Vec<(AssetId, f32)> = expected_ids
        .iter()
        .take(limit)
        .enumerate()
        .map(|(rank, asset)| {
            (
                *asset,
                cfg.face_weight / (cfg.k.max(1.0) + (rank + 1) as f32),
            )
        })
        .collect();

    assert_eq!(out.moments.len(), limit);
    for (moment, (asset, score)) in out.moments.iter().zip(&expected) {
        assert_eq!(moment.asset, *asset, "order must follow RRF rank");
        assert!(
            (moment.score - score).abs() < 1e-6,
            "score for asset {} changed: {} != {}",
            moment.asset,
            moment.score,
            score
        );
    }

    assert_eq!(out.channels.face_hits, count);
    assert_eq!(out.channels.fts_hits, 0);
    assert_eq!(out.channels.reranked, 0);
    assert_eq!(out.trace.channel_union, expected_ids);
    assert_eq!(out.trace.fused, expected_ids);
    assert_eq!(out.trace.aggregated, expected_ids[..limit].to_vec());
    assert_eq!(out.trace.final_results, expected_ids[..limit].to_vec());
}

/// UV2-38b: the partial hydrates only the head (`limit`), and the final result hydrates the rest.
#[test]
fn head_first_hydrates_fewer_rows_before_partial() {
    let count = 60;
    let limit = 5;
    let (index, _ids, person) = seed_face_candidates(count, "vol-head-hydration", 0.95);
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let mut partial_len = None;
    let out = orchestrator
        .search(
            &face_only_request(person, limit),
            SearchToken(62),
            &CancelToken::new(),
            &mut |event| {
                if let AppEvent::SearchPartial { items, .. } = event {
                    partial_len = Some(items.len());
                }
            },
        )
        .expect("head-first search");

    assert_eq!(partial_len, Some(limit));
    assert!(
        out.hydration.partial_assets > 0,
        "the partial must hydrate its head"
    );
    assert!(
        out.hydration.partial_assets <= limit,
        "the partial must not hydrate more than `limit` assets: {}",
        out.hydration.partial_assets
    );
    assert_eq!(
        out.hydration.total_assets, count,
        "the final result must hydrate every fused candidate"
    );
    assert!(
        out.hydration.total_assets > out.hydration.partial_assets,
        "the tail must be hydrated after the partial: {:?}",
        out.hydration
    );
    assert_eq!(
        orchestrator.hydration_rows_loaded(),
        out.hydration.total_assets,
        "the cumulative diagnostic must match this single miss"
    );
}

/// UV2-39: hydration issues a bounded number of batched statements per search, not one per asset.
///
/// With 1 000 face candidates and `limit = 5` the batching budget is: priors (2 chunks) + head
/// (1 chunk × 4 statements) + tail (2 chunks × 4 statements) = 14 statements, regardless of the
/// 1 000 rows hydrated.
#[test]
fn hydration_queries_are_batched_per_chunk() {
    const CHUNK: usize = 500;
    const STATEMENTS_PER_CHUNK: usize = 4;
    let count = 1_000;
    let limit = 5;
    let (index, _ids, person) = seed_face_candidates(count, "vol-hydration-queries", 0.95);
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let out = orchestrator
        .search(
            &face_only_request(person, limit),
            SearchToken(63),
            &CancelToken::new(),
            &mut |_| {},
        )
        .expect("search");

    let stats = out.hydration;
    assert_eq!(stats.total_assets, count);
    let priors = count.div_ceil(CHUNK);
    let head = limit.div_ceil(CHUNK) * STATEMENTS_PER_CHUNK;
    let tail = (count - limit).div_ceil(CHUNK) * STATEMENTS_PER_CHUNK;
    assert_eq!(
        stats.partial_queries,
        priors + head,
        "priors and head run before the partial: {stats:?}"
    );
    assert_eq!(
        stats.total_queries,
        priors + head + tail,
        "every chunk contributes one statement per hydrated table: {stats:?}"
    );
    assert!(
        stats.partial_queries <= stats.total_queries,
        "the partial phase cannot exceed the whole search: {stats:?}"
    );
    assert!(
        stats.total_queries <= 4 * STATEMENTS_PER_CHUNK,
        "batched hydration must stay in the low tens of statements: {stats:?}"
    );
    assert!(
        stats.total_queries * 50 <= stats.total_assets,
        "statements must be far fewer than hydrated rows: {stats:?}"
    );
}

/// UV2-38: per-stage timings are recorded, fit inside `took_ms`, and are zero on a cache hit.
#[test]
fn search_timings_are_recorded_and_zero_on_cache_hit() {
    let index = seed_textual_assets(3, "vol-timings");
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    let req = SearchRequest {
        query: "girassol".to_owned(),
        ..SearchRequest::default()
    };
    let cancel = CancelToken::new();

    for (token, expected_outcome) in [(64, QueryCacheOutcome::Miss), (65, QueryCacheOutcome::Hit)] {
        let out = orchestrator
            .search(&req, SearchToken(token), &cancel, &mut |_| {})
            .expect("search");
        assert_eq!(
            orchestrator.last_query_cache_outcome(),
            Some(expected_outcome)
        );

        let timings = out.timings;
        assert_eq!(
            timings.rerank_ms, 0,
            "Fast mode must not run the cross-encoder: {timings:?}"
        );
        let measured = timings.query_embed_ms
            + timings.retrieval_ms
            + timings.hydration_ms
            + timings.rerank_ms
            + timings.aggregation_ms;
        assert!(
            measured <= out.took_ms + 5,
            "stage timings ({measured}ms) must fit inside took_ms ({}ms): {timings:?}",
            out.took_ms
        );
        if expected_outcome == QueryCacheOutcome::Hit {
            assert_eq!(
                timings,
                SearchTimings::default(),
                "a cache hit replays stored results without running any stage"
            );
        }
    }
}

/// UV2-38: when the head-first partial is already the final page, the final path must reuse it
/// instead of rebuilding moments and re-running diversity; a cache hit must aggregate nothing.
///
/// The page is forced through diversity by giving several assets the same pHash, so the reuse is
/// only accepted because the final order and scores are provably identical — and the rebuilt
/// reference path below proves the reused page is byte-for-byte the same ranking.
#[test]
fn aggregation_is_not_duplicated_when_final_equals_partial() {
    let count = 24;
    let limit = count;
    let (index, expected_ids, person) =
        seed_face_candidates_with_phash(count, "vol-agg-reuse", 0.95, |idx| {
            Some(if idx % 7 == 0 {
                0
            } else {
                (idx as i64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64)
            })
        });
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    // Fast mode with no reranker, and no score-changing personalization: the final order is the
    // fused order, so the partial built over every candidate is already final.
    let mut pipeline = *orchestrator.pipeline_config();
    pipeline.personalization = false;
    orchestrator.set_pipeline_config(pipeline);
    assert!(orchestrator.diversity_config().enabled);

    let request = face_only_request(person, limit);
    let cancel = CancelToken::new();
    let mut partial_items = None;
    let builds_before = orchestrator.aggregation_builds();
    let out = orchestrator
        .search(&request, SearchToken(70), &cancel, &mut |event| {
            if let AppEvent::SearchPartial { items, .. } = event {
                partial_items = Some(items);
            }
        })
        .expect("reuse search");

    assert_eq!(
        orchestrator.aggregation_builds() - builds_before,
        1,
        "the final path must not rebuild the page the partial already produced"
    );
    let partial = partial_items.expect("SearchPartial must be emitted");
    assert_eq!(
        out.moments, partial,
        "the final page must be the partial page"
    );
    assert_eq!(out.moments.len(), count);
    let mut sorted: Vec<AssetId> = out.moments.iter().map(|moment| moment.asset).collect();
    sorted.sort_unstable();
    assert_eq!(sorted, expected_ids);
    assert_ne!(
        out.moments
            .iter()
            .map(|moment| moment.asset)
            .collect::<Vec<_>>(),
        expected_ids,
        "the shared pHashes must make diversity reorder the page for this test to be meaningful"
    );

    // Same key again: served from the query cache, aggregating nothing.
    let builds_before = orchestrator.aggregation_builds();
    let hit = orchestrator
        .search(&request, SearchToken(71), &cancel, &mut |_| {})
        .expect("cache hit");
    assert_eq!(
        orchestrator.last_query_cache_outcome(),
        Some(QueryCacheOutcome::Hit)
    );
    assert_eq!(
        orchestrator.aggregation_builds() - builds_before,
        0,
        "a cache hit must not aggregate moments"
    );
    assert_eq!(hit.timings, SearchTimings::default());
    assert_eq!(hit.moments, out.moments);

    // Reference: `limit - 1` means the head no longer covers every candidate, so the final path has
    // to rebuild. Diversity's greedy selection does not depend on the requested limit, so the
    // rebuilt page is exactly the prefix of the reused one.
    let mut reference = SearchOrchestrator::new(Arc::clone(&index), embedder, None);
    reference.set_pipeline_config(pipeline);
    reference.set_diversity_config(*orchestrator.diversity_config());
    reference.set_query_cache_capacity(0);
    let rebuilt = reference
        .search(
            &face_only_request(person, limit - 1),
            SearchToken(72),
            &cancel,
            &mut |_| {},
        )
        .expect("rebuild search");
    assert_eq!(rebuilt.moments.len(), limit - 1);
    assert_eq!(
        rebuilt.moments,
        out.moments[..limit - 1],
        "reusing the partial must not change the page, its scores or its evidence"
    );
}

/// UV2-38: `aggregation_ms` is measured and fits with the other stages inside `took_ms`.
#[test]
fn timings_include_aggregation() {
    let count = 1_500;
    let limit = 500;
    let (index, _expected_ids, person) =
        seed_face_candidates_with_phash(count, "vol-agg-timings", 0.95, |idx| {
            Some((idx as i64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64))
        });
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let mut orchestrator = SearchOrchestrator::new(index, embedder, None);
    orchestrator.set_query_cache_capacity(0);

    let out = orchestrator
        .search(
            &face_only_request(person, limit),
            SearchToken(73),
            &CancelToken::new(),
            &mut |_| {},
        )
        .expect("search");

    assert_eq!(out.moments.len(), limit);
    assert_eq!(out.trace.final_results.len(), limit);
    assert_eq!(
        out.moments
            .iter()
            .map(|moment| moment.asset)
            .collect::<Vec<_>>(),
        out.trace.final_results
    );
    let timings = out.timings;
    assert!(
        timings.aggregation_ms > 0,
        "a search with results must report non-zero aggregation time: {timings:?}"
    );
    let measured = timings.query_embed_ms
        + timings.retrieval_ms
        + timings.hydration_ms
        + timings.rerank_ms
        + timings.aggregation_ms;
    assert!(
        measured <= out.took_ms + 5,
        "stage timings ({measured}ms) must fit inside took_ms ({}ms): {timings:?}",
        out.took_ms
    );
}
