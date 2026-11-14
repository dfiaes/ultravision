use std::collections::HashMap;
use uv_core::{
    AssetFilter, AssetId, AssetKind, DateRange, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM, Evidence,
    KnnQuery, ModelId, RefKind, Space, VectorIndex, VectorItem, i8_slice_to_bytes, l2_norm_f32,
    model_ids, truncate_l2_normalize_and_quantize_i8,
};
use uv_db::{
    AssetRepo, AssetStatus, CapturedSrc, NewAsset, NewOcrBlock, NewTranscriptSegment,
    PersonFaceRepo, TagAlbumRepo, VolumeRecord, VolumeRepo,
};
use uv_index::{
    AssetMetadataHint, CandidateFeatures, ChannelHit, FeedbackKind, LinearPersonalizer, RrfChannel,
    RrfConfig, SqliteVecIndex, f16_to_f32, f32_to_f16, fuse_rrf,
};

fn seed_asset(
    conn: &rusqlite::Connection,
    vol_id: &str,
    rel_path: &str,
    kind: AssetKind,
    captured_at: i64,
    rating: i32,
    favorite: bool,
) -> AssetId {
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

    AssetRepo::upsert(
        conn,
        &NewAsset {
            volume_id: vol_id.to_owned(),
            rel_path: rel_path.to_owned(),
            file_name: rel_path.to_owned(),
            ext: Some("jpg".to_owned()),
            kind,
            mime: Some("image/jpeg".to_owned()),
            size_bytes: 1024,
            mtime_ns: 1000,
            ctime_ns: None,
            content_hash: None,
            quick_hash: None,
            phash: None,
            dominant_color: None,
            aspect_ratio: None,
            burst_group_id: None,
            width: Some(1920),
            height: Some(1080),
            duration_ms: None,
            orientation: None,
            rotation: None,
            has_audio: Some(false),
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

fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let n = l2_norm_f32(&v);
    for x in &mut v {
        *x /= n;
    }
    v
}

#[test]
fn fp16_roundtrip_is_accurate_for_embeddings() {
    for val in [-1.0_f32, -0.5, -0.0123, 0.0, 0.0001, 0.125, 0.999, 1.0] {
        let rt = f16_to_f32(f32_to_f16(val));
        assert!(
            (rt - val).abs() < 1e-3,
            "fp16 roundtrip error too large for {val}: got {rt}"
        );
    }
}

#[test]
fn vec_map_vec_tables_and_full_blobs_stay_consistent() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2) = index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "a1.jpg", AssetKind::Photo, 100, 3, false);
            let a2 = seed_asset(c, "v1", "a2.jpg", AssetKind::Photo, 200, 5, true);
            Ok((a1, a2))
        })
        .unwrap();

    let full1 = normalized(vec![0.5; EMBEDDING_FULL_DIM]);
    let (q1, _) = truncate_l2_normalize_and_quantize_i8(&full1, EMBEDDING_SEARCH_DIM);
    let item1 = VectorItem {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        dim: EMBEDDING_SEARCH_DIM,
        data: i8_slice_to_bytes(&q1),
        ref_kind: RefKind::Photo,
        ref_id: Some(a1),
        asset: a1,
        scene: None,
        frame: None,
        ts_ms: None,
    };

    let full2 = normalized(vec![-0.5; EMBEDDING_FULL_DIM]);
    let (q2, _) = truncate_l2_normalize_and_quantize_i8(&full2, EMBEDDING_SEARCH_DIM);
    let item2 = VectorItem {
        space: Space::Text,
        model: model_ids::EMBED_GEMMA2_TEXT,
        dim: EMBEDDING_SEARCH_DIM,
        data: i8_slice_to_bytes(&q2),
        ref_kind: RefKind::OcrBlock,
        ref_id: Some(99),
        asset: a2,
        scene: None,
        frame: None,
        ts_ms: None,
    };

    let mut face_bytes = Vec::with_capacity(512 * 4);
    for _ in 0..512 {
        face_bytes.extend_from_slice(&0.05_f32.to_le_bytes());
    }
    let item_face = VectorItem {
        space: Space::Face,
        model: model_ids::FACE_ARCFACE_R100,
        dim: 512,
        data: face_bytes,
        ref_kind: RefKind::Face,
        ref_id: Some(1),
        asset: a2,
        scene: None,
        frame: None,
        ts_ms: None,
    };

    index
        .upsert_with_full_blobs(&[
            (&item1, Some(&full1)),
            (&item2, Some(&full2)),
            (&item_face, None),
        ])
        .unwrap();

    let stats = index.stats().unwrap();
    assert_eq!(stats.visual_count, 1);
    assert_eq!(stats.text_count, 1);
    assert_eq!(stats.face_count, 1);
    assert!(stats.total_bytes > 0);

    // Deleting a1 must clean vec_visual, vec_map, and vec_full_blobs for a1.
    index.delete_asset(a1).unwrap();
    let stats_after = index.stats().unwrap();
    assert_eq!(stats_after.visual_count, 0);
    assert_eq!(stats_after.text_count, 1);
    index
        .with_conn(|c| {
            let map_cnt: i64 = c
                .query_row(
                    "SELECT COUNT(*) FROM vec_map WHERE asset_id = ?1",
                    [a1],
                    |r| r.get(0),
                )
                .unwrap();
            let blob_cnt: i64 = c
                .query_row(
                    "SELECT COUNT(*) FROM vec_full_blobs WHERE asset_id = ?1",
                    [a1],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(map_cnt, 0);
            assert_eq!(blob_cnt, 0);
            Ok(())
        })
        .unwrap();

    // Verify Space::Face (f32[512]) kNN works accurately before deletion.
    let mut face_query = Vec::with_capacity(512 * 4);
    for _ in 0..512 {
        face_query.extend_from_slice(&0.05_f32.to_le_bytes());
    }
    let face_hits = index
        .knn(&KnnQuery {
            space: Space::Face,
            model: model_ids::FACE_ARCFACE_R100,
            vector: &face_query,
            dim: 512,
            k: 5,
            filter: None,
        })
        .unwrap();
    assert_eq!(face_hits.len(), 1);
    assert!(face_hits[0].distance < 1e-4);

    // Delete text space for EMBED_GEMMA2_TEXT only.
    index
        .delete_space(Space::Text, model_ids::EMBED_GEMMA2_TEXT)
        .unwrap();
    assert_eq!(index.stats().unwrap().text_count, 0);
    assert_eq!(index.stats().unwrap().face_count, 1);
}

#[test]
fn knn_strictly_isolates_model_ids() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2) = index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "a1.jpg", AssetKind::Photo, 100, 0, false);
            let a2 = seed_asset(c, "v1", "a2.jpg", AssetKind::Photo, 200, 0, false);
            Ok((a1, a2))
        })
        .unwrap();

    let target_model = model_ids::EMBED_GEMMA2_VISION;
    let foreign_model = ModelId::new("embed.foreign@9.9@fp16");

    let mut v_target = vec![0.0_f32; EMBEDDING_FULL_DIM];
    v_target[0] = 0.8;
    v_target[1] = 0.6;
    let v_target = normalized(v_target);
    let (q_target, _) = truncate_l2_normalize_and_quantize_i8(&v_target, EMBEDDING_SEARCH_DIM);

    // Exact match vector under a DIFFERENT model_id must NEVER be returned!
    let mut v_foreign = vec![0.0_f32; EMBEDDING_FULL_DIM];
    v_foreign[0] = 1.0;
    let v_foreign = normalized(v_foreign);
    let (q_foreign, _) = truncate_l2_normalize_and_quantize_i8(&v_foreign, EMBEDDING_SEARCH_DIM);

    index
        .upsert(&[
            VectorItem {
                space: Space::Visual,
                model: target_model,
                dim: EMBEDDING_SEARCH_DIM,
                data: i8_slice_to_bytes(&q_target),
                ref_kind: RefKind::Photo,
                ref_id: Some(a1),
                asset: a1,
                scene: None,
                frame: None,
                ts_ms: None,
            },
            VectorItem {
                space: Space::Visual,
                model: foreign_model,
                dim: EMBEDDING_SEARCH_DIM,
                data: i8_slice_to_bytes(&q_foreign),
                ref_kind: RefKind::Photo,
                ref_id: Some(a2),
                asset: a2,
                scene: None,
                frame: None,
                ts_ms: None,
            },
        ])
        .unwrap();

    let hits = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: target_model,
            vector: &i8_slice_to_bytes(&q_foreign),
            dim: EMBEDDING_SEARCH_DIM,
            k: 10,
            filter: None,
        })
        .unwrap();

    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].vec_rowid, 1);
}

#[test]
fn knn_applies_asset_filters_and_stage2_768d_matryoshka_rerank() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a_best, a_distractor, a_filtered_out) = index
        .with_conn(|c| {
            let a_best = seed_asset(
                c,
                "v1",
                "best.mp4",
                AssetKind::Video,
                1_700_000_000,
                5,
                true,
            );
            let a_distractor = seed_asset(
                c,
                "v1",
                "dist.mp4",
                AssetKind::Video,
                1_700_000_100,
                5,
                true,
            );
            let a_filtered_out = seed_asset(
                c,
                "v1",
                "old.jpg",
                AssetKind::Photo,
                1_500_000_000,
                1,
                false,
            );

            let ana = PersonFaceRepo::create_person(c, "Ana", 1000).unwrap();
            for aid in [a_best, a_distractor] {
                PersonFaceRepo::insert_face(
                    c,
                    &uv_db::NewFace {
                        asset_id: aid,
                        scene_id: None,
                        frame_id: None,
                        ts_ms: Some(1000),
                        x1: 0.1,
                        y1: 0.1,
                        x2: 0.3,
                        y2: 0.3,
                        det_confidence: Some(0.95),
                        quality: None,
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
                SearchRepo_seed_speech_and_ocr(c, aid);
            }
            let tag = TagAlbumRepo::create_tag(c, "surf", "manual", None, 1000).unwrap();
            TagAlbumRepo::tag_asset(c, a_best, tag, "manual", None, 1000).unwrap();
            TagAlbumRepo::tag_asset(c, a_distractor, tag, "manual", None, 1000).unwrap();
            Ok((a_best, a_distractor, a_filtered_out))
        })
        .unwrap();

    // Query 768d vector: shared weak component in 0..256, strong signal in 256..768.
    let mut query_768 = vec![0.0_f32; EMBEDDING_FULL_DIM];
    query_768[0] = 0.5;
    query_768[300] = 1.0;
    let query_768 = normalized(query_768);
    let (query_256_i8, _) = truncate_l2_normalize_and_quantize_i8(&query_768, EMBEDDING_SEARCH_DIM);

    // Distractor looks CLOSER in 0..256, but points opposite in dim 300!
    let mut distractor_768 = vec![0.0_f32; EMBEDDING_FULL_DIM];
    distractor_768[0] = 0.99;
    distractor_768[300] = -1.0;
    let distractor_768 = normalized(distractor_768);
    let (dist_256_i8, _) =
        truncate_l2_normalize_and_quantize_i8(&distractor_768, EMBEDDING_SEARCH_DIM);

    // Best match is slightly angled in 0..256, but aligns strongly in dim 300!
    let mut best_768 = vec![0.0_f32; EMBEDDING_FULL_DIM];
    best_768[0] = 0.5;
    best_768[1] = 0.25;
    best_768[300] = 1.0;
    let best_768 = normalized(best_768);
    let (best_256_i8, _) = truncate_l2_normalize_and_quantize_i8(&best_768, EMBEDDING_SEARCH_DIM);

    // Filtered out photo has exact match to query_768, but fails AssetFilter!
    let (filt_256_i8, _) = truncate_l2_normalize_and_quantize_i8(&query_768, EMBEDDING_SEARCH_DIM);

    let items = [
        (
            VectorItem {
                space: Space::Visual,
                model: model_ids::EMBED_GEMMA2_VISION,
                dim: EMBEDDING_SEARCH_DIM,
                data: i8_slice_to_bytes(&dist_256_i8),
                ref_kind: RefKind::Photo,
                ref_id: Some(a_distractor),
                asset: a_distractor,
                scene: None,
                frame: None,
                ts_ms: None,
            },
            distractor_768.as_slice(),
        ),
        (
            VectorItem {
                space: Space::Visual,
                model: model_ids::EMBED_GEMMA2_VISION,
                dim: EMBEDDING_SEARCH_DIM,
                data: i8_slice_to_bytes(&best_256_i8),
                ref_kind: RefKind::Photo,
                ref_id: Some(a_best),
                asset: a_best,
                scene: None,
                frame: None,
                ts_ms: None,
            },
            best_768.as_slice(),
        ),
        (
            VectorItem {
                space: Space::Visual,
                model: model_ids::EMBED_GEMMA2_VISION,
                dim: EMBEDDING_SEARCH_DIM,
                data: i8_slice_to_bytes(&filt_256_i8),
                ref_kind: RefKind::Photo,
                ref_id: Some(a_filtered_out),
                asset: a_filtered_out,
                scene: None,
                frame: None,
                ts_ms: None,
            },
            query_768.as_slice(),
        ),
    ];

    let rowids = index
        .upsert_with_full_blobs(&[
            (&items[0].0, Some(items[0].1)),
            (&items[1].0, Some(items[1].1)),
            (&items[2].0, Some(items[2].1)),
        ])
        .unwrap();
    let dist_rowid = rowids[0];
    let best_rowid = rowids[1];
    let filt_rowid = rowids[2];

    let filter = AssetFilter {
        kinds: Some(vec![AssetKind::Video]),
        date: Some(DateRange {
            start_ms: Some(1_600_000_000),
            end_ms: None,
        }),
        people: vec![1],
        min_rating: Some(4),
        favorite_only: true,
        has_speech: Some(true),
        has_text: Some(true),
        ..Default::default()
    };

    let q_bytes = i8_slice_to_bytes(&query_256_i8);
    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &q_bytes,
        dim: EMBEDDING_SEARCH_DIM,
        k: 5,
        filter: Some(&filter),
    };

    // Stage 1 alone (256d) would prefer dist_rowid over best_rowid;
    // Stage 2 (768d via vec_full_blobs) must rank best_rowid #1 and exclude filt_rowid!
    let reranked = index.knn_with_full_query(&q, Some(&query_768)).unwrap();
    assert_eq!(reranked.len(), 2);
    assert!(reranked.iter().all(|n| n.vec_rowid != filt_rowid));
    assert_eq!(reranked[0].vec_rowid, best_rowid);
    assert_eq!(reranked[1].vec_rowid, dist_rowid);
    assert!(reranked[0].distance < reranked[1].distance);
}

#[allow(non_snake_case)]
fn SearchRepo_seed_speech_and_ocr(conn: &rusqlite::Connection, asset_id: AssetId) {
    uv_db::SearchRepo::insert_transcript_segment(
        conn,
        &NewTranscriptSegment {
            asset_id,
            scene_id: None,
            start_ms: 0,
            end_ms: 1000,
            text: "surfando".to_owned(),
            lang: Some("pt".to_owned()),
            speaker_label: None,
            avg_logprob: None,
            no_speech_prob: None,
            model_id: model_ids::ASR_PARAKEET_V3.to_string(),
            created_at: 1000,
            words: vec![],
        },
    )
    .unwrap();
    uv_db::SearchRepo::insert_ocr_block(
        conn,
        &NewOcrBlock {
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: 500,
            x1: 0.0,
            y1: 0.0,
            x2: 0.5,
            y2: 0.5,
            text: "PRAIA".to_owned(),
            confidence: Some(0.9),
            lang: Some("pt".to_owned()),
            model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
            created_at: 1000,
        },
    )
    .unwrap();
}

#[test]
fn rrf_fuses_channels_with_scene_temporal_and_metadata_boosts() {
    // Asset 10: Visual + Face intersect on scene_id = 42 ("Ana surfando").
    // Asset 20: Visual rank 0, Face rank 0 on DIFFERENT scenes far apart (> 5s).
    let hits = vec![
        ChannelHit {
            channel: RrfChannel::Visual,
            asset_id: 20,
            scene_id: Some(1),
            ts_ms: Some(1_000),
            rank: 0,
            raw_score: 0.90,
            evidence: Some(Evidence::Visual {
                score: 0.90,
                scene: Some(1),
                ts_ms: Some(1_000),
            }),
            is_rare_fts_term: false,
        },
        ChannelHit {
            channel: RrfChannel::Face,
            asset_id: 20,
            scene_id: Some(9),
            ts_ms: Some(60_000),
            rank: 0,
            raw_score: 0.95,
            evidence: Some(Evidence::Person {
                person: 1,
                name: "Ana".to_owned(),
                score: 0.95,
            }),
            is_rare_fts_term: false,
        },
        ChannelHit {
            channel: RrfChannel::Visual,
            asset_id: 10,
            scene_id: Some(42),
            ts_ms: Some(12_000),
            rank: 1,
            raw_score: 0.88,
            evidence: Some(Evidence::Visual {
                score: 0.88,
                scene: Some(42),
                ts_ms: Some(12_000),
            }),
            is_rare_fts_term: false,
        },
        ChannelHit {
            channel: RrfChannel::Face,
            asset_id: 10,
            scene_id: Some(42),
            ts_ms: Some(12_100),
            rank: 1,
            raw_score: 0.94,
            evidence: Some(Evidence::Person {
                person: 1,
                name: "Ana".to_owned(),
                score: 0.94,
            }),
            is_rare_fts_term: false,
        },
        ChannelHit {
            channel: RrfChannel::FtsLexical,
            asset_id: 10,
            scene_id: Some(42),
            ts_ms: Some(12_200),
            rank: 0,
            raw_score: 0.99,
            evidence: None,
            is_rare_fts_term: true,
        },
    ];

    let mut meta = HashMap::new();
    meta.insert(
        10,
        AssetMetadataHint {
            favorite: true,
            rating: 5,
        },
    );

    let fused = fuse_rrf(&hits, &meta, &RrfConfig::default());
    assert_eq!(fused.len(), 2);
    assert_eq!(fused[0].asset_id, 10);
    assert!(fused[0].breakdown.scene_intersection);
    assert_eq!(fused[0].scene_id, Some(42));
    assert!(!fused[1].breakdown.scene_intersection);
    assert!(!fused[1].breakdown.temporal_intersection);

    // Verify temporal window (<= 5000ms) intersection triggers when scene_id is absent.
    let temporal_hits = vec![
        ChannelHit {
            channel: RrfChannel::Audio,
            asset_id: 77,
            scene_id: None,
            ts_ms: Some(10_000),
            rank: 0,
            raw_score: 0.8,
            evidence: None,
            is_rare_fts_term: false,
        },
        ChannelHit {
            channel: RrfChannel::Text,
            asset_id: 77,
            scene_id: None,
            ts_ms: Some(13_500),
            rank: 0,
            raw_score: 0.85,
            evidence: None,
            is_rare_fts_term: false,
        },
    ];
    let temp_fused = fuse_rrf(&temporal_hits, &HashMap::new(), &RrfConfig::default());
    assert!(temp_fused[0].breakdown.temporal_intersection);
}

#[test]
fn linear_personalizer_learns_from_feedback_and_reranks() {
    let mut personalizer = LinearPersonalizer::default();

    let feat_a = CandidateFeatures {
        visual_score: 0.80,
        text_score: 0.20,
        audio_score: 0.0,
        person_match: 0.0,
        exact_match: 0.0,
        rating: 0.4,
        favorite: 0.0,
        click_boost: 0.0,
    };
    let feat_b = CandidateFeatures {
        visual_score: 0.72,
        text_score: 0.25,
        audio_score: 0.0,
        person_match: 1.0,
        exact_match: 1.0,
        rating: 1.0,
        favorite: 1.0,
        click_boost: 0.0,
    };

    // Simulate user strongly preferring exact/person/favorite match (asset 2) and hiding asset 1.
    for _ in 0..8 {
        personalizer.record_feedback(2, &feat_b, FeedbackKind::Save);
        personalizer.record_feedback(1, &feat_a, FeedbackKind::Hide);
    }

    assert!(personalizer.asset_click_boost(2) > 0.5);
    assert!(personalizer.asset_click_boost(1) < -0.5);

    let ranked = personalizer.rerank(vec![
        ("asset_1", 1, 0.04, feat_a),
        ("asset_2", 2, 0.03, feat_b),
    ]);
    assert_eq!(ranked[0].0, "asset_2");
    assert!(ranked[0].1 > ranked[1].1);
}
