use std::collections::HashMap;
use uv_core::{
    AssetFilter, AssetId, AssetKind, DateRange, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM, Evidence,
    KnnQuery, ModelId, RefKind, Space, VectorIndex, VectorItem, i8_slice_to_bytes, l2_norm_f32,
    model_ids, truncate_l2_normalize_and_quantize_i8,
};
use uv_db::{
    AssetRepo, AssetStatus, CapturedSrc, NewAsset, NewOcrBlock, NewTranscriptSegment,
    NewVectorEntry, PersonFaceRepo, TagAlbumRepo, VolumeRecord, VolumeRepo,
};
use uv_index::{
    AssetMetadataHint, CandidateFeatures, ChannelHit, FeedbackKind, LinearPersonalizer, RrfChannel,
    RrfConfig, SqliteVecIndex, encode_f16_slice, f16_to_f32, f32_to_f16, fuse_rrf,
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

/// Quantized stage-1 payload (`i8[dim]`) matching `values`.
fn i8_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .map(|v| (v * 127.0).round().clamp(-127.0, 127.0) as i8 as u8)
        .collect()
}

/// Little-endian `f32` bytes, the layout the app writes to `vec_<space>.embedding`.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Inserts a raw stored vector exactly as the app does: bytes straight into
/// `vec_<space>.embedding` and no `vec_full_blobs` row, so only the SQL row-scan fallback
/// can serve it.
fn seed_stored_vector(
    conn: &rusqlite::Connection,
    space: Space,
    model: ModelId,
    asset: AssetId,
    embedding: Vec<u8>,
    dim: usize,
) -> i64 {
    uv_db::SearchRepo::insert_vector(
        conn,
        &NewVectorEntry {
            space,
            embedding,
            ref_kind: RefKind::Photo,
            ref_id: Some(asset),
            asset_id: asset,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: model.as_str().to_owned(),
            dim: i32::try_from(dim).unwrap(),
            created_at: 1000,
            full_blob_f16: None,
        },
    )
    .unwrap()
}

/// Inserts a vector the way the service does: `i8[dim]` search blob plus an `fp16` full blob.
fn seed_vector(
    conn: &rusqlite::Connection,
    space: Space,
    model: ModelId,
    asset: AssetId,
    values: &[f32],
) -> i64 {
    uv_db::SearchRepo::insert_vector(
        conn,
        &NewVectorEntry {
            space,
            embedding: i8_bytes(values),
            ref_kind: if space == Space::Face {
                RefKind::Face
            } else {
                RefKind::Photo
            },
            ref_id: Some(asset),
            asset_id: asset,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: model.as_str().to_owned(),
            dim: i32::try_from(values.len()).unwrap(),
            created_at: 1000,
            full_blob_f16: if space == Space::Face {
                None
            } else {
                Some(encode_f16_slice(values))
            },
        },
    )
    .unwrap()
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

#[test]
fn matrix_loads_contiguous_f16_rows_and_knn_orders_by_cosine() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2, a3) = index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "m1.jpg", AssetKind::Photo, 100, 0, false);
            let a2 = seed_asset(c, "v1", "m2.jpg", AssetKind::Photo, 200, 0, false);
            let a3 = seed_asset(c, "v1", "m3.jpg", AssetKind::Photo, 300, 0, false);
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a1,
                &[1.0, 0.0, 0.0, 0.0],
            );
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a2,
                &[0.6, 0.8, 0.0, 0.0],
            );
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a3,
                &[-1.0, 0.0, 0.0, 0.0],
            );
            Ok((a1, a2, a3))
        })
        .unwrap();

    let matrix = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(matrix.space, Space::Visual);
    assert_eq!(matrix.dim, 4);
    assert_eq!(matrix.rows(), 3);
    assert_eq!(matrix.asset_ids, vec![a1, a2, a3]);
    assert_eq!(matrix.row_ids.len(), 3);
    assert_eq!(matrix.model_id, model_ids::EMBED_GEMMA2_VISION.as_str());
    assert_eq!(matrix.data.len(), 12, "rows * dim fp16 elements");
    assert_eq!(matrix.row_norms.len(), 3);
    assert_eq!(matrix.skipped_rows, 0);
    assert!((matrix.row_f32(0)[0] - 1.0).abs() < 1e-3);

    let hits = index
        .knn_matrix(Space::Visual, &[1.0, 0.0, 0.0, 0.0], 3)
        .unwrap();
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].0, a1);
    assert!((hits[0].1 - 1.0).abs() < 1e-2);
    assert_eq!(hits[1].0, a2);
    assert!((hits[1].1 - 0.6).abs() < 1e-2);
    assert_eq!(hits[2].0, a3);
    assert!(hits[2].1 < -0.9);

    // The second access is a cache hit, not another SQLite load.
    let again = index.load_matrix(Space::Visual).unwrap();
    assert!(std::sync::Arc::ptr_eq(&matrix, &again));
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.loads, 1);
    assert_eq!(stats.hits, 2, "knn_matrix + second load_matrix");
    assert_eq!(stats.entries.len(), 1);
    assert_eq!(stats.entries[0].space, "visual");
    assert_eq!(stats.entries[0].rows, 3);
    assert_eq!(stats.entries[0].dim, 4);
    assert_eq!(
        index.matrix_bytes(Space::Visual).unwrap(),
        matrix.byte_size()
    );
    assert_eq!(index.matrix_bytes(Space::Audio).unwrap(), 0);
    assert_eq!(stats.resident_bytes, matrix.byte_size());

    // Matryoshka: a 2d query is scored on the first two components of the 4d rows.
    let truncated = index.knn_matrix(Space::Visual, &[1.0, 0.0], 2).unwrap();
    assert_eq!(truncated[0].0, a1);
    assert_eq!(truncated[1].0, a2);

    // Unknown spaces load as an empty matrix instead of failing.
    let empty = index.load_matrix(Space::Audio).unwrap();
    assert_eq!(empty.rows(), 0);
    assert_eq!(empty.dim, 0);
    assert!(
        index
            .knn_matrix(Space::Audio, &[1.0, 0.0], 5)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn knn_falls_back_to_row_scan_and_uses_resident_matrix() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (a1, a2) = index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "m1.jpg", AssetKind::Photo, 100, 0, false);
            let a2 = seed_asset(c, "v1", "m2.jpg", AssetKind::Photo, 200, 0, false);
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a1,
                &[1.0, 0.0, 0.0, 0.0],
            );
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a2,
                &[0.0, 1.0, 0.0, 0.0],
            );
            Ok((a1, a2))
        })
        .unwrap();

    let query = i8_bytes(&[1.0, 0.0, 0.0, 0.0]);
    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query,
        dim: 4,
        k: 2,
        filter: None,
    };

    // Nothing is resident yet: the SQL row scan answers and no matrix is loaded.
    let before = index.knn(&q).unwrap();
    assert_eq!(before.len(), 2);
    assert_eq!(before[0].vec_rowid, 1);
    assert!(before[0].distance < before[1].distance);
    assert_eq!(index.matrix_cache_stats().unwrap().loads, 0);

    // Once the matrix is resident, knn scores it in memory (one cache hit).
    let matrix = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(matrix.asset_ids, vec![a1, a2]);
    let after = index.knn(&q).unwrap();
    assert_eq!(after.len(), 2);
    assert_eq!(after[0].vec_rowid, matrix.row_ids[0]);
    assert!((after[0].distance - before[0].distance).abs() < 1e-2);
    assert_eq!(index.matrix_cache_stats().unwrap().hits, 1);

    // A query for another model must not use this matrix (single-model isolation).
    let foreign = index
        .knn(&KnnQuery {
            model: ModelId::new("embed.foreign@9.9@fp16"),
            ..q
        })
        .unwrap();
    assert!(foreign.is_empty());
    assert_eq!(
        index.matrix_cache_stats().unwrap().hits,
        1,
        "foreign model must fall back to SQL"
    );

    // Writes invalidate the cached matrix so stale vectors are never served.
    index.delete_asset(a2).unwrap();
    assert!(!index.is_matrix_cached(Space::Visual).unwrap());
    assert_eq!(index.matrix_bytes(Space::Visual).unwrap(), 0);
}

#[test]
fn matrix_cache_respects_budget_and_evicts_lru() {
    let index = SqliteVecIndex::in_memory().unwrap();
    index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "m1.jpg", AssetKind::Photo, 100, 0, false);
            let a2 = seed_asset(c, "v1", "m2.jpg", AssetKind::Photo, 200, 0, false);
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a1,
                &[1.0, 0.0, 0.0, 0.0],
            );
            seed_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a2,
                &[0.0, 1.0, 0.0, 0.0],
            );
            seed_vector(
                c,
                Space::Text,
                model_ids::EMBED_GEMMA2_TEXT,
                a1,
                &[0.0, 0.0, 1.0, 0.0],
            );
            Ok(())
        })
        .unwrap();

    let visual = index.load_matrix(Space::Visual).unwrap();
    let text = index.load_matrix(Space::Text).unwrap();
    let visual_bytes = index.matrix_bytes(Space::Visual).unwrap();
    let text_bytes = index.matrix_bytes(Space::Text).unwrap();
    assert_eq!(visual_bytes, visual.byte_size());
    assert_eq!(text_bytes, text.byte_size());
    assert_eq!(
        index.matrix_cache_stats().unwrap().resident_bytes,
        visual_bytes + text_bytes
    );

    // Shrinking the budget to a single matrix keeps the most recently used one (`text`).
    index
        .set_matrix_budget(visual_bytes.max(text_bytes))
        .unwrap();
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.evictions, 1);
    assert!(!index.is_matrix_cached(Space::Visual).unwrap());
    assert!(index.is_matrix_cached(Space::Text).unwrap());
    assert_eq!(stats.resident_bytes, text_bytes);

    // Loading `visual` again evicts the then-LRU `text`.
    let reloaded = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(reloaded.rows(), 2);
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.evictions, 2);
    assert!(!index.is_matrix_cached(Space::Text).unwrap());

    // A matrix larger than the whole budget is still usable, but never cached.
    index.set_matrix_budget(1).unwrap();
    assert_eq!(index.matrix_cache_stats().unwrap().resident_bytes, 0);
    let oversized = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(oversized.rows(), 2);
    assert!(!index.is_matrix_cached(Space::Visual).unwrap());
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.oversized_loads, 1);
    assert_eq!(stats.resident_bytes, 0);
    assert_eq!(stats.budget_bytes, 1);
    assert_eq!(
        index
            .knn_matrix(Space::Visual, &[1.0, 0.0, 0.0, 0.0], 1)
            .unwrap()
            .len(),
        1,
        "oversized matrices still answer the current query"
    );
}

#[test]
fn matrix_decodes_face_f32_rows_without_full_blobs() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let face_asset = index
        .with_conn(|c| {
            let asset = seed_asset(c, "v1", "face.jpg", AssetKind::Photo, 100, 0, false);
            let mut raw = Vec::new();
            for value in [1.0_f32, 0.0, 0.0] {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            uv_db::SearchRepo::insert_vector(
                c,
                &NewVectorEntry {
                    space: Space::Face,
                    embedding: raw,
                    ref_kind: RefKind::Face,
                    ref_id: Some(1),
                    asset_id: asset,
                    scene_id: None,
                    frame_id: None,
                    ts_ms: None,
                    model_id: model_ids::FACE_ARCFACE_R100.as_str().to_owned(),
                    dim: 3,
                    created_at: 1000,
                    full_blob_f16: None,
                },
            )
            .unwrap();
            Ok(asset)
        })
        .unwrap();

    let matrix = index.load_matrix(Space::Face).unwrap();
    assert_eq!(matrix.space, Space::Face);
    assert_eq!(matrix.dim, 3);
    assert_eq!(matrix.rows(), 1);
    assert_eq!(matrix.asset_ids, vec![face_asset]);
    assert_eq!(matrix.model_id, model_ids::FACE_ARCFACE_R100.as_str());

    let hits = index.knn_matrix(Space::Face, &[1.0, 0.0, 0.0], 1).unwrap();
    assert_eq!(hits[0].0, face_asset);
    assert!((hits[0].1 - 1.0).abs() < 1e-3);
}

/// `f32[768]` vector with `e0 = a` and `e1 = b` (zeros elsewhere): the shape the app stores
/// in `vec_visual.embedding`.
fn basis_768(a: f32, b: f32) -> Vec<f32> {
    let mut v = vec![0.0_f32; EMBEDDING_FULL_DIM];
    v[0] = a;
    v[1] = b;
    v
}

/// Three `f32[768]` rows (like the app writes) plus an `i8[768]` query: the SQL fallback must
/// decode them by size instead of comparing `blob.len()` with the i8 dimension.
#[test]
fn fallback_decodes_f32_stored_vectors_for_i8_query() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let dim = EMBEDDING_FULL_DIM;
    index
        .with_conn(|c| {
            for (rel, values) in [
                ("f1.jpg", basis_768(1.0, 0.0)),
                ("f2.jpg", basis_768(0.6, 0.8)),
                ("f3.jpg", basis_768(0.3, 0.953_939_2)),
            ] {
                let asset = seed_asset(c, "v1", rel, AssetKind::Photo, 100, 0, false);
                seed_stored_vector(
                    c,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    asset,
                    f32_bytes(&values),
                    dim,
                );
            }
            Ok(())
        })
        .unwrap();

    let query = i8_bytes(&basis_768(1.0, 0.0));
    assert_eq!(query.len(), dim, "i8[768] query, like `embed_query`");

    let hits = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query,
            dim,
            k: 3,
            filter: None,
        })
        .unwrap();

    assert_eq!(hits.len(), 3, "f32 rows must be decoded, not dropped");
    assert_eq!(
        hits.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        vec![1, 2, 3],
        "cosine order: 1.0 > 0.6 > 0.3"
    );
    let similarities: Vec<f32> = hits.iter().map(|n| 1.0 - n.distance).collect();
    assert!(
        similarities.iter().all(|s| *s > 0.0),
        "similarities must be positive: {similarities:?}"
    );
    assert!((similarities[0] - 1.0).abs() < 1e-3);
    assert!((similarities[1] - 0.6).abs() < 1e-3);
    assert!((similarities[2] - 0.3).abs() < 1e-3);

    // The fallback answered from SQLite and must not have materialized a matrix.
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.loads, 0);
    assert_eq!(index.matrix_bytes(Space::Visual).unwrap(), 0);
}

/// The same space can hold `f32`, `f16` and `i8` rows; all of them must be comparable.
#[test]
fn fallback_compares_mixed_f32_f16_and_i8_rows() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let dim = EMBEDDING_FULL_DIM;
    index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "m1.jpg", AssetKind::Photo, 100, 0, false);
            let a2 = seed_asset(c, "v1", "m2.jpg", AssetKind::Photo, 200, 0, false);
            let a3 = seed_asset(c, "v1", "m3.jpg", AssetKind::Photo, 300, 0, false);
            let v1 = basis_768(1.0, 0.0);
            let v2 = basis_768(0.6, 0.8);
            let v3 = basis_768(0.3, 0.953_939_2);
            seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a1,
                f32_bytes(&v1),
                dim,
            );
            seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a2,
                encode_f16_slice(&v2),
                dim,
            );
            seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a3,
                i8_bytes(&v3),
                dim,
            );
            Ok(())
        })
        .unwrap();

    let query = i8_bytes(&basis_768(1.0, 0.0));
    let hits = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query,
            dim,
            k: 3,
            filter: None,
        })
        .unwrap();

    assert_eq!(hits.len(), 3, "f32 + f16 + i8 rows must all be scored");
    assert_eq!(
        hits.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    let similarities: Vec<f32> = hits.iter().map(|n| 1.0 - n.distance).collect();
    assert!((similarities[0] - 1.0).abs() < 1e-3, "f32 row");
    assert!((similarities[1] - 0.6).abs() < 1e-3, "f16 row");
    assert!((similarities[2] - 0.3).abs() < 1e-2, "i8 row");
}

/// A resident matrix keeps answering the query; `matrix_bytes`/cache counters do not move.
#[test]
fn fallback_decode_keeps_matrix_fast_path_and_cache_untouched() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let dim = EMBEDDING_FULL_DIM;
    index
        .with_conn(|c| {
            for (rel, values) in [
                ("c1.jpg", basis_768(1.0, 0.0)),
                ("c2.jpg", basis_768(0.6, 0.8)),
                ("c3.jpg", basis_768(0.3, 0.953_939_2)),
            ] {
                let asset = seed_asset(c, "v1", rel, AssetKind::Photo, 100, 0, false);
                seed_stored_vector(
                    c,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    asset,
                    f32_bytes(&values),
                    dim,
                );
            }
            Ok(())
        })
        .unwrap();

    let query = i8_bytes(&basis_768(1.0, 0.0));
    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query,
        dim,
        k: 3,
        filter: None,
    };

    let from_rows = index.knn(&q).unwrap();
    assert_eq!(from_rows.len(), 3);
    assert_eq!(index.matrix_cache_stats().unwrap().loads, 0);

    let matrix = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(matrix.dim, dim);
    assert_eq!(matrix.rows(), 3);
    let bytes = index.matrix_bytes(Space::Visual).unwrap();
    assert_eq!(bytes, matrix.byte_size());

    let from_matrix = index.knn(&q).unwrap();
    assert_eq!(
        from_matrix.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        from_rows.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        "matrix and row scan must agree on the order"
    );
    for (matrix_hit, row_hit) in from_matrix.iter().zip(&from_rows) {
        assert!((matrix_hit.distance - row_hit.distance).abs() < 1e-2);
    }

    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.loads, 1, "knn reused the resident matrix");
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.entries.len(), 1);
    assert_eq!(index.matrix_bytes(Space::Visual).unwrap(), bytes);
}

/// `f32[768]` row with `e0 = a`, `e1 = b` and `e300 = tail`: the shape the app stores.
fn matryoshka_row(a: f32, b: f32, tail: f32) -> Vec<f32> {
    let mut v = vec![0.0_f32; EMBEDDING_FULL_DIM];
    v[0] = a;
    v[1] = b;
    v[300] = tail;
    v
}

/// The app writes `vec_visual.embedding` as `f32[768]` while `embed_query` produces `i8[256]`.
/// The SQL fallback must select those rows (`m.dim >= q.dim`), decode them at their own
/// dimension, truncate to `q.dim` and score the re-normalized cosine — the same Matryoshka
/// result the resident `fp16` matrix produces.
#[test]
fn fallback_applies_matryoshka_to_a_256d_query_over_768d_rows() {
    let index = SqliteVecIndex::in_memory().unwrap();
    index
        .with_conn(|c| {
            // Signal in 256..768 must be invisible to a 256d query: only `e0`/`e1` matter.
            for (rel, values) in [
                ("mat-a.jpg", matryoshka_row(1.0, 0.0, 0.0)),
                ("mat-b.jpg", matryoshka_row(0.6, 0.8, 1.0)),
                ("mat-c.jpg", matryoshka_row(0.3, 0.953_939_2, -1.0)),
            ] {
                let asset = seed_asset(c, "v1", rel, AssetKind::Photo, 100, 0, false);
                seed_stored_vector(
                    c,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    asset,
                    f32_bytes(&values),
                    EMBEDDING_FULL_DIM,
                );
            }
            Ok(())
        })
        .unwrap();

    // 768d query text embedding, truncated/quantized exactly like `embed_query` does.
    let query_768 = matryoshka_row(1.0, 0.0, 1.0);
    let (query_256_i8, _) = truncate_l2_normalize_and_quantize_i8(&query_768, EMBEDDING_SEARCH_DIM);
    let query = i8_slice_to_bytes(&query_256_i8);
    assert_eq!(query.len(), EMBEDDING_SEARCH_DIM);

    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query,
        dim: EMBEDDING_SEARCH_DIM,
        k: 3,
        filter: None,
    };

    // Nothing resident: the SQL fallback answers, and it must not materialize a matrix.
    let from_rows = index.knn(&q).unwrap();
    assert_eq!(
        from_rows.len(),
        3,
        "768d rows must be reachable from a 256d query"
    );
    assert_eq!(
        from_rows.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        vec![1, 2, 3],
        "cosine over the first 256 components: 1.0 > 0.6 > 0.3"
    );
    let row_sims: Vec<f32> = from_rows.iter().map(|n| 1.0 - n.distance).collect();
    assert!((row_sims[0] - 1.0).abs() < 1e-3);
    assert!((row_sims[1] - 0.6).abs() < 1e-3);
    assert!((row_sims[2] - 0.3).abs() < 1e-3);
    assert_eq!(index.matrix_cache_stats().unwrap().loads, 0);
    assert_eq!(index.matrix_bytes(Space::Visual).unwrap(), 0);

    // Same query against the resident `fp16[768]` matrix: same order, same cosines.
    let matrix = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(matrix.dim, EMBEDDING_FULL_DIM);
    assert_eq!(matrix.rows(), 3);
    let from_matrix = index.knn(&q).unwrap();
    assert_eq!(
        from_matrix.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        from_rows.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        "fallback and matrix must agree on the Matryoshka order"
    );
    for (matrix_hit, row_hit) in from_matrix.iter().zip(&from_rows) {
        let matrix_sim = 1.0 - matrix_hit.distance;
        let row_sim = 1.0 - row_hit.distance;
        assert!(
            (matrix_sim - row_sim).abs() < 1e-3,
            "matrix {matrix_sim} vs fallback {row_sim} (fp16 rounding only)"
        );
    }
}

/// A row smaller than the query cannot be Matryoshka-truncated and must be ignored; a row
/// larger than the query is truncated to `q.dim` and stays reachable.
#[test]
fn fallback_ignores_rows_shorter_than_the_query() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let (short_rowid, wide_rowid, full_rowid) = index
        .with_conn(|c| {
            let a_short = seed_asset(c, "v1", "short.jpg", AssetKind::Photo, 100, 0, false);
            let a_wide = seed_asset(c, "v1", "wide.jpg", AssetKind::Photo, 200, 0, false);
            let a_full = seed_asset(c, "v1", "full.jpg", AssetKind::Photo, 300, 0, false);

            let mut short = vec![0.0_f32; 128];
            short[0] = 1.0;
            let short_rowid = seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a_short,
                f32_bytes(&short),
                128,
            );

            let mut wide = vec![0.0_f32; 512];
            wide[0] = 1.0;
            let wide_rowid = seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a_wide,
                f32_bytes(&wide),
                512,
            );

            let full_rowid = seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a_full,
                f32_bytes(&matryoshka_row(0.6, 0.8, 0.0)),
                EMBEDDING_FULL_DIM,
            );
            Ok((short_rowid, wide_rowid, full_rowid))
        })
        .unwrap();

    let (query_256_i8, _) =
        truncate_l2_normalize_and_quantize_i8(&matryoshka_row(1.0, 0.0, 0.0), EMBEDDING_SEARCH_DIM);
    let query = i8_slice_to_bytes(&query_256_i8);

    let hits = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query,
            dim: EMBEDDING_SEARCH_DIM,
            k: 5,
            filter: None,
        })
        .unwrap();

    assert_eq!(
        hits.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        vec![wide_rowid, full_rowid],
        "the 128d row is smaller than the query and must be skipped"
    );
    assert!(
        hits.iter().all(|n| n.vec_rowid != short_rowid),
        "dim < q.dim must never be scored"
    );
    let sims: Vec<f32> = hits.iter().map(|n| 1.0 - n.distance).collect();
    assert!((sims[0] - 1.0).abs() < 1e-3, "512d row truncated to 256d");
    assert!((sims[1] - 0.6).abs() < 1e-3);
}

/// `m.dim >= q.dim` must not break the `AssetFilter` pushdown of the SQL fallback.
#[test]
fn fallback_matryoshka_keeps_asset_filter_pushdown() {
    let index = SqliteVecIndex::in_memory().unwrap();
    index
        .with_conn(|c| {
            let video = seed_asset(c, "v1", "clip.mp4", AssetKind::Video, 100, 5, true);
            let photo = seed_asset(c, "v1", "still.jpg", AssetKind::Photo, 200, 5, true);
            for (asset, values) in [
                (video, matryoshka_row(1.0, 0.0, 0.0)),
                (photo, matryoshka_row(1.0, 0.0, 0.0)),
            ] {
                seed_stored_vector(
                    c,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    asset,
                    f32_bytes(&values),
                    EMBEDDING_FULL_DIM,
                );
            }
            Ok(())
        })
        .unwrap();

    let (query_256_i8, _) =
        truncate_l2_normalize_and_quantize_i8(&matryoshka_row(1.0, 0.0, 0.0), EMBEDDING_SEARCH_DIM);
    let query = i8_slice_to_bytes(&query_256_i8);

    let filter = AssetFilter {
        kinds: Some(vec![AssetKind::Video]),
        min_rating: Some(4),
        favorite_only: true,
        ..Default::default()
    };

    let hits = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query,
            dim: EMBEDDING_SEARCH_DIM,
            k: 5,
            filter: Some(&filter),
        })
        .unwrap();

    assert_eq!(hits.len(), 1, "only the video row passes the filter");
    assert_eq!(hits[0].vec_rowid, 1);
    assert!(hits[0].distance < 1e-3, "identical 256d prefix");
}

/// A resident matrix answers first; the Matryoshka row scan only runs without one.
#[test]
fn matryoshka_fallback_only_runs_without_a_resident_matrix() {
    let index = SqliteVecIndex::in_memory().unwrap();
    index
        .with_conn(|c| {
            for (rel, values) in [
                ("p1.jpg", matryoshka_row(1.0, 0.0, 0.0)),
                ("p2.jpg", matryoshka_row(0.6, 0.8, 0.0)),
            ] {
                let asset = seed_asset(c, "v1", rel, AssetKind::Photo, 100, 0, false);
                seed_stored_vector(
                    c,
                    Space::Visual,
                    model_ids::EMBED_GEMMA2_VISION,
                    asset,
                    f32_bytes(&values),
                    EMBEDDING_FULL_DIM,
                );
            }
            Ok(())
        })
        .unwrap();

    let (query_256_i8, _) =
        truncate_l2_normalize_and_quantize_i8(&matryoshka_row(1.0, 0.0, 0.0), EMBEDDING_SEARCH_DIM);
    let query = i8_slice_to_bytes(&query_256_i8);
    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query,
        dim: EMBEDDING_SEARCH_DIM,
        k: 2,
        filter: None,
    };

    let from_rows = index.knn(&q).unwrap();
    assert_eq!(from_rows.len(), 2);
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.loads, 0, "no matrix was materialized");
    assert_eq!(stats.hits, 0);

    let matrix = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(matrix.dim, EMBEDDING_FULL_DIM);
    let from_matrix = index.knn(&q).unwrap();
    assert_eq!(
        from_matrix.iter().map(|n| n.vec_rowid).collect::<Vec<_>>(),
        from_rows.iter().map(|n| n.vec_rowid).collect::<Vec<_>>()
    );
    let stats = index.matrix_cache_stats().unwrap();
    assert_eq!(stats.loads, 1);
    assert_eq!(stats.hits, 1, "the resident matrix served the second query");

    // A filtered query never uses the matrix (pushdown stays in SQL), even when resident.
    let filter = AssetFilter {
        kinds: Some(vec![AssetKind::Photo]),
        ..Default::default()
    };
    let filtered = index
        .knn(&KnnQuery {
            filter: Some(&filter),
            ..q
        })
        .unwrap();
    assert_eq!(filtered.len(), 2);
    assert_eq!(
        index.matrix_cache_stats().unwrap().hits,
        1,
        "filtered queries must keep falling back to the row scan"
    );
}

/// A row whose blob length matches no known layout is skipped, never a panic or an error.
#[test]
fn fallback_skips_rows_with_incompatible_blob_len() {
    let index = SqliteVecIndex::in_memory().unwrap();
    let dim = 4;
    index
        .with_conn(|c| {
            let a1 = seed_asset(c, "v1", "ok.jpg", AssetKind::Photo, 100, 0, false);
            let a2 = seed_asset(c, "v1", "bad.jpg", AssetKind::Photo, 200, 0, false);
            seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a1,
                f32_bytes(&[1.0, 0.0, 0.0, 0.0]),
                dim,
            );
            // 3 bytes for a `dim = 4` row: not i8 (4), f16 (8) or f32 (16).
            seed_stored_vector(
                c,
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                a2,
                vec![1, 2, 3],
                dim,
            );
            Ok(())
        })
        .unwrap();

    let query = i8_bytes(&[1.0, 0.0, 0.0, 0.0]);
    let q = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query,
        dim,
        k: 5,
        filter: None,
    };

    let hits = index.knn(&q).unwrap();
    assert_eq!(hits.len(), 1, "incompatible row must be skipped");
    assert_eq!(hits[0].vec_rowid, 1);
    assert!(hits[0].distance < 1e-3);

    // The matrix path skips the same row and still answers the query.
    let matrix = index.load_matrix(Space::Visual).unwrap();
    assert_eq!(matrix.rows(), 1);
    assert_eq!(matrix.skipped_rows, 1);
    let from_matrix = index.knn(&q).unwrap();
    assert_eq!(from_matrix.len(), 1);
    assert_eq!(from_matrix[0].vec_rowid, 1);
}

fn rrf_hit(channel: RrfChannel, asset_id: AssetId, rank: usize, raw_score: f32) -> ChannelHit {
    ChannelHit {
        channel,
        asset_id,
        scene_id: None,
        ts_ms: None,
        rank,
        raw_score,
        evidence: None,
        is_rare_fts_term: false,
    }
}

/// F3.6: caption, OCR and speech start at the same default weight as the asset-field FTS.
#[test]
fn rrf_text_channels_default_to_the_fts_weight() {
    let cfg = RrfConfig::default();
    assert_eq!(cfg.caption_weight, cfg.fts_weight);
    assert_eq!(cfg.ocr_weight, cfg.fts_weight);
    assert_eq!(cfg.speech_weight, cfg.fts_weight);
    assert_eq!(cfg.weight_for(RrfChannel::Caption), cfg.fts_weight);
    assert_eq!(cfg.weight_for(RrfChannel::Ocr), cfg.fts_weight);
    assert_eq!(cfg.weight_for(RrfChannel::Speech), cfg.fts_weight);

    assert!(RrfChannel::Caption.is_lexical());
    assert!(RrfChannel::Ocr.is_lexical());
    assert!(RrfChannel::Speech.is_lexical());
    assert!(RrfChannel::FtsLexical.is_lexical());
    assert!(!RrfChannel::Visual.is_lexical());
    assert!(!RrfChannel::Face.is_lexical());
}

/// F3.6: each lexical source gets its own breakdown field and feeds `lexical_score`.
#[test]
fn rrf_breakdown_tracks_caption_ocr_and_speech() {
    let hits = vec![
        rrf_hit(RrfChannel::Caption, 1, 0, 0.90),
        rrf_hit(RrfChannel::Ocr, 1, 0, 0.80),
        rrf_hit(RrfChannel::Speech, 1, 1, 0.70),
        rrf_hit(RrfChannel::Visual, 2, 0, 0.95),
    ];
    let fused = fuse_rrf(&hits, &HashMap::new(), &RrfConfig::default());
    let textual = fused.iter().find(|c| c.asset_id == 1).unwrap();
    assert_eq!(textual.breakdown.caption_score, 0.90);
    assert_eq!(textual.breakdown.ocr_score, 0.80);
    assert_eq!(textual.breakdown.speech_score, 0.70);
    assert_eq!(textual.breakdown.fts_score, 0.0);
    assert_eq!(textual.breakdown.lexical_score(), 0.90);
    assert!(textual.breakdown.has_textual_evidence());

    let visual = fused.iter().find(|c| c.asset_id == 2).unwrap();
    assert_eq!(visual.breakdown.lexical_score(), 0.0);
    assert!(!visual.breakdown.has_textual_evidence());
}

/// F3.6: a single hit's channel weight decides the order; weights are configurable per channel.
#[test]
fn rrf_channel_weights_reorder_single_channel_hits() {
    let hits = vec![
        rrf_hit(RrfChannel::Caption, 1, 0, 0.9),
        rrf_hit(RrfChannel::Visual, 2, 0, 0.9),
    ];

    let default_order = fuse_rrf(&hits, &HashMap::new(), &RrfConfig::default());
    assert_eq!(
        default_order[0].asset_id, 1,
        "caption weight 1.15 > visual 1.0"
    );

    let cfg = RrfConfig {
        caption_weight: 0.5,
        ..RrfConfig::default()
    };
    let flipped = fuse_rrf(&hits, &HashMap::new(), &cfg);
    assert_eq!(
        flipped[0].asset_id, 2,
        "lowering caption weight flips order"
    );
}

/// F3.6: weights of channels that produced no hits never affect the fused order.
#[test]
fn rrf_absent_channels_do_not_change_order() {
    let hits = vec![
        rrf_hit(RrfChannel::Visual, 30, 0, 0.9),
        rrf_hit(RrfChannel::Visual, 10, 1, 0.8),
        rrf_hit(RrfChannel::Visual, 20, 2, 0.7),
    ];
    let baseline = fuse_rrf(&hits, &HashMap::new(), &RrfConfig::default());

    let cfg = RrfConfig {
        caption_weight: 100.0,
        ocr_weight: 100.0,
        speech_weight: 100.0,
        ..RrfConfig::default()
    };
    let with_absent_weights = fuse_rrf(&hits, &HashMap::new(), &cfg);

    let order = |fused: &[uv_index::FusedCandidate]| {
        fused
            .iter()
            .map(|c| (c.asset_id, c.rrf_score.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(order(&baseline), order(&with_absent_weights));
}

/// F3.6: repeated fusion is deterministic, including equal scores and scene-intersection ties.
#[test]
fn rrf_is_deterministic_with_stable_tie_breaks() {
    let equal_hits = vec![
        rrf_hit(RrfChannel::Caption, 9, 0, 0.8),
        rrf_hit(RrfChannel::Caption, 3, 0, 0.8),
        rrf_hit(RrfChannel::Caption, 7, 0, 0.8),
    ];

    let expected: Vec<AssetId> = vec![3, 7, 9];
    for _ in 0..20 {
        let fused = fuse_rrf(&equal_hits, &HashMap::new(), &RrfConfig::default());
        let ids: Vec<AssetId> = fused.iter().map(|c| c.asset_id).collect();
        assert_eq!(ids, expected, "equal scores must tie-break by asset id");
    }

    // Two scenes tie on channel count: the lowest `scene_id` must win every run.
    let mut scene_hits = Vec::new();
    for scene in [9, 3] {
        for channel in [RrfChannel::Visual, RrfChannel::Face] {
            let mut hit = rrf_hit(channel, 42, 0, 0.8);
            hit.scene_id = Some(scene);
            hit.ts_ms = Some(scene * 100);
            scene_hits.push(hit);
        }
    }
    for _ in 0..20 {
        let fused = fuse_rrf(&scene_hits, &HashMap::new(), &RrfConfig::default());
        assert!(fused[0].breakdown.scene_intersection);
        assert_eq!(fused[0].scene_id, Some(3));
    }
}

/// F3.6: the rare-term boost applies to every lexical channel, not only `FtsLexical`.
#[test]
fn rrf_rare_term_boost_applies_to_caption_ocr_and_speech() {
    for channel in [RrfChannel::Caption, RrfChannel::Ocr, RrfChannel::Speech] {
        let mut hit = rrf_hit(channel, 5, 0, 0.7);
        hit.is_rare_fts_term = true;
        let boosted = fuse_rrf(&[hit.clone()], &HashMap::new(), &RrfConfig::default());
        hit.is_rare_fts_term = false;
        let plain = fuse_rrf(&[hit], &HashMap::new(), &RrfConfig::default());
        let delta = boosted[0].rrf_score - plain[0].rrf_score;
        assert!(
            (delta - RrfConfig::default().rare_fts_boost).abs() < 1e-6,
            "{channel:?} rare boost delta was {delta}"
        );
    }
}
