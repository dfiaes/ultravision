//! UV2-107: channel masks must remove hits, not merely set their RRF weight to zero.

use std::sync::Arc;

use uv_core::{
    AssetFilter, AssetId, AssetKind, CancelToken, RefKind, SearchMode, SearchRequest, SearchToken,
    Space, TextRole, VectorItem, model_ids,
};
use uv_db::{
    AssetRepo, AssetStatus, CapturedSrc, NewAsset, NewOcrBlock, SearchRepo, VolumeRecord,
    VolumeRepo,
};
use uv_index::SqliteVecIndex;
use uv_ml::EmbeddingGemma2Embedder;
use uv_search::{SearchChannels, SearchOrchestrator, SearchPipelineConfig};

fn seed_asset(
    conn: &rusqlite::Connection,
    file_name: &str,
    kind: AssetKind,
    favorite: bool,
) -> AssetId {
    let volume_id = "vol-ablation";
    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: volume_id.to_owned(),
            label: "Ablation".to_owned(),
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
            volume_id: volume_id.to_owned(),
            rel_path: file_name.to_owned(),
            file_name: file_name.to_owned(),
            ext: Some(
                if kind == AssetKind::Video {
                    "mp4"
                } else {
                    "jpg"
                }
                .to_owned(),
            ),
            kind,
            mime: Some(if kind == AssetKind::Video {
                "video/mp4".to_owned()
            } else {
                "image/jpeg".to_owned()
            }),
            size_bytes: 2048,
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
            duration_ms: (kind == AssetKind::Video).then_some(20_000),
            orientation: None,
            rotation: None,
            has_audio: Some(false),
            captured_at: Some(1000),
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
            rating: 0,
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

fn search(
    orchestrator: &SearchOrchestrator,
    query: &str,
    filter: AssetFilter,
    group_into_moments: bool,
) -> Vec<AssetId> {
    let mut sink = |_| {};
    orchestrator
        .search(
            &SearchRequest {
                query: query.to_owned(),
                mode: SearchMode::Fast,
                filters: filter,
                limit: 10,
                group_into_moments,
            },
            SearchToken(1),
            &CancelToken::new(),
            &mut sink,
        )
        .unwrap()
        .moments
        .into_iter()
        .map(|moment| moment.asset)
        .collect()
}

#[test]
fn lexical_and_visual_masks_remove_real_hits_and_hybrid_keeps_the_union() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let (visual_asset, lexical_asset) = index
        .with_conn(|conn| {
            let visual_asset = seed_asset(conn, "visual.jpg", AssetKind::Photo, false);
            let lexical_asset = seed_asset(conn, "lexical.jpg", AssetKind::Photo, false);
            uv_db::AssetRepo::set_ai_caption(
                conn,
                lexical_asset,
                Some("uma girafa amarela no zoológico"),
            )?;
            Ok((visual_asset, lexical_asset))
        })
        .unwrap();

    let mat = embedder
        .embed_text_with_title("girafa", TextRole::Query, None)
        .unwrap();
    let full = mat.full_f32.to_f32_vec().unwrap();
    let item = VectorItem {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        dim: mat.search_i8.dim,
        data: mat.search_i8.data,
        ref_kind: RefKind::Photo,
        ref_id: Some(visual_asset),
        asset: visual_asset,
        scene: None,
        frame: None,
        ts_ms: None,
    };
    index
        .upsert_with_full_blobs(&[(&item, Some(full.as_slice()))])
        .unwrap();

    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    orchestrator.set_pipeline_config(SearchPipelineConfig {
        channels: SearchChannels::lexical(),
        personalization: true,
    });
    assert_eq!(
        search(&orchestrator, "girafa", AssetFilter::default(), true),
        vec![lexical_asset]
    );

    orchestrator.set_pipeline_config(SearchPipelineConfig {
        channels: SearchChannels::visual(),
        personalization: true,
    });
    assert_eq!(
        search(&orchestrator, "girafa", AssetFilter::default(), true),
        vec![visual_asset]
    );

    orchestrator.set_pipeline_config(SearchPipelineConfig {
        channels: SearchChannels::hybrid_exact(),
        personalization: true,
    });
    let hybrid = search(&orchestrator, "girafa", AssetFilter::default(), true);
    assert!(hybrid.contains(&visual_asset), "{hybrid:?}");
    assert!(hybrid.contains(&lexical_asset), "{hybrid:?}");
}

#[test]
fn filter_only_fallback_does_not_leak_into_visual_only_ablation() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let favorite = index
        .with_conn(|conn| Ok(seed_asset(conn, "favorite.jpg", AssetKind::Photo, true)))
        .unwrap();
    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    let filter = AssetFilter {
        favorite_only: true,
        ..AssetFilter::default()
    };

    orchestrator.set_pipeline_config(SearchPipelineConfig {
        channels: SearchChannels::visual(),
        personalization: true,
    });
    assert!(search(&orchestrator, "", filter.clone(), true).is_empty());

    orchestrator.set_pipeline_config(SearchPipelineConfig {
        channels: SearchChannels::lexical(),
        personalization: true,
    });
    assert_eq!(search(&orchestrator, "", filter, true), vec![favorite]);
}

#[test]
fn aggregation_switch_collapses_video_windows_without_changing_retrieval() {
    let index = Arc::new(SqliteVecIndex::in_memory().unwrap());
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let video = index
        .with_conn(|conn| {
            let asset = seed_asset(conn, "video.mp4", AssetKind::Video, false);
            for (ts, text) in [(0, "girafa primeiro"), (10_000, "girafa segundo")] {
                SearchRepo::insert_ocr_block(
                    conn,
                    &NewOcrBlock {
                        asset_id: asset,
                        scene_id: None,
                        frame_id: None,
                        ts_ms: ts,
                        x1: 0.0,
                        y1: 0.0,
                        x2: 0.5,
                        y2: 0.5,
                        text: text.to_owned(),
                        confidence: Some(0.9),
                        lang: Some("pt".to_owned()),
                        model_id: model_ids::OCR_PPOCRV6_SMALL.to_string(),
                        created_at: 1000,
                    },
                )?;
            }
            Ok(asset)
        })
        .unwrap();
    let mut orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);
    orchestrator.set_pipeline_config(SearchPipelineConfig {
        channels: SearchChannels::lexical(),
        personalization: true,
    });

    let aggregated = search(&orchestrator, "girafa", AssetFilter::default(), true);
    assert_eq!(aggregated.len(), 2, "{aggregated:?}");
    assert!(aggregated.iter().all(|asset| *asset == video));

    let collapsed = search(&orchestrator, "girafa", AssetFilter::default(), false);
    assert_eq!(collapsed, vec![video]);
}
