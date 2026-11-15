//! Legacy `library.json` -> `library.db` importer (F2.3, decisions D2/D14/D23).
//!
//! User data is preserved: notes/ratings/favorites, manual tags, people and the
//! identity assignment of faces. AI artifacts without provenance are never imported
//! as real data: their stage is stored as `legacy_unverified`, legacy captions/tags
//! stay out of `asset_fts`, and `F3.10` regenerates them with the new models.
//!
//! Scope notes (deliberate, documented instead of inventing data):
//! - `CatalogAsset.visual_vec_f32` is not imported: the JSON has no model provenance,
//!   so storing it as a real embedding would violate D14. The `visual_embedding`
//!   stage is recorded as `legacy_unverified` when a vector exists.
//! - Scenes, OCR blocks and transcript segments are imported (F2.14) so the evidence survives the
//!   JSON cut. They keep the stage model id when there is provenance and a documented fallback
//!   otherwise; only a `done` stage enters `ocr_fts`/`transcript_fts`, so a legacy row is stored
//!   with `legacy_unverified` provenance but stays out of search/ranking. The conversion mirrors
//!   `CatalogDbStore`: scenes use the snippet index as `seq` and `rep_ts_ms` (or `start_ms`) as
//!   `keyframe_ts_ms`; OCR keeps `bbox`/`confidence`/`lang` when the JSON has them (old JSON
//!   without a bbox defaults to the whole frame `0,0,1,1`); transcript keeps `lang` and its model
//!   id, and has no `transcript_words` (the snippet has no word timing).
//! - `locked_person` is stored both as `faces.locked_person` and as a
//!   `face_feedback(action = 'assign')` row, so the flag survives either read path.
//! - `FaceSnippet.bbox` is `[x1, y1, largura, altura]`; the importer converts it to the
//!   `faces` corner columns (`x2 = x1 + largura`, `y2 = y1 + altura`).
//! - Face embeddings are stored in `vec_face` with the legacy ArcFace model id and
//!   the `faces` stage marked `legacy_unverified`, so a later reindex can replace them.
//! - Person ids are remapped because `PersonFaceRepo::create_person` is name-keyed;
//!   the old `person_id` -> new `person_id` mapping is applied to every face.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use uv_app::service::{
    ASR_MODEL_FALLBACK, AssetStages, CatalogAsset, LibraryCatalog, OCR_MODEL_FALLBACK,
    SCENE_DETECTOR_FALLBACK, StageProvenance, StageStatus,
};
use uv_core::{FaceId, PersonId, RefKind, Space, UvError, VolumeKind, VolumeState, model_ids};
use uv_db::{
    AssetRepo, AssetStatus, DerivativeKind, DerivativeRepo, NewAsset, NewDerivative, NewFace,
    NewOcrBlock, NewScene, NewTranscriptSegment, NewVectorEntry, PersonFaceRepo, SceneRepo,
    SearchRepo, StageStatusRecord, StageStatusRepo, TagAlbumRepo, VolumeRecord, VolumeRepo,
};

use crate::cli::ImportJsonArgs;

/// Deterministic volume used for every imported catalog.
pub const IMPORT_VOLUME_ID: &str = "vol-import";

/// Message attached to every quarantined legacy artifact.
pub const LEGACY_REASON: &str =
    "artefato de IA legado sem proveniência; mantido fora do FTS/ranking até a reindexação (F3.10)";

/// Stage keys persisted in `asset_stage_status`, matching `AssetStages` field names.
const STAGE_KEYS: [&str; 7] = [
    "visual_embedding",
    "caption",
    "tags",
    "ocr",
    "faces",
    "asr",
    "scenes",
];

/// Counts produced by one import run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportJsonOut {
    pub json_path: String,
    pub library_db: String,
    pub dry_run: bool,
    pub assets_read: usize,
    pub assets_imported: usize,
    pub assets_skipped: usize,
    pub tags_manual: usize,
    pub tags_ai: usize,
    pub tags_legacy_skipped: usize,
    pub people: usize,
    pub faces_imported: usize,
    pub faces_skipped: usize,
    pub face_embeddings: usize,
    pub derivatives: usize,
    pub stages_recorded: usize,
    pub stages_legacy: usize,
    /// Scene rows written from `asset.scenes` (F2.14).
    pub scenes_imported: usize,
    /// OCR block rows written from `asset.ocr_blocks` (F2.14).
    pub ocr_blocks_imported: usize,
    /// Transcript segment rows written from `asset.transcript_segments` (F2.14).
    pub transcript_segments_imported: usize,
    pub errors: Vec<String>,
}

/// Runs the importer selected by the CLI arguments.
pub fn run_import_json(args: &ImportJsonArgs) -> Result<ImportJsonOut, UvError> {
    let json_path = resolve_catalog_path(&args.json)?;
    let catalog = load_catalog(&json_path)?;
    let db_path = resolve_db_path(&args.db);

    let mut out = ImportJsonOut {
        json_path: json_path.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        dry_run: args.dry_run,
        ..ImportJsonOut::default()
    };

    if args.dry_run {
        // A dry run executes the real importer against an in-memory database: the
        // destination file is never created and the counts mirror the actual work.
        let mut conn = uv_db::open_in_memory()?;
        let tx = conn.transaction().map_err(db_err)?;
        import_catalog(&tx, &catalog, &mut out)?;
        // Dropping `tx` discards everything; nothing is persisted.
    } else {
        let mut conn = uv_db::open_rw(&db_path)?;
        let tx = conn.transaction().map_err(db_err)?;
        import_catalog(&tx, &catalog, &mut out)?;
        tx.commit().map_err(db_err)?;
    }

    Ok(out)
}

/// Resolves `--json` to the catalog file (directory -> `<dir>/library.json`).
pub fn resolve_catalog_path(path: &Path) -> Result<PathBuf, UvError> {
    let catalog_path = if path.is_dir() {
        path.join("library.json")
    } else {
        path.to_path_buf()
    };
    if !catalog_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library.json não encontrado: {}",
            catalog_path.display()
        )));
    }
    Ok(catalog_path)
}

/// Resolves `--db` to the database file (directory -> `<dir>/library.db`).
pub fn resolve_db_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("library.db")
    } else {
        path.to_path_buf()
    }
}

/// Reads and validates a legacy catalog.
pub fn load_catalog(path: &Path) -> Result<LibraryCatalog, UvError> {
    let raw = fs::read_to_string(path)?;
    serde_json::from_str(&raw)
        .map_err(|error| UvError::InvalidInput(format!("library.json inválido: {error}")))
}

fn db_err(error: impl std::fmt::Display) -> UvError {
    UvError::Database(error.to_string())
}

fn import_catalog(
    conn: &Connection,
    catalog: &LibraryCatalog,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    let now_ms = uv_db::now_unix_ms();
    upsert_import_volume(conn, catalog)?;

    let mut people_map: HashMap<PersonId, PersonId> = HashMap::new();
    for (old_id, name) in &catalog.people {
        match PersonFaceRepo::create_person(conn, name, now_ms) {
            Ok(new_id) => {
                people_map.insert(*old_id, new_id);
                out.people += 1;
            }
            Err(err) => out.errors.push(format!("pessoa {old_id} ({name}): {err}")),
        }
    }

    out.assets_read = catalog.assets.len();
    for asset in &catalog.assets {
        match import_asset(conn, catalog, asset, &people_map, now_ms, out) {
            Ok(()) => out.assets_imported += 1,
            Err(err) => {
                out.assets_skipped += 1;
                out.errors
                    .push(format!("asset {} ({}): {err}", asset.id, asset.rel_path));
            }
        }
    }

    Ok(())
}

fn upsert_import_volume(conn: &Connection, catalog: &LibraryCatalog) -> Result<(), UvError> {
    let first_root = catalog.roots.first();
    let label = first_root
        .and_then(|root| root.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "imported".to_owned());
    let mount_path = first_root.map(|root| root.to_string_lossy().into_owned());

    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: IMPORT_VOLUME_ID.to_owned(),
            label,
            kind: VolumeKind::Fixed,
            serial: None,
            mount_path,
            fs: None,
            total_bytes: None,
            free_bytes: None,
            last_seen_at: None,
            state: VolumeState::Online,
        },
    )
}

fn import_asset(
    conn: &Connection,
    catalog: &LibraryCatalog,
    asset: &CatalogAsset,
    people_map: &HashMap<PersonId, PersonId>,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    if asset.rel_path.trim().is_empty() || asset.file_name.trim().is_empty() {
        return Err(UvError::InvalidInput(
            "rel_path/file_name vazio no catálogo".to_owned(),
        ));
    }

    let (new_asset, hash_error) = map_new_asset(asset, now_ms);
    if let Some(error) = hash_error {
        out.errors.push(format!("asset {}: {error}", asset.id));
    }
    let asset_id = AssetRepo::upsert(conn, &new_asset)?;

    let manual_tag_names = import_manual_tags(conn, catalog, asset, asset_id, now_ms, out);
    import_ai_tags(conn, asset, asset_id, &manual_tag_names, now_ms, out);
    import_caption(conn, asset, asset_id)?;
    import_derivatives(conn, asset, asset_id, now_ms, out)?;
    import_faces(conn, asset, asset_id, people_map, now_ms, out)?;
    // F2.14: scenes before OCR/transcript, matching the store's write order.
    import_scenes(conn, asset, asset_id, out)?;
    import_ocr_blocks(conn, asset, asset_id, now_ms, out)?;
    import_transcript(conn, asset, asset_id, now_ms, out)?;
    import_stages(conn, asset, asset_id, now_ms, out)?;

    Ok(())
}

fn map_new_asset(asset: &CatalogAsset, now_ms: i64) -> (NewAsset, Option<String>) {
    let mut hash_error = None;
    let content_hash = {
        let raw = asset.content_hash.trim();
        if raw.is_empty() {
            None
        } else {
            match hex::decode(raw) {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    // A corrupt hash must not cost the user's metadata: import without it.
                    hash_error = Some(format!(
                        "content_hash inválido ({err}); importando sem hash de conteúdo"
                    ));
                    None
                }
            }
        }
    };
    let ext = Path::new(&asset.file_name)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase());

    let new_asset = NewAsset {
        volume_id: IMPORT_VOLUME_ID.to_owned(),
        rel_path: asset.rel_path.clone(),
        file_name: asset.file_name.clone(),
        ext,
        kind: asset.kind,
        mime: None,
        size_bytes: i64::try_from(asset.file_size_bytes).unwrap_or(i64::MAX),
        mtime_ns: asset.modified_at_ms.saturating_mul(1_000_000),
        ctime_ns: None,
        content_hash,
        quick_hash: None,
        phash: asset.phash,
        dominant_color: asset.dominant_color.clone(),
        aspect_ratio: asset.aspect_ratio.map(f64::from),
        burst_group_id: None,
        width: asset.width.and_then(|width| i32::try_from(width).ok()),
        height: asset.height.and_then(|height| i32::try_from(height).ok()),
        duration_ms: asset.duration_ms,
        orientation: None,
        rotation: None,
        has_audio: None,
        captured_at: asset.captured_at_ms,
        captured_src: None,
        gps_lat: asset.gps_lat,
        gps_lon: asset.gps_lon,
        gps_alt: None,
        camera_make: asset.camera_make.clone(),
        camera_model: asset.camera_model.clone(),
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
        rating: asset.rating.clamp(0, 5),
        favorite: asset.favorite,
        // The catalog has no standalone user note field (`text_blob` is derived).
        note: None,
        status: AssetStatus::Ready,
        error: None,
        indexed_at: Some(now_ms),
        now_ms,
    };
    (new_asset, hash_error)
}

fn import_manual_tags(
    conn: &Connection,
    catalog: &LibraryCatalog,
    asset: &CatalogAsset,
    asset_id: i64,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> HashSet<String> {
    let mut seen: HashSet<String> = HashSet::new();
    for old_tag_id in &asset.tags {
        let Some(name) = catalog.tags.get(old_tag_id) else {
            out.errors.push(format!(
                "asset {}: tag manual {old_tag_id} não existe em catalog.tags",
                asset.id
            ));
            continue;
        };
        let normalized = name.to_lowercase();
        if !seen.insert(normalized) {
            continue;
        }
        match TagAlbumRepo::create_tag(conn, name, "manual", None, now_ms).and_then(|tag_id| {
            TagAlbumRepo::tag_asset(conn, asset_id, tag_id, "manual", Some(1.0), now_ms)
        }) {
            Ok(()) => out.tags_manual += 1,
            Err(err) => out
                .errors
                .push(format!("asset {}: tag manual '{name}': {err}", asset.id)),
        }
    }
    seen
}

fn import_ai_tags(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    manual_tag_names: &HashSet<String>,
    now_ms: i64,
    out: &mut ImportJsonOut,
) {
    let tags_stage: &StageProvenance = &asset.stages.tags;
    if tags_stage.status != StageStatus::Done {
        // Legacy/quarantined AI tags never reach `asset_tags`, so they also stay out of FTS.
        out.tags_legacy_skipped += asset.ai_tags.len();
        return;
    }

    let mut seen: HashSet<String> = HashSet::new();
    for name in &asset.ai_tags {
        let normalized = name.to_lowercase();
        // Manual tags win: an AI tag never overwrites the user's own provenance.
        if !seen.insert(normalized.clone()) || manual_tag_names.contains(&normalized) {
            continue;
        }
        match TagAlbumRepo::create_tag(conn, name, "auto", None, now_ms).and_then(|tag_id| {
            TagAlbumRepo::tag_asset_with_model(
                conn,
                asset_id,
                tag_id,
                "ai",
                None,
                tags_stage.model_id.as_deref(),
                now_ms,
            )
        }) {
            Ok(()) => out.tags_ai += 1,
            Err(err) => out
                .errors
                .push(format!("asset {}: tag de IA '{name}': {err}", asset.id)),
        }
    }
}

fn import_caption(conn: &Connection, asset: &CatalogAsset, asset_id: i64) -> Result<(), UvError> {
    let Some(caption) = asset
        .ai_caption
        .as_deref()
        .map(str::trim)
        .filter(|caption| !caption.is_empty())
    else {
        return Ok(());
    };
    if asset.stages.caption.status != StageStatus::Done {
        // Withheld on purpose: the legacy caption must not enter `asset_fts`.
        return Ok(());
    }
    AssetRepo::set_ai_caption(conn, asset_id, Some(caption))
}

fn import_derivatives(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    let thumbs: [(DerivativeKind, &Option<String>); 2] = [
        (DerivativeKind::Thumb256, &asset.thumb_256_path),
        (DerivativeKind::Thumb1024, &asset.thumb_1024_path),
    ];

    for (kind, path) in thumbs {
        let Some(rel_path) = path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
        else {
            continue;
        };
        // `derivatives` defines `UNIQUE(asset_id, kind, variant, ts_ms)`, but SQLite treats
        // NULLs as distinct, so a NULL `ts_ms` (photos) never conflicts. Delete first so the
        // import stays idempotent and the catalog path wins.
        DerivativeRepo::delete_by_kind(conn, asset_id, kind)?;
        DerivativeRepo::upsert(
            conn,
            &NewDerivative {
                asset_id,
                kind,
                variant: "default".to_owned(),
                rel_path: rel_path.to_owned(),
                width: None,
                height: None,
                ts_ms: None,
                bytes: None,
                created_at: now_ms,
            },
        )?;
        out.derivatives += 1;
    }
    Ok(())
}

fn import_faces(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    people_map: &HashMap<PersonId, PersonId>,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    if asset.face_entries.is_empty() {
        return Ok(());
    }

    let mut imported_bboxes = existing_face_bboxes(conn, asset_id)?;
    for face in &asset.face_entries {
        // `FaceSnippet.bbox` is `[x1, y1, largura, altura]`; `faces` stores corners.
        let x1 = f64::from(face.bbox[0]);
        let y1 = f64::from(face.bbox[1]);
        let x2 = x1 + f64::from(face.bbox[2]);
        let y2 = y1 + f64::from(face.bbox[3]);
        let key = bbox_key(x1, y1, x2, y2);
        if !imported_bboxes.insert(key) {
            out.faces_skipped += 1;
            continue;
        }

        let person_id = face
            .person_id
            .and_then(|old_id| people_map.get(&old_id).copied());
        if let (Some(old_person), None) = (face.person_id, person_id) {
            out.errors.push(format!(
                "asset {}: rosto {} referencia pessoa {old_person} desconhecida",
                asset.id, face.face_id
            ));
        }

        let face_model = model_ids::FACE_ARCFACE_R100.to_string();
        let new_face = NewFace {
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            x1,
            y1,
            x2,
            y2,
            det_confidence: Some(f64::from(face.confidence)),
            quality: None,
            blur_score: None,
            pose_yaw: None,
            pose_pitch: None,
            embedding_model: face_model.clone(),
            person_id,
            cluster_id: None,
            cluster_conf: None,
            created_at: now_ms,
        };
        let face_id: FaceId = PersonFaceRepo::insert_face(conn, &new_face)?;
        PersonFaceRepo::set_face_locked(conn, face_id, face.locked_person)?;

        if face.locked_person
            && let Some(person_id) = person_id
        {
            // Keep the feedback row as well: clustering and audit tooling read it.
            PersonFaceRepo::assign_face(conn, face_id, person_id, now_ms)?;
        }

        if !face.embedding.is_empty() {
            let dim = i32::try_from(face.embedding.len()).map_err(|_| {
                UvError::InvalidInput(format!(
                    "asset {}: embedding de rosto grande demais",
                    asset.id
                ))
            })?;
            SearchRepo::insert_vector(
                conn,
                &NewVectorEntry {
                    space: Space::Face,
                    embedding: f32_bytes(&face.embedding),
                    ref_kind: RefKind::Face,
                    ref_id: Some(face_id),
                    asset_id,
                    scene_id: None,
                    frame_id: None,
                    ts_ms: None,
                    model_id: face_model,
                    dim,
                    created_at: now_ms,
                    full_blob_f16: None,
                },
            )?;
            out.face_embeddings += 1;
        }

        out.faces_imported += 1;
    }

    Ok(())
}

/// Writes the asset's scenes, replacing whatever a previous run left behind (F2.14).
///
/// Mirrors `CatalogDbStore::sync_scenes`: the snippet index is the `seq`, `rep_ts_ms` (or
/// `start_ms`) is the `keyframe_ts_ms`, and `threshold`/`avg_motion`/`quality` stay NULL.
fn import_scenes(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    if asset.scenes.is_empty() {
        return Ok(());
    }
    SceneRepo::delete_for_asset(conn, asset_id)?;

    let detector = asset
        .stages
        .scenes
        .model_id
        .as_deref()
        .unwrap_or(SCENE_DETECTOR_FALLBACK)
        .to_owned();
    let scenes: Vec<NewScene> = asset
        .scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| NewScene {
            seq: i32::try_from(index).unwrap_or(i32::MAX),
            start_ms: scene.start_ms,
            end_ms: scene.end_ms,
            keyframe_ts_ms: scene.rep_ts_ms.unwrap_or(scene.start_ms),
            detector: detector.clone(),
            threshold: None,
            avg_motion: None,
            quality: None,
        })
        .collect();
    out.scenes_imported += SceneRepo::upsert_batch(conn, asset_id, &scenes)?.len();
    Ok(())
}

/// Writes the asset's OCR blocks, replacing a previous run (F2.14/F2.20).
///
/// `bbox`/`confidence`/`lang` come from the JSON when it has them; a snippet from old JSON without
/// a bbox defaults to the whole frame (`0,0,1,1`), exactly like the store. Only a `done` stage
/// enters `ocr_fts`; a legacy row is stored but quarantined from search/ranking.
fn import_ocr_blocks(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    if asset.ocr_blocks.is_empty() {
        return Ok(());
    }
    SearchRepo::delete_ocr_blocks_for_asset(conn, asset_id)?;

    let stage = &asset.stages.ocr;
    let searchable = stage.status == StageStatus::Done;
    let model_id = stage.model_id.as_deref().unwrap_or(OCR_MODEL_FALLBACK);
    for block in &asset.ocr_blocks {
        let text = block.text.trim();
        if text.is_empty() {
            continue;
        }
        let new_block = NewOcrBlock {
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: block.ts_ms,
            x1: f64::from(block.bbox[0]),
            y1: f64::from(block.bbox[1]),
            x2: f64::from(block.bbox[2]),
            y2: f64::from(block.bbox[3]),
            text: text.to_owned(),
            confidence: block.confidence.map(f64::from),
            lang: block.lang.clone(),
            model_id: model_id.to_owned(),
            created_at: now_ms,
        };
        if searchable {
            SearchRepo::insert_ocr_block(conn, &new_block)?;
        } else {
            SearchRepo::insert_ocr_block_quarantined(conn, &new_block)?;
        }
        out.ocr_blocks_imported += 1;
    }
    Ok(())
}

/// Writes the asset's transcript segments, replacing a previous run (F2.14/F2.20).
///
/// `lang` and the per-segment model id come from the JSON when present; old JSON has neither, so
/// the `asr` stage model id is used. `transcript_words` is empty (the snippet has no word timing).
/// Only a `done` stage enters `transcript_fts`; legacy segments are stored but quarantined.
fn import_transcript(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    if asset.transcript_segments.is_empty() {
        return Ok(());
    }
    SearchRepo::delete_transcript_segments_for_asset(conn, asset_id)?;

    let stage = &asset.stages.asr;
    let searchable = stage.status == StageStatus::Done;
    let stage_model = stage.model_id.as_deref().unwrap_or(ASR_MODEL_FALLBACK);
    for segment in &asset.transcript_segments {
        let text = segment.text.trim();
        if text.is_empty() {
            continue;
        }
        let new_segment = NewTranscriptSegment {
            asset_id,
            scene_id: None,
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            text: text.to_owned(),
            lang: segment.lang.clone(),
            speaker_label: None,
            avg_logprob: None,
            no_speech_prob: None,
            model_id: segment
                .model_id
                .clone()
                .unwrap_or_else(|| stage_model.to_owned()),
            created_at: now_ms,
            words: Vec::new(),
        };
        if searchable {
            SearchRepo::insert_transcript_segment(conn, &new_segment)?;
        } else {
            SearchRepo::insert_transcript_segment_quarantined(conn, &new_segment)?;
        }
        out.transcript_segments_imported += 1;
    }
    Ok(())
}

fn import_stages(
    conn: &Connection,
    asset: &CatalogAsset,
    asset_id: i64,
    now_ms: i64,
    out: &mut ImportJsonOut,
) -> Result<(), UvError> {
    for (key, provenance) in stage_entries(&asset.stages) {
        let legacy = provenance.status == StageStatus::LegacyUnverified
            || (provenance.status == StageStatus::Pending && artifact_present(asset, key));
        let record = StageStatusRecord {
            asset_id,
            stage: key.to_owned(),
            status: if legacy {
                "legacy_unverified".to_owned()
            } else {
                status_str(provenance.status).to_owned()
            },
            model_id: if legacy {
                None
            } else {
                provenance.model_id.clone()
            },
            provider: if legacy {
                None
            } else {
                provenance.provider.clone()
            },
            mode: if legacy {
                None
            } else {
                provenance.mode.clone()
            },
            error: if legacy {
                Some(
                    provenance
                        .error
                        .clone()
                        .unwrap_or_else(|| LEGACY_REASON.to_owned()),
                )
            } else {
                provenance.error.clone()
            },
            updated_at: provenance.updated_at_ms.unwrap_or(now_ms),
        };
        StageStatusRepo::upsert(conn, &record)?;
        out.stages_recorded += 1;
        if legacy {
            out.stages_legacy += 1;
        }
    }
    Ok(())
}

fn stage_entries(stages: &AssetStages) -> [(&'static str, &StageProvenance); 7] {
    [
        (STAGE_KEYS[0], &stages.visual_embedding),
        (STAGE_KEYS[1], &stages.caption),
        (STAGE_KEYS[2], &stages.tags),
        (STAGE_KEYS[3], &stages.ocr),
        (STAGE_KEYS[4], &stages.faces),
        (STAGE_KEYS[5], &stages.asr),
        (STAGE_KEYS[6], &stages.scenes),
    ]
}

fn artifact_present(asset: &CatalogAsset, stage: &str) -> bool {
    match stage {
        "visual_embedding" => asset.visual_vec_f32.is_some(),
        "caption" => asset
            .ai_caption
            .as_deref()
            .is_some_and(|caption| !caption.trim().is_empty()),
        "tags" => !asset.ai_tags.is_empty(),
        "ocr" => !asset.ocr_blocks.is_empty(),
        "faces" => !asset.face_entries.is_empty() || !asset.faces.is_empty(),
        "asr" => !asset.transcript_segments.is_empty(),
        "scenes" => !asset.scenes.is_empty(),
        _ => false,
    }
}

fn status_str(status: StageStatus) -> &'static str {
    match status {
        StageStatus::Pending => "pending",
        StageStatus::Running => "running",
        StageStatus::Done => "done",
        StageStatus::Failed => "failed",
        StageStatus::Skipped => "skipped",
        StageStatus::LegacyUnverified => "legacy_unverified",
    }
}

fn existing_face_bboxes(
    conn: &Connection,
    asset_id: i64,
) -> Result<HashSet<(u64, u64, u64, u64)>, UvError> {
    let mut stmt = conn
        .prepare("SELECT x1, y1, x2, y2 FROM faces WHERE asset_id = ?1")
        .map_err(db_err)?;
    let rows = stmt
        .query_map([asset_id], |row| {
            Ok(bbox_key(
                row.get::<_, f64>(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
            ))
        })
        .map_err(db_err)?;
    rows.collect::<Result<HashSet<_>, _>>().map_err(db_err)
}

fn bbox_key(x1: f64, y1: f64, x2: f64, y2: f64) -> (u64, u64, u64, u64) {
    (x1.to_bits(), y1.to_bits(), x2.to_bits(), y2.to_bits())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}
