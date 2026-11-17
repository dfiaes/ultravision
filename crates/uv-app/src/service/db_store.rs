//! Durable catalog storage backed by `library.db` (F2.4, decisions D14/D23).
//!
//! `library.db` is the source of truth once it exists: [`CatalogDbStore::load`] rebuilds the
//! in-memory [`LibraryCatalog`], [`CatalogDbStore::save`] writes the whole catalog back in one
//! transaction and [`CatalogDbStore::save_assets`] writes only the assets a user edit touched.
//! `library.json` is exported afterwards as a backup only.
//!
//! F2.12: every write goes through the [`DbHandle`] the store owns, so the catalog store and the
//! ingest pipeline share a single [`uv_db::DbWriterActor`] per library instead of racing two
//! writers. Structural changes (roots, import, prune, end of scan) use the full [`save`]; user
//! mutations use [`save_assets`].
//!
//! Boundary (ADR-0003): `uv-db` (and `rusqlite`, re-exported by it) may only be imported from
//! `uv-app/src/service/**`. No UI module talks to SQLite.
//!
//! Scope notes (deliberate, documented instead of inventing data):
//! - Scenes, OCR blocks and transcript segments round-trip through `library.db` (F2.14/F2.20). The
//!   catalog snippets carry only what the app model has: scenes lose `seq`/`detector`/`threshold`
//!   and keep `rep_ts_ms` = `scenes.keyframe_ts_ms`; OCR keeps `ts_ms`/`text`, the
//!   `[x1, y1, x2, y2]` corners, `confidence` and `lang` (old JSON without a bbox defaults to the
//!   whole frame `0,0,1,1`); transcript keeps `start_ms`/`end_ms`/`text`, `lang` and its model id.
//!   Per-word timing (`transcript_words`) and the `scene_id` links are not reconstructed because
//!   the snippets have no field for them; the next reindex (F3.10) repopulates both.
//! - Rows of `scenes`/`ocr_blocks`/`transcript_segments` are replaced when their stage is terminal
//!   (`done`, `skipped`, `failed`, `legacy_unverified`) and left untouched while it is
//!   `pending`/`running`, mirroring the vector rule: an in-flight ingest must not lose what it just
//!   wrote. Only `done` rows enter `ocr_fts`/`transcript_fts`; quarantined rows are stored but stay
//!   out of search.
//! - Visual vectors are only loaded when the `visual_embedding` stage is `done` (provenance rule,
//!   D14). Legacy vectors stay out of the DB instead of being imported as if they were real.
//! - `visual_vec_f32`/face embeddings are only written when their stage is `done`; the model id
//!   comes from the stage provenance, never guessed.
//! - Detached assets live under the `vol-detached` volume with the absolute path in `rel_path`, so
//!   the absolute `path` survives the round trip even when the asset is outside every root.
//! - `FaceSnippet.bbox` is `[x1, y1, largura, altura]` (the app/UI convention), while the
//!   `faces` table stores corners (`x2 = x1 + largura`, `y2 = y1 + altura`). The conversion lives
//!   here and in the F2.3 importer so both write the same geometry.
//! - `locked_person` round-trips through `faces.locked_person` (the feedback row is still written
//!   for compatibility with `face_feedback`-based flows).
//! - `preview_unavailable` round-trips through `assets.preview_unavailable`, so the F0.9 "sem
//!   preview" marker survives a restart instead of triggering preview retries.
//! - The store owns the `asset_tags` links: a save replaces the asset's manual and AI tags and
//!   removes orphan tags. `CatalogAsset.people` is derived from `face_entries.person_id` on load,
//!   matching the invariant the service keeps when it clusters faces.
//! - F2.12: orphan people and unused tags are only pruned by the full [`CatalogDbStore::save`].
//!   After a rename/merge the previous `people` row (or a tag nothing links to) stays in the DB
//!   until the next structural save; the incremental path never deletes them, because a rating
//!   click must not scan the whole catalog.
//! - Session-only fields have no column yet and are reset on load: `xmp_exported`,
//!   `duplicate_group`, `best_shot_score` and `is_best_shot`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, RwLock};

use serde::{Deserialize, Serialize};
use uv_core::{
    AssetFilter, AssetId, CancelToken, FaceId, LibraryId, PersonId, RefKind, Space, TagId, UvError,
    VolumeKind, VolumeState, model_ids,
};
use uv_db::rusqlite::Connection;
use uv_db::{
    AssetDuplicateRepo, AssetRecord, AssetRepo, AssetStatus, DbHandle, DbWriterActor,
    DerivativeKind, DerivativeRepo, FaceRecord, NewAsset, NewDerivative, NewFace, NewOcrBlock,
    NewScene, NewTranscriptSegment, NewVectorEntry, PersonFaceRepo, SceneRepo, SearchRepo,
    StageStatusRecord, StageStatusRepo, TagAlbumRepo, VolumeRecord, VolumeRepo, WriterConfig,
    db_err, with_savepoint,
};
use uv_ml::{adult_score, adult_score_model_id, adult_tag_score, skin_ratio};
use uv_platform::normalize_local_path;

use super::{
    AssetStages, CatalogAsset, CustomTag, FaceSnippet, LibraryCatalog, OcrSnippet, SceneSnippet,
    SmartFolder, StageProvenance, StageStatus, TranscriptSnippet, build_asset_text_blob,
    default_smart_folders, hex_encode,
};

/// Volume id prefix that carries the absolute root path (`root:E:\fotos`).
const VOLUME_ROOT_PREFIX: &str = "root:";
/// Volume used for assets whose root was removed but which are still catalogued.
const VOLUME_DETACHED: &str = "vol-detached";
/// Volume used for assets that are outside every registered root.
const VOLUME_UNROOTED: &str = "vol-unrooted";
/// `settings` key holding [`CatalogMeta`] (roots, library identity, counters, smart folders).
const META_KEY: &str = "uv.catalog.meta";
/// `settings` key holding the `db asset id -> catalog asset id` map.
const ASSET_ID_MAP_KEY: &str = "uv.catalog.asset_ids";
/// `scenes.detector` used when the `scenes` stage has no model provenance (F2.14).
pub const SCENE_DETECTOR_FALLBACK: &str = "ffmpeg.scene-detect";
/// `ocr_blocks.model_id` used when the `ocr` stage has no model provenance (F2.14).
pub const OCR_MODEL_FALLBACK: &str = "ocr.unknown";
/// `transcript_segments.model_id` used when the `asr` stage has no model provenance (F2.14).
pub const ASR_MODEL_FALLBACK: &str = "asr.unknown";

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

/// Library-level fields that have no dedicated `uv-db` table.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CatalogMeta {
    #[serde(default)]
    library_id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    roots: Vec<std::path::PathBuf>,
    #[serde(default)]
    paused: bool,
    #[serde(default)]
    next_asset_id: AssetId,
    #[serde(default)]
    next_tag_id: TagId,
    #[serde(default)]
    next_person_id: PersonId,
    #[serde(default)]
    next_face_id: i64,
    #[serde(default)]
    smart_folders: Vec<SmartFolder>,
    /// Free-text custom tags (F3.4). Saved queries, never `asset_tags` evidence.
    #[serde(default)]
    custom_tags: Vec<CustomTag>,
}

/// One asset loaded from the DB before the catalog-level maps are complete.
struct LoadedAsset {
    record: AssetRecord,
    catalog_id: AssetId,
    /// Canonical asset whose artifacts back this row (the row itself for non-duplicates).
    artifact_id: AssetId,
    stages: AssetStages,
    manual_tag_ids: Vec<TagId>,
    ai_tags: Vec<String>,
    faces: Vec<FaceRecord>,
    thumb_256_path: Option<String>,
    thumb_1024_path: Option<String>,
    scenes: Vec<SceneSnippet>,
    ocr_blocks: Vec<OcrSnippet>,
    transcript_segments: Vec<TranscriptSnippet>,
}

/// One keyset page of the grid: the assets plus the cursor of the following page (`None` = last).
pub type CatalogAssetPage = (Vec<CatalogAsset>, Option<(i64, i64)>);

/// Counters of one [`CatalogDbStore`] write (F2.12).
///
/// `assets_written` counts upserted assets, so a full [`CatalogDbStore::save`] of a 50-asset
/// catalog reports 50 and an incremental [`CatalogDbStore::save_assets`] of one rating edit
/// reports 1. `tags_linked` is the number of `asset_tags` links the written assets keep after the
/// sync (manual + AI), and `faces_written`/`stages_written` count the rows re-created for them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveStats {
    pub assets_written: usize,
    pub assets_deleted: usize,
    pub tags_linked: usize,
    pub faces_written: usize,
    pub stages_written: usize,
}

impl SaveStats {
    fn merge(&mut self, other: Self) {
        self.assets_written += other.assets_written;
        self.assets_deleted += other.assets_deleted;
        self.tags_linked += other.tags_linked;
        self.faces_written += other.faces_written;
        self.stages_written += other.stages_written;
    }
}

/// Durable `library.db` store for the app catalog.
pub struct CatalogDbStore {
    /// Single writer actor for this library, shared with the ingest pipeline (F2.12).
    db: DbHandle,
    /// `db asset id -> catalog asset id` as last written by [`CatalogDbStore::save`],
    /// [`CatalogDbStore::save_assets`] or read by [`CatalogDbStore::load`]. Search runs inside the
    /// DB and returns row ids, while the app and the UI key assets by the catalog id that survived
    /// the JSON -> DB import (F2.3/F2.6).
    asset_ids: RwLock<HashMap<AssetId, AssetId>>,
    /// Counters of the last full or incremental write, for diagnostics and tests.
    last_save_stats: Mutex<SaveStats>,
}

impl CatalogDbStore {
    /// Opens a store that owns its own writer actor.
    ///
    /// The app uses [`CatalogDbStore::with_handle`] instead, so the catalog store and the ingest
    /// pipeline share one writer; this constructor is for standalone callers (CLI, tests).
    pub fn new(db_path: impl Into<std::path::PathBuf>) -> Result<Self, UvError> {
        let db = DbWriterActor::spawn(db_path.into(), WriterConfig::default())?;
        Ok(Self::with_handle(db))
    }

    /// Wraps an existing writer actor (F2.12).
    #[must_use]
    pub fn with_handle(db: DbHandle) -> Self {
        Self {
            db,
            asset_ids: RwLock::new(HashMap::new()),
            last_save_stats: Mutex::new(SaveStats::default()),
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        self.db.path()
    }

    /// The writer actor this store writes through, shared with the ingest pipeline (F2.12).
    #[must_use]
    pub fn db(&self) -> &DbHandle {
        &self.db
    }

    /// Counters of the last full or incremental write.
    #[must_use]
    pub fn last_save_stats(&self) -> SaveStats {
        *self
            .last_save_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set_last_save_stats(&self, stats: SaveStats) {
        *self
            .last_save_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = stats;
    }

    /// Ensures the `root:<path>` volume row exists (F2.8).
    ///
    /// The ingest orchestrator writes assets under the same `root:<path>` volume ids this store
    /// uses, and `assets.volume_id` is a foreign key, so the row must exist before a scan starts.
    pub fn ensure_root_volume(&self, root: &Path) -> Result<(), UvError> {
        let root = root.to_path_buf();
        self.db
            .write_interactive(move |conn| upsert_volume(conn, &root))
    }

    /// Returns the `db asset id -> catalog asset id` map of the last load/save.
    ///
    /// An empty map means "ids are used as-is" (fresh library, nothing remapped yet).
    #[must_use]
    pub fn asset_id_map(&self) -> HashMap<AssetId, AssetId> {
        self.asset_ids
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set_asset_id_map(&self, map: HashMap<AssetId, AssetId>) {
        *self
            .asset_ids
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = map;
    }

    /// Rebuilds the in-memory catalog from `library.db`.
    pub fn load(&self) -> Result<LibraryCatalog, UvError> {
        let conn = self.db.read_conn()?;
        let meta = read_meta(&conn);
        let id_map = read_asset_id_map(&conn);
        self.set_asset_id_map(id_map.clone());
        let duplicate_map = AssetDuplicateRepo::canonical_map(&conn)?;

        let mut volumes: Vec<VolumeRecord> = VolumeRepo::list(&conn)?;
        volumes.sort_by(|a, b| a.id.cmp(&b.id));
        let volume_map: HashMap<String, VolumeRecord> = volumes
            .iter()
            .map(|volume| (volume.id.clone(), volume.clone()))
            .collect();

        let mut people: HashMap<PersonId, String> = HashMap::new();
        for person in PersonFaceRepo::list_people(&conn)? {
            people.insert(person.id, person.name);
        }

        let mut tags: HashMap<TagId, String> = HashMap::new();
        let mut visual_models: HashSet<String> = HashSet::new();
        let mut face_models: HashSet<String> = HashSet::new();
        let mut loaded: Vec<LoadedAsset> = Vec::new();

        for record in AssetRepo::list_all(&conn)? {
            let catalog_id = id_map.get(&record.id).copied().unwrap_or(record.id);
            let artifact_id = duplicate_map.get(&record.id).copied().unwrap_or(record.id);
            loaded.push(load_loaded_asset(
                &conn,
                record,
                catalog_id,
                artifact_id,
                &mut tags,
                &mut visual_models,
                &mut face_models,
            )?);
        }

        // Vectors are loaded once per model id (never mixing models) and joined in memory.
        let mut visual_vectors: HashMap<AssetId, Vec<f32>> = HashMap::new();
        for model_id in &visual_models {
            for row in SearchRepo::load_vectors(&conn, Space::Visual, model_id)? {
                if row.ref_kind == RefKind::Photo && !row.embedding.is_empty() {
                    visual_vectors
                        .entry(row.asset_id)
                        .or_insert_with(|| f32_vec(&row.embedding));
                }
            }
        }
        let mut face_vectors: HashMap<FaceId, Vec<f32>> = HashMap::new();
        for model_id in &face_models {
            for row in SearchRepo::load_vectors(&conn, Space::Face, model_id)? {
                if let Some(face_id) = row.ref_id
                    && !row.embedding.is_empty()
                {
                    face_vectors
                        .entry(face_id)
                        .or_insert_with(|| f32_vec(&row.embedding));
                }
            }
        }

        let mut roots: Vec<std::path::PathBuf> = meta
            .roots
            .iter()
            .map(|root| normalize_local_path(root))
            .collect();
        // F5.16: `meta.roots` is the source of truth. Deriving roots from every `root:` volume
        // resurrected folders the user had removed/ejected and even added parent folders that were
        // never registered. Volumes are only used to rebuild roots for legacy libraries whose meta
        // predates the roots list.
        if roots.is_empty() {
            for volume in &volumes {
                let candidate = if let Some(root) = volume.id.strip_prefix(VOLUME_ROOT_PREFIX) {
                    Some(std::path::PathBuf::from(root))
                } else if volume.id != VOLUME_DETACHED {
                    volume.mount_path.as_deref().map(std::path::PathBuf::from)
                } else {
                    None
                };
                if let Some(root) = candidate
                    && !root.as_os_str().is_empty()
                    && !roots.contains(&root)
                {
                    roots.push(normalize_local_path(&root));
                }
            }
        }
        // Last-resort recovery for a library whose metadata/volumes were lost: rebuild the roots
        // from the asset volume ids (`root:<path>`) so the next save does not move every asset to
        // `vol-unrooted` and fail the foreign key.
        if roots.is_empty() {
            let mut stmt = conn
                .prepare("SELECT DISTINCT volume_id FROM assets WHERE volume_id LIKE 'root:%'")
                .map_err(db_err)?;
            let ids = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(db_err)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(db_err)?;
            for id in ids {
                if let Some(root) = id.strip_prefix(VOLUME_ROOT_PREFIX) {
                    let root = normalize_local_path(std::path::Path::new(root));
                    if !roots.contains(&root) {
                        roots.push(root);
                    }
                }
            }
        }

        let mut assets = Vec::new();
        let mut detached_assets = Vec::new();
        let mut max_face_id = 0_i64;
        for item in loaded {
            let (path, rel_path, detached) = location_for(&item.record, &volume_map);
            let asset = build_catalog_asset(
                &item,
                path,
                rel_path,
                &people,
                &visual_vectors,
                &face_vectors,
            );
            if let Some(face_id) = asset.face_entries.iter().map(|f| f.face_id).max() {
                max_face_id = max_face_id.max(face_id);
            }
            if detached {
                detached_assets.push(asset);
            } else {
                assets.push(asset);
            }
        }
        assets.sort_by_key(|asset| asset.id);
        detached_assets.sort_by_key(|asset| asset.id);

        // The text blob is derived, never persisted: rebuild it from the DB pieces.
        for asset in assets.iter_mut().chain(detached_assets.iter_mut()) {
            asset.text_blob = build_asset_text_blob(asset, &tags, &people);
        }

        let max_asset_id = assets
            .iter()
            .chain(detached_assets.iter())
            .map(|asset| asset.id)
            .max()
            .unwrap_or(0);
        let max_tag_id = tags.keys().copied().max().unwrap_or(0);
        let max_person_id = people.keys().copied().max().unwrap_or(0);

        Ok(LibraryCatalog {
            library_id: if meta.library_id.is_empty() {
                LibraryId::new("lib-1")
            } else {
                LibraryId::new(meta.library_id)
            },
            name: meta.name,
            roots,
            paused: meta.paused,
            next_asset_id: meta.next_asset_id.max(max_asset_id + 1).max(1),
            next_tag_id: meta.next_tag_id.max(max_tag_id + 1).max(1),
            next_person_id: meta.next_person_id.max(max_person_id + 1).max(1),
            next_face_id: meta.next_face_id.max(max_face_id + 1).max(1),
            assets,
            detached_assets,
            tags,
            people,
            smart_folders: if meta.smart_folders.is_empty() {
                default_smart_folders()
            } else {
                meta.smart_folders
            },
            custom_tags: meta.custom_tags,
        })
    }

    /// Loads one keyset page of the grid from `library.db` (F2.5).
    ///
    /// A page carries the same per-asset metadata the full load exposes (stages, manual/AI tags,
    /// faces, derivatives, rating, favorite, thumbnails), but **not** the vectors: those are only
    /// needed by search and by the F1.2 on-demand detail path, and cloning them per page would
    /// defeat the point of paging. `cursor` is the cursor returned by the previous call; `None`
    /// restarts at the first page.
    pub fn load_page(
        &self,
        cursor: Option<(i64, i64)>,
        limit: usize,
        filter: &AssetFilter,
    ) -> Result<CatalogAssetPage, UvError> {
        let conn = self.db.read_conn()?;
        let id_map = self.asset_id_map();

        let volume_map: HashMap<String, VolumeRecord> = VolumeRepo::list(&conn)?
            .into_iter()
            .map(|volume| (volume.id.clone(), volume))
            .collect();

        let people: HashMap<PersonId, String> = PersonFaceRepo::list_people(&conn)?
            .into_iter()
            .map(|person| (person.id, person.name))
            .collect();

        let page = AssetRepo::list_page(&conn, filter, cursor, limit)?;
        let duplicate_map = AssetDuplicateRepo::canonical_map(&conn)?;

        let mut tags: HashMap<TagId, String> = HashMap::new();
        let mut visual_models: HashSet<String> = HashSet::new();
        let mut face_models: HashSet<String> = HashSet::new();
        let no_visual_vectors: HashMap<AssetId, Vec<f32>> = HashMap::new();
        let no_face_vectors: HashMap<FaceId, Vec<f32>> = HashMap::new();

        let mut assets = Vec::with_capacity(page.records.len());
        for record in page.records {
            let catalog_id = id_map.get(&record.id).copied().unwrap_or(record.id);
            let artifact_id = duplicate_map.get(&record.id).copied().unwrap_or(record.id);
            let (path, rel_path, _detached) = location_for(&record, &volume_map);
            let item = load_loaded_asset(
                &conn,
                record,
                catalog_id,
                artifact_id,
                &mut tags,
                &mut visual_models,
                &mut face_models,
            )?;
            let mut asset = build_catalog_asset(
                &item,
                path,
                rel_path,
                &people,
                &no_visual_vectors,
                &no_face_vectors,
            );
            asset.text_blob = build_asset_text_blob(&asset, &tags, &people);
            assets.push(asset);
        }

        Ok((assets, page.next_cursor))
    }

    /// Writes the whole catalog to `library.db` in a single transaction (structural save).
    ///
    /// Rows that are no longer part of the catalog are removed. Every asset's scenes, OCR blocks
    /// and transcript segments are replaced from its snippets (F2.14), except while their stage is
    /// `pending`/`running`. Orphan people and unused tags are pruned here and only here.
    ///
    /// F2.12: the transaction runs inside the shared writer actor (`write_bulk`), so a scan and a
    /// structural save never race two connections. Cost: the closure must be `Send + 'static`, so
    /// the catalog is cloned once per full save; that is why user edits go through
    /// [`CatalogDbStore::save_assets`] instead.
    pub fn save(&self, catalog: &LibraryCatalog) -> Result<(), UvError> {
        let catalog = catalog.clone();
        // F2.8: only rows this store already owned may be deleted. The ingest orchestrator writes
        // assets/jobs directly to `library.db`, so a save that runs while a scan is in flight
        // would otherwise delete rows the scan just created (they are not in the in-memory
        // projection yet). Rows created outside the store join the owned set on the next load.
        let owned: HashSet<AssetId> = self.asset_id_map().into_keys().collect();

        let (stats, asset_id_map) = self.db.write_bulk(move |conn| {
            // A failing full save must not commit a half-written catalog: the savepoint rolls back
            // inside the actor's micro-batch transaction.
            with_savepoint(conn, "catalog_save", || {
                write_full_catalog(conn, &catalog, &owned)
            })
        })?;

        self.set_asset_id_map(asset_id_map);
        self.set_last_save_stats(stats);
        // F2.17: `write_bulk` answers only after the actor's micro-batch commits, so the rows are
        // already visible to the next reader (no interactive barrier needed).
        Ok(())
    }

    /// Writes only `ids` to `library.db`, in one interactive (UI priority) transaction (F2.12).
    ///
    /// Used by user mutations (rating, favorite, tags, people/faces) so editing one asset no longer
    /// rewrites the whole catalog. Unlike [`CatalogDbStore::save`] it never prunes orphan people or
    /// unused tags: those are structural cleanups owned by the full save. Assets in `ids` that are
    /// no longer in `catalog` are deleted when this store owned them.
    pub fn save_assets(
        &self,
        catalog: &LibraryCatalog,
        ids: &[AssetId],
    ) -> Result<SaveStats, UvError> {
        let wanted: HashSet<AssetId> = ids.iter().copied().collect();
        if wanted.is_empty() {
            return Ok(SaveStats::default());
        }

        let meta = catalog_meta(catalog);
        let roots: Vec<std::path::PathBuf> = catalog
            .roots
            .iter()
            .map(|root| normalize_local_path(root))
            .collect();

        // Only the affected assets are cloned: a full `CatalogAsset` carries vectors, faces and
        // transcript, so this keeps an edit proportional to what it touched.
        let mut selected: Vec<(CatalogAsset, bool)> = Vec::new();
        for asset in &catalog.assets {
            if wanted.contains(&asset.id) {
                selected.push((asset.clone(), false));
            }
        }
        for asset in &catalog.detached_assets {
            if wanted.contains(&asset.id) {
                selected.push((asset.clone(), true));
            }
        }

        let present: HashSet<AssetId> = selected.iter().map(|(asset, _)| asset.id).collect();
        let asset_id_map = self.asset_id_map();
        let missing: Vec<AssetId> = wanted
            .iter()
            .filter(|id| !present.contains(id))
            .filter_map(|id| {
                asset_id_map
                    .iter()
                    .find(|(_, catalog_id)| *catalog_id == id)
                    .map(|(db_id, _)| *db_id)
            })
            .collect();

        // Names are only needed for the people/tags the affected assets reference; creating every
        // tag in a 50k library on a rating click would defeat the incremental path.
        let mut person_ids: HashSet<PersonId> = HashSet::new();
        let mut tag_ids: HashSet<TagId> = HashSet::new();
        for (asset, _) in &selected {
            person_ids.extend(asset.people.iter().copied());
            person_ids.extend(asset.face_entries.iter().filter_map(|face| face.person_id));
            tag_ids.extend(asset.tags.iter().copied());
        }
        let people: Vec<(PersonId, String)> = person_ids
            .into_iter()
            .filter_map(|id| catalog.people.get(&id).map(|name| (id, name.clone())))
            .collect();
        let tags: Vec<(TagId, String)> = tag_ids
            .into_iter()
            .filter_map(|id| catalog.tags.get(&id).map(|name| (id, name.clone())))
            .collect();

        let (stats, asset_id_map) = self.db.write_interactive(move |conn| {
            with_savepoint(conn, "catalog_save_assets", || {
                write_asset_subset(
                    conn,
                    &meta,
                    &roots,
                    &people,
                    &tags,
                    &selected,
                    &missing,
                    asset_id_map,
                )
            })
        })?;

        self.set_asset_id_map(asset_id_map);
        self.set_last_save_stats(stats);
        Ok(stats)
    }

    /// Persists only the library-level metadata (F3.4).
    ///
    /// Used by custom-tag create/remove: the tag list lives in the `settings` `CatalogMeta` row,
    /// so it can be saved incrementally without rewriting a single asset. The full
    /// [`CatalogDbStore::save`] still writes the same metadata as part of structural changes.
    pub fn save_meta(&self, catalog: &LibraryCatalog) -> Result<(), UvError> {
        let meta = catalog_meta(catalog);
        self.db
            .write_interactive(move |conn| write_meta(conn, &meta))?;
        Ok(())
    }
}

/// Writes every asset of `catalog` and prunes the rows the store owns but the catalog dropped.
fn write_full_catalog(
    conn: &Connection,
    catalog: &LibraryCatalog,
    owned: &HashSet<AssetId>,
) -> Result<(SaveStats, HashMap<AssetId, AssetId>), UvError> {
    let now_ms = uv_db::now_unix_ms();
    let roots: Vec<std::path::PathBuf> = catalog
        .roots
        .iter()
        .map(|root| normalize_local_path(root))
        .collect();

    for root in &roots {
        upsert_volume(conn, root)?;
    }
    // F5.16: drop `root:` volumes the user removed/ejected, but only when no asset still points at
    // them (assets are moved to `vol-detached` before the save).
    let keep: Vec<String> = roots.iter().map(|root| root_volume_id(root)).collect();
    VolumeRepo::delete_unused_root_volumes(conn, &keep)?;
    upsert_fixed_volume(conn, VOLUME_DETACHED, "detached", None)?;
    upsert_fixed_volume(conn, VOLUME_UNROOTED, "unrooted", None)?;

    // People are name-keyed in `uv-db`; the F2.3 importer remaps ids the same way.
    let mut people_map: HashMap<PersonId, PersonId> = HashMap::new();
    for (person_id, name) in &catalog.people {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        people_map.insert(
            *person_id,
            PersonFaceRepo::create_person(conn, name, now_ms)?,
        );
    }

    // Manual tags: catalog tag id -> database tag id.
    let mut tag_map: HashMap<TagId, TagId> = HashMap::new();
    for (tag_id, name) in &catalog.tags {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        tag_map.insert(
            *tag_id,
            TagAlbumRepo::create_tag(conn, name, "manual", None, now_ms)?,
        );
    }

    let existing_ids = AssetRepo::list_ids(conn)?;
    let mut asset_id_map: HashMap<AssetId, AssetId> = HashMap::new();
    let mut stats = SaveStats::default();

    for asset in &catalog.assets {
        let asset_stats = sync_asset(
            conn,
            &roots,
            asset,
            false,
            &people_map,
            &tag_map,
            now_ms,
            &mut asset_id_map,
        )?;
        stats.merge(asset_stats);
    }
    for asset in &catalog.detached_assets {
        let asset_stats = sync_asset(
            conn,
            &roots,
            asset,
            true,
            &people_map,
            &tag_map,
            now_ms,
            &mut asset_id_map,
        )?;
        stats.merge(asset_stats);
    }

    let live: HashSet<AssetId> = asset_id_map.keys().copied().collect();
    for stale in existing_ids
        .into_iter()
        .filter(|id| owned.contains(id) && !live.contains(id))
    {
        AssetRepo::delete(conn, stale)?;
        stats.assets_deleted += 1;
    }

    let keep_people: Vec<PersonId> = people_map.values().copied().collect();
    PersonFaceRepo::delete_people_except(conn, &keep_people)?;
    TagAlbumRepo::delete_unused_tags(conn)?;

    write_meta(conn, &catalog_meta(catalog))?;
    write_asset_id_map(conn, &asset_id_map)?;

    Ok((stats, asset_id_map))
}

/// Writes the affected assets, deleting the ones the catalog no longer has.
#[allow(clippy::too_many_arguments)]
fn write_asset_subset(
    conn: &Connection,
    meta: &CatalogMeta,
    roots: &[std::path::PathBuf],
    people: &[(PersonId, String)],
    tags: &[(TagId, String)],
    selected: &[(CatalogAsset, bool)],
    missing: &[AssetId],
    mut asset_id_map: HashMap<AssetId, AssetId>,
) -> Result<(SaveStats, HashMap<AssetId, AssetId>), UvError> {
    let now_ms = uv_db::now_unix_ms();

    for root in roots {
        upsert_volume(conn, root)?;
    }
    upsert_fixed_volume(conn, VOLUME_DETACHED, "detached", None)?;
    upsert_fixed_volume(conn, VOLUME_UNROOTED, "unrooted", None)?;

    let mut people_map: HashMap<PersonId, PersonId> = HashMap::new();
    for (person_id, name) in people {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        people_map.insert(
            *person_id,
            PersonFaceRepo::create_person(conn, name, now_ms)?,
        );
    }

    let mut tag_map: HashMap<TagId, TagId> = HashMap::new();
    for (tag_id, name) in tags {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        tag_map.insert(
            *tag_id,
            TagAlbumRepo::create_tag(conn, name, "manual", None, now_ms)?,
        );
    }

    let mut stats = SaveStats::default();
    for (asset, detached) in selected {
        let asset_stats = sync_asset(
            conn,
            roots,
            asset,
            *detached,
            &people_map,
            &tag_map,
            now_ms,
            &mut asset_id_map,
        )?;
        stats.merge(asset_stats);
    }

    for db_id in missing {
        AssetRepo::delete(conn, *db_id)?;
        asset_id_map.remove(db_id);
        stats.assets_deleted += 1;
    }

    write_meta(conn, meta)?;
    write_asset_id_map(conn, &asset_id_map)?;
    Ok((stats, std::mem::take(&mut asset_id_map)))
}

#[allow(clippy::too_many_arguments)]
fn sync_asset(
    conn: &Connection,
    roots: &[std::path::PathBuf],
    asset: &CatalogAsset,
    detached: bool,
    people_map: &HashMap<PersonId, PersonId>,
    tag_map: &HashMap<TagId, TagId>,
    now_ms: i64,
    asset_id_map: &mut HashMap<AssetId, AssetId>,
) -> Result<SaveStats, UvError> {
    let (volume_id, rel_path) = db_location(roots, asset, detached);
    let new_asset = new_asset_row(asset, volume_id, rel_path, now_ms);
    let asset_id = AssetRepo::upsert(conn, &new_asset)?;
    AssetRepo::set_preview_unavailable(conn, asset_id, asset.preview_unavailable)?;
    // F3.8: sanitize legacy/hand-edited JSON instead of failing the whole save on a bad score.
    let adult_score = asset
        .adult_score
        .filter(|score| score.is_finite())
        .map(|score| score.clamp(0.0, 1.0));
    AssetRepo::set_adult_score(
        conn,
        asset_id,
        adult_score,
        asset.adult_score_model.as_deref(),
    )?;

    asset_id_map.insert(asset_id, asset.id);

    let tags_linked = sync_tags(conn, asset_id, asset, tag_map, now_ms)?;
    sync_caption(conn, asset_id, asset)?;
    sync_derivatives(conn, asset_id, asset, now_ms)?;
    let faces_written = sync_faces(conn, asset_id, asset, people_map, now_ms)?;
    sync_visual_vector(conn, asset_id, asset, now_ms)?;
    // F2.14: scenes must be written before the OCR/transcript rows that could reference them; the
    // snippets carry no `scene_id`, so the order only matters for the delete/replace cycle.
    sync_scenes(conn, asset_id, asset)?;
    sync_ocr_blocks(conn, asset_id, asset, now_ms)?;
    sync_transcript(conn, asset_id, asset, now_ms)?;
    let stages_written = sync_stages(conn, asset_id, asset, now_ms)?;

    Ok(SaveStats {
        assets_written: 1,
        assets_deleted: 0,
        tags_linked,
        faces_written,
        stages_written,
    })
}

/// Maps a catalog asset to its `(volume_id, rel_path)` pair inside the DB.
fn db_location(
    roots: &[std::path::PathBuf],
    asset: &CatalogAsset,
    detached: bool,
) -> (String, String) {
    if detached {
        return (VOLUME_DETACHED.to_owned(), path_to_db(&asset.path));
    }

    // Longest matching root wins, so nested roots keep the shortest relative path.
    let asset_path = normalize_local_path(&asset.path);
    let best = roots
        .iter()
        .filter(|root| asset_path.starts_with(root))
        .max_by_key(|root| root.components().count());

    match best {
        Some(root) => {
            let rel = asset_path.strip_prefix(root).unwrap_or(&asset_path);
            (root_volume_id(root), path_to_db(rel))
        }
        None => (VOLUME_UNROOTED.to_owned(), path_to_db(&asset_path)),
    }
}

fn location_for(
    record: &AssetRecord,
    volumes: &HashMap<String, VolumeRecord>,
) -> (std::path::PathBuf, String, bool) {
    let rel_path = record.rel_path.replace('\\', "/");
    if record.volume_id == VOLUME_DETACHED {
        // Detached assets keep the absolute path in `rel_path`.
        return (
            normalize_local_path(std::path::Path::new(&record.rel_path)),
            rel_path,
            true,
        );
    }
    let mount = if let Some(root) = record.volume_id.strip_prefix(VOLUME_ROOT_PREFIX) {
        Some(std::path::PathBuf::from(root))
    } else {
        volumes
            .get(&record.volume_id)
            .and_then(|volume| volume.mount_path.as_deref())
            .map(std::path::PathBuf::from)
    };
    match mount {
        Some(root) => (
            normalize_local_path(&root.join(&record.rel_path)),
            rel_path,
            false,
        ),
        None => (
            normalize_local_path(Path::new(&record.rel_path)),
            rel_path,
            false,
        ),
    }
}

fn build_catalog_asset(
    item: &LoadedAsset,
    path: std::path::PathBuf,
    rel_path: String,
    people: &HashMap<PersonId, String>,
    visual_vectors: &HashMap<AssetId, Vec<f32>>,
    face_vectors: &HashMap<FaceId, Vec<f32>>,
) -> CatalogAsset {
    let record = &item.record;
    let stages = &item.stages;

    let face_entries: Vec<FaceSnippet> = item
        .faces
        .iter()
        .map(|face| FaceSnippet {
            face_id: face.id,
            person_id: face.person_id,
            // `faces` stores corners; `FaceSnippet` carries `[x1, y1, largura, altura]`.
            // Legacy rows written before F2.13 may hold inverted corners, so clamp negatives.
            bbox: [
                face.x1 as f32,
                face.y1 as f32,
                (face.x2 - face.x1).max(0.0) as f32,
                (face.y2 - face.y1).max(0.0) as f32,
            ],
            confidence: face.det_confidence.unwrap_or(0.0) as f32,
            embedding: face_vectors.get(&face.id).cloned().unwrap_or_default(),
            locked_person: face.locked_person,
        })
        .collect();

    let mut asset_people: Vec<PersonId> = Vec::new();
    for face in &face_entries {
        if let Some(person_id) = face.person_id
            && people.contains_key(&person_id)
            && !asset_people.contains(&person_id)
        {
            asset_people.push(person_id);
        }
    }

    let visual_vec_f32 = if stages.visual_embedding.is_done() {
        visual_vectors.get(&item.artifact_id).cloned()
    } else {
        None
    };

    CatalogAsset {
        id: item.catalog_id,
        path,
        rel_path,
        file_name: record.file_name.clone(),
        kind: record.kind,
        file_size_bytes: u64::try_from(record.size_bytes).unwrap_or(0),
        modified_at_ms: record.mtime_ns.div_euclid(1_000_000),
        width: record.width.and_then(|w| u32::try_from(w).ok()),
        height: record.height.and_then(|h| u32::try_from(h).ok()),
        duration_ms: record.duration_ms,
        captured_at_ms: record.captured_at,
        gps_lat: record.gps_lat,
        gps_lon: record.gps_lon,
        camera_make: record.camera_make.clone(),
        camera_model: record.camera_model.clone(),
        content_hash: record
            .content_hash
            .as_deref()
            .map(hex_encode)
            .unwrap_or_default(),
        phash: record.phash,
        dominant_color: record.dominant_color.clone(),
        aspect_ratio: record.aspect_ratio.map(|value| value as f32),
        thumb_256_path: item.thumb_256_path.clone(),
        thumb_1024_path: item.thumb_1024_path.clone(),
        preview_unavailable: record.preview_unavailable,
        adult_score: record.adult_score,
        adult_score_model: record.adult_score_model.clone(),
        ai_caption: record.ai_caption.clone(),
        ai_tags: item.ai_tags.clone(),
        rating: record.rating,
        favorite: record.favorite,
        tags: item.manual_tag_ids.clone(),
        people: asset_people,
        faces: Vec::new(),
        transcript_segments: item.transcript_segments.clone(),
        ocr_blocks: item.ocr_blocks.clone(),
        scenes: item.scenes.clone(),
        face_entries,
        duplicate_group: None,
        best_shot_score: 0.0,
        is_best_shot: false,
        text_blob: String::new(),
        visual_vec_f32,
        xmp_exported: false,
        vlm_done: stages.visual_embedding.is_done(),
        ocr_done: stages.ocr.is_done(),
        faces_done: stages.faces.is_done(),
        asr_done: stages.asr.is_done(),
        scenes_done: stages.scenes.is_done(),
        stages: item.stages.clone(),
    }
}

/// Loads everything the catalog needs for one asset except the vectors (stages, tags, faces and
/// thumbnails), filling the tag and model-id accumulators used by the full [`CatalogDbStore::load`].
fn load_loaded_asset(
    conn: &Connection,
    record: AssetRecord,
    catalog_id: AssetId,
    artifact_id: AssetId,
    tags: &mut HashMap<TagId, String>,
    visual_models: &mut HashSet<String>,
    face_models: &mut HashSet<String>,
) -> Result<LoadedAsset, UvError> {
    let mut record = record;
    if artifact_id != record.id
        && let Some(canonical) = AssetRepo::get_by_id(conn, artifact_id)?
    {
        record.ai_caption = canonical.ai_caption;
        record.preview_unavailable = canonical.preview_unavailable;
        record.adult_score = canonical.adult_score;
        record.adult_score_model = canonical.adult_score_model;
    }
    let stages = load_stages(conn, artifact_id)?;

    let mut manual_tag_ids = Vec::new();
    let mut ai_tags = Vec::new();
    // F5.8: classify the link by `asset_tags.source`, not by the tag's global `kind`. A promoted
    // tag keeps the `tags` row it already had (the name is unique), so `kind` alone would report
    // it as AI again after a reload.
    {
        let mut stmt = conn
            .prepare(
                "SELECT t.id, t.name, at.source
                 FROM tags t
                 JOIN asset_tags at ON at.tag_id = t.id
                 WHERE at.asset_id = ?1
                 ORDER BY t.name",
            )
            .map_err(db_err)?;
        let rows = stmt
            .query_map([artifact_id], |row| {
                Ok((
                    row.get::<_, TagId>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .map_err(db_err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(db_err)?;
        for (tag_id, name, source) in rows {
            if source == "manual" {
                tags.entry(tag_id).or_insert(name);
                manual_tag_ids.push(tag_id);
            } else {
                ai_tags.push(name);
            }
        }
    }

    if stages.visual_embedding.is_done()
        && let Some(model_id) = &stages.visual_embedding.model_id
    {
        visual_models.insert(model_id.clone());
    }

    let faces = PersonFaceRepo::list_faces_for_asset(conn, artifact_id)?;
    for face in &faces {
        face_models.insert(face.embedding_model.clone());
    }

    let mut thumb_256_path = None;
    let mut thumb_1024_path = None;
    for derivative in DerivativeRepo::list_for_asset(conn, artifact_id)? {
        match derivative.kind {
            DerivativeKind::Thumb256 => {
                thumb_256_path.get_or_insert(derivative.rel_path);
            }
            // Videos store their 1024px frame as a `poster`, not `thumb1024`; map both so the
            // inspector/viewer preview works for videos too (F5.16).
            DerivativeKind::Thumb1024 | DerivativeKind::Poster => {
                thumb_1024_path.get_or_insert(derivative.rel_path);
            }
            _ => {}
        }
    }

    // F2.14: scenes/OCR/transcript are reconstructed from their tables. They are loaded for every
    // stage status (an imported `legacy_unverified` row is still evidence the inspector shows), and
    // a re-save mirrors exactly what was loaded.
    let scenes: Vec<SceneSnippet> = SceneRepo::list_for_asset(conn, artifact_id)?
        .into_iter()
        .map(|scene| SceneSnippet {
            start_ms: scene.start_ms,
            end_ms: scene.end_ms,
            rep_ts_ms: Some(scene.keyframe_ts_ms),
            // Scene vectors have no column in the DB (the `scenes` table has no embedding).
            visual_vec_f32: Vec::new(),
            // Captioning per scene is not persisted either (F3.10).
            caption: None,
        })
        .collect();
    let ocr_blocks: Vec<OcrSnippet> = SearchRepo::list_ocr_blocks_for_asset(conn, artifact_id)?
        .into_iter()
        .map(|block| OcrSnippet {
            block_id: block.id,
            ts_ms: block.ts_ms,
            text: block.text,
            // `ocr_blocks` stores corners; the snippet uses the same `[x1, y1, x2, y2]` order.
            bbox: [
                block.x1 as f32,
                block.y1 as f32,
                block.x2 as f32,
                block.y2 as f32,
            ],
            confidence: block.confidence.map(|confidence| confidence as f32),
            lang: block.lang,
        })
        .collect();
    let transcript_segments: Vec<TranscriptSnippet> =
        SearchRepo::list_transcript_segments_for_asset(conn, artifact_id)?
            .into_iter()
            .map(|segment| TranscriptSnippet {
                segment_id: segment.id,
                start_ms: segment.start_ms,
                end_ms: segment.end_ms,
                text: segment.text,
                lang: segment.lang,
                model_id: Some(segment.model_id),
            })
            .collect();

    Ok(LoadedAsset {
        record,
        catalog_id,
        artifact_id,
        stages,
        manual_tag_ids,
        ai_tags,
        faces,
        thumb_256_path,
        thumb_1024_path,
        scenes,
        ocr_blocks,
        transcript_segments,
    })
}

fn load_stages(conn: &Connection, asset_id: AssetId) -> Result<AssetStages, UvError> {
    let mut stages = AssetStages::default();
    for record in StageStatusRepo::list_for_asset(conn, asset_id)? {
        let Some(status) = stage_status_from_str(&record.status) else {
            tracing::warn!(
                asset = asset_id,
                stage = %record.stage,
                status = %record.status,
                "unknown stage status in library.db"
            );
            continue;
        };
        let provenance = StageProvenance {
            status,
            error: record.error,
            model_id: record.model_id,
            provider: record.provider,
            mode: record.mode,
            updated_at_ms: Some(record.updated_at),
        };
        match record.stage.as_str() {
            "visual_embedding" => stages.visual_embedding = provenance,
            "caption" => stages.caption = provenance,
            "tags" => stages.tags = provenance,
            "ocr" => stages.ocr = provenance,
            "faces" => stages.faces = provenance,
            "asr" => stages.asr = provenance,
            "scenes" => stages.scenes = provenance,
            other => tracing::warn!(asset = asset_id, stage = other, "unknown stage key"),
        }
    }
    Ok(stages)
}

fn new_asset_row(
    asset: &CatalogAsset,
    volume_id: String,
    rel_path: String,
    now_ms: i64,
) -> NewAsset {
    let ext = Path::new(&asset.file_name)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase());

    NewAsset {
        volume_id,
        rel_path,
        file_name: asset.file_name.clone(),
        ext,
        kind: asset.kind,
        mime: None,
        size_bytes: i64::try_from(asset.file_size_bytes).unwrap_or(i64::MAX),
        mtime_ns: asset.modified_at_ms.saturating_mul(1_000_000),
        ctime_ns: None,
        content_hash: hex_decode(&asset.content_hash),
        quick_hash: None,
        phash: asset.phash,
        dominant_color: asset.dominant_color.clone(),
        aspect_ratio: asset.aspect_ratio.map(f64::from),
        burst_group_id: None,
        width: asset.width.and_then(|w| i32::try_from(w).ok()),
        height: asset.height.and_then(|h| i32::try_from(h).ok()),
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
        note: None,
        status: AssetStatus::Ready,
        error: None,
        indexed_at: Some(now_ms),
        now_ms,
    }
}

fn sync_tags(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    tag_map: &HashMap<TagId, TagId>,
    now_ms: i64,
) -> Result<usize, UvError> {
    let existing_sources: Vec<(TagId, String)> = {
        let mut stmt = conn
            .prepare("SELECT tag_id, source FROM asset_tags WHERE asset_id = ?1")
            .map_err(db_err)?;
        stmt.query_map([asset_id], |row| {
            Ok((row.get::<_, TagId>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(db_err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(db_err)?
    };
    let existing_manual: HashSet<TagId> = existing_sources
        .iter()
        .filter(|(_, source)| source == "manual")
        .map(|(id, _)| *id)
        .collect();
    let existing_ai: HashSet<TagId> = existing_sources
        .iter()
        .filter(|(_, source)| source != "manual")
        .map(|(id, _)| *id)
        .collect();

    let mut wanted_manual: HashSet<TagId> = HashSet::new();
    for tag_id in &asset.tags {
        match tag_map.get(tag_id) {
            Some(db_tag_id) => {
                wanted_manual.insert(*db_tag_id);
            }
            None => tracing::warn!(
                asset = asset.id,
                tag = tag_id,
                "catalog tag referenced by asset is missing from catalog.tags"
            ),
        }
    }
    for stale in existing_manual.difference(&wanted_manual) {
        TagAlbumRepo::untag_asset(conn, asset_id, *stale)?;
    }
    for added in wanted_manual.difference(&existing_manual) {
        TagAlbumRepo::tag_asset(conn, asset_id, *added, "manual", Some(1.0), now_ms)?;
    }

    let mut wanted_ai: HashSet<TagId> = HashSet::new();
    if asset.stages.tags.is_done() {
        let model_id = asset.stages.tags.model_id.as_deref();
        for name in &asset.ai_tags {
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            let db_tag_id = TagAlbumRepo::create_tag(conn, name, "auto", None, now_ms)?;
            // Manual provenance always wins over a generated tag with the same name.
            if wanted_manual.contains(&db_tag_id) {
                continue;
            }
            wanted_ai.insert(db_tag_id);
            // F5.8: keep the row (and its confidence/model provenance) when it already exists.
            // Rewriting every AI link on each save used to discard the per-tag evidence of the
            // tags the user did not touch; only new links are inserted now.
            if !existing_ai.contains(&db_tag_id) {
                TagAlbumRepo::tag_asset_ai(
                    conn,
                    asset_id,
                    db_tag_id,
                    None,
                    model_id.unwrap_or(""),
                    now_ms,
                )?;
            }
        }
    }
    for stale in existing_ai
        .iter()
        .filter(|id| !wanted_ai.contains(id) && !wanted_manual.contains(id))
    {
        TagAlbumRepo::untag_asset(conn, asset_id, *stale)?;
    }

    Ok(wanted_manual.len() + wanted_ai.len())
}

fn sync_caption(conn: &Connection, asset_id: AssetId, asset: &CatalogAsset) -> Result<(), UvError> {
    let caption = if asset.stages.caption.is_done() {
        asset
            .ai_caption
            .as_deref()
            .map(str::trim)
            .filter(|caption| !caption.is_empty())
    } else {
        // A legacy/withheld caption never reaches `assets.ai_caption` (F2.3/D14).
        None
    };
    AssetRepo::set_ai_caption(conn, asset_id, caption)
}

fn sync_derivatives(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    now_ms: i64,
) -> Result<(), UvError> {
    let thumbs: [(DerivativeKind, &Option<String>); 2] = [
        (DerivativeKind::Thumb256, &asset.thumb_256_path),
        (DerivativeKind::Thumb1024, &asset.thumb_1024_path),
    ];

    for (kind, path) in thumbs {
        // `delete_by_kind` keeps the upsert idempotent (the `ts_ms` NULL never conflicts).
        DerivativeRepo::delete_by_kind(conn, asset_id, kind)?;
        let Some(rel_path) = path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
        else {
            continue;
        };
        DerivativeRepo::upsert(
            conn,
            &NewDerivative {
                asset_id,
                kind,
                variant: "default".to_owned(),
                rel_path: rel_path.replace('\\', "/"),
                width: None,
                height: None,
                ts_ms: None,
                bytes: None,
                created_at: now_ms,
            },
        )?;
    }

    Ok(())
}

fn sync_faces(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    people_map: &HashMap<PersonId, PersonId>,
    now_ms: i64,
) -> Result<usize, UvError> {
    // Face vectors are keyed by face id, so they must be dropped before the faces are recreated.
    SearchRepo::delete_vectors_for_asset(conn, asset_id, Space::Face)?;
    PersonFaceRepo::delete_faces_for_asset(conn, asset_id)?;

    for face in &asset.face_entries {
        let person_id = face
            .person_id
            .and_then(|person| people_map.get(&person).copied());
        let model_id = model_ids::FACE_ARCFACE_R100.to_string();
        // `FaceSnippet.bbox` is `[x1, y1, largura, altura]`; `faces` stores corners.
        let x1 = f64::from(face.bbox[0]);
        let y1 = f64::from(face.bbox[1]);
        let x2 = x1 + f64::from(face.bbox[2]);
        let y2 = y1 + f64::from(face.bbox[3]);
        let face_id = PersonFaceRepo::insert_face(
            conn,
            &NewFace {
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
                embedding_model: model_id.clone(),
                person_id,
                cluster_id: None,
                cluster_conf: None,
                created_at: now_ms,
            },
        )?;
        PersonFaceRepo::set_face_locked(conn, face_id, face.locked_person)?;

        if face.locked_person
            && let Some(person_id) = person_id
        {
            PersonFaceRepo::assign_face(conn, face_id, person_id, now_ms)?;
        }

        if !face.embedding.is_empty() {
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
                    model_id: model_id.clone(),
                    dim: i32::try_from(face.embedding.len()).unwrap_or(i32::MAX),
                    created_at: now_ms,
                    full_blob_f16: None,
                },
            )?;
        }
    }

    Ok(asset.face_entries.len())
}

fn sync_visual_vector(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    now_ms: i64,
) -> Result<(), UvError> {
    let stage = &asset.stages.visual_embedding;

    // F2.8: `Pending`/`Running` means "no evidence yet", not "delete the vectors". The ingest
    // orchestrator writes vectors straight into `vec_visual`/`vec_map` and does not stamp stage
    // rows yet, so deleting on `Pending` would destroy the artifacts a scan just produced.
    // Artifacts that must not survive (`legacy_unverified`, failed or skipped stages) are still
    // removed, because the importer/stages stamp those explicitly.
    if matches!(stage.status, StageStatus::Pending | StageStatus::Running) {
        return Ok(());
    }

    SearchRepo::delete_vectors_for_asset(conn, asset_id, Space::Visual)?;

    if !stage.is_done() {
        return Ok(());
    }
    let (Some(embedding), Some(model_id)) =
        (asset.visual_vec_f32.as_ref(), stage.model_id.as_deref())
    else {
        return Ok(());
    };
    if embedding.is_empty() {
        return Ok(());
    }

    SearchRepo::insert_vector(
        conn,
        &NewVectorEntry {
            space: Space::Visual,
            embedding: f32_bytes(embedding),
            ref_kind: RefKind::Photo,
            ref_id: Some(asset_id),
            asset_id,
            scene_id: None,
            frame_id: None,
            ts_ms: None,
            model_id: model_id.to_owned(),
            dim: i32::try_from(embedding.len()).unwrap_or(i32::MAX),
            created_at: now_ms,
            full_blob_f16: None,
        },
    )?;

    Ok(())
}

/// Replaces the asset's `scenes` rows with the catalog snippets (F2.14).
///
/// `seq` is the snippet position (the snippet has no seq), `detector` comes from the `scenes`
/// stage model id, `keyframe_ts_ms` from `rep_ts_ms` (falling back to `start_ms` because the column
/// is NOT NULL), and `threshold`/`avg_motion`/`quality` stay NULL: the app snippet never had them.
fn sync_scenes(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
) -> Result<usize, UvError> {
    let stage = &asset.stages.scenes;
    if matches!(stage.status, StageStatus::Pending | StageStatus::Running) {
        // An in-flight ingest owns these rows; the in-memory projection has no evidence yet.
        return Ok(0);
    }

    SceneRepo::delete_for_asset(conn, asset_id)?;

    let detector = stage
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

    if scenes.is_empty() {
        return Ok(0);
    }
    SceneRepo::upsert_batch(conn, asset_id, &scenes).map(|ids| ids.len())
}

/// Replaces the asset's `ocr_blocks` rows with the catalog snippets (F2.14/F2.20).
///
/// `bbox`/`confidence`/`lang` come from the snippet, so a rating edit no longer degrades real
/// ingest geometry. A snippet deserialized from old JSON has no bbox and defaults to the whole
/// frame (`0,0,1,1`); `model_id` still comes from the `ocr` stage. Only a `done` stage syncs
/// `ocr_fts` — anything else is stored but quarantined from search/ranking.
fn sync_ocr_blocks(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    now_ms: i64,
) -> Result<usize, UvError> {
    let stage = &asset.stages.ocr;
    if matches!(stage.status, StageStatus::Pending | StageStatus::Running) {
        return Ok(0);
    }

    SearchRepo::delete_ocr_blocks_for_asset(conn, asset_id)?;

    let model_id = stage.model_id.as_deref().unwrap_or(OCR_MODEL_FALLBACK);
    let searchable = stage.is_done();
    let mut written = 0;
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
        written += 1;
    }
    Ok(written)
}

/// Replaces the asset's `transcript_segments` rows with the catalog snippets (F2.14/F2.20).
///
/// `lang` and the per-segment `model_id` come from the snippet when present; a snippet from old
/// JSON has neither, so the `asr` stage model id is used. `transcript_words` is not written because
/// the snippet has no word timing. Only a `done` stage syncs `transcript_fts`.
fn sync_transcript(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    now_ms: i64,
) -> Result<usize, UvError> {
    let stage = &asset.stages.asr;
    if matches!(stage.status, StageStatus::Pending | StageStatus::Running) {
        return Ok(0);
    }

    SearchRepo::delete_transcript_segments_for_asset(conn, asset_id)?;

    let stage_model = stage.model_id.as_deref().unwrap_or(ASR_MODEL_FALLBACK);
    let searchable = stage.is_done();
    let mut written = 0;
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
        written += 1;
    }
    Ok(written)
}

fn sync_stages(
    conn: &Connection,
    asset_id: AssetId,
    asset: &CatalogAsset,
    now_ms: i64,
) -> Result<usize, UvError> {
    let entries = stage_entries(&asset.stages);
    for (stage, provenance) in entries {
        StageStatusRepo::upsert(
            conn,
            &StageStatusRecord {
                asset_id,
                stage: stage.to_owned(),
                status: status_str(provenance.status).to_owned(),
                model_id: provenance.model_id.clone(),
                provider: provenance.provider.clone(),
                mode: provenance.mode.clone(),
                error: provenance.error.clone(),
                updated_at: provenance.updated_at_ms.unwrap_or(now_ms),
            },
        )?;
    }
    Ok(entries.len())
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

fn stage_status_from_str(raw: &str) -> Option<StageStatus> {
    match raw {
        "pending" => Some(StageStatus::Pending),
        "running" => Some(StageStatus::Running),
        "done" => Some(StageStatus::Done),
        "failed" => Some(StageStatus::Failed),
        "skipped" => Some(StageStatus::Skipped),
        "legacy_unverified" => Some(StageStatus::LegacyUnverified),
        _ => None,
    }
}

fn read_meta(conn: &Connection) -> CatalogMeta {
    let Ok(Some(raw)) = SearchRepo::get_setting(conn, META_KEY) else {
        return CatalogMeta::default();
    };
    serde_json::from_str(&raw).unwrap_or_else(|error| {
        tracing::warn!(error = %error, "invalid catalog metadata in library.db; using defaults");
        CatalogMeta::default()
    })
}

fn write_meta(conn: &Connection, meta: &CatalogMeta) -> Result<(), UvError> {
    let raw = serde_json::to_string(meta)
        .map_err(|error| UvError::Database(format!("serialize catalog metadata: {error}")))?;
    SearchRepo::set_setting(conn, META_KEY, &raw)
}

/// Library-level fields of `catalog` that have no dedicated `uv-db` table.
fn catalog_meta(catalog: &LibraryCatalog) -> CatalogMeta {
    CatalogMeta {
        library_id: catalog.library_id.as_str().to_owned(),
        name: catalog.name.clone(),
        roots: catalog
            .roots
            .iter()
            .map(|root| normalize_local_path(root))
            .collect(),
        paused: catalog.paused,
        next_asset_id: catalog.next_asset_id,
        next_tag_id: catalog.next_tag_id,
        next_person_id: catalog.next_person_id,
        next_face_id: catalog.next_face_id,
        smart_folders: catalog.smart_folders.clone(),
        custom_tags: catalog.custom_tags.clone(),
    }
}

fn read_asset_id_map(conn: &Connection) -> HashMap<AssetId, AssetId> {
    let Ok(Some(raw)) = SearchRepo::get_setting(conn, ASSET_ID_MAP_KEY) else {
        return HashMap::new();
    };
    serde_json::from_str(&raw).unwrap_or_else(|error| {
        tracing::warn!(error = %error, "invalid asset id map in library.db; using row ids");
        HashMap::new()
    })
}

fn write_asset_id_map(
    conn: &Connection,
    id_map: &HashMap<AssetId, AssetId>,
) -> Result<(), UvError> {
    let raw = serde_json::to_string(id_map)
        .map_err(|error| UvError::Database(format!("serialize asset id map: {error}")))?;
    SearchRepo::set_setting(conn, ASSET_ID_MAP_KEY, &raw)
}

fn upsert_volume(conn: &Connection, root: &Path) -> Result<(), UvError> {
    let label = root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| path_to_db(root));
    upsert_fixed_volume(conn, &root_volume_id(root), &label, Some(&path_to_db(root)))
}

fn upsert_fixed_volume(
    conn: &Connection,
    id: &str,
    label: &str,
    mount_path: Option<&str>,
) -> Result<(), UvError> {
    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: id.to_owned(),
            label: label.to_owned(),
            kind: VolumeKind::Fixed,
            serial: None,
            mount_path: mount_path.map(str::to_owned),
            fs: None,
            total_bytes: None,
            free_bytes: None,
            last_seen_at: None,
            state: VolumeState::Online,
        },
    )
}

fn root_volume_id(root: &Path) -> String {
    format!(
        "{VOLUME_ROOT_PREFIX}{}",
        path_to_db(&normalize_local_path(root))
    )
}

/// Volume id this store assigns to assets under `root` (`root:<path>`), shared with the ingest
/// orchestrator so both write the same `(volume_id, rel_path)` rows (F2.8).
pub(super) fn volume_id_for_root(root: &Path) -> String {
    root_volume_id(root)
}

/// Reconstructs `adult_score` for assets whose tag stage already ran (F3.8).
///
/// The `uv-ingest` pipeline writes the calibrated AI tags with `asset_tags.confidence` and the
/// scorer `model_id`, but it does not write the adult score. This app-side pass rebuilds it
/// without re-running any model:
///
/// 1. one query collects the AI tags (name + confidence) of every asset whose `tags` stage is
///    `done` and whose `adult_score` is still NULL;
/// 2. adult dictionary terms become [`uv_ml::TagScore`]s through [`uv_ml::adult_tag_score`];
/// 3. only assets with actual adult evidence need the existing `thumb256` derivative, from which
///    the skin-proportion corroboration is measured;
/// 4. the score and provenance are written with [`AssetRepo::set_adult_score`].
///
/// Assets without a completed tag stage or without AI tags stay NULL. The pass is best effort: a
/// missing/unreadable thumbnail just contributes a zero skin cue. It never blocks indexing and
/// never deletes, hides or reorders anything.
pub fn backfill_adult_scores(
    db: &DbHandle,
    cache_dir: &Path,
    cancel: &CancelToken,
) -> Result<usize, UvError> {
    let mut pending: Vec<(AssetId, f32, Option<String>)> = Vec::new();
    {
        let conn = db.read_conn()?;
        let mut stmt = conn
            .prepare(
                "
                SELECT at.asset_id, t.name, at.confidence, at.model_id
                FROM asset_tags at
                JOIN tags t ON t.id = at.tag_id
                JOIN assets a ON a.id = at.asset_id
                WHERE a.adult_score IS NULL
                  AND at.source <> 'manual'
                  AND at.confidence IS NOT NULL
                  AND EXISTS (
                    SELECT 1 FROM asset_stage_status s
                    WHERE s.asset_id = a.id AND s.stage = 'tags' AND s.status = 'done'
                  )
                ORDER BY at.asset_id
                ",
            )
            .map_err(db_err)?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, AssetId>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f64>(2)?,
                    row.get::<_, Option<String>>(3)?,
                ))
            })
            .map_err(db_err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(db_err)?;

        let mut grouped: Vec<(AssetId, Vec<uv_ml::TagScore>, Option<String>)> = Vec::new();
        for (asset_id, name, confidence, tag_model) in rows {
            if cancel.is_cancelled() {
                return Ok(0);
            }
            if grouped.last().map(|group| group.0) != Some(asset_id) {
                grouped.push((asset_id, Vec::new(), None));
            }
            let Some(group) = grouped.last_mut() else {
                continue;
            };
            if group.2.is_none() {
                group.2 = tag_model.filter(|model| !model.trim().is_empty());
            }
            if let Some(score) = adult_tag_score(&name, confidence as f32) {
                group.1.push(score);
            }
        }

        for (asset_id, tags, model) in grouped {
            if cancel.is_cancelled() {
                return Ok(0);
            }
            // The skin cue only corroborates semantic evidence; without an adult tag the score is
            // exactly 0.0 and no image is decoded.
            let skin = if tags.iter().any(|tag| tag.is_adult) {
                thumb_skin_ratio(&conn, cache_dir, asset_id)
            } else {
                0.0
            };
            pending.push((
                asset_id,
                adult_score(&tags, skin),
                model.map(|model| adult_score_model_id(&model)),
            ));
        }
    }

    // Deterministic order for diagnostics and tests.
    pending.sort_by_key(|(asset_id, _, _)| *asset_id);

    if pending.is_empty() {
        return Ok(0);
    }
    let total = pending.len();
    db.write_bulk(move |conn| {
        for (asset_id, score, model) in &pending {
            AssetRepo::set_adult_score(conn, *asset_id, Some(*score), model.as_deref())?;
        }
        Ok(total)
    })
}

/// Skin-proportion cue read from the asset's existing `thumb256` derivative.
///
/// A missing derivative or an undecodable thumbnail returns `0.0`: the score then relies only on
/// the semantic tag evidence, never on an invented value.
fn thumb_skin_ratio(conn: &Connection, cache_dir: &Path, asset_id: AssetId) -> f32 {
    let Some(rel) = DerivativeRepo::list_for_asset(conn, asset_id)
        .ok()
        .and_then(|derivatives| {
            derivatives
                .into_iter()
                .find(|derivative| derivative.kind == DerivativeKind::Thumb256)
                .map(|derivative| derivative.rel_path)
        })
    else {
        return 0.0;
    };
    let Ok(image) = image::open(cache_dir.join(rel)) else {
        return 0.0;
    };
    let rgba = image.to_rgba8();
    let rgba = uv_core::RgbaImage {
        width: rgba.width(),
        height: rgba.height(),
        data: rgba.into_raw(),
    };
    skin_ratio(&rgba)
}

fn path_to_db(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn f32_vec(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _remainder) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn hex_decode(raw: &str) -> Option<Vec<u8>> {
    let raw = raw.trim();
    if raw.is_empty() || !raw.len().is_multiple_of(2) || !raw.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    let (pairs, _remainder) = raw.as_bytes().as_chunks::<2>();
    for pair in pairs {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        bytes.push(((hi << 4) | lo) as u8);
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trip_and_rejects_invalid_input() {
        let bytes = vec![0x00, 0x7f, 0xff, 0x10];
        let encoded = hex_encode(&bytes);
        assert_eq!(hex_decode(&encoded), Some(bytes));
        assert_eq!(hex_decode("abc"), None);
        assert_eq!(hex_decode("zz"), None);
        assert_eq!(hex_decode(""), None);
    }

    #[test]
    fn f32_bytes_round_trip() {
        let values = vec![1.0_f32, -0.5, 3.25];
        assert_eq!(f32_vec(&f32_bytes(&values)), values);
    }

    #[test]
    fn root_volume_id_normalizes_extended_paths() {
        assert_eq!(
            root_volume_id(std::path::Path::new(r"\\?\E:\download\pt1")),
            "root:E:/download/pt1"
        );
        assert_eq!(
            root_volume_id(std::path::Path::new(r"//?/E:/download/pt1")),
            "root:E:/download/pt1"
        );
    }

    #[test]
    fn db_location_prefers_the_longest_matching_root() {
        let roots = vec![
            std::path::PathBuf::from("C:/fotos"),
            std::path::PathBuf::from("C:/fotos/viagem"),
        ];
        let mut asset = CatalogAsset {
            path: std::path::PathBuf::from("C:/fotos/viagem/praia.jpg"),
            ..CatalogAsset::default()
        };
        let (volume, rel) = db_location(&roots, &asset, false);
        assert_eq!(volume, "root:C:/fotos/viagem");
        assert_eq!(rel, "praia.jpg");

        asset.path = std::path::PathBuf::from("D:/fora/a.jpg");
        let (volume, rel) = db_location(&roots, &asset, false);
        assert_eq!(volume, VOLUME_UNROOTED);
        assert_eq!(rel, "D:/fora/a.jpg");

        let (volume, rel) = db_location(&roots, &asset, true);
        assert_eq!(volume, VOLUME_DETACHED);
        assert_eq!(rel, "D:/fora/a.jpg");
    }
}
