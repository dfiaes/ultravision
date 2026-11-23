//! Exact-duplicate links (F6.12).
//!
//! A duplicate keeps its own `assets` row and path, but resolves artifacts from the canonical row.
//! The only artifact physically copied is the visual vector (so kNN search can return the duplicate
//! without running the encoder again); everything else is read through `canonical_id`.

use std::collections::{HashMap, HashSet};

use rusqlite::{Connection, OptionalExtension, params, types::Value};
use uv_core::{AssetId, UvError};

use crate::repos::index_generation::IndexGenerationRepo;
use crate::{AssetRepo, error::SqliteResultExt, now_unix_ms};

pub struct AssetDuplicateRepo;

impl AssetDuplicateRepo {
    /// Marks `asset_id` as an exact duplicate of `canonical_id`.
    ///
    /// The link always points at the root canonical, so a duplicate of a duplicate cannot create a
    /// chain that loses the canonical's stage/face/derivative artifacts.
    pub fn set(
        conn: &Connection,
        asset_id: AssetId,
        canonical_id: AssetId,
        now_ms: i64,
    ) -> Result<(), UvError> {
        let canonical_id = Self::root_canonical(conn, canonical_id)?;
        if asset_id == canonical_id {
            return Err(UvError::InvalidInput(
                "um asset não pode ser duplicata de si mesmo".to_owned(),
            ));
        }
        conn.execute(
            "INSERT INTO asset_duplicates (asset_id, canonical_id, created_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(asset_id) DO UPDATE SET canonical_id = excluded.canonical_id",
            params![asset_id, canonical_id, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    /// Direct parent stored in `asset_duplicates`, without following chains.
    fn direct_canonical_of(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Option<AssetId>, UvError> {
        conn.query_row(
            "SELECT canonical_id FROM asset_duplicates WHERE asset_id = ?1",
            params![asset_id],
            |row| row.get(0),
        )
        .optional()
        .map_db()
    }

    /// Root canonical of `asset_id`, following any legacy chain. Returns `asset_id` itself when it
    /// is not a duplicate.
    pub fn root_canonical(conn: &Connection, asset_id: AssetId) -> Result<AssetId, UvError> {
        let mut current = asset_id;
        let mut seen = HashSet::new();
        loop {
            if !seen.insert(current) {
                return Err(UvError::InvalidInput(
                    "ciclo detectado nos vínculos de duplicata".to_owned(),
                ));
            }
            match Self::direct_canonical_of(conn, current)? {
                Some(parent) => current = parent,
                None => return Ok(current),
            }
        }
    }

    pub fn canonical_of(conn: &Connection, asset_id: AssetId) -> Result<Option<AssetId>, UvError> {
        let Some(direct) = Self::direct_canonical_of(conn, asset_id)? else {
            return Ok(None);
        };
        Ok(Some(Self::root_canonical(conn, direct)?))
    }

    /// Full duplicate -> canonical map, loaded once per catalog page/load.
    ///
    /// Legacy chains are flattened in memory so the load path always sees the root canonical.
    pub fn canonical_map(conn: &Connection) -> Result<HashMap<AssetId, AssetId>, UvError> {
        let mut stmt = conn
            .prepare("SELECT asset_id, canonical_id FROM asset_duplicates")
            .map_db()?;
        let direct = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .map_db()?
            .collect::<Result<HashMap<AssetId, AssetId>, _>>()
            .map_db()?;
        let mut resolved = HashMap::with_capacity(direct.len());
        for &asset_id in direct.keys() {
            let mut current = asset_id;
            let mut seen = HashSet::new();
            while let Some(&parent) = direct.get(&current) {
                if !seen.insert(current) {
                    return Err(UvError::InvalidInput(
                        "ciclo detectado nos vínculos de duplicata".to_owned(),
                    ));
                }
                current = parent;
            }
            resolved.insert(asset_id, current);
        }
        Ok(resolved)
    }

    pub fn remove(conn: &Connection, asset_id: AssetId) -> Result<(), UvError> {
        conn.execute(
            "DELETE FROM asset_duplicates WHERE asset_id = ?1",
            params![asset_id],
        )
        .map_db()?;
        Ok(())
    }

    /// Copies technical metadata, caption, adult score, tags and the visual vector from
    /// `canonical_id` to `asset_id`. Never copies user edits (rating/favorite/note).
    pub fn clone_artifacts(
        conn: &Connection,
        asset_id: AssetId,
        canonical_id: AssetId,
    ) -> Result<(), UvError> {
        let canonical_id = Self::root_canonical(conn, canonical_id)?;
        if asset_id == canonical_id {
            return Err(UvError::InvalidInput(
                "um asset não pode copiar artefatos de si mesmo".to_owned(),
            ));
        }
        let now_ms = now_unix_ms();
        conn.execute(
            "UPDATE assets SET
               phash = (SELECT phash FROM assets WHERE id = ?2),
               dominant_color = (SELECT dominant_color FROM assets WHERE id = ?2),
               aspect_ratio = (SELECT aspect_ratio FROM assets WHERE id = ?2),
               width = (SELECT width FROM assets WHERE id = ?2),
               height = (SELECT height FROM assets WHERE id = ?2),
               duration_ms = (SELECT duration_ms FROM assets WHERE id = ?2),
               orientation = (SELECT orientation FROM assets WHERE id = ?2),
               rotation = (SELECT rotation FROM assets WHERE id = ?2),
               has_audio = (SELECT has_audio FROM assets WHERE id = ?2),
               captured_at = (SELECT captured_at FROM assets WHERE id = ?2),
               captured_src = (SELECT captured_src FROM assets WHERE id = ?2),
               gps_lat = (SELECT gps_lat FROM assets WHERE id = ?2),
               gps_lon = (SELECT gps_lon FROM assets WHERE id = ?2),
               gps_alt = (SELECT gps_alt FROM assets WHERE id = ?2),
               camera_make = (SELECT camera_make FROM assets WHERE id = ?2),
               camera_model = (SELECT camera_model FROM assets WHERE id = ?2),
               lens = (SELECT lens FROM assets WHERE id = ?2),
               iso = (SELECT iso FROM assets WHERE id = ?2),
               f_number = (SELECT f_number FROM assets WHERE id = ?2),
               exposure = (SELECT exposure FROM assets WHERE id = ?2),
               focal_len = (SELECT focal_len FROM assets WHERE id = ?2),
               codec_video = (SELECT codec_video FROM assets WHERE id = ?2),
               codec_audio = (SELECT codec_audio FROM assets WHERE id = ?2),
               fps = (SELECT fps FROM assets WHERE id = ?2),
               bitrate_bps = (SELECT bitrate_bps FROM assets WHERE id = ?2),
               color_primaries = (SELECT color_primaries FROM assets WHERE id = ?2),
               hdr = (SELECT hdr FROM assets WHERE id = ?2),
               ai_caption = (SELECT ai_caption FROM assets WHERE id = ?2),
               preview_unavailable = (SELECT preview_unavailable FROM assets WHERE id = ?2),
               adult_score = (SELECT adult_score FROM assets WHERE id = ?2),
               adult_score_model = (SELECT adult_score_model FROM assets WHERE id = ?2),
               updated_at = ?3
             WHERE id = ?1",
            params![asset_id, canonical_id, now_ms],
        )
        .map_db()?;

        conn.execute(
            "INSERT OR IGNORE INTO asset_tags
               (asset_id, tag_id, source, confidence, model_id, created_at)
             SELECT ?1, tag_id, source, confidence, model_id, ?3
             FROM asset_tags WHERE asset_id = ?2",
            params![asset_id, canonical_id, now_ms],
        )
        .map_db()?;

        Self::clone_photo_visual(conn, asset_id, canonical_id, now_ms)?;
        AssetRepo::refresh_fts(conn, asset_id)?;
        Ok(())
    }

    fn clone_photo_visual(
        conn: &Connection,
        asset_id: AssetId,
        canonical_id: AssetId,
        now_ms: i64,
    ) -> Result<(), UvError> {
        let generation = IndexGenerationRepo::published_generation_if_supported(conn)?;
        let mut args: Vec<Value> = vec![Value::Integer(canonical_id)];
        let mut sql = String::from(
            "SELECT vec_rowid, model_id, dim, generation FROM vec_map
             WHERE space = 'visual' AND asset_id = ?1 AND ref_kind = 'photo'",
        );
        if let Some(generation) = generation {
            args.push(Value::Integer(generation));
            sql.push_str(&format!(" AND generation = ?{}", args.len()));
        }
        sql.push_str(" ORDER BY vec_rowid LIMIT 1");

        let source: Option<(i64, String, i64, i64)> = conn
            .query_row(&sql, rusqlite::params_from_iter(args), |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .optional()
            .map_db()?;
        let Some((source_rowid, model_id, dim, generation)) = source else {
            return Ok(());
        };
        conn.execute(
            "INSERT INTO vec_visual (embedding)
             SELECT embedding FROM vec_visual WHERE rowid = ?1",
            params![source_rowid],
        )
        .map_db()?;
        let new_rowid = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO vec_full_blobs (space, vec_rowid, asset_id, model_id, embedding_f16)
             SELECT 'visual', ?1, ?2, model_id, embedding_f16
             FROM vec_full_blobs WHERE space = 'visual' AND vec_rowid = ?3",
            params![new_rowid, asset_id, source_rowid],
        )
        .map_db()?;
        conn.execute(
            "INSERT INTO vec_map
               (space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms,
                model_id, dim, created_at, generation)
             VALUES ('visual', ?1, 'photo', ?2, ?2, NULL, NULL, NULL, ?3, ?4, ?5, ?6)",
            params![new_rowid, asset_id, model_id, dim, now_ms, generation],
        )
        .map_db()?;
        Ok(())
    }
}
