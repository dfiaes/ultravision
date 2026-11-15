use crate::error::{SqliteResultExt, with_savepoint};
use crate::repos::asset::AssetRepo;
use rusqlite::{Connection, params};
use uv_core::{AssetId, PlaceId, TagId, UvError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagRecord {
    pub id: TagId,
    pub name: String,
    pub color: Option<String>,
    pub kind: String,
    pub created_at: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewPlace {
    pub name: String,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub radius_m: Option<i32>,
    pub kind: Option<String>,
    pub source: Option<String>,
    pub created_at: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlbumRecord {
    pub id: i64,
    pub name: String,
    pub kind: String,
    pub cover_asset_id: Option<AssetId>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmartFolderRecord {
    pub id: i64,
    pub name: String,
    pub query_json: String,
    pub created_at: i64,
    pub updated_at: i64,
}

pub struct TagAlbumRepo;

impl TagAlbumRepo {
    pub fn create_tag(
        conn: &Connection,
        name: &str,
        kind: &str,
        color: Option<&str>,
        now_ms: i64,
    ) -> Result<TagId, UvError> {
        conn.execute(
            "
            INSERT INTO tags (name, color, kind, created_at)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(name) DO UPDATE SET
              color = COALESCE(excluded.color, tags.color)
            ",
            params![name, color, kind, now_ms],
        )
        .map_db()?;

        conn.query_row("SELECT id FROM tags WHERE name = ?1", params![name], |r| {
            r.get(0)
        })
        .map_db()
    }

    pub fn tag_asset(
        conn: &Connection,
        asset_id: AssetId,
        tag_id: TagId,
        source: &str,
        confidence: Option<f64>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        Self::tag_asset_with_model(conn, asset_id, tag_id, source, confidence, None, now_ms)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tag_asset_with_model(
        conn: &Connection,
        asset_id: AssetId,
        tag_id: TagId,
        source: &str,
        confidence: Option<f64>,
        model_id: Option<&str>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "tag_asset", || {
            conn.execute(
                "
                INSERT INTO asset_tags
                  (asset_id, tag_id, source, confidence, model_id, created_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                ON CONFLICT(asset_id, tag_id) DO UPDATE SET
                  source = excluded.source,
                  confidence = excluded.confidence,
                  model_id = excluded.model_id
                ",
                params![asset_id, tag_id, source, confidence, model_id, now_ms],
            )
            .map_db()?;
            AssetRepo::refresh_fts(conn, asset_id)
        })
    }

    /// Adds an AI tag without ever overwriting a manual one (F3.3).
    ///
    /// `asset_tags` holds one row per `(asset_id, tag_id)` and the user owns `source = 'manual'`.
    /// This method inserts a new `source = 'ai'` row, refreshes `confidence`/`model_id` only when
    /// the existing row is already AI-produced, and leaves manual tags untouched. Returns `true`
    /// when a row was inserted or refreshed.
    pub fn tag_asset_ai(
        conn: &Connection,
        asset_id: AssetId,
        tag_id: TagId,
        confidence: Option<f64>,
        model_id: &str,
        now_ms: i64,
    ) -> Result<bool, UvError> {
        with_savepoint(conn, "tag_asset_ai", || {
            let changed = conn
                .execute(
                    "
                    INSERT INTO asset_tags
                      (asset_id, tag_id, source, confidence, model_id, created_at)
                    VALUES (?1, ?2, 'ai', ?3, ?4, ?5)
                    ON CONFLICT(asset_id, tag_id) DO UPDATE SET
                      confidence = excluded.confidence,
                      model_id = excluded.model_id
                    WHERE asset_tags.source = 'ai'
                    ",
                    params![asset_id, tag_id, confidence, model_id, now_ms],
                )
                .map_db()?;
            if changed > 0 {
                AssetRepo::refresh_fts(conn, asset_id)?;
            }
            Ok(changed > 0)
        })
    }

    pub fn untag_asset(conn: &Connection, asset_id: AssetId, tag_id: TagId) -> Result<(), UvError> {
        with_savepoint(conn, "untag_asset", || {
            conn.execute(
                "DELETE FROM asset_tags WHERE asset_id = ?1 AND tag_id = ?2",
                params![asset_id, tag_id],
            )
            .map_db()?;
            AssetRepo::refresh_fts(conn, asset_id)
        })
    }

    /// Removes tags no longer linked to any asset (catalog sync cleanup).
    pub fn delete_unused_tags(conn: &Connection) -> Result<usize, UvError> {
        conn.execute(
            "DELETE FROM tags WHERE NOT EXISTS (SELECT 1 FROM asset_tags at WHERE at.tag_id = tags.id)",
            [],
        )
        .map_db()
    }

    pub fn list_tags_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<TagRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT t.id, t.name, t.color, t.kind, t.created_at
                FROM tags t
                JOIN asset_tags at ON at.tag_id = t.id
                WHERE at.asset_id = ?1
                ORDER BY t.name
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], |r| {
                Ok(TagRecord {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    color: r.get(2)?,
                    kind: r.get(3)?,
                    created_at: r.get(4)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn create_place(conn: &Connection, place: &NewPlace) -> Result<PlaceId, UvError> {
        conn.execute(
            "
            INSERT INTO places (name, lat, lon, radius_m, kind, source, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(name) DO UPDATE SET
              lat = COALESCE(excluded.lat, places.lat),
              lon = COALESCE(excluded.lon, places.lon)
            ",
            params![
                place.name,
                place.lat,
                place.lon,
                place.radius_m,
                place.kind,
                place.source,
                place.created_at,
            ],
        )
        .map_db()?;
        conn.query_row(
            "SELECT id FROM places WHERE name = ?1",
            params![place.name],
            |r| r.get(0),
        )
        .map_db()
    }

    pub fn link_asset_place(
        conn: &Connection,
        asset_id: AssetId,
        place_id: PlaceId,
        confidence: Option<f64>,
        source: Option<&str>,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "link_place", || {
            conn.execute(
                "
                INSERT INTO asset_places (asset_id, place_id, confidence, source)
                VALUES (?1, ?2, ?3, ?4)
                ON CONFLICT(asset_id, place_id) DO UPDATE SET
                  confidence = excluded.confidence,
                  source = excluded.source
                ",
                params![asset_id, place_id, confidence, source],
            )
            .map_db()?;
            AssetRepo::refresh_fts(conn, asset_id)
        })
    }

    pub fn create_album(
        conn: &Connection,
        name: &str,
        kind: &str,
        cover_asset_id: Option<AssetId>,
        now_ms: i64,
    ) -> Result<i64, UvError> {
        conn.execute(
            "
            INSERT INTO albums (name, kind, cover_asset_id, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?4)
            ",
            params![name, kind, cover_asset_id, now_ms],
        )
        .map_db()?;
        Ok(conn.last_insert_rowid())
    }

    pub fn add_asset_to_album(
        conn: &Connection,
        album_id: i64,
        asset_id: AssetId,
        position: Option<i32>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        conn.execute(
            "
            INSERT INTO album_assets (album_id, asset_id, position, added_at)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(album_id, asset_id) DO UPDATE SET
              position = COALESCE(excluded.position, album_assets.position)
            ",
            params![album_id, asset_id, position, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    pub fn list_albums(conn: &Connection) -> Result<Vec<AlbumRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "SELECT id, name, kind, cover_asset_id, created_at, updated_at FROM albums ORDER BY name",
            )
            .map_db()?;
        let rows = stmt
            .query_map([], |r| {
                Ok(AlbumRecord {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    kind: r.get(2)?,
                    cover_asset_id: r.get(3)?,
                    created_at: r.get(4)?,
                    updated_at: r.get(5)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn list_album_assets(conn: &Connection, album_id: i64) -> Result<Vec<AssetId>, UvError> {
        let mut stmt = conn
            .prepare(
                "SELECT asset_id FROM album_assets WHERE album_id = ?1 ORDER BY COALESCE(position, 2147483647), added_at",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![album_id], |r| r.get(0))
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn create_smart_folder(
        conn: &Connection,
        name: &str,
        query_json: &str,
        now_ms: i64,
    ) -> Result<i64, UvError> {
        conn.execute(
            "
            INSERT INTO smart_folders (name, query_json, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?3)
            ",
            params![name, query_json, now_ms],
        )
        .map_db()?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_smart_folders(conn: &Connection) -> Result<Vec<SmartFolderRecord>, UvError> {
        let mut stmt = conn
            .prepare("SELECT id, name, query_json, created_at, updated_at FROM smart_folders ORDER BY name")
            .map_db()?;
        let rows = stmt
            .query_map([], |r| {
                Ok(SmartFolderRecord {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    query_json: r.get(2)?,
                    created_at: r.get(3)?,
                    updated_at: r.get(4)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }
}
