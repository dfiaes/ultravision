use crate::error::{OptionalExt, SqliteResultExt, with_savepoint};
use crate::repos::asset::AssetRepo;
use rusqlite::{Connection, params};
use uv_core::{AssetId, FaceId, FrameId, PersonId, SceneId, TsMs, UvError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersonRecord {
    pub id: PersonId,
    pub name: String,
    pub cover_face_id: Option<FaceId>,
    pub hidden: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PersonSummary {
    pub id: PersonId,
    pub name: String,
    pub cover_face_id: Option<FaceId>,
    pub cover_asset_id: Option<AssetId>,
    pub hidden: bool,
    pub face_count: i64,
    pub asset_count: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewFace {
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub det_confidence: Option<f64>,
    pub quality: Option<f64>,
    pub blur_score: Option<f64>,
    pub pose_yaw: Option<f64>,
    pub pose_pitch: Option<f64>,
    pub embedding_model: String,
    pub person_id: Option<PersonId>,
    pub cluster_id: Option<i64>,
    pub cluster_conf: Option<f64>,
    pub created_at: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FaceRecord {
    pub id: FaceId,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub det_confidence: Option<f64>,
    pub quality: Option<f64>,
    pub blur_score: Option<f64>,
    pub pose_yaw: Option<f64>,
    pub pose_pitch: Option<f64>,
    pub embedding_model: String,
    pub person_id: Option<PersonId>,
    pub cluster_id: Option<i64>,
    pub cluster_conf: Option<f64>,
    /// The user pinned this face to `person_id` (merged/verified identity).
    pub locked_person: bool,
    pub created_at: i64,
}

pub struct PersonFaceRepo;

impl PersonFaceRepo {
    pub fn create_person(conn: &Connection, name: &str, now_ms: i64) -> Result<PersonId, UvError> {
        conn.execute(
            "
            INSERT INTO people (name, hidden, created_at, updated_at)
            VALUES (?1, 0, ?2, ?2)
            ON CONFLICT(name) DO UPDATE SET updated_at = excluded.updated_at
            ",
            params![name, now_ms],
        )
        .map_db()?;

        conn.query_row(
            "SELECT id FROM people WHERE name = ?1",
            params![name],
            |r| r.get(0),
        )
        .map_db()
    }

    pub fn rename_person(
        conn: &Connection,
        id: PersonId,
        new_name: &str,
        now_ms: i64,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "person_rename", || {
            conn.execute(
                "UPDATE people SET name = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, new_name, now_ms],
            )
            .map_db()?;

            let mut stmt = conn
                .prepare("SELECT DISTINCT asset_id FROM faces WHERE person_id = ?1")
                .map_db()?;
            let asset_ids: Vec<AssetId> = stmt
                .query_map(params![id], |r| r.get(0))
                .map_db()?
                .collect::<Result<Vec<_>, _>>()
                .map_db()?;

            for asset_id in asset_ids {
                AssetRepo::refresh_fts(conn, asset_id)?;
            }
            Ok(())
        })
    }

    pub fn get_person(conn: &Connection, id: PersonId) -> Result<Option<PersonRecord>, UvError> {
        conn.query_row(
            "SELECT id, name, cover_face_id, hidden, created_at, updated_at FROM people WHERE id = ?1",
            params![id],
            row_to_person,
        )
        .optional()
        .map_db()
    }

    pub fn list_people(conn: &Connection) -> Result<Vec<PersonRecord>, UvError> {
        let mut stmt = conn
            .prepare("SELECT id, name, cover_face_id, hidden, created_at, updated_at FROM people ORDER BY name")
            .map_db()?;
        let rows = stmt
            .query_map([], row_to_person)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn insert_face(conn: &Connection, face: &NewFace) -> Result<FaceId, UvError> {
        with_savepoint(conn, "face_insert", || {
            conn.execute(
                "
                INSERT INTO faces (
                  asset_id, scene_id, frame_id, ts_ms, x1, y1, x2, y2,
                  det_confidence, quality, blur_score, pose_yaw, pose_pitch,
                  embedding_model, person_id, cluster_id, cluster_conf, created_at
                ) VALUES (
                  ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                  ?9, ?10, ?11, ?12, ?13,
                  ?14, ?15, ?16, ?17, ?18
                )
                ",
                params![
                    face.asset_id,
                    face.scene_id,
                    face.frame_id,
                    face.ts_ms,
                    face.x1,
                    face.y1,
                    face.x2,
                    face.y2,
                    face.det_confidence,
                    face.quality,
                    face.blur_score,
                    face.pose_yaw,
                    face.pose_pitch,
                    face.embedding_model,
                    face.person_id,
                    face.cluster_id,
                    face.cluster_conf,
                    face.created_at,
                ],
            )
            .map_db()?;
            let face_id = conn.last_insert_rowid();
            if face.person_id.is_some() {
                AssetRepo::refresh_fts(conn, face.asset_id)?;
            }
            Ok(face_id)
        })
    }

    pub fn assign_face(
        conn: &Connection,
        face_id: FaceId,
        person_id: PersonId,
        now_ms: i64,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "face_assign", || {
            let asset_id: AssetId = conn
                .query_row(
                    "SELECT asset_id FROM faces WHERE id = ?1",
                    params![face_id],
                    |r| r.get(0),
                )
                .map_db()?;

            conn.execute(
                "UPDATE faces SET person_id = ?2 WHERE id = ?1",
                params![face_id, person_id],
            )
            .map_db()?;
            conn.execute(
                "INSERT INTO face_feedback (face_id, person_id, action, created_at) VALUES (?1, ?2, 'assign', ?3)",
                params![face_id, person_id, now_ms],
            )
            .map_db()?;

            AssetRepo::refresh_fts(conn, asset_id)
        })
    }

    /// Sets the `locked_person` flag: the user pinned this face to its person (F2.13).
    pub fn set_face_locked(
        conn: &Connection,
        face_id: FaceId,
        locked: bool,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE faces SET locked_person = ?2 WHERE id = ?1",
            params![face_id, i64::from(locked)],
        )
        .map_db()?;
        Ok(())
    }

    pub fn reject_face(
        conn: &Connection,
        face_id: FaceId,
        person_id: PersonId,
        now_ms: i64,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "face_reject", || {
            let asset_id: AssetId = conn
                .query_row(
                    "SELECT asset_id FROM faces WHERE id = ?1",
                    params![face_id],
                    |r| r.get(0),
                )
                .map_db()?;

            conn.execute(
                "UPDATE faces SET person_id = NULL WHERE id = ?1 AND person_id = ?2",
                params![face_id, person_id],
            )
            .map_db()?;
            conn.execute(
                "INSERT INTO face_feedback (face_id, person_id, action, created_at) VALUES (?1, ?2, 'reject', ?3)",
                params![face_id, person_id, now_ms],
            )
            .map_db()?;

            AssetRepo::refresh_fts(conn, asset_id)
        })
    }

    /// Deletes every face of `asset_id` (feedback rows cascade) and refreshes the asset FTS.
    pub fn delete_faces_for_asset(conn: &Connection, asset_id: AssetId) -> Result<usize, UvError> {
        with_savepoint(conn, "faces_delete_asset", || {
            let removed = conn
                .execute("DELETE FROM faces WHERE asset_id = ?1", params![asset_id])
                .map_db()?;
            AssetRepo::refresh_fts(conn, asset_id)?;
            Ok(removed)
        })
    }

    /// Deletes people that are not in `keep` (catalog sync cleanup).
    pub fn delete_people_except(conn: &Connection, keep: &[PersonId]) -> Result<usize, UvError> {
        if keep.is_empty() {
            return conn.execute("DELETE FROM people", []).map_db();
        }
        let placeholders: Vec<String> = (1..=keep.len()).map(|i| format!("?{i}")).collect();
        let sql = format!(
            "DELETE FROM people WHERE id NOT IN ({})",
            placeholders.join(", ")
        );
        conn.execute(&sql, rusqlite::params_from_iter(keep.iter().copied()))
            .map_db()
    }

    pub fn list_faces_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<FaceRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT
                  id, asset_id, scene_id, frame_id, ts_ms, x1, y1, x2, y2,
                  det_confidence, quality, blur_score, pose_yaw, pose_pitch,
                  embedding_model, person_id, cluster_id, cluster_conf, created_at, locked_person
                FROM faces WHERE asset_id = ?1 ORDER BY id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], row_to_face)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn list_faces_in_scene(
        conn: &Connection,
        scene_id: SceneId,
    ) -> Result<Vec<FaceRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT
                  id, asset_id, scene_id, frame_id, ts_ms, x1, y1, x2, y2,
                  det_confidence, quality, blur_score, pose_yaw, pose_pitch,
                  embedding_model, person_id, cluster_id, cluster_conf, created_at, locked_person
                FROM faces WHERE scene_id = ?1 ORDER BY id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![scene_id], row_to_face)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn set_cover_face(
        conn: &Connection,
        person_id: PersonId,
        face_id: FaceId,
        now_ms: i64,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE people SET cover_face_id = ?2, updated_at = ?3 WHERE id = ?1",
            params![person_id, face_id, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    pub fn list_people_with_counts(
        conn: &Connection,
        include_hidden: bool,
    ) -> Result<Vec<PersonSummary>, UvError> {
        let where_sql = if include_hidden {
            ""
        } else {
            "WHERE p.hidden = 0"
        };
        let sql = format!(
            "
            SELECT
              p.id,
              p.name,
              p.cover_face_id,
              COALESCE(cf.asset_id, (SELECT f2.asset_id FROM faces f2 WHERE f2.person_id = p.id ORDER BY COALESCE(f2.quality, f2.det_confidence, 0.0) DESC, f2.id ASC LIMIT 1)),
              p.hidden,
              COUNT(f.id) AS face_count,
              COUNT(DISTINCT f.asset_id) AS asset_count,
              p.created_at,
              p.updated_at
            FROM people p
            LEFT JOIN faces f ON f.person_id = p.id
            LEFT JOIN faces cf ON cf.id = p.cover_face_id
            {where_sql}
            GROUP BY p.id
            ORDER BY asset_count DESC, face_count DESC, p.name ASC
            "
        );
        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map([], |r| {
                let hidden_i: i64 = r.get(4)?;
                Ok(PersonSummary {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    cover_face_id: r.get(2)?,
                    cover_asset_id: r.get(3)?,
                    hidden: hidden_i != 0,
                    face_count: r.get(5)?,
                    asset_count: r.get(6)?,
                    created_at: r.get(7)?,
                    updated_at: r.get(8)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }
}

fn row_to_person(row: &rusqlite::Row<'_>) -> Result<PersonRecord, rusqlite::Error> {
    let hidden_i: i64 = row.get(3)?;
    Ok(PersonRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        cover_face_id: row.get(2)?,
        hidden: hidden_i != 0,
        created_at: row.get(4)?,
        updated_at: row.get(5)?,
    })
}

fn row_to_face(row: &rusqlite::Row<'_>) -> Result<FaceRecord, rusqlite::Error> {
    let locked_person_i: i64 = row.get(19)?;
    Ok(FaceRecord {
        id: row.get(0)?,
        asset_id: row.get(1)?,
        scene_id: row.get(2)?,
        frame_id: row.get(3)?,
        ts_ms: row.get(4)?,
        x1: row.get(5)?,
        y1: row.get(6)?,
        x2: row.get(7)?,
        y2: row.get(8)?,
        det_confidence: row.get(9)?,
        quality: row.get(10)?,
        blur_score: row.get(11)?,
        pose_yaw: row.get(12)?,
        pose_pitch: row.get(13)?,
        embedding_model: row.get(14)?,
        person_id: row.get(15)?,
        cluster_id: row.get(16)?,
        cluster_conf: row.get(17)?,
        locked_person: locked_person_i != 0,
        created_at: row.get(18)?,
    })
}
