//! Undo log for person merges (F3.9).
//!
//! `MergePeople` is destructive: it moves every face of the source people into the target and
//! deletes the source rows. [`PersonMergeRepo`] records exactly what moved so `UndoMerge` can put
//! the faces back and re-create the source person with its old name.

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use uv_core::{AssetId, FaceId, PersonId, UvError};

use crate::error::{OptionalExt, SqliteResultExt};

/// Previous state of one face moved by a merge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MergeFaceState {
    pub face_id: FaceId,
    /// Asset the face belongs to. `None` for rows written before the field existed.
    #[serde(default)]
    pub asset_id: Option<AssetId>,
    /// Normalized `[x1, y1, largura, altura]`, used to find the face again after the app reloaded
    /// its catalog from `library.db` (a full save re-creates face rows with new ids).
    #[serde(default)]
    pub bbox: [f32; 4],
    /// Person the face belonged to before the merge.
    pub person_id: Option<PersonId>,
    /// `locked_person` before the merge.
    pub locked: bool,
}

impl MergeFaceState {
    /// True when `face` is the recorded face, by id or (after a reload) by bbox on the same asset.
    #[must_use]
    pub fn matches(&self, asset_id: AssetId, face_id: FaceId, bbox: [f32; 4]) -> bool {
        if self.face_id == face_id {
            return true;
        }
        if self.asset_id != Some(asset_id) {
            return false;
        }
        let close = |a: f32, b: f32| (a - b).abs() <= 0.02;
        close(self.bbox[0], bbox[0])
            && close(self.bbox[1], bbox[1])
            && close(self.bbox[2], bbox[2])
            && close(self.bbox[3], bbox[3])
    }
}

/// One recorded `MergePeople`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonMergeRecord {
    pub id: i64,
    pub target_person_id: PersonId,
    pub source_person_id: PersonId,
    pub source_name: String,
    pub faces: Vec<MergeFaceState>,
    pub created_at: i64,
    pub undone_at: Option<i64>,
}

impl PersonMergeRecord {
    /// True when the merge was already undone.
    #[must_use]
    pub fn is_undone(&self) -> bool {
        self.undone_at.is_some()
    }
}

/// Input of [`PersonMergeRepo::insert`].
#[derive(Clone, Debug, PartialEq)]
pub struct NewPersonMerge {
    pub target_person_id: PersonId,
    pub source_person_id: PersonId,
    pub source_name: String,
    pub faces: Vec<MergeFaceState>,
    pub created_at: i64,
}

pub struct PersonMergeRepo;

impl PersonMergeRepo {
    /// Appends one merge to the undo log and returns its id.
    pub fn insert(conn: &Connection, merge: &NewPersonMerge) -> Result<i64, UvError> {
        let faces_json = serde_json::to_string(&merge.faces)
            .map_err(|e| UvError::Database(format!("serialize merge faces: {e}")))?;
        conn.execute(
            "
            INSERT INTO person_merges
              (target_person_id, source_person_id, source_name, faces_json, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ",
            params![
                merge.target_person_id,
                merge.source_person_id,
                merge.source_name,
                faces_json,
                merge.created_at,
            ],
        )
        .map_db()?;
        Ok(conn.last_insert_rowid())
    }

    pub fn get(conn: &Connection, id: i64) -> Result<Option<PersonMergeRecord>, UvError> {
        conn.query_row(
            "
            SELECT id, target_person_id, source_person_id, source_name, faces_json, created_at,
                   undone_at
            FROM person_merges WHERE id = ?1
            ",
            params![id],
            row_to_merge,
        )
        .optional()
        .map_db()
    }

    /// Most recent merges first, so the UI can offer "desfazer" for the last one.
    pub fn list_recent(conn: &Connection, limit: usize) -> Result<Vec<PersonMergeRecord>, UvError> {
        let limit = i64::try_from(limit.max(1)).unwrap_or(i64::MAX);
        let mut stmt = conn
            .prepare(
                "
                SELECT id, target_person_id, source_person_id, source_name, faces_json, created_at,
                       undone_at
                FROM person_merges ORDER BY id DESC LIMIT ?1
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![limit], row_to_merge)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Stamps `undone_at`; returns `false` when the merge does not exist or was already undone.
    pub fn mark_undone(conn: &Connection, id: i64, now_ms: i64) -> Result<bool, UvError> {
        let changed = conn
            .execute(
                "UPDATE person_merges SET undone_at = ?2 WHERE id = ?1 AND undone_at IS NULL",
                params![id, now_ms],
            )
            .map_db()?;
        Ok(changed > 0)
    }
}

fn row_to_merge(row: &rusqlite::Row<'_>) -> Result<PersonMergeRecord, rusqlite::Error> {
    let faces_json: String = row.get(4)?;
    let faces: Vec<MergeFaceState> = serde_json::from_str(&faces_json).unwrap_or_default();
    Ok(PersonMergeRecord {
        id: row.get(0)?,
        target_person_id: row.get(1)?,
        source_person_id: row.get(2)?,
        source_name: row.get(3)?,
        faces,
        created_at: row.get(5)?,
        undone_at: row.get(6)?,
    })
}
