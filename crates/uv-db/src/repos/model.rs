use crate::error::{OptionalExt, SqliteResultExt};
use rusqlite::{Connection, params};
use uv_core::UvError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRecord {
    pub id: String,
    pub role: String,
    pub name: String,
    pub version: String,
    pub dtype: Option<String>,
    pub dim: Option<i32>,
    pub files_json: String,
    pub sha256: String,
    pub license: Option<String>,
    pub size_bytes: Option<i64>,
    pub state: String,
    pub installed_at: Option<i64>,
    pub meta_json: Option<String>,
}

pub struct ModelRepo;

impl ModelRepo {
    pub fn upsert(conn: &Connection, m: &ModelRecord) -> Result<(), UvError> {
        conn.execute(
            "
            INSERT INTO models (
              id, role, name, version, dtype, dim, files_json, sha256, license, size_bytes, state, installed_at, meta_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
            ON CONFLICT(id) DO UPDATE SET
              role = excluded.role,
              name = excluded.name,
              version = excluded.version,
              dtype = excluded.dtype,
              dim = excluded.dim,
              files_json = excluded.files_json,
              sha256 = excluded.sha256,
              license = excluded.license,
              size_bytes = excluded.size_bytes,
              state = excluded.state,
              installed_at = COALESCE(excluded.installed_at, models.installed_at),
              meta_json = excluded.meta_json
            ",
            params![
                m.id,
                m.role,
                m.name,
                m.version,
                m.dtype,
                m.dim,
                m.files_json,
                m.sha256,
                m.license,
                m.size_bytes,
                m.state,
                m.installed_at,
                m.meta_json,
            ],
        )
        .map_db()?;
        Ok(())
    }

    pub fn get(conn: &Connection, id: &str) -> Result<Option<ModelRecord>, UvError> {
        conn.query_row(
            "
            SELECT id, role, name, version, dtype, dim, files_json, sha256, license, size_bytes, state, installed_at, meta_json
            FROM models WHERE id = ?1
            ",
            params![id],
            row_to_model,
        )
        .optional()
        .map_db()
    }

    pub fn list(conn: &Connection) -> Result<Vec<ModelRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, role, name, version, dtype, dim, files_json, sha256, license, size_bytes, state, installed_at, meta_json
                FROM models ORDER BY role, id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map([], row_to_model)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn set_state(
        conn: &Connection,
        id: &str,
        state: &str,
        installed_at: Option<i64>,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE models SET state = ?2, installed_at = COALESCE(?3, installed_at) WHERE id = ?1",
            params![id, state, installed_at],
        )
        .map_db()?;
        Ok(())
    }
}

fn row_to_model(row: &rusqlite::Row<'_>) -> Result<ModelRecord, rusqlite::Error> {
    Ok(ModelRecord {
        id: row.get(0)?,
        role: row.get(1)?,
        name: row.get(2)?,
        version: row.get(3)?,
        dtype: row.get(4)?,
        dim: row.get(5)?,
        files_json: row.get(6)?,
        sha256: row.get(7)?,
        license: row.get(8)?,
        size_bytes: row.get(9)?,
        state: row.get(10)?,
        installed_at: row.get(11)?,
        meta_json: row.get(12)?,
    })
}
