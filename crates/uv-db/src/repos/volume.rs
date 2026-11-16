use crate::error::{OptionalExt, SqliteResultExt};
use rusqlite::{Connection, params};
use uv_core::{UvError, VolumeKind, VolumeState};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeRecord {
    pub id: String,
    pub label: String,
    pub kind: VolumeKind,
    pub serial: Option<String>,
    pub mount_path: Option<String>,
    pub fs: Option<String>,
    pub total_bytes: Option<i64>,
    pub free_bytes: Option<i64>,
    pub last_seen_at: Option<i64>,
    pub state: VolumeState,
}

pub struct VolumeRepo;

impl VolumeRepo {
    pub fn upsert(conn: &Connection, vol: &VolumeRecord) -> Result<(), UvError> {
        conn.execute(
            "
            INSERT INTO volumes (
              id, label, kind, serial, mount_path, fs, total_bytes, free_bytes, last_seen_at, state
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
            ON CONFLICT(id) DO UPDATE SET
              label = excluded.label,
              kind = excluded.kind,
              serial = excluded.serial,
              mount_path = excluded.mount_path,
              fs = excluded.fs,
              total_bytes = excluded.total_bytes,
              free_bytes = excluded.free_bytes,
              last_seen_at = excluded.last_seen_at,
              state = excluded.state
            ",
            params![
                vol.id,
                vol.label,
                kind_to_str(vol.kind),
                vol.serial,
                vol.mount_path,
                vol.fs,
                vol.total_bytes,
                vol.free_bytes,
                vol.last_seen_at,
                state_to_str(vol.state),
            ],
        )
        .map_db()?;
        Ok(())
    }

    pub fn get(conn: &Connection, id: &str) -> Result<Option<VolumeRecord>, UvError> {
        conn.query_row(
            "
            SELECT id, label, kind, serial, mount_path, fs, total_bytes, free_bytes, last_seen_at, state
            FROM volumes WHERE id = ?1
            ",
            params![id],
            row_to_volume,
        )
        .optional()
        .map_db()
    }

    pub fn list(conn: &Connection) -> Result<Vec<VolumeRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, label, kind, serial, mount_path, fs, total_bytes, free_bytes, last_seen_at, state
                FROM volumes ORDER BY label, id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map([], row_to_volume)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn set_state(
        conn: &Connection,
        id: &str,
        state: VolumeState,
        last_seen_at: Option<i64>,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE volumes SET state = ?2, last_seen_at = COALESCE(?3, last_seen_at) WHERE id = ?1",
            params![id, state_to_str(state), last_seen_at],
        )
        .map_db()?;
        Ok(())
    }

    pub fn delete(conn: &Connection, id: &str) -> Result<(), UvError> {
        conn.execute("DELETE FROM volumes WHERE id = ?1", params![id])
            .map_db()?;
        Ok(())
    }

    /// Deletes `root:` volumes that are not in `keep` and no longer own any asset.
    ///
    /// Used after the user removes/ejects a root: the assets are moved to `vol-detached` first, so
    /// the old volume row is dead. Rows still referenced by an asset are preserved (defensive).
    pub fn delete_unused_root_volumes(
        conn: &Connection,
        keep: &[String],
    ) -> Result<usize, UvError> {
        let mut sql = String::from(
            "DELETE FROM volumes
             WHERE id LIKE 'root:%'
               AND NOT EXISTS (SELECT 1 FROM assets a WHERE a.volume_id = volumes.id)",
        );
        if !keep.is_empty() {
            sql.push_str(" AND id NOT IN (");
            sql.push_str(&vec!["?"; keep.len()].join(","));
            sql.push(')');
        }
        let mut stmt = conn.prepare(&sql).map_db()?;
        let removed = stmt
            .execute(rusqlite::params_from_iter(keep.iter()))
            .map_db()?;
        Ok(removed)
    }
}

fn row_to_volume(row: &rusqlite::Row<'_>) -> Result<VolumeRecord, rusqlite::Error> {
    let kind_s: String = row.get(2)?;
    let state_s: String = row.get(9)?;
    Ok(VolumeRecord {
        id: row.get(0)?,
        label: row.get(1)?,
        kind: str_to_kind(&kind_s),
        serial: row.get(3)?,
        mount_path: row.get(4)?,
        fs: row.get(5)?,
        total_bytes: row.get(6)?,
        free_bytes: row.get(7)?,
        last_seen_at: row.get(8)?,
        state: str_to_state(&state_s),
    })
}

fn kind_to_str(k: VolumeKind) -> &'static str {
    match k {
        VolumeKind::Fixed => "fixed",
        VolumeKind::Removable => "removable",
        VolumeKind::Network => "network",
    }
}

fn str_to_kind(s: &str) -> VolumeKind {
    match s {
        "removable" => VolumeKind::Removable,
        "network" => VolumeKind::Network,
        _ => VolumeKind::Fixed,
    }
}

fn state_to_str(s: VolumeState) -> &'static str {
    match s {
        VolumeState::Online => "online",
        VolumeState::Offline => "offline",
        VolumeState::ReadOnly => "read_only",
        VolumeState::Error => "error",
    }
}

fn str_to_state(s: &str) -> VolumeState {
    match s {
        "offline" => VolumeState::Offline,
        "read_only" => VolumeState::ReadOnly,
        "error" => VolumeState::Error,
        _ => VolumeState::Online,
    }
}
