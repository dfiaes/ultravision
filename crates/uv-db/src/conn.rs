use crate::error::{SqliteResultExt, now_unix_ms};
use rusqlite::{Connection, OpenFlags};
use sha2::{Digest, Sha256};
use std::path::Path;
use uv_core::UvError;

const MIGRATION_0001_NAME: &str = "0001_init";
const MIGRATION_0001_SQL: &str = include_str!("../migrations/0001_init.sql");
const MIGRATION_0002_NAME: &str = "0002_provenance_and_caption";
const MIGRATION_0002_SQL: &str = include_str!("../migrations/0002_provenance_and_caption.sql");
const MIGRATION_0003_NAME: &str = "0003_asset_caption";
const MIGRATION_0003_SQL: &str = include_str!("../migrations/0003_asset_caption.sql");
const MIGRATION_0004_NAME: &str = "0004_asset_face_flags";
const MIGRATION_0004_SQL: &str = include_str!("../migrations/0004_asset_face_flags.sql");
const MIGRATION_0005_NAME: &str = "0005_adult_score";
const MIGRATION_0005_SQL: &str = include_str!("../migrations/0005_adult_score.sql");
const MIGRATION_0006_NAME: &str = "0006_person_merges";
const MIGRATION_0006_SQL: &str = include_str!("../migrations/0006_person_merges.sql");
const MIGRATION_0007_NAME: &str = "0007_asset_duplicates";
const MIGRATION_0007_SQL: &str = include_str!("../migrations/0007_asset_duplicates.sql");
const MIGRATION_0008_NAME: &str = "0008_eval_feedback";
const MIGRATION_0008_SQL: &str = include_str!("../migrations/0008_eval_feedback.sql");
const MIGRATION_0009_NAME: &str = "0009_index_generations";
const MIGRATION_0009_SQL: &str = include_str!("../migrations/0009_index_generations.sql");
const MIGRATION_0010_NAME: &str = "0010_space_journal";
const MIGRATION_0010_SQL: &str = include_str!("../migrations/0010_space_journal.sql");

/// Summary returned by [`db_check`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbCheckReport {
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub schema_version: u32,
    pub journal_mode: String,
}

/// Applies all Section 3.1 PRAGMAs for a read-write connection.
///
/// `page_size` and `auto_vacuum` take effect when called on a fresh database before table creation;
/// SQLite safely ignores `page_size` if tables already exist.
pub fn apply_rw_pragmas(conn: &Connection) -> Result<(), UvError> {
    conn.execute_batch(
        "
        PRAGMA page_size = 8192;
        PRAGMA auto_vacuum = INCREMENTAL;
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;
        PRAGMA busy_timeout = 5000;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -65536;
        PRAGMA mmap_size = 268435456;
        ",
    )
    .map_db()
}

/// Applies Section 3.1 PRAGMAs suitable for a `?mode=ro` read-only connection.
pub fn apply_ro_pragmas(conn: &Connection) -> Result<(), UvError> {
    conn.execute_batch(
        "
        PRAGMA foreign_keys = ON;
        PRAGMA busy_timeout = 5000;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -65536;
        PRAGMA mmap_size = 268435456;
        ",
    )
    .map_db()
}

/// Opens (or creates) a read-write library database, configures PRAGMAs, and runs pending migrations.
pub fn open_rw(path: &Path) -> Result<Connection, UvError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let mut conn = Connection::open_with_flags(path, flags).map_db()?;
    apply_rw_pragmas(&conn)?;
    run_migrations(&mut conn)?;
    Ok(conn)
}

/// Opens an existing library database in strict read-only mode (`SQLITE_OPEN_READ_ONLY`).
pub fn open_ro(path: &Path) -> Result<Connection, UvError> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags).map_db()?;
    apply_ro_pragmas(&conn)?;
    Ok(conn)
}

/// Opens an isolated in-memory database with PRAGMAs and migrations applied (for unit tests).
pub fn open_in_memory() -> Result<Connection, UvError> {
    let mut conn = Connection::open_in_memory().map_db()?;
    apply_rw_pragmas(&conn)?;
    run_migrations(&mut conn)?;
    Ok(conn)
}

/// Idempotently applies embedded SQL migrations and records SHA-256 checksums in `schema_migrations`.
pub fn run_migrations(conn: &mut Connection) -> Result<u32, UvError> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS schema_migrations (
          version    INTEGER PRIMARY KEY,
          name       TEXT    NOT NULL,
          checksum   TEXT    NOT NULL,
          applied_at INTEGER NOT NULL
        );
        ",
    )
    .map_db()?;

    apply_migration(conn, 1, MIGRATION_0001_NAME, MIGRATION_0001_SQL)?;
    apply_migration(conn, 2, MIGRATION_0002_NAME, MIGRATION_0002_SQL)?;
    apply_migration(conn, 3, MIGRATION_0003_NAME, MIGRATION_0003_SQL)?;
    apply_migration(conn, 4, MIGRATION_0004_NAME, MIGRATION_0004_SQL)?;
    apply_migration(conn, 5, MIGRATION_0005_NAME, MIGRATION_0005_SQL)?;
    apply_migration(conn, 6, MIGRATION_0006_NAME, MIGRATION_0006_SQL)?;
    apply_migration(conn, 7, MIGRATION_0007_NAME, MIGRATION_0007_SQL)?;
    apply_migration(conn, 8, MIGRATION_0008_NAME, MIGRATION_0008_SQL)?;
    apply_migration(conn, 9, MIGRATION_0009_NAME, MIGRATION_0009_SQL)?;
    apply_migration(conn, 10, MIGRATION_0010_NAME, MIGRATION_0010_SQL)?;
    Ok(10)
}

fn apply_migration(
    conn: &mut Connection,
    version: u32,
    name: &str,
    sql: &str,
) -> Result<(), UvError> {
    // The checksum must not depend on Git's line-ending checkout policy. Hash LF-normalized SQL
    // and also accept the legacy CRLF checksum written by older Windows builds.
    let normalized = sql.replace("\r\n", "\n");
    let checksum = sha256_hex(&normalized);
    let legacy_crlf_checksum = sha256_hex(&normalized.replace('\n', "\r\n"));
    let existing: Option<String> = conn
        .query_row(
            "SELECT checksum FROM schema_migrations WHERE version = ?1",
            [version],
            |row| row.get(0),
        )
        .optional()
        .map_db()?;

    match existing {
        Some(found) if found == checksum || found == legacy_crlf_checksum => return Ok(()),
        Some(found) => {
            return Err(UvError::Database(format!(
                "migration v{version} checksum mismatch: expected {checksum}, found {found}"
            )));
        }
        None => {}
    }

    let tx = conn.transaction().map_db()?;
    tx.execute_batch(sql).map_db()?;
    tx.execute(
        "INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?1, ?2, ?3, ?4)",
        rusqlite::params![version, name, checksum, now_unix_ms()],
    )
    .map_db()?;
    tx.commit().map_db()?;
    Ok(())
}

/// Runs `PRAGMA integrity_check` and `PRAGMA foreign_key_check` as required by Gate D2 (`uv-cli db check`).
pub fn db_check(conn: &Connection) -> Result<DbCheckReport, UvError> {
    let mut stmt = conn.prepare("PRAGMA integrity_check").map_db()?;
    let integrity_rows: Vec<String> = stmt
        .query_map([], |row| row.get(0))
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;

    let integrity_ok = integrity_rows.len() == 1 && integrity_rows[0] == "ok";
    if !integrity_ok {
        return Err(UvError::Database(format!(
            "PRAGMA integrity_check failed: {}",
            integrity_rows.join("; ")
        )));
    }

    let mut fk_stmt = conn.prepare("PRAGMA foreign_key_check").map_db()?;
    let fk_violations: Vec<String> = fk_stmt
        .query_map([], |row| {
            let table: String = row.get(0)?;
            let rowid: i64 = row.get(1)?;
            let parent: String = row.get(2)?;
            let fkid: i64 = row.get(3)?;
            Ok(format!("{table} rowid={rowid} -> {parent} (fkid={fkid})"))
        })
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;

    if !fk_violations.is_empty() {
        return Err(UvError::Database(format!(
            "PRAGMA foreign_key_check failed: {}",
            fk_violations.join("; ")
        )));
    }

    let schema_version: u32 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get(0),
        )
        .map_db()?;

    let journal_mode: String = conn
        .query_row("PRAGMA journal_mode", [], |row| row.get(0))
        .map_db()?;

    Ok(DbCheckReport {
        integrity_ok: true,
        foreign_keys_ok: true,
        schema_version,
        journal_mode,
    })
}

fn sha256_hex(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

trait OptionalExt<T> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error>;
}

impl<T> OptionalExt<T> for Result<T, rusqlite::Error> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error> {
        match self {
            Ok(v) => Ok(Some(v)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e),
        }
    }
}
