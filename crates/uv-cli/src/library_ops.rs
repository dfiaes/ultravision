//! Library DB backup/restore and `library.json` export (F2.9).
//!
//! The SQLite database is the single source of truth since F2.4, and `library.json` is a
//! portable, human-readable export/backup (D23). This module implements the three operations
//! that make that promise usable from the CLI:
//!
//! - `db backup`: checkpoint the WAL and copy the database with `VACUUM INTO`, then verify the
//!   copy with `db_check` before reporting success. `VACUUM INTO` runs inside a read
//!   transaction, so the copy is consistent even while the app keeps writing.
//! - `db restore`: validate the backup first (integrity + schema compatibility) and only then
//!   copy it to `<library>/library.db.restore.tmp`, fsync and rename over the destination.
//!   A corrupt backup never touches the existing library.
//! - `export-json`: rebuild the catalog with [`CatalogDbStore::load`] and write `library.json`
//!   atomically (`tmp` + rename).
//!
//! Scope notes:
//! - Restore expects a self-contained backup, i.e. one produced by `db backup` (or a cleanly
//!   checkpointed database). A raw copy of a `library.db` that still had data in `-wal` cannot
//!   be completed here because the backup file must not be modified during validation.
//! - Only the database file is restored; cache/thumbnails are content-addressed and are
//!   regenerated on demand, so they are not part of the backup.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uv_app::service::CatalogDbStore;
use uv_core::{AssetId, UvError};
use uv_db::{IndexGeneration, IndexGenerationRepo, db_check, open_in_memory, open_ro, open_rw};

use crate::cli::{
    DbBackupArgs, DbResetArgs, DbRestoreArgs, ExportJsonArgs, IndexGenerationAbandonArgs,
    IndexGenerationListArgs, IndexGenerationPublishArgs,
};
use crate::fixtures::resolve_library_paths;

/// Report produced by `uv-cli db backup`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbBackupOut {
    pub backup_path: String,
    pub source_db: String,
    pub bytes: u64,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub schema_version: u32,
    pub journal_mode: String,
}

/// Report produced by `uv-cli db restore`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbRestoreOut {
    pub library_db: String,
    pub backup_path: String,
    pub bytes: u64,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub schema_version: u32,
    pub journal_mode: String,
}

/// Report produced by `uv-cli db reset` (F5.18).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbResetOut {
    pub library_db: String,
    pub removed_files: Vec<String>,
    pub cache_removed: bool,
    pub schema_version: u32,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
}

/// One index generation as reported by `uv-cli index generation`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexGenerationOut {
    pub id: i64,
    pub state: String,
    pub base_generation: Option<i64>,
    pub asset_count: i64,
    pub vector_count: i64,
    pub manifest_sha256: Option<String>,
    pub created_at_ms: i64,
}

impl From<IndexGeneration> for IndexGenerationOut {
    fn from(generation: IndexGeneration) -> Self {
        Self {
            id: generation.id,
            state: generation.state.as_str().to_owned(),
            base_generation: generation.base_generation,
            asset_count: generation.asset_count,
            vector_count: generation.vector_count,
            manifest_sha256: generation.manifest_sha256,
            created_at_ms: generation.created_at_ms,
        }
    }
}

/// Report produced by `uv-cli index generation list`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexGenerationListOut {
    pub library_db: String,
    pub published_generation: i64,
    pub building_generation: Option<i64>,
    pub generations: Vec<IndexGenerationOut>,
}

/// Report produced by `uv-cli index generation publish|abandon`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexGenerationActionOut {
    pub library_db: String,
    pub action: String,
    pub generation: IndexGenerationOut,
    pub published_generation: i64,
    pub building_generation: Option<i64>,
}

/// Lists index generations and the published/building pointers (UV2-104).
pub fn run_index_generation_list(
    args: &IndexGenerationListArgs,
) -> Result<IndexGenerationListOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    require_file(&db_path, "library database")?;
    let conn = open_rw(&db_path)?;
    Ok(IndexGenerationListOut {
        library_db: db_path.to_string_lossy().into_owned(),
        published_generation: IndexGenerationRepo::published_generation(&conn)?,
        building_generation: IndexGenerationRepo::building_generation(&conn)?,
        generations: IndexGenerationRepo::list(&conn)?
            .into_iter()
            .map(IndexGenerationOut::from)
            .collect(),
    })
}

/// Publishes a building generation atomically, optionally verifying its manifest (UV2-104).
pub fn run_index_generation_publish(
    args: &IndexGenerationPublishArgs,
) -> Result<IndexGenerationActionOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    require_file(&db_path, "library database")?;
    let conn = open_rw(&db_path)?;
    IndexGenerationRepo::publish_with_manifest(&conn, args.id, args.manifest_sha256.as_deref())?;
    index_generation_action(&conn, &db_path, "publish", args.id)
}

/// Retires a building generation without publishing it (UV2-104).
pub fn run_index_generation_abandon(
    args: &IndexGenerationAbandonArgs,
) -> Result<IndexGenerationActionOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    require_file(&db_path, "library database")?;
    let conn = open_rw(&db_path)?;
    IndexGenerationRepo::abandon(&conn, args.id)?;
    index_generation_action(&conn, &db_path, "abandon", args.id)
}

fn index_generation_action(
    conn: &rusqlite::Connection,
    db_path: &Path,
    action: &str,
    id: i64,
) -> Result<IndexGenerationActionOut, UvError> {
    let generation = IndexGenerationRepo::get(conn, id)?.ok_or_else(|| {
        UvError::Database(format!(
            "index generation {id} does not exist after {action}"
        ))
    })?;
    Ok(IndexGenerationActionOut {
        library_db: db_path.to_string_lossy().into_owned(),
        action: action.to_owned(),
        generation: IndexGenerationOut::from(generation),
        published_generation: IndexGenerationRepo::published_generation(conn)?,
        building_generation: IndexGenerationRepo::building_generation(conn)?,
    })
}

/// Deletes the catalog, export and (optionally) the cache, then creates an empty schema.
///
/// This is the explicit "start over" path: it requires `--force`, never touches the original
/// media files, and reports every file it removed.
pub fn run_db_reset(args: &DbResetArgs) -> Result<DbResetOut, UvError> {
    if !args.force {
        return Err(UvError::InvalidInput(
            "db reset apaga o catálogo e o cache; repita com --force".to_owned(),
        ));
    }
    let (db_path, cache_dir) = resolve_library_paths(&args.library);
    let lib_dir = db_path.parent().unwrap_or_else(|| Path::new("."));

    let mut candidates: Vec<PathBuf> = vec![
        db_path.clone(),
        PathBuf::from(format!("{}-wal", db_path.display())),
        PathBuf::from(format!("{}-shm", db_path.display())),
        lib_dir.join("library.json"),
        lib_dir.join("reindex-report.json"),
        lib_dir.join("duplicate_choices.json"),
    ];
    for index in 1..=3 {
        candidates.push(lib_dir.join(format!("library.json.bak{index}")));
    }

    let mut removed_files = Vec::new();
    for path in candidates {
        if path.is_file() {
            fs::remove_file(&path)?;
            removed_files.push(path.to_string_lossy().into_owned());
        }
    }

    let cache_removed = if !args.keep_cache && cache_dir.is_dir() {
        fs::remove_dir_all(&cache_dir)?;
        true
    } else {
        false
    };

    fs::create_dir_all(lib_dir)?;
    let conn = open_rw(&db_path)?;
    let report = db_check(&conn)?;
    Ok(DbResetOut {
        library_db: db_path.to_string_lossy().into_owned(),
        removed_files,
        cache_removed,
        schema_version: report.schema_version,
        integrity_ok: report.integrity_ok,
        foreign_keys_ok: report.foreign_keys_ok,
    })
}

/// Report produced by `uv-cli export-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportJsonOut {
    pub library_db: String,
    pub json_path: String,
    pub bytes: u64,
    pub assets: usize,
    pub detached_assets: usize,
    pub tags_manual: usize,
    pub tags_ai: usize,
    pub people: usize,
    pub faces: usize,
    pub stages: usize,
    pub roots: usize,
    pub next_asset_id: AssetId,
}

/// Writes a consistent, verified backup of `library.db`.
pub fn run_db_backup(args: &DbBackupArgs) -> Result<DbBackupOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    require_file(&db_path, "library database")?;

    if args.out.exists() {
        if !args.force {
            return Err(UvError::InvalidInput(format!(
                "backup destination already exists (use --force to overwrite): {}",
                args.out.display()
            )));
        }
        fs::remove_file(&args.out)?;
    }
    remove_sidecars(&args.out);
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let conn = open_rw(&db_path)?;
    // Flush pending WAL frames so the copy is self-contained. Libraries that never enabled WAL
    // return a checkpoint row instead of an error, which is fine.
    let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    let source_check = db_check(&conn)?;

    let vacuum_sql = format!("VACUUM INTO {}", sql_literal(&args.out));
    if let Err(err) = conn.execute_batch(&vacuum_sql) {
        drop(conn);
        let _ = fs::remove_file(&args.out);
        return Err(UvError::Database(err.to_string()));
    }
    drop(conn);

    let backup_check = {
        let backup_conn = open_ro(&args.out)?;
        db_check(&backup_conn)?
    };
    if backup_check.schema_version != source_check.schema_version {
        return Err(UvError::Database(format!(
            "backup schema version {} differs from source {}",
            backup_check.schema_version, source_check.schema_version
        )));
    }

    Ok(DbBackupOut {
        backup_path: args.out.to_string_lossy().into_owned(),
        source_db: db_path.to_string_lossy().into_owned(),
        bytes: fs::metadata(&args.out)?.len(),
        integrity_ok: backup_check.integrity_ok,
        foreign_keys_ok: backup_check.foreign_keys_ok,
        schema_version: backup_check.schema_version,
        journal_mode: backup_check.journal_mode,
    })
}

/// Validates `--backup` and atomically restores it as `<library>/library.db`.
pub fn run_db_restore(args: &DbRestoreArgs) -> Result<DbRestoreOut, UvError> {
    require_file(&args.backup, "backup database")?;

    // Validate the backup before touching the destination: a corrupt file must never cost the
    // user the library that is currently installed.
    let backup_check = {
        let backup_conn = open_ro(&args.backup)?;
        db_check(&backup_conn)?
    };
    let expected_schema = current_schema_version()?;
    if backup_check.schema_version != expected_schema {
        return Err(UvError::InvalidInput(format!(
            "incompatible backup schema version {} (this build expects {expected_schema})",
            backup_check.schema_version
        )));
    }

    let (db_path, _) = resolve_library_paths(&args.library);
    if db_path.exists() && !args.force {
        return Err(UvError::InvalidInput(format!(
            "library database already exists (use --force to replace it): {}",
            db_path.display()
        )));
    }
    let parent = db_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let tmp_path = parent.join("library.db.restore.tmp");
    let _ = fs::remove_file(&tmp_path);
    remove_sidecars(&tmp_path);
    fs::copy(&args.backup, &tmp_path)?;
    // fsync the copy before the rename so a crash cannot leave a truncated database behind.
    fs::OpenOptions::new()
        .write(true)
        .open(&tmp_path)?
        .sync_all()?;

    // Drop stale WAL/SHM sidecars of the old database, otherwise SQLite could replay frames
    // that do not belong to the restored file.
    remove_sidecars(&db_path);
    if let Err(err) = fs::rename(&tmp_path, &db_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    let restored_check = {
        let conn = open_rw(&db_path)?;
        db_check(&conn)?
    };

    Ok(DbRestoreOut {
        library_db: db_path.to_string_lossy().into_owned(),
        backup_path: args.backup.to_string_lossy().into_owned(),
        bytes: fs::metadata(&db_path)?.len(),
        integrity_ok: restored_check.integrity_ok,
        foreign_keys_ok: restored_check.foreign_keys_ok,
        schema_version: restored_check.schema_version,
        journal_mode: restored_check.journal_mode,
    })
}

/// Exports the `library.db` catalog to `library.json` (readable backup / portability).
pub fn run_export_json(args: &ExportJsonArgs) -> Result<ExportJsonOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.db);
    require_file(&db_path, "library database")?;

    let out_path = args
        .out
        .clone()
        .unwrap_or_else(|| default_catalog_path(&args.db));
    if out_path.exists() && !args.force {
        return Err(UvError::InvalidInput(format!(
            "export destination already exists (use --force to overwrite): {}",
            out_path.display()
        )));
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let catalog = CatalogDbStore::new(db_path.clone())?.load()?;
    let json = serde_json::to_string_pretty(&catalog)
        .map_err(|error| UvError::InvalidInput(format!("serialize library.json: {error}")))?;

    let tmp_path = sibling_tmp_path(&out_path);
    let _ = fs::remove_file(&tmp_path);
    fs::write(&tmp_path, json)?;
    fs::OpenOptions::new()
        .write(true)
        .open(&tmp_path)?
        .sync_all()?;
    if let Err(err) = fs::rename(&tmp_path, &out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    let counts = {
        let conn = open_ro(&db_path)?;
        ExportCounts {
            tags_manual: scalar_count(
                &conn,
                "SELECT COUNT(*) FROM asset_tags WHERE source = 'manual'",
            )?,
            tags_ai: scalar_count(&conn, "SELECT COUNT(*) FROM asset_tags WHERE source = 'ai'")?,
            people: scalar_count(&conn, "SELECT COUNT(*) FROM people")?,
            faces: scalar_count(&conn, "SELECT COUNT(*) FROM faces")?,
            stages: scalar_count(&conn, "SELECT COUNT(*) FROM asset_stage_status")?,
        }
    };

    Ok(ExportJsonOut {
        library_db: db_path.to_string_lossy().into_owned(),
        json_path: out_path.to_string_lossy().into_owned(),
        bytes: fs::metadata(&out_path)?.len(),
        assets: catalog.assets.len(),
        detached_assets: catalog.detached_assets.len(),
        tags_manual: counts.tags_manual,
        tags_ai: counts.tags_ai,
        people: counts.people,
        faces: counts.faces,
        stages: counts.stages,
        roots: catalog.roots.len(),
        next_asset_id: catalog.next_asset_id,
    })
}

struct ExportCounts {
    tags_manual: usize,
    tags_ai: usize,
    people: usize,
    faces: usize,
    stages: usize,
}

fn require_file(path: &Path, label: &str) -> Result<(), UvError> {
    if !path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "{label} not found: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Renders a path as a SQLite string literal (single quotes doubled).
fn sql_literal(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "''"))
}

fn remove_sidecars(db_path: &Path) {
    for suffix in ["-wal", "-shm"] {
        let _ = fs::remove_file(PathBuf::from(format!("{}{suffix}", db_path.display())));
    }
}

/// `<library.json>` -> `<library.json>.tmp`, kept next to the destination for an atomic rename.
fn sibling_tmp_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "library.json".to_owned());
    path.with_file_name(format!("{file_name}.tmp"))
}

fn default_catalog_path(db: &Path) -> PathBuf {
    if db.is_dir() {
        return db.join("library.json");
    }
    db.parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("library.json")
}

/// Schema version this build migrates to, read from a throwaway in-memory database.
fn current_schema_version() -> Result<u32, UvError> {
    let conn = open_in_memory()?;
    Ok(db_check(&conn)?.schema_version)
}

fn scalar_count(conn: &rusqlite::Connection, sql: &str) -> Result<usize, UvError> {
    let value: i64 = conn
        .query_row(sql, [], |row| row.get(0))
        .map_err(|error| UvError::Database(error.to_string()))?;
    usize::try_from(value).map_err(|_| UvError::Database(format!("negative row count for {sql}")))
}
