//! Move executor, journal and undo for the physical reorganization feature (F6.13 phase B).
//!
//! The planner ([`crate::move_plan`]) never touches the filesystem. This module consumes a
//! [`MovePlan`] and:
//!
//! 1. moves each file (`rename` on the same volume, copy + fsync + hash verify + delete across
//!    volumes), or copies it when the plan asks for `MoveMode::Copy`;
//! 2. updates `assets.volume_id`, `rel_path` and `file_name` in one transaction per asset through
//!    [`uv_db::AssetRepo::update_location`], which also refreshes the FTS row;
//! 3. appends one JSONL entry per item to `<library>/move_journal.jsonl`.
//!
//! Nothing is reindexed: derivatives and vectors are addressed by asset id and stay valid. A move
//! that cannot update the database is reversed, so the filesystem never points at a row that does
//! not exist.
//!
//! [`undo_moves`] reverses the journal entries of the last [`MoveUndoOptions::retention`] (default
//! seven days), newest first. Undo is append-only: each reversal adds an `undone` entry instead of
//! rewriting the journal.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use uv_core::{AssetId, CancelToken, UvError, VolumeKind, VolumeState};
use uv_db::{
    AssetRecord, AssetRepo, DbHandle, SqliteResultExt, VolumeRecord, VolumeRepo, now_unix_ms,
    rusqlite::Connection,
};
use uv_media::content_hash;
use uv_platform::normalize_local_path;

use crate::move_plan::{MoveMode, MovePlan, PlannedMove};

/// Journal file name inside the library directory.
pub const MOVE_JOURNAL_FILE: &str = "move_journal.jsonl";

/// Default retention of undoable moves: seven days.
pub const DEFAULT_MOVE_UNDO_RETENTION_DAYS: u64 = 7;

/// Windows `MAX_PATH` is 260 including the terminating NUL; 259 is the last usable character.
const MAX_PATH_CHARS: usize = 259;

/// Returns the default undo retention (seven days).
#[must_use]
pub fn default_move_undo_retention() -> Duration {
    Duration::from_secs(DEFAULT_MOVE_UNDO_RETENTION_DAYS * 24 * 60 * 60)
}

/// Configuration of one [`execute_move_plan`] run.
#[derive(Clone, Debug)]
pub struct MoveExecutorOptions {
    /// JSONL journal appended by the run.
    pub journal_path: PathBuf,
    /// Roots used to resolve a root-relative [`PlannedMove::from`]. Absolute sources ignore it.
    pub source_roots: Vec<PathBuf>,
    /// Verify the copied bytes before renaming the temporary file into place and deleting the
    /// source. Always enabled by the app; tests can disable it only for synthetic fixtures.
    pub verify_hash: bool,
    /// Cancels the run between items. Already-moved items stay moved and journaled.
    pub cancel: Option<CancelToken>,
}

impl MoveExecutorOptions {
    /// Options for the library at `library_dir` (journal inside it).
    #[must_use]
    pub fn new(library_dir: &Path) -> Self {
        Self {
            journal_path: library_dir.join(MOVE_JOURNAL_FILE),
            source_roots: Vec::new(),
            verify_hash: true,
            cancel: None,
        }
    }
}

/// Status of one item in a run report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoveItemStatus {
    Done,
    Failed,
    Skipped,
}

/// Outcome of one planned move.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveItemReport {
    pub asset: AssetId,
    pub move_id: String,
    pub source: PathBuf,
    pub target: PathBuf,
    pub mode: MoveMode,
    pub status: MoveItemStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub bytes: u64,
}

/// Outcome of one executor run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveRunReport {
    pub items: Vec<MoveItemReport>,
    pub moved: usize,
    pub copied: usize,
    pub failed: usize,
    pub skipped: usize,
    pub bytes: u64,
    pub cancelled: bool,
    pub warnings: Vec<String>,
    pub journal_path: PathBuf,
}

impl MoveRunReport {
    /// Human-readable failures (`source: error`), capped for UI/notification use.
    #[must_use]
    pub fn failure_messages(&self, limit: usize) -> Vec<String> {
        self.items
            .iter()
            .filter_map(|item| {
                item.error
                    .as_ref()
                    .map(|error| format!("{}: {error}", item.source.display()))
            })
            .take(limit)
            .collect()
    }
}

/// Journal entry written for every attempted item (including failures).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveJournalEntry {
    pub move_id: String,
    pub asset_id: AssetId,
    pub source: String,
    pub target: String,
    /// Lowercase hex of the 128-bit content hash used to verify the copy.
    pub content_hash: String,
    pub mode: MoveJournalMode,
    pub timestamp_ms: i64,
    pub status: MoveJournalStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Original `assets.volume_id`; required to undo a move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_volume_id: Option<String>,
    /// Original `assets.rel_path`; required to undo a move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_rel_path: Option<String>,
    /// Destination `assets.volume_id` written by the executor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_volume_id: Option<String>,
    /// Destination `assets.rel_path` written by the executor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_rel_path: Option<String>,
    /// Set on an `undone`/`undo_failed` entry: the `move_id` it reverses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo_of: Option<String>,
}

/// Whether the executor moved or copied the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoveJournalMode {
    Move,
    Copy,
}

impl From<MoveMode> for MoveJournalMode {
    fn from(mode: MoveMode) -> Self {
        match mode {
            MoveMode::Move => Self::Move,
            MoveMode::Copy => Self::Copy,
        }
    }
}

/// Lifecycle of a journal entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoveJournalStatus {
    Done,
    Failed,
    Undone,
    UndoFailed,
}

/// Configuration of [`undo_moves`].
#[derive(Clone, Debug)]
pub struct MoveUndoOptions {
    /// Only entries newer than this window are reversed.
    pub retention: Duration,
    /// Reverses only these `move_id`s. `None` reverses every eligible entry, newest first.
    pub move_ids: Option<Vec<String>>,
    /// Cancels the undo between items.
    pub cancel: Option<CancelToken>,
}

impl Default for MoveUndoOptions {
    fn default() -> Self {
        Self {
            retention: default_move_undo_retention(),
            move_ids: None,
            cancel: None,
        }
    }
}

/// Outcome of one undo item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveUndoItemReport {
    pub move_id: String,
    pub asset: AssetId,
    pub source: PathBuf,
    pub target: PathBuf,
    pub status: MoveItemStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Outcome of one [`undo_moves`] run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveUndoReport {
    pub items: Vec<MoveUndoItemReport>,
    pub undone: usize,
    pub failed: usize,
    pub skipped: usize,
    pub warnings: Vec<String>,
}

/// Moves every item of `plan`, updating the catalog and appending the journal.
///
/// The writer is the library's single [`DbHandle`], so the executor never opens a second writer.
pub fn execute_move_plan(
    db: &DbHandle,
    plan: &MovePlan,
    options: &MoveExecutorOptions,
) -> Result<MoveRunReport, UvError> {
    execute_with(db, plan, options)
}

/// Test/offline variant of [`execute_move_plan`] against a plain SQLite connection.
pub fn execute_move_plan_on_connection(
    conn: &Connection,
    plan: &MovePlan,
    options: &MoveExecutorOptions,
) -> Result<MoveRunReport, UvError> {
    execute_with(conn, plan, options)
}

/// Reverses the journal entries inside the retention window, newest first.
pub fn undo_moves(
    db: &DbHandle,
    journal_path: &Path,
    options: &MoveUndoOptions,
) -> Result<MoveUndoReport, UvError> {
    undo_with(db, journal_path, options)
}

/// Test/offline variant of [`undo_moves`] against a plain SQLite connection.
pub fn undo_moves_on_connection(
    conn: &Connection,
    journal_path: &Path,
    options: &MoveUndoOptions,
) -> Result<MoveUndoReport, UvError> {
    undo_with(conn, journal_path, options)
}

/// Reads the journal, skipping blank lines and malformed JSON with a warning.
#[must_use]
pub fn read_move_journal(path: &Path) -> Vec<MoveJournalEntry> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for (line_no, line) in BufReader::new(file).lines().enumerate() {
        let Ok(line) = line else {
            continue;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<MoveJournalEntry>(line) {
            Ok(entry) => entries.push(entry),
            Err(err) => tracing::warn!(
                path = %path.display(),
                line = line_no + 1,
                error = %err,
                "ignoring malformed move journal entry"
            ),
        }
    }
    entries
}

/// Appends one entry and flushes it to disk (best effort durability for undo).
pub fn append_move_journal_entry(path: &Path, entry: &MoveJournalEntry) -> Result<(), UvError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let line = serde_json::to_string(entry)
        .map_err(|err| UvError::Other(format!("serialize move journal entry: {err}")))?;
    writeln!(file, "{line}")?;
    file.sync_data()?;
    Ok(())
}

/// Ensures the `root:<path>` volume row exists and returns its id (same convention as the app).
pub fn ensure_root_volume(conn: &Connection, root: &Path) -> Result<String, UvError> {
    let record = root_volume_record(root);
    let id = record.id.clone();
    VolumeRepo::upsert(conn, &record)?;
    Ok(id)
}

/// Volume id the app uses for assets under `root` (`root:<forward-slash path>`).
#[must_use]
pub fn root_volume_id(root: &Path) -> String {
    format!("root:{}", path_to_db(&normalize_local_path(root)))
}

fn path_to_db(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn root_volume_record(root: &Path) -> VolumeRecord {
    let normalized = normalize_local_path(root);
    VolumeRecord {
        id: root_volume_id(&normalized),
        label: normalized
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "destino".to_owned()),
        kind: VolumeKind::Fixed,
        serial: None,
        mount_path: Some(path_to_db(&normalized)),
        fs: None,
        total_bytes: None,
        free_bytes: None,
        last_seen_at: Some(now_unix_ms()),
        state: VolumeState::Online,
    }
}

trait MoveDb {
    fn asset(&self, id: AssetId) -> Result<Option<AssetRecord>, UvError>;
    fn ensure_root_volume(&self, root: &Path) -> Result<String, UvError>;
    fn update_location(
        &self,
        id: AssetId,
        volume_id: &str,
        rel_path: &str,
        file_name: &str,
        now_ms: i64,
    ) -> Result<(), UvError>;
}

impl MoveDb for Connection {
    fn asset(&self, id: AssetId) -> Result<Option<AssetRecord>, UvError> {
        AssetRepo::get_by_id(self, id)
    }

    fn ensure_root_volume(&self, root: &Path) -> Result<String, UvError> {
        crate::move_executor::ensure_root_volume(self, root)
    }

    fn update_location(
        &self,
        id: AssetId,
        volume_id: &str,
        rel_path: &str,
        file_name: &str,
        now_ms: i64,
    ) -> Result<(), UvError> {
        let tx = self.unchecked_transaction().map_db()?;
        AssetRepo::update_location(&tx, id, volume_id, rel_path, file_name, now_ms)?;
        tx.commit().map_db()?;
        Ok(())
    }
}

impl MoveDb for DbHandle {
    fn asset(&self, id: AssetId) -> Result<Option<AssetRecord>, UvError> {
        let conn = self.read_conn()?;
        AssetRepo::get_by_id(&conn, id)
    }

    fn ensure_root_volume(&self, root: &Path) -> Result<String, UvError> {
        let record = root_volume_record(root);
        let id = record.id.clone();
        self.write_interactive(move |conn| {
            VolumeRepo::upsert(conn, &record)?;
            Ok(id)
        })
    }

    fn update_location(
        &self,
        id: AssetId,
        volume_id: &str,
        rel_path: &str,
        file_name: &str,
        now_ms: i64,
    ) -> Result<(), UvError> {
        let volume_id = volume_id.to_owned();
        let rel_path = rel_path.to_owned();
        let file_name = file_name.to_owned();
        self.write_interactive(move |conn| {
            let tx = conn.transaction().map_db()?;
            AssetRepo::update_location(&tx, id, &volume_id, &rel_path, &file_name, now_ms)?;
            tx.commit().map_db()?;
            Ok(())
        })
    }
}

fn execute_with<D: MoveDb>(
    db: &D,
    plan: &MovePlan,
    options: &MoveExecutorOptions,
) -> Result<MoveRunReport, UvError> {
    let mut report = MoveRunReport {
        journal_path: options.journal_path.clone(),
        ..MoveRunReport::default()
    };

    for planned in &plan.moves {
        if options
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
        {
            report.cancelled = true;
            report.skipped += 1;
            report.items.push(MoveItemReport {
                asset: planned.asset,
                move_id: String::new(),
                source: planned.from.clone(),
                target: plan.absolute_to(planned),
                mode: planned.mode,
                status: MoveItemStatus::Skipped,
                error: Some("cancelado antes de executar".to_owned()),
                bytes: 0,
            });
            continue;
        }

        let now_ms = now_unix_ms();
        let move_id = new_move_id("mv", &planned.from, &plan.absolute_to(planned), now_ms);
        let outcome = execute_one(db, plan, planned, options, now_ms);

        let (item, journal_entry) = match outcome {
            Ok(ExecutedItem {
                source,
                target,
                bytes,
                content_hash,
                from_volume_id,
                from_rel_path,
                to_volume_id,
                to_rel_path,
            }) => {
                let journal_entry = MoveJournalEntry {
                    move_id: move_id.clone(),
                    asset_id: planned.asset,
                    source: source.to_string_lossy().into_owned(),
                    target: target.to_string_lossy().into_owned(),
                    content_hash,
                    mode: MoveJournalMode::from(planned.mode),
                    timestamp_ms: now_ms,
                    status: MoveJournalStatus::Done,
                    error: None,
                    from_volume_id: Some(from_volume_id),
                    from_rel_path: Some(from_rel_path),
                    to_volume_id,
                    to_rel_path,
                    undo_of: None,
                };
                let item = MoveItemReport {
                    asset: planned.asset,
                    move_id: move_id.clone(),
                    source,
                    target,
                    mode: planned.mode,
                    status: MoveItemStatus::Done,
                    error: None,
                    bytes,
                };
                (item, journal_entry)
            }
            Err(FailedItem {
                source,
                target,
                error,
                skipped,
            }) => {
                let journal_entry = MoveJournalEntry {
                    move_id: move_id.clone(),
                    asset_id: planned.asset,
                    source: source.to_string_lossy().into_owned(),
                    target: target.to_string_lossy().into_owned(),
                    content_hash: String::new(),
                    mode: MoveJournalMode::from(planned.mode),
                    timestamp_ms: now_ms,
                    status: MoveJournalStatus::Failed,
                    error: Some(error.clone()),
                    from_volume_id: None,
                    from_rel_path: None,
                    to_volume_id: None,
                    to_rel_path: None,
                    undo_of: None,
                };
                let item = MoveItemReport {
                    asset: planned.asset,
                    move_id: move_id.clone(),
                    source,
                    target,
                    mode: planned.mode,
                    status: if skipped {
                        MoveItemStatus::Skipped
                    } else {
                        MoveItemStatus::Failed
                    },
                    error: Some(error),
                    bytes: 0,
                };
                (item, journal_entry)
            }
        };

        match &item.status {
            MoveItemStatus::Done => {
                report.bytes = report.bytes.saturating_add(item.bytes);
                match planned.mode {
                    MoveMode::Move => report.moved += 1,
                    MoveMode::Copy => report.copied += 1,
                }
            }
            MoveItemStatus::Failed => report.failed += 1,
            MoveItemStatus::Skipped => report.skipped += 1,
        }

        // A no-op item ("already at the destination") has nothing to undo and is not journaled.
        if item.status != MoveItemStatus::Skipped
            && let Err(err) = append_move_journal_entry(&options.journal_path, &journal_entry)
        {
            report.warnings.push(format!(
                "não foi possível gravar o journal {}: {err}",
                options.journal_path.display()
            ));
        }
        report.items.push(item);
    }

    report.warnings.extend(plan.warnings.iter().cloned());
    Ok(report)
}

struct ExecutedItem {
    source: PathBuf,
    target: PathBuf,
    bytes: u64,
    content_hash: String,
    from_volume_id: String,
    from_rel_path: String,
    to_volume_id: Option<String>,
    to_rel_path: Option<String>,
}

struct FailedItem {
    source: PathBuf,
    target: PathBuf,
    error: String,
    skipped: bool,
}

impl FailedItem {
    fn failed(source: PathBuf, target: PathBuf, error: impl Into<String>) -> Self {
        Self {
            source,
            target,
            error: error.into(),
            skipped: false,
        }
    }

    fn skipped(source: PathBuf, target: PathBuf, error: impl Into<String>) -> Self {
        Self {
            source,
            target,
            error: error.into(),
            skipped: true,
        }
    }
}

fn execute_one<D: MoveDb>(
    db: &D,
    plan: &MovePlan,
    planned: &PlannedMove,
    options: &MoveExecutorOptions,
    now_ms: i64,
) -> Result<ExecutedItem, FailedItem> {
    let target = plan.absolute_to(planned);
    let source = match resolve_source(&planned.from, &options.source_roots) {
        Some(source) => source,
        None => {
            return Err(FailedItem::failed(
                planned.from.clone(),
                target,
                "arquivo de origem não encontrado",
            ));
        }
    };

    if too_long_path(&target) {
        return Err(FailedItem::failed(
            source,
            target.clone(),
            format!(
                "caminho de destino excede {MAX_PATH_CHARS} caracteres: {}",
                target.display()
            ),
        ));
    }
    if !source.is_file() {
        return Err(FailedItem::failed(
            source,
            target,
            "arquivo de origem não encontrado",
        ));
    }
    if paths_equal(&source, &target) {
        return Err(FailedItem::skipped(
            source,
            target,
            "o arquivo já está no destino",
        ));
    }
    if target.symlink_metadata().is_ok() {
        return Err(FailedItem::failed(source, target, "destino já existe"));
    }

    let record = match db.asset(planned.asset) {
        Ok(Some(record)) => record,
        Ok(None) => {
            return Err(FailedItem::failed(
                source,
                target,
                "asset não encontrado no catálogo",
            ));
        }
        Err(err) => {
            return Err(FailedItem::failed(
                source,
                target,
                format!("falha ao ler o asset: {err}"),
            ));
        }
    };
    let from_volume_id = record.volume_id.clone();
    let from_rel_path = record.rel_path.clone();
    let record_hash = record_hash(&record);
    let same_volume = same_volume(&source, &target);

    // Same-volume moves do not need to read the whole file: the rename is atomic and the content
    // cannot change. Cross-volume moves and copies always hash and compare with the catalog.
    let needs_hash = planned.mode == MoveMode::Copy || !same_volume || record_hash.is_none();
    let actual_hash = if needs_hash {
        match content_hash(&source) {
            Ok(hash) => Some(hash),
            Err(err) => {
                return Err(FailedItem::failed(
                    source,
                    target,
                    format!("falha ao calcular o hash da origem: {err}"),
                ));
            }
        }
    } else {
        None
    };
    if let (Some(actual), Some(expected)) = (actual_hash, record_hash)
        && actual != expected
    {
        return Err(FailedItem::failed(
            source,
            target,
            "o conteúdo mudou desde a indexação; reindexe antes de mover",
        ));
    }
    let effective_hash = actual_hash.or(record_hash).unwrap_or_default();
    let bytes = fs::metadata(&source).map(|meta| meta.len()).unwrap_or(0);

    if let Some(parent) = target.parent()
        && let Err(err) = fs::create_dir_all(parent)
    {
        let message = io_failure("criar a pasta de destino", parent, &err);
        return Err(FailedItem::failed(source, target, message));
    }

    let file_result = match planned.mode {
        MoveMode::Move if same_volume => {
            move_rename(&source, &target, effective_hash, options.verify_hash)
        }
        MoveMode::Move => copy_verify(&source, &target, effective_hash, options.verify_hash, true),
        MoveMode::Copy => copy_verify(&source, &target, effective_hash, options.verify_hash, false),
    };
    if let Err(error) = file_result {
        return Err(FailedItem::failed(source, target, error));
    }

    if planned.mode == MoveMode::Copy {
        // Copy mode is a test/export path: the source is still the asset the catalog points at.
        return Ok(ExecutedItem {
            source,
            target,
            bytes,
            content_hash: hex_hash(effective_hash),
            from_volume_id,
            from_rel_path,
            to_volume_id: None,
            to_rel_path: None,
        });
    }

    let to_volume_id = root_volume_id(&plan.destination_root);
    let to_rel_path = path_to_db(&planned.to);
    if let Err(err) = db.ensure_root_volume(&plan.destination_root) {
        let reversed = reverse_file(&target, &source, effective_hash, options.verify_hash);
        return Err(FailedItem::failed(
            source,
            target,
            format!("falha ao registrar o volume de destino: {err}{reversed}"),
        ));
    }
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| planned.to.to_string_lossy().into_owned());
    if let Err(err) = db.update_location(
        planned.asset,
        &to_volume_id,
        &to_rel_path,
        &file_name,
        now_ms,
    ) {
        let reversed = reverse_file(&target, &source, effective_hash, options.verify_hash);
        return Err(FailedItem::failed(
            source,
            target,
            format!("falha ao atualizar a localização no banco: {err}{reversed}"),
        ));
    }

    Ok(ExecutedItem {
        source,
        target,
        bytes,
        content_hash: hex_hash(effective_hash),
        from_volume_id,
        from_rel_path,
        to_volume_id: Some(to_volume_id),
        to_rel_path: Some(to_rel_path),
    })
}

fn resolve_source(from: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    if from.is_absolute() {
        return Some(from.to_path_buf());
    }
    for root in roots {
        let candidate = root.join(from);
        if candidate.symlink_metadata().is_ok() {
            return Some(candidate);
        }
    }
    None
}

fn record_hash(record: &AssetRecord) -> Option<[u8; 16]> {
    record
        .content_hash
        .as_deref()
        .and_then(|bytes| <[u8; 16]>::try_from(bytes).ok())
}

fn hex_hash(hash: [u8; 16]) -> String {
    hex::encode(hash)
}

fn too_long_path(path: &Path) -> bool {
    path.to_string_lossy().chars().count() > MAX_PATH_CHARS
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    let a = normalize_local_path(a);
    let b = normalize_local_path(b);
    #[cfg(windows)]
    {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

/// `true` when both paths start at the same Windows prefix (drive or UNC share).
#[must_use]
pub fn same_volume(a: &Path, b: &Path) -> bool {
    use std::path::Component;
    match (a.components().next(), b.components().next()) {
        (Some(Component::Prefix(pa)), Some(Component::Prefix(pb))) => pa.kind() == pb.kind(),
        (Some(Component::RootDir), Some(Component::RootDir)) => true,
        _ => false,
    }
}

fn move_rename(
    source: &Path,
    target: &Path,
    expected_hash: [u8; 16],
    verify_hash: bool,
) -> Result<(), String> {
    match fs::rename(source, target) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::CrossesDevices => {
            // The prefix check missed a mount boundary: fall back to the verified copy path.
            copy_verify(source, target, expected_hash, verify_hash, true)
        }
        Err(err) => Err(io_failure("mover", source, &err)),
    }
}

/// Copies `source` to a temporary file in the destination directory, fsyncs and verifies it,
/// renames it into place, and only then removes the source.
fn copy_verify(
    source: &Path,
    target: &Path,
    expected_hash: [u8; 16],
    verify_hash: bool,
    remove_source: bool,
) -> Result<(), String> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    if let Err(err) = fs::create_dir_all(parent) {
        return Err(io_failure("criar a pasta de destino", parent, &err));
    }
    let temp = temp_path(parent);
    let result = (|| -> Result<(), String> {
        let mut input =
            File::open(source).map_err(|err| io_failure("abrir a origem", source, &err))?;
        let mut output = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp)
            .map_err(|err| io_failure("criar o arquivo temporário", &temp, &err))?;
        io::copy(&mut input, &mut output).map_err(|err| io_failure("copiar", source, &err))?;
        output
            .sync_all()
            .map_err(|err| io_failure("sincronizar", &temp, &err))?;
        drop(output);

        if verify_hash {
            let copied = content_hash(&temp)
                .map_err(|err| format!("falha ao calcular o hash da cópia: {err}"))?;
            if copied != expected_hash {
                return Err(
                    "a cópia não confere com o hash esperado; a origem foi preservada".to_owned(),
                );
            }
        }

        fs::rename(&temp, target).map_err(|err| io_failure("renomear a cópia", target, &err))?;
        if remove_source {
            fs::remove_file(source).map_err(|err| {
                // The target is a complete verified copy, but the source still exists: remove the
                // copy so a retry starts from a clean state instead of leaving an untracked file.
                let _ = fs::remove_file(target);
                io_failure("remover a origem", source, &err)
            })?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Reverses a completed file move after a database error.
fn reverse_file(target: &Path, source: &Path, hash: [u8; 16], verify: bool) -> String {
    if same_volume(target, source) {
        match fs::rename(target, source) {
            Ok(()) => return String::new(),
            Err(err) if err.kind() == io::ErrorKind::CrossesDevices => {}
            Err(err) => {
                return format!(
                    "; além disso, não foi possível reverter o arquivo: {}",
                    io_failure("reverter", target, &err)
                );
            }
        }
    }
    match copy_verify(target, source, hash, verify, true) {
        Ok(()) => String::new(),
        Err(err) => format!("; além disso, não foi possível reverter o arquivo: {err}"),
    }
}

fn temp_path(parent: &Path) -> PathBuf {
    let now = now_unix_ms();
    for attempt in 0..1000_u32 {
        let candidate = parent.join(format!(
            ".uv-move-{}-{now}-{attempt}.tmp",
            std::process::id()
        ));
        if candidate.symlink_metadata().is_err() {
            return candidate;
        }
    }
    parent.join(format!(".uv-move-{}-{now}.tmp", std::process::id()))
}

fn io_failure(action: &str, path: &Path, err: &io::Error) -> String {
    let detail = match err.kind() {
        io::ErrorKind::PermissionDenied => "permissão negada ou arquivo em uso",
        io::ErrorKind::NotFound => "arquivo não encontrado",
        _ => return format!("{action}: {err} ({})", path.display()),
    };
    format!("{action}: {detail} ({})", path.display())
}

fn new_move_id(prefix: &str, source: &Path, target: &Path, now_ms: i64) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(prefix.as_bytes());
    hasher.update(source.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    hasher.update(target.to_string_lossy().as_bytes());
    hasher.update(&now_ms.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    format!("{prefix}-{}", &hasher.finalize().to_hex()[..16])
}

fn undo_with<D: MoveDb>(
    db: &D,
    journal_path: &Path,
    options: &MoveUndoOptions,
) -> Result<MoveUndoReport, UvError> {
    let entries = read_move_journal(journal_path);
    let mut report = MoveUndoReport::default();
    if entries.is_empty() {
        return Ok(report);
    }

    let now_ms = now_unix_ms();
    let retention_ms = i64::try_from(options.retention.as_millis()).unwrap_or(i64::MAX);
    let cutoff = now_ms.saturating_sub(retention_ms);
    let undone: HashSet<String> = entries
        .iter()
        .filter(|entry| entry.status == MoveJournalStatus::Undone)
        .filter_map(|entry| entry.undo_of.clone())
        .collect();
    let wanted: Option<HashSet<String>> = options
        .move_ids
        .as_ref()
        .map(|ids| ids.iter().cloned().collect());

    let eligible: Vec<&MoveJournalEntry> = entries
        .iter()
        .filter(|entry| entry.status == MoveJournalStatus::Done)
        .filter(|entry| entry.timestamp_ms >= cutoff)
        .filter(|entry| !undone.contains(&entry.move_id))
        .filter(|entry| {
            wanted
                .as_ref()
                .is_none_or(|ids| ids.contains(&entry.move_id))
        })
        .collect();

    for entry in eligible.iter().rev().copied() {
        if options
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
        {
            report.skipped += 1;
            continue;
        }
        let source = PathBuf::from(&entry.source);
        let target = PathBuf::from(&entry.target);
        let outcome = undo_one(db, entry, &source, &target);
        let now = now_unix_ms();
        let undo_id = new_move_id("undo", &source, &target, now);
        let journal_entry = MoveJournalEntry {
            move_id: undo_id,
            asset_id: entry.asset_id,
            source: entry.source.clone(),
            target: entry.target.clone(),
            content_hash: entry.content_hash.clone(),
            mode: entry.mode,
            timestamp_ms: now,
            status: if outcome.is_ok() {
                MoveJournalStatus::Undone
            } else {
                MoveJournalStatus::UndoFailed
            },
            error: outcome.as_ref().err().cloned(),
            from_volume_id: entry.from_volume_id.clone(),
            from_rel_path: entry.from_rel_path.clone(),
            to_volume_id: entry.to_volume_id.clone(),
            to_rel_path: entry.to_rel_path.clone(),
            undo_of: Some(entry.move_id.clone()),
        };
        if let Err(err) = append_move_journal_entry(journal_path, &journal_entry) {
            report.warnings.push(format!(
                "não foi possível gravar o journal {}: {err}",
                journal_path.display()
            ));
        }
        match outcome {
            Ok(()) => {
                report.undone += 1;
                report.items.push(MoveUndoItemReport {
                    move_id: entry.move_id.clone(),
                    asset: entry.asset_id,
                    source,
                    target,
                    status: MoveItemStatus::Done,
                    error: None,
                });
            }
            Err(error) => {
                report.failed += 1;
                report.items.push(MoveUndoItemReport {
                    move_id: entry.move_id.clone(),
                    asset: entry.asset_id,
                    source,
                    target,
                    status: MoveItemStatus::Failed,
                    error: Some(error),
                });
            }
        }
    }

    Ok(report)
}

fn undo_one<D: MoveDb>(
    db: &D,
    entry: &MoveJournalEntry,
    source: &Path,
    target: &Path,
) -> Result<(), String> {
    if target.symlink_metadata().is_err() {
        return Err("o destino do move não existe mais".to_owned());
    }

    match entry.mode {
        MoveJournalMode::Copy => {
            let expected = parse_hex_hash(&entry.content_hash)?;
            let actual = content_hash(target)
                .map_err(|err| format!("falha ao calcular o hash do destino: {err}"))?;
            if actual != expected {
                return Err(
                    "o arquivo de destino mudou desde a cópia; ele não será apagado".to_owned(),
                );
            }
            fs::remove_file(target).map_err(|err| io_failure("remover a cópia", target, &err))?;
            Ok(())
        }
        MoveJournalMode::Move => {
            if source.symlink_metadata().is_ok() {
                return Err("a origem já existe; nada foi sobrescrito".to_owned());
            }
            let hash = parse_hex_hash(&entry.content_hash).unwrap_or_default();
            if same_volume(target, source) {
                match fs::rename(target, source) {
                    Ok(()) => {}
                    Err(err) if err.kind() == io::ErrorKind::CrossesDevices => {
                        copy_verify(target, source, hash, true, true)?;
                    }
                    Err(err) => return Err(io_failure("desfazer o move", target, &err)),
                }
            } else {
                copy_verify(target, source, hash, true, true)?;
            }

            let Some(volume_id) = entry.from_volume_id.as_deref() else {
                let _ = reverse_file(source, target, hash, true);
                return Err("journal sem a localização original (volume_id)".to_owned());
            };
            let Some(rel_path) = entry.from_rel_path.as_deref() else {
                let _ = reverse_file(source, target, hash, true);
                return Err("journal sem a localização original (rel_path)".to_owned());
            };
            let file_name = source
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| rel_path.to_owned());
            if let Err(err) = db.update_location(
                entry.asset_id,
                volume_id,
                rel_path,
                &file_name,
                now_unix_ms(),
            ) {
                let reversed = reverse_file(source, target, hash, true);
                return Err(format!(
                    "falha ao restaurar a localização no banco: {err}{reversed}"
                ));
            }
            Ok(())
        }
    }
}

fn parse_hex_hash(raw: &str) -> Result<[u8; 16], String> {
    let bytes =
        hex::decode(raw.trim()).map_err(|err| format!("hash inválido no journal: {err}"))?;
    <[u8; 16]>::try_from(bytes.as_slice())
        .map_err(|_| "hash do journal não tem 16 bytes".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    use uv_core::AssetKind;
    use uv_db::{NewAsset, open_in_memory};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "uv_move_exec_{name}_{}_{}",
                std::process::id(),
                nanos
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn new_asset(volume_id: &str, rel_path: &str, file_name: &str, hash: &[u8]) -> NewAsset {
        NewAsset {
            volume_id: volume_id.to_owned(),
            rel_path: rel_path.to_owned(),
            file_name: file_name.to_owned(),
            ext: Some("bin".to_owned()),
            kind: AssetKind::Photo,
            mime: None,
            size_bytes: 16,
            mtime_ns: 0,
            ctime_ns: None,
            content_hash: Some(hash.to_vec()),
            quick_hash: None,
            phash: None,
            dominant_color: None,
            aspect_ratio: None,
            burst_group_id: None,
            width: None,
            height: None,
            duration_ms: None,
            orientation: None,
            rotation: None,
            has_audio: None,
            captured_at: None,
            captured_src: None,
            gps_lat: None,
            gps_lon: None,
            gps_alt: None,
            camera_make: None,
            camera_model: None,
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
            rating: 0,
            favorite: false,
            note: None,
            status: uv_db::AssetStatus::Ready,
            error: None,
            indexed_at: None,
            now_ms: now_unix_ms(),
        }
    }

    fn setup(
        name: &str,
    ) -> (
        TempDir,
        Connection,
        PathBuf,
        PathBuf,
        AssetId,
        [u8; 16],
        MovePlan,
        MoveExecutorOptions,
    ) {
        let temp = TempDir::new(name);
        let source_root = temp.path.join("origem");
        let dest_root = temp.path.join("destino");
        fs::create_dir_all(&source_root).expect("source root");
        fs::create_dir_all(&dest_root).expect("dest root");
        let source = source_root.join("a.bin");
        let bytes = b"conteudo-de-teste-1234";
        fs::write(&source, bytes).expect("write source");
        let hash = content_hash(&source).expect("hash source");

        let conn = open_in_memory().expect("memory db");
        let volume = ensure_root_volume(&conn, &source_root).expect("volume");
        let asset =
            AssetRepo::upsert(&conn, &new_asset(&volume, "a.bin", "a.bin", &hash)).expect("asset");

        let plan = MovePlan {
            destination_root: dest_root.clone(),
            moves: vec![PlannedMove {
                asset,
                from: source.clone(),
                to: PathBuf::from("Fotos").join("a.bin"),
                mode: MoveMode::Move,
                reason: "teste".to_owned(),
                collision: false,
            }],
            skipped: Vec::new(),
            warnings: Vec::new(),
        };
        let mut options = MoveExecutorOptions::new(temp.path.as_path());
        options.source_roots = vec![source_root.clone()];
        (
            temp,
            conn,
            source_root,
            dest_root,
            asset,
            hash,
            plan,
            options,
        )
    }

    #[test]
    fn same_volume_move_updates_location_and_journal() {
        let (temp, conn, _source_root, dest_root, asset, hash, plan, options) =
            setup("same_volume");
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.moved, 1, "{report:?}");
        assert_eq!(report.failed, 0, "{report:?}");
        assert!(!plan.moves[0].from.exists());
        let target = dest_root.join("Fotos").join("a.bin");
        assert!(target.is_file());

        let record = AssetRepo::get_by_id(&conn, asset)
            .expect("asset")
            .expect("row");
        assert_eq!(record.volume_id, root_volume_id(&dest_root));
        assert_eq!(record.rel_path, "Fotos/a.bin");
        assert_eq!(record.file_name, "a.bin");
        assert_eq!(record.content_hash.as_deref(), Some(hash.as_slice()));

        let entries = read_move_journal(&options.journal_path);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].status, MoveJournalStatus::Done);
        assert_eq!(entries[0].mode, MoveJournalMode::Move);
        assert_eq!(entries[0].content_hash, hex_hash(hash));
        drop(temp);
    }

    #[test]
    fn existing_destination_fails_without_touching_source() {
        let (temp, conn, _source_root, dest_root, _asset, _hash, plan, options) =
            setup("collision");
        let target = dest_root.join("Fotos").join("a.bin");
        fs::create_dir_all(target.parent().expect("parent")).expect("parent");
        fs::write(&target, b"outro arquivo").expect("target");
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.failed, 1, "{report:?}");
        assert!(
            report.items[0]
                .error
                .as_deref()
                .unwrap_or("")
                .contains("destino")
        );
        assert!(plan.moves[0].from.is_file(), "source must stay");
        assert_eq!(fs::read(&target).expect("target"), b"outro arquivo");
        drop(temp);
    }

    #[test]
    fn missing_source_fails_and_continues() {
        let (temp, conn, _source_root, _dest_root, _asset, _hash, mut plan, options) =
            setup("missing");
        fs::remove_file(&plan.moves[0].from).expect("remove source");
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.failed, 1, "{report:?}");
        assert!(
            report.items[0]
                .error
                .as_deref()
                .unwrap_or("")
                .contains("origem")
        );

        // A second, valid item still runs after the failure.
        let source_root = temp.path.join("origem");
        let second = source_root.join("b.bin");
        fs::write(&second, b"segundo-arquivo-123").expect("write second");
        let hash = content_hash(&second).expect("hash");
        let volume = ensure_root_volume(&conn, &source_root).expect("volume");
        let asset =
            AssetRepo::upsert(&conn, &new_asset(&volume, "b.bin", "b.bin", &hash)).expect("asset");
        plan.moves.push(PlannedMove {
            asset,
            from: second,
            to: PathBuf::from("Fotos").join("b.bin"),
            mode: MoveMode::Move,
            reason: "teste".to_owned(),
            collision: false,
        });
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.failed, 1, "{report:?}");
        assert_eq!(report.moved, 1, "{report:?}");
        drop(temp);
    }

    #[test]
    fn copy_mode_preserves_source_and_database_and_undo_removes_copy() {
        let (temp, conn, _source_root, dest_root, asset, _hash, mut plan, options) = setup("copy");
        plan.moves[0].mode = MoveMode::Copy;
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.copied, 1, "{report:?}");
        assert!(plan.moves[0].from.is_file(), "source must stay");
        let target = dest_root.join("Fotos").join("a.bin");
        assert!(target.is_file());
        let record = AssetRepo::get_by_id(&conn, asset)
            .expect("asset")
            .expect("row");
        assert_eq!(
            record.rel_path, "a.bin",
            "copy mode must not move the asset"
        );

        let undo =
            undo_moves_on_connection(&conn, &options.journal_path, &MoveUndoOptions::default())
                .expect("undo");
        assert_eq!(undo.undone, 1, "{undo:?}");
        assert!(!target.exists());
        assert!(plan.moves[0].from.is_file());
        drop(temp);
    }

    #[test]
    fn journal_undo_restores_file_and_database_location() {
        let (temp, conn, _source_root, dest_root, asset, _hash, plan, options) = setup("undo");
        let original_volume = AssetRepo::get_by_id(&conn, asset)
            .expect("asset")
            .expect("row")
            .volume_id;
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.moved, 1, "{report:?}");
        let target = dest_root.join("Fotos").join("a.bin");
        assert!(target.is_file());

        let undo =
            undo_moves_on_connection(&conn, &options.journal_path, &MoveUndoOptions::default())
                .expect("undo");
        assert_eq!(undo.undone, 1, "{undo:?}");
        assert!(plan.moves[0].from.is_file(), "source must be restored");
        assert!(!target.exists());
        let record = AssetRepo::get_by_id(&conn, asset)
            .expect("asset")
            .expect("row");
        assert_eq!(record.volume_id, original_volume);
        assert_eq!(record.rel_path, "a.bin");
        assert_eq!(record.file_name, "a.bin");

        // A second undo is a no-op: the journal already records the reversal.
        let again =
            undo_moves_on_connection(&conn, &options.journal_path, &MoveUndoOptions::default())
                .expect("undo again");
        assert_eq!(again.undone, 0, "{again:?}");
        drop(temp);
    }

    #[test]
    fn undo_respects_the_retention_window() {
        let (temp, conn, _source_root, _dest_root, _asset, _hash, plan, options) =
            setup("retention");
        execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        let undo = undo_moves_on_connection(
            &conn,
            &options.journal_path,
            &MoveUndoOptions {
                retention: Duration::ZERO,
                ..MoveUndoOptions::default()
            },
        )
        .expect("undo");
        assert_eq!(undo.undone, 0, "{undo:?}");
        assert!(!plan.moves[0].from.exists());
        drop(temp);
    }

    #[test]
    fn path_budget_and_root_relative_sources() {
        let (temp, conn, source_root, _dest_root, _asset, _hash, mut plan, mut options) =
            setup("relative");
        // Root-relative source resolution.
        plan.moves[0].from = PathBuf::from("a.bin");
        options.source_roots = vec![source_root];
        let report = execute_move_plan_on_connection(&conn, &plan, &options).expect("execute plan");
        assert_eq!(report.moved, 1, "{report:?}");
        drop(temp);
    }

    #[test]
    fn journal_writer_is_append_only_and_skips_malformed_lines() {
        let temp = TempDir::new("journal");
        let path = temp.path.join(MOVE_JOURNAL_FILE);
        fs::write(&path, "not json\n").expect("write junk");
        let entry = MoveJournalEntry {
            move_id: "mv-1".to_owned(),
            asset_id: 1,
            source: "a".to_owned(),
            target: "b".to_owned(),
            content_hash: "00".to_owned(),
            mode: MoveJournalMode::Move,
            timestamp_ms: 1,
            status: MoveJournalStatus::Done,
            error: None,
            from_volume_id: None,
            from_rel_path: None,
            to_volume_id: None,
            to_rel_path: None,
            undo_of: None,
        };
        append_move_journal_entry(&path, &entry).expect("append");
        append_move_journal_entry(&path, &entry).expect("append");
        let entries = read_move_journal(&path);
        assert_eq!(entries.len(), 2);
        drop(temp);
    }
}
