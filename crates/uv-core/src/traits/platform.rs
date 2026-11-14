use crate::error::UvError;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Classification of filesystem change notifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WatchEventKind {
    Created,
    Modified,
    Removed,
    Renamed,
}

/// Debounced filesystem event emitted by a `WatchSession`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchEvent {
    pub kind: WatchEventKind,
    pub path: PathBuf,
    pub old_path: Option<PathBuf>,
}

/// Active directory watcher handle.
pub trait WatchSession: Send {
    fn poll_events(&mut self) -> Result<Vec<WatchEvent>, UvError>;
    fn stop(&mut self) -> Result<(), UvError>;
}

/// Filesystem watcher factory implemented in `uv-platform`.
pub trait FileWatcher: Send + Sync {
    fn watch(&self, roots: &[PathBuf]) -> Result<Box<dyn WatchSession>, UvError>;
}

/// Physical storage classification matching `volumes.kind` in SQLite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VolumeKind {
    Fixed,
    Removable,
    Network,
}

/// Mount availability state matching `volumes.state` in SQLite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VolumeState {
    Online,
    Offline,
    ReadOnly,
    Error,
}

/// Storage volume descriptor returned by `VolumeProvider`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeInfo {
    pub id: String,
    pub label: String,
    pub kind: VolumeKind,
    pub serial: Option<String>,
    pub mount_path: Option<PathBuf>,
    pub fs: Option<String>,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub state: VolumeState,
}

/// OS volume enumeration and path-to-volume resolution.
pub trait VolumeProvider: Send + Sync {
    fn enumerate(&self) -> Result<Vec<VolumeInfo>, UvError>;
    fn identify(&self, path: &Path) -> Result<VolumeInfo, UvError>;
}

/// Tray icon status indicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrayState {
    Idle,
    Indexing { done: u64, total: u64 },
    Paused,
    Error,
}

/// RAII guard holding a single-instance OS lock/mutex until dropped.
pub struct InstanceGuard {
    on_drop: Option<Box<dyn FnOnce() + Send>>,
}

impl InstanceGuard {
    pub fn new(on_drop: impl FnOnce() + Send + 'static) -> Self {
        Self {
            on_drop: Some(Box::new(on_drop)),
        }
    }

    pub fn noop() -> Self {
        Self { on_drop: None }
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if let Some(cb) = self.on_drop.take() {
            cb();
        }
    }
}

/// OS shell, file explorer, tray, and single-instance integration.
pub trait ShellIntegration: Send + Sync {
    fn show_in_explorer(&self, path: &Path) -> Result<(), UvError>;
    fn open_with_default(&self, path: &Path) -> Result<(), UvError>;
    fn set_tray(&self, state: TrayState) -> Result<(), UvError>;
    fn single_instance(&self, id: &str) -> Result<InstanceGuard, UvError>;
}
