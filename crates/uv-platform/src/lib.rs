//! OS integration: file watchers, volume enumeration, tray state, single-instance, and Windows shell.
//!
//! `uv-platform` is the only crate in the workspace allowed to contain `#[cfg(windows)]`.

pub mod shell;
pub mod volume;
pub mod watcher;

pub use shell::WindowsShellIntegration;
pub use volume::WindowsVolumeProvider;
pub use watcher::{NotifyFileWatcher, NotifyWatchSession};
