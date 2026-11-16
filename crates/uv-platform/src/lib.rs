//! OS integration: file watchers, volume enumeration, tray state, single-instance, and Windows shell.
//!
//! `uv-platform` is the only crate in the workspace allowed to contain `#[cfg(windows)]`.

pub mod process;
pub mod shell;
pub mod volume;
pub mod watcher;

pub use process::{configure_no_window, eject_drive, set_dll_directory};
pub use shell::{WindowsShellIntegration, normalize_local_path};
pub use volume::WindowsVolumeProvider;
pub use watcher::{NotifyFileWatcher, NotifyWatchSession};
