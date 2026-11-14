use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

use uv_core::{InstanceGuard, ShellIntegration, TrayState, UvError};

/// Windows shell, file explorer, tray state, and single-instance integration.
#[derive(Debug, Clone)]
pub struct WindowsShellIntegration {
    tray_state: Arc<Mutex<TrayState>>,
}

impl Default for WindowsShellIntegration {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsShellIntegration {
    pub fn new() -> Self {
        Self {
            tray_state: Arc::new(Mutex::new(TrayState::Idle)),
        }
    }

    /// Returns the most recently set `TrayState`.
    pub fn tray_state(&self) -> TrayState {
        *self
            .tray_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl ShellIntegration for WindowsShellIntegration {
    fn show_in_explorer(&self, path: &Path) -> Result<(), UvError> {
        show_in_os_explorer(path)
    }

    fn open_with_default(&self, path: &Path) -> Result<(), UvError> {
        open_with_os_default(path)
    }

    fn set_tray(&self, state: TrayState) -> Result<(), UvError> {
        let mut guard = self
            .tray_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = state;
        tracing::debug!(?state, "tray state updated");
        Ok(())
    }

    fn single_instance(&self, id: &str) -> Result<InstanceGuard, UvError> {
        acquire_single_instance(id)
    }
}

#[cfg(windows)]
fn strip_win_extended_prefix(path: &Path) -> String {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        s.into_owned()
    }
}

#[cfg(windows)]
fn show_in_os_explorer(path: &Path) -> Result<(), UvError> {
    let clean = strip_win_extended_prefix(path);
    let mut cmd = Command::new("explorer.exe");
    if path.is_dir() {
        cmd.arg(&clean);
    } else {
        cmd.args(["/select,", &clean]);
    }
    cmd.spawn()
        .map_err(|e| UvError::Platform(format!("falha ao abrir explorer.exe: {e}")))?;
    Ok(())
}

#[cfg(not(windows))]
fn show_in_os_explorer(path: &Path) -> Result<(), UvError> {
    tracing::debug!(path = %path.display(), "show_in_explorer noop outside Windows");
    Ok(())
}

#[cfg(windows)]
fn open_with_os_default(path: &Path) -> Result<(), UvError> {
    let clean = strip_win_extended_prefix(path);
    Command::new("cmd")
        .args(["/C", "start", ""])
        .arg(&clean)
        .spawn()
        .map_err(|e| UvError::Platform(format!("falha ao abrir arquivo padrão: {e}")))?;
    Ok(())
}

#[cfg(not(windows))]
fn open_with_os_default(path: &Path) -> Result<(), UvError> {
    tracing::debug!(path = %path.display(), "open_with_default noop outside Windows");
    Ok(())
}

#[cfg(windows)]
fn acquire_single_instance(id: &str) -> Result<InstanceGuard, UvError> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE};
    use windows_sys::Win32::System::Threading::CreateMutexW;

    let sanitized: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mutex_name = format!("Local\\UltraVision-{sanitized}");
    let mut wide: Vec<u16> = OsStr::new(&mutex_name).encode_wide().collect();
    wide.push(0);

    let handle: HANDLE = unsafe { CreateMutexW(std::ptr::null(), 1, wide.as_ptr()) };
    if handle.is_null() {
        return Err(UvError::Io(std::io::Error::last_os_error()));
    }

    let err = unsafe { GetLastError() };
    if err == ERROR_ALREADY_EXISTS {
        unsafe {
            CloseHandle(handle);
        }
        return Err(UvError::Platform(format!(
            "outra instância já está em execução (mutex: {mutex_name})"
        )));
    }

    let raw_handle = handle as usize;
    Ok(InstanceGuard::new(move || unsafe {
        CloseHandle(raw_handle as HANDLE);
    }))
}

#[cfg(not(windows))]
fn acquire_single_instance(id: &str) -> Result<InstanceGuard, UvError> {
    let lock_path = std::env::temp_dir().join(format!("ultravision-{id}.lock"));
    if lock_path.exists() {
        return Err(UvError::Platform(format!(
            "outra instância já está em execução ({})",
            lock_path.display()
        )));
    }
    std::fs::write(&lock_path, std::process::id().to_string())?;
    Ok(InstanceGuard::new(move || {
        let _ = std::fs::remove_file(lock_path);
    }))
}
