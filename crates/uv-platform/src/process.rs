//! Process and dynamic-library helpers that isolate Windows-only APIs.

use std::path::Path;

/// Configures `cmd` to run without opening a console window on Windows.
///
/// No-op on other platforms.
pub fn configure_no_window(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;

        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Adds `dir` to the DLL search path for the current process on Windows.
///
/// Used before loading the ONNX Runtime CUDA/DirectML shared libraries.
/// No-op on other platforms.
pub fn set_dll_directory(dir: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;

        unsafe extern "system" {
            fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
        }

        let wide: Vec<u16> = dir
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
        unsafe {
            let _ = SetDllDirectoryW(wide.as_ptr());
        }
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
    }
}

/// Ejects the given Windows drive (for example `E:`) through the shell.
///
/// Returns an error when the shell command cannot be spawned. The eject verb is
/// fire-and-forget in the Windows shell, so a non-zero exit code is not surfaced
/// here; callers that need that check must extend this helper.
pub fn eject_drive(drive: &str) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::process::Command;

        let script = format!(
            "$shell = New-Object -ComObject Shell.Application; \
             $item = $shell.Namespace(17).ParseName('{drive}\\'); \
             if ($item) {{ $item.InvokeVerb('Eject') }}"
        );
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-Command", &script]);
        configure_no_window(&mut cmd);
        let output = cmd.output()?;
        if !output.status.success() {
            return Err(std::io::Error::other(format!(
                "powershell eject failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = drive;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "volume ejection is only supported on Windows",
        ))
    }
}
