use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use uv_core::{UvError, VolumeInfo, VolumeKind, VolumeProvider, VolumeState};

const VOLUME_MARKER_FILE: &str = ".uv-volume";

/// OS-backed storage volume enumerator and path-to-volume resolver.
#[derive(Debug, Default, Clone)]
pub struct WindowsVolumeProvider;

impl WindowsVolumeProvider {
    pub fn new() -> Self {
        Self
    }

    /// Reads the `.uv-volume` UUID marker from `mount_path` if present and non-empty.
    pub fn read_volume_marker(mount_path: &Path) -> Option<String> {
        let marker = mount_path.join(VOLUME_MARKER_FILE);
        let raw = fs::read_to_string(marker).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    /// Ensures a `.uv-volume` UUID marker exists in `mount_path` and returns its UUID.
    pub fn ensure_volume_marker(mount_path: &Path) -> Result<String, UvError> {
        if let Some(existing) = Self::read_volume_marker(mount_path) {
            return Ok(existing);
        }
        let uuid = generate_uuid_v4();
        let marker = mount_path.join(VOLUME_MARKER_FILE);
        fs::write(&marker, format!("{uuid}\n"))?;
        Ok(uuid)
    }
}

impl VolumeProvider for WindowsVolumeProvider {
    fn enumerate(&self) -> Result<Vec<VolumeInfo>, UvError> {
        enumerate_os_volumes()
    }

    fn identify(&self, path: &Path) -> Result<VolumeInfo, UvError> {
        let resolved = resolve_existing_or_self(path);
        let volumes = self.enumerate()?;

        // Check for a `.uv-volume` marker walking up from `resolved`
        let marker_uuid = find_nearest_marker(&resolved);

        // Match the volume with the longest matching mount_path prefix.
        let best = volumes
            .into_iter()
            .filter(|v| {
                v.mount_path
                    .as_ref()
                    .is_some_and(|mp| path_starts_with_case_insensitive(&resolved, mp))
            })
            .max_by_key(|v| v.mount_path.as_ref().map_or(0, |mp| mp.as_os_str().len()));

        match best {
            Some(mut info) => {
                if let Some(uuid) = marker_uuid {
                    info.id = uuid;
                }
                Ok(info)
            }
            None => Err(UvError::VolumeOffline(format!(
                "nenhum volume montado encontrado para {}",
                path.display()
            ))),
        }
    }
}

fn resolve_existing_or_self(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return strip_extended_prefix(canon);
    }
    let mut cur = path.to_path_buf();
    while let Some(parent) = cur.parent() {
        if parent.exists()
            && let Ok(canon) = fs::canonicalize(parent)
        {
            return strip_extended_prefix(canon);
        }
        cur = parent.to_path_buf();
    }
    path.to_path_buf()
}

fn strip_extended_prefix(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        path
    }
}

fn path_starts_with_case_insensitive(path: &Path, prefix: &Path) -> bool {
    let p_str = path.to_string_lossy().to_lowercase();
    let pre_str = prefix.to_string_lossy().to_lowercase();
    p_str.starts_with(&pre_str)
}

fn find_nearest_marker(start: &Path) -> Option<String> {
    let mut cur = if start.is_file() {
        start.parent()?.to_path_buf()
    } else {
        start.to_path_buf()
    };
    loop {
        if let Some(uuid) = WindowsVolumeProvider::read_volume_marker(&cur) {
            return Some(uuid);
        }
        if !cur.pop() {
            break;
        }
    }
    None
}

fn generate_uuid_v4() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id() as u128;
    let mut x = nanos ^ (pid << 64) ^ 0x9e37_79b9_7f4a_7c15_u128;
    // SplitMix-style mixing
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9_u128);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb_u128);
    x ^= x >> 31;

    let mut bytes = x.to_le_bytes();
    bytes[6] = (bytes[6] & 0x0f) | 0x40; // version 4
    bytes[8] = (bytes[8] & 0x3f) | 0x80; // variant 1

    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

#[cfg(windows)]
fn enumerate_os_volumes() -> Result<Vec<VolumeInfo>, UvError> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use windows_sys::Win32::Storage::FileSystem::{
        GetDiskFreeSpaceExW, GetDriveTypeW, GetLogicalDriveStringsW, GetVolumeInformationW,
    };
    use windows_sys::Win32::System::WindowsProgramming::{
        DRIVE_FIXED, DRIVE_REMOTE, DRIVE_REMOVABLE,
    };

    const FILE_READ_ONLY_VOLUME_FLAG: u32 = 0x0008_0000;

    let needed = unsafe { GetLogicalDriveStringsW(0, std::ptr::null_mut()) };
    if needed == 0 {
        return Err(UvError::Io(std::io::Error::last_os_error()));
    }

    let mut buf = vec![0u16; needed as usize + 1];
    let written = unsafe { GetLogicalDriveStringsW(buf.len() as u32, buf.as_mut_ptr()) };
    if written == 0 {
        return Err(UvError::Io(std::io::Error::last_os_error()));
    }

    let mut result = Vec::new();
    for slice in buf[..written as usize].split(|&c| c == 0) {
        if slice.is_empty() {
            continue;
        }
        let drive_os = OsString::from_wide(slice);
        let drive_path = PathBuf::from(&drive_os);
        let mut wide_root: Vec<u16> = drive_os.encode_wide().collect();
        wide_root.push(0);

        let drive_type = unsafe { GetDriveTypeW(wide_root.as_ptr()) };
        let kind = match drive_type {
            DRIVE_FIXED => VolumeKind::Fixed,
            DRIVE_REMOVABLE => VolumeKind::Removable,
            DRIVE_REMOTE => VolumeKind::Network,
            _ => continue,
        };

        let mut vol_name = [0u16; 260];
        let mut fs_name = [0u16; 260];
        let mut serial_num: u32 = 0;
        let mut max_comp_len: u32 = 0;
        let mut fs_flags: u32 = 0;

        let ok = unsafe {
            GetVolumeInformationW(
                wide_root.as_ptr(),
                vol_name.as_mut_ptr(),
                vol_name.len() as u32,
                &mut serial_num,
                &mut max_comp_len,
                &mut fs_flags,
                fs_name.as_mut_ptr(),
                fs_name.len() as u32,
            )
        };

        let (label, serial, fs, state) = if ok != 0 {
            let label = utf16_cstr_to_string(&vol_name);
            let fs_str = utf16_cstr_to_string(&fs_name);
            let serial_str = format!("{:04X}-{:04X}", serial_num >> 16, serial_num & 0xFFFF);
            let state = if (fs_flags & FILE_READ_ONLY_VOLUME_FLAG) != 0 {
                VolumeState::ReadOnly
            } else {
                VolumeState::Online
            };
            (
                if label.is_empty() {
                    drive_path.to_string_lossy().to_string()
                } else {
                    label
                },
                Some(serial_str),
                if fs_str.is_empty() {
                    None
                } else {
                    Some(fs_str)
                },
                state,
            )
        } else {
            (
                drive_path.to_string_lossy().to_string(),
                None,
                None,
                VolumeState::Offline,
            )
        };

        let mut free_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;
        let space_ok = unsafe {
            GetDiskFreeSpaceExW(
                wide_root.as_ptr(),
                &mut free_avail,
                &mut total_bytes,
                &mut total_free,
            )
        };
        let (total_opt, free_opt) = if space_ok != 0 {
            (Some(total_bytes), Some(free_avail))
        } else {
            (None, None)
        };

        let marker_id = WindowsVolumeProvider::read_volume_marker(&drive_path);
        let id = marker_id.unwrap_or_else(|| match &serial {
            Some(s) => format!("win-vol-{s}"),
            None => format!("win-path-{}", drive_path.to_string_lossy()),
        });

        result.push(VolumeInfo {
            id,
            label,
            kind,
            serial,
            mount_path: Some(drive_path),
            fs,
            total_bytes: total_opt,
            free_bytes: free_opt,
            state,
        });
    }

    Ok(result)
}

#[cfg(windows)]
fn utf16_cstr_to_string(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

#[cfg(not(windows))]
fn enumerate_os_volumes() -> Result<Vec<VolumeInfo>, UvError> {
    let root = PathBuf::from("/");
    let id = WindowsVolumeProvider::read_volume_marker(&root)
        .unwrap_or_else(|| "posix-root".to_string());
    Ok(vec![VolumeInfo {
        id,
        label: "root".to_string(),
        kind: VolumeKind::Fixed,
        serial: None,
        mount_path: Some(root),
        fs: None,
        total_bytes: None,
        free_bytes: None,
        state: VolumeState::Online,
    }])
}
