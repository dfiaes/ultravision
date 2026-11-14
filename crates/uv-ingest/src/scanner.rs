use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use uv_core::{AssetKind, CancelToken, UvError};

/// Discovered supported media file on disk during a root scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredFile {
    pub abs_path: PathBuf,
    pub rel_path: String,
    pub file_name: String,
    pub ext: Option<String>,
    pub kind: AssetKind,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub ctime_ns: Option<i64>,
}

/// Classifies a path by extension into a supported UltraVision [`AssetKind`].
pub fn is_supported_media_path(path: &Path) -> Option<AssetKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    classify_extension(&ext)
}

/// Maps a lowercase file extension (without dot) to [`AssetKind`].
pub fn classify_extension(ext: &str) -> Option<AssetKind> {
    match ext {
        "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "heic" | "heif"
        | "avif" => Some(AssetKind::Photo),
        "mp4" | "m4v" | "mov" | "mkv" | "webm" | "avi" | "wmv" | "ts" | "mts" => {
            Some(AssetKind::Video)
        }
        "wav" | "wave" | "mp3" | "flac" | "m4a" | "aac" | "ogg" | "opus" => Some(AssetKind::Audio),
        _ => None,
    }
}

/// Normalizes a path relative to `root` using `/` separators.
pub fn normalize_rel_path(root: &Path, file_path: &Path) -> Result<String, UvError> {
    let rel = file_path.strip_prefix(root).map_err(|_| {
        UvError::InvalidInput(format!(
            "path {} is outside root {}",
            file_path.display(),
            root.display()
        ))
    })?;
    let mut parts = Vec::new();
    for comp in rel.components() {
        parts.push(comp.as_os_str().to_string_lossy().into_owned());
    }
    Ok(parts.join("/"))
}

/// Recursively scans `root` for supported media files, skipping hidden dot-entries.
pub fn scan_directory(root: &Path, cancel: &CancelToken) -> Result<Vec<DiscoveredFile>, UvError> {
    if !root.exists() {
        return Err(UvError::VolumeOffline(format!(
            "root directory does not exist: {}",
            root.display()
        )));
    }
    if !root.is_dir() {
        return Err(UvError::InvalidInput(format!(
            "root path is not a directory: {}",
            root.display()
        )));
    }

    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        cancel.check()?;
        let entries = fs::read_dir(&dir)?;
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            let name_os = entry.file_name();
            let name = name_os.to_string_lossy();
            if name.starts_with('.') {
                continue;
            }

            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(path);
                continue;
            }
            if !file_type.is_file() {
                continue;
            }

            let Some(kind) = is_supported_media_path(&path) else {
                continue;
            };

            let meta = entry.metadata()?;
            let rel_path = normalize_rel_path(root, &path)?;
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            let mtime_ns = meta.modified().ok().map(system_time_to_nanos).unwrap_or(0);
            let ctime_ns = meta.created().ok().map(system_time_to_nanos);

            out.push(DiscoveredFile {
                abs_path: path,
                rel_path,
                file_name: name.into_owned(),
                ext,
                kind,
                size_bytes: meta.len() as i64,
                mtime_ns,
                ctime_ns,
            });
        }
    }

    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

fn system_time_to_nanos(ts: SystemTime) -> i64 {
    match ts.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos().min(i64::MAX as u128) as i64,
        Err(err) => -(err.duration().as_nanos().min(i64::MAX as u128) as i64),
    }
}
