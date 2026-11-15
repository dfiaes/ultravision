//! Atomic catalog persistence, rotating backups and recovery.

use super::*;

const CATALOG_BACKUP_COUNT: usize = 3;

pub(super) fn catalog_json_path(dir: &Path) -> PathBuf {
    dir.join("library.json")
}

pub(super) fn catalog_tmp_path(dir: &Path) -> PathBuf {
    dir.join("library.json.tmp")
}

pub(super) fn catalog_backup_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("library.json.bak{index}"))
}

pub(super) fn write_catalog_atomic(dir: &Path, catalog: &LibraryCatalog) -> Result<(), UvError> {
    write_catalog_atomic_with_backup(dir, catalog, true)
}

pub(super) fn write_catalog_atomic_with_backup(
    dir: &Path,
    catalog: &LibraryCatalog,
    rotate_backups: bool,
) -> Result<(), UvError> {
    use std::io::Write;

    let json_path = catalog_json_path(dir);
    let tmp_path = catalog_tmp_path(dir);
    let serialized = serde_json::to_string(catalog)
        .map_err(|e| UvError::Platform(format!("serialize catalog: {e}")))?;

    {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(serialized.as_bytes())?;
        file.sync_all()?;
    }

    if rotate_backups {
        let _ = fs::remove_file(catalog_backup_path(dir, CATALOG_BACKUP_COUNT));
        for index in (1..CATALOG_BACKUP_COUNT).rev() {
            let from = catalog_backup_path(dir, index);
            if from.is_file() {
                let _ = fs::rename(&from, catalog_backup_path(dir, index + 1));
            }
        }
        if json_path.is_file() {
            let _ = fs::rename(&json_path, catalog_backup_path(dir, 1));
        }
    }

    fs::rename(&tmp_path, &json_path)?;
    Ok(())
}

pub(super) fn read_catalog_with_recovery(dir: &Path) -> Result<Option<LibraryCatalog>, UvError> {
    let mut candidates = vec![catalog_json_path(dir), catalog_tmp_path(dir)];
    candidates.extend((1..=CATALOG_BACKUP_COUNT).map(|index| catalog_backup_path(dir, index)));

    let mut last_error: Option<(PathBuf, String)> = None;
    for (index, path) in candidates.iter().enumerate() {
        if !path.is_file() {
            continue;
        }
        match fs::read_to_string(path) {
            Ok(raw) => match serde_json::from_str::<LibraryCatalog>(&raw) {
                Ok(catalog) => {
                    if index > 0 {
                        tracing::warn!(path = %path.display(), "recovered library catalog from fallback");
                        write_catalog_atomic_with_backup(dir, &catalog, false)?;
                    }
                    return Ok(Some(catalog));
                }
                Err(err) => last_error = Some((path.clone(), err.to_string())),
            },
            Err(err) => last_error = Some((path.clone(), err.to_string())),
        }
    }

    match last_error {
        Some((path, error)) => Err(UvError::InvalidInput(format!(
            "corrupt library catalog {}: {error}",
            path.display()
        ))),
        None => Ok(None),
    }
}
