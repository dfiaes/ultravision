//! UV2-104 follow-up: vector-only reindex publishes a clean building generation.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use uv_cli::{
    CliProfile, IndexArgs, IndexReindexArgs, ensure_photos_fixture, expected_rel_path, run_index,
    run_index_reindex,
};
use uv_db::{IndexGenerationRepo, db_check, open_ro};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("uv-cli-reindex-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn reindex_args(
    library: &Path,
    root: Option<&Path>,
    resume: bool,
    allow_deterministic: bool,
    out: &Path,
) -> IndexReindexArgs {
    IndexReindexArgs {
        library: library.to_path_buf(),
        root: root.map(Path::to_path_buf),
        vectors_only: true,
        resume,
        profile: CliProfile::M0,
        require_real: !allow_deterministic,
        allow_deterministic,
        out: Some(out.to_path_buf()),
        json: true,
    }
}

fn index_photos(temp: &TempDir, count: usize) -> (PathBuf, PathBuf) {
    let photos = temp.path().join("photos");
    ensure_photos_fixture(&photos, count).unwrap();
    let library = temp.path().join("library");
    run_index(&IndexArgs {
        library: Some(library.clone()),
        root: Some(photos.clone()),
        limit: None,
        profile: CliProfile::M0,
        json: true,
    })
    .unwrap();
    (library, photos)
}

fn published_generation(db_path: &Path) -> i64 {
    let conn = open_ro(db_path).unwrap();
    IndexGenerationRepo::published_generation(&conn).unwrap()
}

fn building_generation(db_path: &Path) -> Option<(i64, String)> {
    let conn = open_ro(db_path).unwrap();
    let generation = IndexGenerationRepo::building_generation(&conn).unwrap()?;
    let record = IndexGenerationRepo::get(&conn, generation)
        .unwrap()
        .expect("building row");
    Some((generation, record.state.as_str().to_owned()))
}

fn vector_count(db_path: &Path, generation: i64) -> i64 {
    let conn = open_ro(db_path).unwrap();
    conn.query_row(
        "SELECT COUNT(*) FROM vec_map WHERE generation = ?1",
        [generation],
        |row| row.get(0),
    )
    .unwrap()
}

fn pending_reindex_jobs(db_path: &Path) -> i64 {
    let conn = open_ro(db_path).unwrap();
    conn.query_row(
        "SELECT COUNT(*) FROM jobs
         WHERE kind IN ('embed_visual', 'embed_audio', 'embed_text')
           AND state IN ('queued', 'running')",
        [],
        |row| row.get(0),
    )
    .unwrap()
}

#[test]
fn vector_only_reindex_publishes_generation_two_without_losing_vectors() {
    let temp = TempDir::new();
    let (library, photos) = index_photos(&temp, 3);

    let db_path = library.join("library.db");
    let before = {
        let conn = open_ro(&db_path).unwrap();
        let generation = IndexGenerationRepo::published_generation(&conn).unwrap();
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM vec_map WHERE generation = ?1 AND space = 'visual'",
                [generation],
                |row| row.get(0),
            )
            .unwrap();
        (generation, count)
    };
    assert_eq!(before.0, 1);
    assert!(before.1 > 0);

    let report_path = temp.path().join("reindex.json");
    let report = run_index_reindex(&reindex_args(
        &library,
        Some(&photos),
        false,
        true,
        &report_path,
    ))
    .unwrap();

    assert!(!report.resumed);
    assert_eq!(report.previous_generation, 1);
    assert_eq!(report.generation, 2);
    assert_eq!(report.published_generation, 2);
    assert_eq!(report.stats.selected, 3);
    assert_eq!(report.stats.failed, 0);
    assert_eq!(report.stats.skipped_missing, 0);
    assert_eq!(report.stats.jobs_pending, 0);
    assert!(report.stats.embeddings_computed > 0);
    assert!(!report.require_real);
    assert!(report.deterministic_fallback_allowed);
    assert!(report.integrity_ok);
    assert!(report.foreign_keys_ok);
    assert_eq!(report.schema_version, 10);
    assert_eq!(report.target_vector_count, vector_count(&db_path, 2));

    let json: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(json["require_real"], Value::Bool(false));
    assert_eq!(json["deterministic_fallback_allowed"], Value::Bool(true));

    let conn = open_ro(&db_path).unwrap();
    let generation_1: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = 1 AND space = 'visual'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let generation_2: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE generation = 2 AND space = 'visual'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(generation_1, before.1);
    assert_eq!(generation_2, before.1);
    let record = IndexGenerationRepo::get(&conn, 2).unwrap().unwrap();
    assert_eq!(record.asset_count, 3);
    assert_eq!(record.vector_count, report.target_vector_count);
    assert!(db_check(&conn).unwrap().integrity_ok);
    assert_eq!(pending_reindex_jobs(&db_path), 0);
}

#[test]
fn missing_media_blocks_publish_and_restored_file_resumes_the_same_building() {
    let temp = TempDir::new();
    let (library, photos) = index_photos(&temp, 2);
    let db_path = library.join("library.db");
    let missing = expected_rel_path(0, 0);
    fs::remove_file(photos.join(&missing)).unwrap();

    let failed_report = temp.path().join("missing.json");
    let error = run_index_reindex(&reindex_args(
        &library,
        Some(&photos),
        false,
        true,
        &failed_report,
    ))
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("missing media"), "{message}");
    assert!(message.contains("building"), "{message}");
    assert!(message.contains("--resume"), "{message}");
    assert!(!failed_report.exists());
    assert_eq!(published_generation(&db_path), 1);
    assert_eq!(
        building_generation(&db_path),
        Some((2, "building".to_owned()))
    );

    // The failed deterministic build must not be resumed under the strict-real policy, even
    // before the manager is constructed or any media is processed.
    let strict_report = temp.path().join("strict-policy.json");
    let error = run_index_reindex(&reindex_args(
        &library,
        Some(&photos),
        true,
        false,
        &strict_report,
    ))
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("manifest mismatch"), "{message}");
    assert!(!strict_report.exists());
    assert_eq!(published_generation(&db_path), 1);
    assert_eq!(
        building_generation(&db_path),
        Some((2, "building".to_owned()))
    );

    ensure_photos_fixture(&photos, 2).unwrap();
    let report = run_index_reindex(&reindex_args(
        &library,
        Some(&photos),
        true,
        true,
        &temp.path().join("resumed.json"),
    ))
    .unwrap();
    assert!(report.resumed);
    assert_eq!(report.previous_generation, 1);
    assert_eq!(report.generation, 2);
    assert_eq!(report.published_generation, 2);
    assert_eq!(report.stats.selected, 2);
    assert_eq!(report.stats.skipped_missing, 0);
    assert_eq!(report.stats.jobs_pending, 0);
    assert_eq!(pending_reindex_jobs(&db_path), 0);
    assert_eq!(building_generation(&db_path), None);
}

#[test]
fn explicit_root_never_falls_back_to_the_old_volume_mount() {
    let temp = TempDir::new();
    let (library, old_root) = index_photos(&temp, 1);
    let db_path = library.join("library.db");
    let new_root = temp.path().join("authoritative-root");
    fs::create_dir_all(&new_root).unwrap();

    // The old mount still contains the file. An empty explicit root must still be treated as
    // authoritative and block publication instead of silently reindexing the old media.
    let error = run_index_reindex(&reindex_args(
        &library,
        Some(&new_root),
        false,
        true,
        &temp.path().join("wrong-root.json"),
    ))
    .unwrap_err();
    assert!(error.to_string().contains("missing media"), "{error}");
    assert_eq!(published_generation(&db_path), 1);
    assert_eq!(
        building_generation(&db_path),
        Some((2, "building".to_owned()))
    );

    let rel_path = expected_rel_path(0, 0);
    let destination = new_root.join(&rel_path);
    fs::create_dir_all(destination.parent().unwrap()).unwrap();
    fs::copy(old_root.join(rel_path), destination).unwrap();

    let report = run_index_reindex(&reindex_args(
        &library,
        Some(&new_root),
        true,
        true,
        &temp.path().join("authoritative-root.json"),
    ))
    .unwrap();
    assert!(report.resumed);
    assert_eq!(report.generation, 2);
    assert_eq!(report.published_generation, 2);
    assert_eq!(report.media_root, Some(new_root.display().to_string()));
    assert_eq!(report.stats.skipped_missing, 0);
}
