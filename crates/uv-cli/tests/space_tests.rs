//! G6: `space report`, `space apply` (dry-run/hardlink) and `space undo`.
//!
//! Every test builds a throwaway library with two exact copies on the same volume. Hardlink
//! assertions use the OS link count, so the test proves that both paths keep the same storage.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::Connection;
use uv_cli::cli::{SpaceApplyArgs, SpaceReportArgs, SpaceUndoArgs};
use uv_cli::commands::{
    SpaceItemStatus, SpaceReportOut, run_space_apply, run_space_report, run_space_undo,
};
use uv_core::{AssetKind, VolumeKind, VolumeState};
use uv_db::{AssetRepo, AssetStatus, NewAsset, VolumeRecord, VolumeRepo, open_rw};
use uv_ingest::root_volume_id;
use uv_media::content_hash;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("uv-cli-space-{}-{stamp}", std::process::id()));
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

struct PairFixture {
    temp: TempDir,
    library: PathBuf,
    media: PathBuf,
    canonical: PathBuf,
    duplicate: PathBuf,
    canonical_id: i64,
    duplicate_id: i64,
    hash: [u8; 16],
    size: u64,
}

impl PairFixture {
    fn same_volume(duplicate_bytes: Option<&[u8]>) -> Self {
        let temp = TempDir::new();
        let media = temp.path().join("media");
        let library = temp.path().join("library");
        fs::create_dir_all(&media).unwrap();
        fs::create_dir_all(&library).unwrap();

        let canonical = media.join("canonical.jpg");
        let duplicate = media.join("duplicate.jpg");
        let bytes = b"ultavision-space-fixture-0123456789";
        fs::write(&canonical, bytes).unwrap();
        fs::write(&duplicate, duplicate_bytes.unwrap_or(bytes)).unwrap();
        let hash = content_hash(&canonical).unwrap();
        let size = bytes.len() as u64;

        let db_path = library.join("library.db");
        let conn = open_rw(&db_path).unwrap();
        let volume_id = root_volume_id(&media);
        insert_volume(&conn, &volume_id, &media);
        let canonical_id = insert_asset(&conn, &volume_id, "canonical.jpg", hash, size);
        let duplicate_id = insert_asset(&conn, &volume_id, "duplicate.jpg", hash, size);
        drop(conn);

        Self {
            temp,
            library,
            media,
            canonical,
            duplicate,
            canonical_id,
            duplicate_id,
            hash,
            size,
        }
    }
}

fn insert_volume(conn: &Connection, id: &str, mount_path: &Path) {
    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: id.to_owned(),
            label: "space-test".to_owned(),
            kind: VolumeKind::Fixed,
            serial: None,
            mount_path: Some(mount_path.to_string_lossy().into_owned()),
            fs: None,
            total_bytes: None,
            free_bytes: None,
            last_seen_at: Some(uv_db::now_unix_ms()),
            state: VolumeState::Online,
        },
    )
    .unwrap();
}

fn insert_asset(
    conn: &Connection,
    volume_id: &str,
    rel_path: &str,
    hash: [u8; 16],
    size_bytes: u64,
) -> i64 {
    AssetRepo::upsert(
        conn,
        &NewAsset {
            volume_id: volume_id.to_owned(),
            rel_path: rel_path.to_owned(),
            file_name: rel_path.to_owned(),
            ext: Some("jpg".to_owned()),
            kind: AssetKind::Photo,
            mime: Some("image/jpeg".to_owned()),
            size_bytes: i64::try_from(size_bytes).unwrap(),
            mtime_ns: 1,
            ctime_ns: None,
            content_hash: Some(hash.to_vec()),
            quick_hash: None,
            phash: None,
            dominant_color: None,
            aspect_ratio: None,
            burst_group_id: None,
            width: Some(64),
            height: Some(64),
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
            status: AssetStatus::Ready,
            error: None,
            indexed_at: Some(uv_db::now_unix_ms()),
            now_ms: uv_db::now_unix_ms(),
        },
    )
    .unwrap()
}

fn report(library: &Path) -> SpaceReportOut {
    run_space_report(&SpaceReportArgs {
        library: library.to_path_buf(),
        json: true,
    })
    .unwrap()
}

fn apply_args(
    library: &Path,
    dry_run: bool,
    hardlink: bool,
    report: Option<&Path>,
    journal: Option<&Path>,
) -> SpaceApplyArgs {
    SpaceApplyArgs {
        library: library.to_path_buf(),
        dry_run,
        hardlink,
        report: report.map(Path::to_path_buf),
        journal: journal.map(Path::to_path_buf),
        json: true,
    }
}

fn undo_args(library: &Path, journal: &Path) -> SpaceUndoArgs {
    SpaceUndoArgs {
        library: library.to_path_buf(),
        journal: journal.to_path_buf(),
        json: true,
    }
}

fn link_count(path: &Path) -> u64 {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    unsafe extern "system" {
        fn GetFileInformationByHandle(
            file: *mut core::ffi::c_void,
            info: *mut ByHandleFileInformation,
        ) -> i32;
    }

    let file = fs::File::open(path).unwrap();
    // SAFETY: the struct is plain-old-data and the handle stays open for the call.
    let mut info: ByHandleFileInformation = unsafe { std::mem::zeroed() };
    // SAFETY: `file` owns a valid handle and `info` points to writable storage.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    assert_ne!(ok, 0, "GetFileInformationByHandle failed");
    u64::from(info.number_of_links)
}

fn set_mtime(path: &Path, seconds: u64) {
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(seconds))
        .unwrap();
}

fn media_entries(media: &Path) -> usize {
    fs::read_dir(media).unwrap().count()
}

#[test]
fn space_report_counts_logical_bytes_and_exact_duplicates() {
    let fixture = PairFixture::same_volume(None);
    let out = report(&fixture.library);

    assert_eq!(out.assets, 2);
    assert_eq!(out.total_logical_bytes, fixture.size * 2);
    assert_eq!(out.exact_duplicate_groups, 1);
    assert_eq!(out.duplicate_copies, 1);
    assert_eq!(out.reclaimable_bytes, fixture.size);
    assert_eq!(out.hardlink_candidates, 1);
    assert_eq!(out.hardlink_reclaimable_bytes, fixture.size);
    assert!(out.risks.is_empty(), "{:?}", out.risks);
    assert_eq!(out.groups.len(), 1);

    let group = &out.groups[0];
    assert_eq!(group.content_hash, hex::encode(fixture.hash));
    assert_eq!(group.canonical_asset_id, fixture.canonical_id);
    assert_eq!(group.members.len(), 2);
    assert_eq!(group.extra_copies, 1);
    assert!(
        group
            .members
            .iter()
            .any(|member| member.asset_id == fixture.duplicate_id
                && member.hash_ok
                && member.linkable
                && member.same_volume_as_canonical)
    );
}

#[test]
fn space_dry_run_does_not_touch_media_bytes_or_mtime() {
    let fixture = PairFixture::same_volume(None);
    set_mtime(&fixture.canonical, 1_600_000_000);
    set_mtime(&fixture.duplicate, 1_600_000_100);
    let before = [
        (
            fs::read(&fixture.canonical).unwrap(),
            fs::metadata(&fixture.canonical)
                .unwrap()
                .modified()
                .unwrap(),
        ),
        (
            fs::read(&fixture.duplicate).unwrap(),
            fs::metadata(&fixture.duplicate)
                .unwrap()
                .modified()
                .unwrap(),
        ),
    ];
    let report_path = fixture.temp.path().join("space-dry.json");
    let journal_path = fixture.temp.path().join("space-journal.jsonl");

    let out = run_space_apply(&apply_args(
        &fixture.library,
        true,
        false,
        Some(&report_path),
        Some(&journal_path),
    ))
    .unwrap();

    assert!(out.dry_run);
    assert_eq!(out.planned, 1);
    assert_eq!(out.hardlinked, 0);
    assert_eq!(out.failed, 0);
    assert_eq!(out.bytes_reclaimed, 0);
    assert_eq!(out.bytes_planned, fixture.size);
    assert!(report_path.is_file(), "dry-run must write only the report");
    assert!(!journal_path.exists(), "dry-run must not create a journal");
    assert_eq!(media_entries(&fixture.media), 2);
    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(written["mode"], "dry_run");
    assert_eq!(written["items"][0]["status"], "planned");
    assert_eq!(written["report"]["groups"][0]["extra_copies"], 1);

    for (path, (bytes, mtime)) in [
        (&fixture.canonical, &before[0]),
        (&fixture.duplicate, &before[1]),
    ] {
        assert_eq!(
            &fs::read(path).unwrap(),
            bytes,
            "{} changed",
            path.display()
        );
        assert_eq!(
            &fs::metadata(path).unwrap().modified().unwrap(),
            mtime,
            "{} mtime changed",
            path.display()
        );
    }
    assert_eq!(link_count(&fixture.canonical), 1);
    assert_eq!(link_count(&fixture.duplicate), 1);
}

#[test]
fn space_hardlink_keeps_both_paths_and_shares_storage() {
    let fixture = PairFixture::same_volume(None);
    let journal_path = fixture.temp.path().join("space-journal.jsonl");
    let report_path = fixture.temp.path().join("space-apply.json");

    let out = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        Some(&report_path),
        Some(&journal_path),
    ))
    .unwrap();

    assert_eq!(out.hardlinked, 1);
    assert_eq!(out.failed, 0);
    assert_eq!(out.skipped, 0);
    assert_eq!(out.bytes_reclaimed, fixture.size);
    assert_eq!(out.items.len(), 1);
    assert_eq!(out.items[0].status, SpaceItemStatus::Done);
    assert_eq!(out.items[0].canonical_asset_id, fixture.canonical_id);

    assert!(fixture.canonical.is_file());
    assert!(fixture.duplicate.is_file());
    assert_eq!(
        fs::read(&fixture.canonical).unwrap(),
        fs::read(&fixture.duplicate).unwrap()
    );
    assert_eq!(link_count(&fixture.canonical), 2);
    assert_eq!(link_count(&fixture.duplicate), 2);
    assert!(report_path.is_file());

    let journal = fs::read_to_string(&journal_path).unwrap();
    let lines = journal.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 1, "{journal}");
    let entry: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert!(
        entry["move_id"]
            .as_str()
            .unwrap()
            .starts_with("space-link-")
    );
    assert_eq!(entry["mode"], "copy");
    assert_eq!(entry["status"], "done");
}

#[test]
fn space_undo_restores_independent_copies_and_is_idempotent() {
    let fixture = PairFixture::same_volume(None);
    let journal_path = fixture.temp.path().join("space-journal.jsonl");

    let applied = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        None,
        Some(&journal_path),
    ))
    .unwrap();
    assert_eq!(applied.hardlinked, 1);
    assert_eq!(link_count(&fixture.canonical), 2);
    assert_eq!(link_count(&fixture.duplicate), 2);

    let undone = run_space_undo(&undo_args(&fixture.library, &journal_path)).unwrap();
    assert_eq!(undone.undone, 1);
    assert_eq!(undone.failed, 0);
    assert_eq!(undone.bytes_restored, fixture.size);
    assert_eq!(link_count(&fixture.canonical), 1);
    assert_eq!(link_count(&fixture.duplicate), 1);
    assert_eq!(
        fs::read(&fixture.canonical).unwrap(),
        fs::read(&fixture.duplicate).unwrap()
    );

    let journal = fs::read_to_string(&journal_path).unwrap();
    let lines = journal.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 2, "{journal}");
    let restore: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
    assert!(
        restore["move_id"]
            .as_str()
            .unwrap()
            .starts_with("space-restore-")
    );
    assert_eq!(restore["status"], "undone");
    assert!(
        restore["undo_of"]
            .as_str()
            .unwrap()
            .starts_with("space-link-")
    );

    let again = run_space_undo(&undo_args(&fixture.library, &journal_path)).unwrap();
    assert_eq!(again.undone, 0);
    assert_eq!(again.failed, 0);
}

#[test]
fn space_apply_refuses_divergent_content() {
    // Same length, different bytes, but the catalog still claims the canonical hash.
    let divergent = b"ultavision-space-fixture-9876543210";
    let fixture = PairFixture::same_volume(Some(divergent));
    let before = fs::read(&fixture.duplicate).unwrap();
    let journal_path = fixture.temp.path().join("space-journal.jsonl");

    let out = report(&fixture.library);
    assert_eq!(out.hardlink_candidates, 0);
    assert!(
        out.risks
            .iter()
            .any(|risk| risk.kind == "content_changed" && risk.severity == "error"),
        "{:?}",
        out.risks
    );

    let dry_run = run_space_apply(&apply_args(&fixture.library, true, false, None, None)).unwrap();
    assert_eq!(dry_run.planned, 0);
    assert_eq!(dry_run.skipped, 1);
    assert_eq!(
        dry_run
            .items
            .iter()
            .find(|item| item.asset_id == fixture.duplicate_id)
            .unwrap()
            .status,
        SpaceItemStatus::Skipped
    );

    let applied = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        None,
        Some(&journal_path),
    ))
    .unwrap();
    assert_eq!(applied.hardlinked, 0);
    assert_eq!(applied.failed, 0);
    assert_eq!(fs::read(&fixture.duplicate).unwrap(), before);
    assert_eq!(link_count(&fixture.canonical), 1);
    assert_eq!(link_count(&fixture.duplicate), 1);
    assert!(!journal_path.exists(), "no entry should be journaled");
    assert_eq!(media_entries(&fixture.media), 2);
}

#[test]
fn space_apply_refuses_cross_volume_duplicates() {
    let temp = TempDir::new();
    let media = temp.path().join("media");
    let library = temp.path().join("library");
    fs::create_dir_all(&media).unwrap();
    fs::create_dir_all(&library).unwrap();
    let canonical = media.join("canonical.jpg");
    let duplicate = media.join("duplicate.jpg");
    let bytes = b"ultavision-space-cross-volume-012345";
    fs::write(&canonical, bytes).unwrap();
    fs::write(&duplicate, bytes).unwrap();
    let hash = content_hash(&canonical).unwrap();
    let size = bytes.len() as u64;

    // Different volume ids that deliberately resolve to the same real mount path: the filesystem
    // lookup works, so only the volume policy can refuse the hardlink.
    let (volume_a, volume_b) = if cfg!(windows) {
        ("root:C:\\uv-space-a", "root:D:\\uv-space-b")
    } else {
        ("root:/uv-space-a", "root:/uv-space-b")
    };
    let db_path = library.join("library.db");
    let conn = open_rw(&db_path).unwrap();
    insert_volume(&conn, volume_a, &media);
    insert_volume(&conn, volume_b, &media);
    insert_asset(&conn, volume_a, "canonical.jpg", hash, size);
    insert_asset(&conn, volume_b, "duplicate.jpg", hash, size);
    drop(conn);

    let out = report(&library);
    assert_eq!(out.exact_duplicate_groups, 1);
    assert_eq!(out.hardlink_candidates, 0);
    assert_eq!(out.hardlink_reclaimable_bytes, 0);
    assert!(
        out.risks.iter().any(|risk| risk.kind == "cross_volume"),
        "{:?}",
        out.risks
    );

    let journal_path = temp.path().join("space-journal.jsonl");
    let applied = run_space_apply(&apply_args(
        &library,
        false,
        true,
        None,
        Some(&journal_path),
    ))
    .unwrap();
    assert_eq!(applied.hardlinked, 0);
    assert_eq!(applied.skipped, 1);
    assert_eq!(link_count(&canonical), 1);
    assert_eq!(link_count(&duplicate), 1);
    assert_eq!(fs::read(&canonical).unwrap(), fs::read(&duplicate).unwrap());
}

#[test]
fn space_undo_rejects_an_invalid_journal() {
    let fixture = PairFixture::same_volume(None);
    let journal_path = fixture.temp.path().join("space-journal.jsonl");
    fs::write(&journal_path, "{not-json}\n").unwrap();

    let error = run_space_undo(&undo_args(&fixture.library, &journal_path)).unwrap_err();
    assert!(
        error.to_string().contains("journal inválido"),
        "unexpected error: {error}"
    );
    assert_eq!(
        fs::read(&fixture.canonical).unwrap().len(),
        fixture.size as usize
    );
    assert_eq!(link_count(&fixture.canonical), 1);

    let error = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        None,
        Some(&journal_path),
    ))
    .unwrap_err();
    assert!(
        error.to_string().contains("journal inválido"),
        "apply must validate the journal before touching files: {error}"
    );
    assert_eq!(link_count(&fixture.canonical), 1);
    assert_eq!(link_count(&fixture.duplicate), 1);

    let reserved = fixture.library.join("move_journal.jsonl");
    let error = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        None,
        Some(&reserved),
    ))
    .unwrap_err();
    assert!(
        error.to_string().contains("reservado"),
        "the F6.13 journal must stay dedicated: {error}"
    );
    assert!(!reserved.exists());
    assert_eq!(link_count(&fixture.canonical), 1);
}

#[test]
fn space_apply_refuses_output_paths_that_collide_with_media_or_db() {
    let fixture = PairFixture::same_volume(None);
    let before = fs::read(&fixture.duplicate).unwrap();

    let error = run_space_apply(&apply_args(
        &fixture.library,
        true,
        false,
        Some(&fixture.duplicate),
        None,
    ))
    .unwrap_err();
    assert!(
        error.to_string().contains("não pode sobrescrever"),
        "report must not overwrite a media asset: {error}"
    );
    assert_eq!(fs::read(&fixture.duplicate).unwrap(), before);

    let db_path = fixture.library.join("library.db");
    let error = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        None,
        Some(&db_path),
    ))
    .unwrap_err();
    assert!(
        error.to_string().contains("não pode sobrescrever"),
        "journal must not overwrite the database: {error}"
    );
    assert!(db_path.is_file());

    let same = fixture.temp.path().join("same-output.jsonl");
    let error = run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        Some(&same),
        Some(&same),
    ))
    .unwrap_err();
    assert!(
        error.to_string().contains("devem ser arquivos diferentes"),
        "journal and report must be distinct files: {error}"
    );
    assert!(!same.exists());
}

#[test]
fn space_undo_rejects_a_journal_from_another_library() {
    let first = PairFixture::same_volume(None);
    let journal_path = first.temp.path().join("space-journal.jsonl");
    run_space_apply(&apply_args(
        &first.library,
        false,
        true,
        None,
        Some(&journal_path),
    ))
    .unwrap();
    assert_eq!(link_count(&first.canonical), 2);

    let second = PairFixture::same_volume(None);
    let error = run_space_undo(&undo_args(&second.library, &journal_path)).unwrap_err();
    assert!(
        error.to_string().contains("não pertence à biblioteca"),
        "undo must refuse a journal from another library: {error}"
    );
    assert_eq!(link_count(&first.canonical), 2);
    assert_eq!(link_count(&first.duplicate), 2);
}

#[test]
fn space_undo_refuses_a_divergent_duplicate() {
    let fixture = PairFixture::same_volume(None);
    let journal_path = fixture.temp.path().join("space-journal.jsonl");
    run_space_apply(&apply_args(
        &fixture.library,
        false,
        true,
        None,
        Some(&journal_path),
    ))
    .unwrap();
    assert_eq!(link_count(&fixture.duplicate), 2);

    // Break the link and put different bytes at the duplicate path: undo must not clobber it.
    fs::remove_file(&fixture.duplicate).unwrap();
    fs::write(&fixture.duplicate, b"conteudo-divergente-0123456789abcdef").unwrap();
    let before = fs::read(&fixture.duplicate).unwrap();

    let out = run_space_undo(&undo_args(&fixture.library, &journal_path)).unwrap();
    assert_eq!(out.undone, 0);
    assert_eq!(out.failed, 1);
    assert_eq!(fs::read(&fixture.duplicate).unwrap(), before);
    assert!(
        out.items[0]
            .error
            .as_deref()
            .is_some_and(|error| error.contains("divergente")),
        "{:?}",
        out.items
    );
}
