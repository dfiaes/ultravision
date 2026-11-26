//! Real concurrency and corruption coverage for the SQLite writer actor (F2.10).
//!
//! These tests exercise the actual file-backed database (not `:memory:`): WAL reads concurrent
//! with a batching writer, `busy_timeout` between competing writers, bounded-queue backpressure,
//! crash-in-the-middle-of-a-transaction recovery, and restore after header corruption.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use uv_core::{AssetKind, UvError, VolumeKind, VolumeState};
use uv_db::{
    AssetRepo, AssetStatus, DbWriterActor, NewAsset, SqliteResultExt, VolumeRecord, VolumeRepo,
    WriterConfig, db_check, open_ro, open_rw,
};

/// `busy_timeout` configured by `apply_rw_pragmas`/`apply_ro_pragmas`.
const BUSY_TIMEOUT_MS: u128 = 5_000;

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_db_conc_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn db_path(&self) -> PathBuf {
        self.dir.join("library.db")
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// SQLite sidecar path (`library.db` + `-wal`/`-shm`).
fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut raw = path.as_os_str().to_owned();
    raw.push(suffix);
    PathBuf::from(raw)
}

fn seed_volume(conn: &rusqlite::Connection, id: &str) {
    VolumeRepo::upsert(
        conn,
        &VolumeRecord {
            id: id.to_owned(),
            label: "Principal".to_owned(),
            kind: VolumeKind::Fixed,
            serial: Some("SER-001".to_owned()),
            mount_path: Some("E:\\".to_owned()),
            fs: Some("NTFS".to_owned()),
            total_bytes: Some(1_000_000_000),
            free_bytes: Some(500_000_000),
            last_seen_at: Some(1_700_000_000_000),
            state: VolumeState::Online,
        },
    )
    .expect("seed volume");
}

fn make_new_asset(volume_id: &str, rel_path: &str, file_name: &str) -> NewAsset {
    NewAsset {
        volume_id: volume_id.to_owned(),
        rel_path: rel_path.to_owned(),
        file_name: file_name.to_owned(),
        ext: Some("jpg".to_owned()),
        kind: AssetKind::Photo,
        mime: Some("image/jpeg".to_owned()),
        size_bytes: 2_048,
        mtime_ns: 1_700_000_000_000_000_000,
        ctime_ns: None,
        content_hash: Some(rel_path.as_bytes().to_vec()),
        quick_hash: Some(vec![0xCD; 16]),
        phash: Some(0x1234_5678_9ABC_DEF0_u64 as i64),
        dominant_color: Some("#1E88E5".to_owned()),
        aspect_ratio: Some(1.5),
        burst_group_id: None,
        width: Some(1600),
        height: Some(1067),
        duration_ms: None,
        orientation: Some(1),
        rotation: Some(0),
        has_audio: None,
        captured_at: Some(1_700_000_000_000),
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
        indexed_at: Some(1_700_000_001_000),
        now_ms: 1_700_000_001_000,
    }
}

fn insert_asset_checked(
    conn: &rusqlite::Connection,
    volume_id: &str,
    index: usize,
) -> Result<i64, UvError> {
    AssetRepo::upsert(
        conn,
        &make_new_asset(
            volume_id,
            &format!("photos/img_{index}.jpg"),
            &format!("img_{index}.jpg"),
        ),
    )
}

fn insert_asset(conn: &rusqlite::Connection, volume_id: &str, index: usize) -> i64 {
    insert_asset_checked(conn, volume_id, index).expect("insert asset")
}

/// Two read-only connections keep answering while a writer batches N assets through the actor.
///
/// WAL must allow snapshot reads without `database is locked`; observed counts must be monotonic
/// and must end at the committed total.
#[test]
fn wal_supports_two_readers_while_a_writer_batches() {
    const TOTAL: usize = 120;

    let tmp = TempDbDir::new("wal_readers");
    let db_path = tmp.db_path();
    let handle = DbWriterActor::spawn(
        &db_path,
        WriterConfig {
            bulk_batch_max: 8,
            bulk_batch_window: Duration::from_millis(20),
            ..Default::default()
        },
    )
    .expect("spawn writer actor");

    handle
        .write_interactive(|conn| {
            seed_volume(conn, "vol-wal");
            Ok(())
        })
        .expect("seed volume");

    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let mut readers = Vec::new();
    for _ in 0..2 {
        let path = db_path.clone();
        let stop = Arc::clone(&stop);
        let ready_tx = ready_tx.clone();
        readers.push(thread::spawn(move || {
            // `open_ro` is the same path used by the UI/search reads.
            let conn = open_ro(&path).expect("open_ro must succeed while the writer batches");
            let journal_mode: String = conn
                .query_row("PRAGMA journal_mode", [], |row| row.get(0))
                .expect("read journal_mode");
            let _ = ready_tx.send(());

            let mut observed: Vec<u64> = Vec::new();
            while !stop.load(Ordering::SeqCst) {
                let counts = AssetRepo::counts(&conn)
                    .expect("read-only count must not fail with `database is locked`");
                observed.push(counts.photos);
                thread::yield_now();
            }
            observed.push(
                AssetRepo::counts(&conn)
                    .expect("final read-only count")
                    .photos,
            );
            (journal_mode, observed)
        }));
    }
    drop(ready_tx);
    for _ in 0..2 {
        ready_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("both readers must be ready before the writer starts");
    }

    let started = Instant::now();
    for index in 0..TOTAL {
        handle
            .write_bulk(move |conn| Ok(insert_asset(conn, "vol-wal", index)))
            .expect("bulk insert");
    }
    let write_elapsed = started.elapsed();
    // F2.17: `write_bulk` replies only after the enclosing micro-batch commits, so the last insert
    // is already durable here (no barrier needed).
    stop.store(true, Ordering::SeqCst);

    for reader in readers {
        let (journal_mode, observed) = reader.join().expect("reader thread");
        assert_eq!(
            journal_mode.to_lowercase(),
            "wal",
            "read-only connections must run in WAL mode"
        );
        assert!(
            !observed.is_empty(),
            "the reader must have observed at least one snapshot"
        );
        assert!(
            observed.windows(2).all(|pair| pair[0] <= pair[1]),
            "observed counts must be monotonic: {observed:?}"
        );
        assert!(
            observed.iter().all(|count| *count <= TOTAL as u64),
            "no reader may observe uncommitted rows: {observed:?}"
        );
        assert_eq!(
            *observed.last().unwrap(),
            TOTAL as u64,
            "readers must converge on the committed total"
        );
    }

    let ro = handle.read_conn().expect("read_conn");
    assert_eq!(AssetRepo::counts(&ro).expect("counts").photos, TOTAL as u64);
    let report = db_check(&ro).expect("integrity after concurrent batches");
    assert!(report.integrity_ok && report.foreign_keys_ok);
    drop(ro);

    handle.shutdown().expect("shutdown");
    eprintln!(
        "wal_supports_two_readers_while_a_writer_batches: {TOTAL} bulk inserts in {write_elapsed:?}"
    );
}

/// A second writer waits for the `BEGIN IMMEDIATE` lock instead of failing with `SQLITE_BUSY`.
#[test]
fn busy_timeout_waits_for_a_competing_writer() {
    let tmp = TempDbDir::new("busy_timeout");
    let db_path = tmp.db_path();

    // Both connections must be opened (and migrated) before the lock is taken.
    let conn_a = open_rw(&db_path).expect("open rw A");
    let conn_b = open_rw(&db_path).expect("open rw B");
    seed_volume(&conn_a, "vol-busy");

    conn_a
        .execute_batch("BEGIN IMMEDIATE")
        .expect("A acquires the write lock");
    // Uncommitted on purpose: it is what makes B wait.
    insert_asset(&conn_a, "vol-busy", 0);

    let (about_to_write_tx, about_to_write_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<Result<Duration, UvError>>();
    let b = thread::spawn(move || {
        let _ = about_to_write_tx.send(());
        let started = Instant::now();
        let outcome = insert_asset_checked(&conn_b, "vol-busy", 1).map(|_| started.elapsed());
        let _ = done_tx.send(outcome);
        drop(conn_b);
    });

    about_to_write_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("B must signal before writing");
    // Hold the lock long enough that B is forced to wait on `busy_timeout`.
    thread::sleep(Duration::from_millis(200));
    conn_a.execute_batch("COMMIT").expect("A commits");

    let waited = done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("B must finish once A commits")
        .expect("B must wait, not fail with SQLITE_BUSY");
    b.join().expect("writer thread B");

    assert!(
        waited >= Duration::from_millis(100),
        "B must have waited for A's lock, waited {waited:?}"
    );
    assert!(
        waited < Duration::from_millis(BUSY_TIMEOUT_MS as u64),
        "B must not exhaust busy_timeout, waited {waited:?}"
    );

    // Both rows are visible now: A's committed insert and B's write.
    assert_eq!(AssetRepo::counts(&conn_a).expect("counts").photos, 2);
    assert!(
        AssetRepo::get_by_path(&conn_a, "vol-busy", "photos/img_1.jpg")
            .expect("lookup B's row")
            .is_some(),
        "B's write must be committed"
    );
    eprintln!("busy_timeout_waits_for_a_competing_writer: B waited {waited:?}");
}

/// The bounded bulk queue rejects `try_enqueue_bulk` when saturated and unblocks blocked producers
/// once the writer makes room.
#[test]
fn bulk_queue_backpressure_is_bounded() {
    let tmp = TempDbDir::new("backpressure");
    let handle = DbWriterActor::spawn(
        tmp.db_path(),
        WriterConfig {
            bulk_batch_max: 1,
            bulk_batch_window: Duration::from_millis(10),
            interactive_queue_capacity: 4,
            bulk_queue_capacity: 1,
            reader_pool_size: 4,
        },
    )
    .expect("spawn writer actor");

    let stats = handle.writer_queue_stats();
    assert_eq!(stats.bulk_capacity, 1);
    assert_eq!(stats.interactive_capacity, 4);
    assert_eq!(stats.bulk_queued, 0);
    assert_eq!(stats.interactive_queued, 0);

    // Block the single writer thread inside a bulk task so nothing drains the bulk queue.
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let blocker = handle.clone();
    let blocker_thread = thread::spawn(move || {
        blocker.write_bulk(move |_conn| {
            let _ = started_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(60));
            Ok(())
        })
    });
    started_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the writer must start the blocking task");

    // One message fits the capacity-1 queue.
    let (ran_tx, ran_rx) = mpsc::channel::<()>();
    handle
        .try_enqueue_bulk(move |_conn| {
            let _ = ran_tx.send(());
            Ok(())
        })
        .expect("first try_enqueue_bulk must fit");
    assert_eq!(handle.writer_queue_stats().bulk_queued, 1);

    // The second one must be rejected instead of blocking or growing the queue.
    let err = handle
        .try_enqueue_bulk(|_conn| Ok(()))
        .expect_err("a full bulk queue must reject try_enqueue_bulk");
    match err {
        UvError::Database(message) => assert_eq!(message, "writer bulk queue full"),
        other => panic!("expected UvError::Database, got {other:?}"),
    }
    assert_eq!(handle.writer_queue_stats().bulk_queued, 1);

    // `write_bulk` (blocking) must wait for room rather than fail.
    let (blocked_done_tx, blocked_done_rx) = mpsc::channel::<bool>();
    let blocking = handle.clone();
    let blocking_thread = thread::spawn(move || {
        let outcome = blocking.write_bulk(|_conn| Ok(()));
        let _ = blocked_done_tx.send(outcome.is_ok());
    });
    assert!(
        blocked_done_rx
            .recv_timeout(Duration::from_millis(200))
            .is_err(),
        "write_bulk must block while the bulk queue is full"
    );

    release_tx.send(()).expect("release the writer");
    blocker_thread
        .join()
        .expect("blocker thread")
        .expect("blocker write_bulk");
    ran_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the queued task must run after the writer is released");
    assert!(
        blocked_done_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("the blocked producer must finish"),
        "the blocked write_bulk must succeed once there is room"
    );
    blocking_thread.join().expect("blocking producer thread");

    assert_eq!(handle.writer_queue_stats().bulk_queued, 0);
    handle.shutdown().expect("shutdown");
}

/// F2.17: a `write_bulk` producer is answered only after the micro-batch `COMMIT`.
///
/// A failed `COMMIT` must reach the caller as `Err` (never `Ok`) and must leave no row behind.
#[test]
fn bulk_reply_waits_for_commit_and_reports_commit_failure() {
    let tmp = TempDbDir::new("bulk_commit_failure");
    let handle = DbWriterActor::spawn(
        tmp.db_path(),
        WriterConfig {
            bulk_batch_max: 1,
            bulk_batch_window: Duration::from_millis(5),
            ..Default::default()
        },
    )
    .expect("spawn writer actor");

    handle
        .write_interactive(|conn| {
            seed_volume(conn, "vol-commit");
            Ok(())
        })
        .expect("seed volume");

    // The task itself succeeds; the failure is deferred to `COMMIT`. Deferred foreign keys are the
    // portable way to make an otherwise valid write fail exactly at commit time (`PRAGMA query_only`
    // does not block the commit of an already-open write transaction).
    let err = handle
        .write_bulk(|conn| {
            conn.execute_batch("PRAGMA defer_foreign_keys = ON")
                .map_db()?;
            AssetRepo::upsert(
                conn,
                &make_new_asset("vol-missing", "photos/ghost.jpg", "ghost.jpg"),
            )?;
            Ok(())
        })
        .expect_err("a failed COMMIT must be reported to the bulk producer");
    match err {
        UvError::Database(message) => assert!(
            !message.is_empty(),
            "the commit failure must carry a diagnostic message"
        ),
        other => panic!("expected UvError::Database, got {other:?}"),
    }

    // The micro-batch was rolled back: the producer's `Err` must match what is on disk.
    let ro = handle.read_conn().expect("read_conn");
    assert_eq!(
        AssetRepo::counts(&ro).expect("counts").photos,
        0,
        "a failed commit must not leave rows behind"
    );
    assert!(
        AssetRepo::get_by_path(&ro, "vol-missing", "photos/ghost.jpg")
            .expect("lookup rolled-back row")
            .is_none(),
        "the rolled-back row must not be visible"
    );
    drop(ro);

    // The writer keeps working after a failed commit.
    handle
        .write_bulk(|conn| insert_asset_checked(conn, "vol-commit", 0))
        .expect("the actor must recover after a failed commit");
    let ro = handle.read_conn().expect("read_conn");
    assert_eq!(AssetRepo::counts(&ro).expect("counts").photos, 1);
    drop(ro);

    handle.shutdown().expect("shutdown");
}

/// F2.17: when `write_bulk` returns `Ok`, the row is already committed and visible to a reader.
#[test]
fn bulk_reply_means_the_row_is_already_committed() {
    let tmp = TempDbDir::new("bulk_commit_visible");
    let handle = DbWriterActor::spawn(
        tmp.db_path(),
        WriterConfig {
            bulk_batch_max: 4,
            bulk_batch_window: Duration::from_millis(20),
            ..Default::default()
        },
    )
    .expect("spawn writer actor");

    handle
        .write_interactive(|conn| {
            seed_volume(conn, "vol-visible");
            Ok(())
        })
        .expect("seed volume");

    // Opened before the write: a separate read-only connection must observe the committed row
    // immediately after `write_bulk` returns, with no interactive barrier in between.
    let ro = handle.read_conn().expect("open_ro");
    let id = handle
        .write_bulk(|conn| insert_asset_checked(conn, "vol-visible", 0))
        .expect("bulk insert");

    assert!(
        AssetRepo::get_by_id(&ro, id)
            .expect("read committed row")
            .is_some(),
        "the row must be committed before the bulk producer is answered"
    );
    assert_eq!(AssetRepo::counts(&ro).expect("counts").photos, 1);
    drop(ro);

    handle.shutdown().expect("shutdown");
}

/// A copy taken while a transaction is open (crash mid-write) recovers to the last committed state.
#[test]
fn crash_mid_write_leaves_a_recoverable_database() {
    const COMMITTED: usize = 12;

    let tmp = TempDbDir::new("crash");
    let db_path = tmp.db_path();
    let conn = open_rw(&db_path).expect("open rw");
    seed_volume(&conn, "vol-crash");
    for index in 0..COMMITTED {
        insert_asset(&conn, "vol-crash", index);
    }
    assert_eq!(
        AssetRepo::counts(&conn).expect("counts").photos,
        COMMITTED as u64
    );

    // Second connection: an insert that is never committed, like a process killed mid-write.
    let writer = open_rw(&db_path).expect("open competing writer");
    writer
        .execute_batch("BEGIN IMMEDIATE")
        .expect("writer takes the lock");
    AssetRepo::upsert(
        &writer,
        &make_new_asset("vol-crash", "photos/uncommitted.jpg", "uncommitted.jpg"),
    )
    .expect("uncommitted insert");

    // Snapshot the database file plus its WAL while the transaction is still open.
    let snapshot_dir = TempDbDir::new("crash_snapshot");
    let snapshot_db = snapshot_dir.db_path();
    let wal = sidecar(&db_path, "-wal");
    assert!(wal.exists(), "the WAL file must exist while writing");
    std::fs::copy(&db_path, &snapshot_db).expect("copy main db file");
    std::fs::copy(&wal, sidecar(&snapshot_db, "-wal")).expect("copy WAL file");

    // The snapshot must open cleanly, pass integrity, and expose only committed rows.
    let recovered = open_rw(&snapshot_db).expect("open recovered snapshot");
    let report = db_check(&recovered).expect("recovered snapshot must pass db_check");
    assert!(report.integrity_ok);
    assert!(report.foreign_keys_ok);
    assert_eq!(report.journal_mode.to_lowercase(), "wal");
    assert_eq!(
        AssetRepo::counts(&recovered).expect("counts").photos,
        COMMITTED as u64,
        "recovery must roll back the uncommitted insert"
    );
    assert!(
        AssetRepo::get_by_path(&recovered, "vol-crash", "photos/uncommitted.jpg")
            .expect("lookup uncommitted row")
            .is_none(),
        "no partially written row may survive recovery"
    );
    let partial: i64 = recovered
        .query_row(
            "SELECT COUNT(*) FROM assets WHERE rel_path = 'photos/uncommitted.jpg'",
            [],
            |row| row.get(0),
        )
        .expect("count partial rows");
    assert_eq!(partial, 0, "no partially written row may survive recovery");
    drop(recovered);

    // Roll back the open transaction so the temp dir can be removed cleanly.
    writer.execute_batch("ROLLBACK").expect("rollback");
    drop(writer);
    drop(conn);
}

/// Corrupting the header makes `db_check` fail; restoring the backup makes it pass again.
#[test]
fn restore_after_corruption_passes_integrity_check() {
    const ROWS: usize = 5;

    let tmp = TempDbDir::new("corruption");
    let db_path = tmp.db_path();
    let conn = open_rw(&db_path).expect("open rw");
    seed_volume(&conn, "vol-corrupt");
    for index in 0..ROWS {
        insert_asset(&conn, "vol-corrupt", index);
    }
    // Fold the WAL into the main file so the backup is a single self-contained database.
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_row| Ok(()))
        .expect("checkpoint before backup");
    assert!(db_check(&conn).expect("healthy db").integrity_ok);
    drop(conn);

    let backup = tmp.path("library.backup.db");
    std::fs::copy(&db_path, &backup).expect("copy backup");

    let corrupt = tmp.path("library.corrupt.db");
    std::fs::copy(&db_path, &corrupt).expect("copy to corrupt");
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&corrupt)
            .expect("open corrupt copy for writing");
        file.seek(SeekFrom::Start(0)).expect("seek to header");
        file.write_all(b"NOT-A-SQLITE-DATABASE-HEADER")
            .expect("overwrite header");
        file.sync_all().expect("flush corruption");
    }

    // Open without pragmas so the failure surfaces in `db_check`, not while applying PRAGMAs.
    let corrupted = uv_db::rusqlite::Connection::open_with_flags(
        &corrupt,
        uv_db::rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .expect("sqlite defers header validation until the first query");
    let err = db_check(&corrupted).expect_err("a corrupted header must fail db_check");
    match err {
        UvError::Database(message) => assert!(
            !message.is_empty(),
            "corruption must be reported with a database error"
        ),
        other => panic!("expected UvError::Database, got {other:?}"),
    }
    drop(corrupted);

    // Remove stale sidecars, restore the healthy backup over the corrupt file, and re-check.
    for suffix in ["-wal", "-shm"] {
        let _ = std::fs::remove_file(sidecar(&corrupt, suffix));
    }
    std::fs::copy(&backup, &corrupt).expect("restore backup over corrupt db");

    let restored = open_ro(&corrupt).expect("open restored database");
    let report = db_check(&restored).expect("restored database must pass db_check");
    assert!(report.integrity_ok);
    assert!(report.foreign_keys_ok);
    assert_eq!(report.journal_mode.to_lowercase(), "wal");
    assert_eq!(report.schema_version, 10);
    assert_eq!(
        AssetRepo::counts(&restored).expect("counts").photos,
        ROWS as u64
    );
}
