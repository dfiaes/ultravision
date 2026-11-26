//! UV2-36a: reusable read-only SQLite connection pool.
//!
//! These tests use a real file-backed WAL database (never `:memory:`) so the same code paths the
//! UI/search readers use are exercised: strict `SQLITE_OPEN_READ_ONLY` handles, `query_only`,
//! FTS5 reads, bounded checkout, and concurrent readers while the writer actor batches.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use uv_core::UvError;
use uv_db::rusqlite::{self, params};
use uv_db::{
    DbWriterActor, ReadPool, ReadPoolConfig, SqliteResultExt, WriterConfig, open_ro, open_rw,
};

struct TempDbDir {
    dir: PathBuf,
}

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("uv_db_pool_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn db_path(&self) -> PathBuf {
        self.dir.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Creates a migrated database at `path` (via the real writer opener) and seeds the FTS index.
fn seeded_db(path: &Path) {
    let conn = open_rw(path).expect("migrate database");
    seed_fts(&conn, 0, "sunset over the beach");
    seed_fts(&conn, 1, "sunrise over the mountains");
}

fn seed_fts(conn: &rusqlite::Connection, rowid: i64, file_name: &str) {
    conn.execute(
        "INSERT INTO asset_fts(rowid, file_name, note, tags, people, place) \
         VALUES (?1, ?2, '', '', '', '')",
        params![rowid, file_name],
    )
    .expect("seed asset_fts");
}

fn fts_count(conn: &rusqlite::Connection) -> i64 {
    conn.query_row("SELECT COUNT(*) FROM asset_fts", [], |row| row.get(0))
        .map_db()
        .expect("count asset_fts")
}

fn pool(path: &Path, config: ReadPoolConfig) -> ReadPool {
    ReadPool::open(path, config).expect("open read pool")
}

#[test]
fn defaults_are_sized_for_readers() {
    let config = ReadPoolConfig::default();
    assert_eq!(config.size, 4);
    assert_eq!(config.cache_kib, 8192, "readers default to 8 MiB of cache");
    assert!(config.query_only, "readers default to query_only");
    assert_eq!(config.checkout_timeout, Duration::from_secs(5));
    assert_eq!(WriterConfig::default().reader_pool_size, 4);

    let tmp = TempDbDir::new("defaults");
    seeded_db(&tmp.db_path());
    let pool = pool(&tmp.db_path(), ReadPoolConfig::default());
    assert_eq!(pool.size(), 4);
    let stats = pool.stats();
    assert_eq!(stats.open, 4, "the pool opens its connections eagerly");
    assert_eq!(stats.idle, 4);
    assert_eq!(stats.checkouts, 0);
    assert_eq!(stats.waits, 0);
}

#[test]
fn pool_reuses_connections_and_bounds_opens() {
    let tmp = TempDbDir::new("reuse");
    seeded_db(&tmp.db_path());
    let pool = pool(
        &tmp.db_path(),
        ReadPoolConfig {
            size: 2,
            ..ReadPoolConfig::default()
        },
    );

    let first = pool.checkout().expect("first checkout");
    let second = pool.checkout().expect("second checkout");
    assert_eq!(fts_count(&first), 2);
    assert_eq!(fts_count(&second), 2);

    let saturated = pool.stats();
    assert_eq!(saturated.open, 2);
    assert_eq!(saturated.idle, 0);
    assert_eq!(saturated.checkouts, 2);

    drop(first);
    drop(second);
    let returned = pool.stats();
    assert_eq!(returned.open, 2, "dropping a guard must not close the conn");
    assert_eq!(returned.idle, 2);

    // The same two handles are reused: open never exceeds `size`.
    let third = pool.checkout().expect("third checkout");
    let fourth = pool.checkout().expect("fourth checkout");
    assert_eq!(fts_count(&third), 2);
    assert_eq!(fts_count(&fourth), 2);
    let reused = pool.stats();
    assert_eq!(reused.open, 2, "no extra connection may be opened");
    assert_eq!(reused.checkouts, 4);
    drop(third);
    drop(fourth);

    pool.with_conn(|conn| {
        assert_eq!(fts_count(conn), 2);
        Ok(())
    })
    .expect("with_conn");
    assert_eq!(pool.stats().open, 2);
    assert_eq!(pool.stats().idle, 2);
}

#[test]
fn read_only_connection_rejects_writes() {
    let tmp = TempDbDir::new("read_only");
    seeded_db(&tmp.db_path());
    let pool = pool(&tmp.db_path(), ReadPoolConfig::default());

    pool.with_conn(|conn| {
        let query_only: i32 = conn
            .query_row("PRAGMA query_only", [], |row| row.get(0))
            .map_db()?;
        assert_eq!(query_only, 1, "query_only must be enabled by default");

        let err = conn
            .execute(
                "INSERT INTO asset_fts(rowid, file_name, note, tags, people, place) \
                 VALUES (99, 'forbidden', '', '', '', '')",
                [],
            )
            .expect_err("a read-only connection must reject INSERT");
        let message = err.to_string().to_lowercase();
        assert!(
            message.contains("readonly") || message.contains("read-only"),
            "unexpected write error: {message}"
        );

        let affected = conn
            .execute("DELETE FROM asset_fts WHERE rowid = 1", [])
            .expect_err("a read-only connection must reject DELETE");
        assert!(
            affected.to_string().to_lowercase().contains("read"),
            "unexpected delete error: {affected}"
        );
        Ok(())
    })
    .expect("read-only assertions");

    // Nothing was written: the reference read-write connection still sees the seed.
    let rw = open_rw(&tmp.db_path()).expect("open rw");
    assert_eq!(fts_count(&rw), 2);
}

#[test]
fn query_only_is_configurable() {
    let tmp = TempDbDir::new("query_only_off");
    seeded_db(&tmp.db_path());
    let pool = pool(
        &tmp.db_path(),
        ReadPoolConfig {
            query_only: false,
            ..ReadPoolConfig::default()
        },
    );

    pool.with_conn(|conn| {
        let query_only: i32 = conn
            .query_row("PRAGMA query_only", [], |row| row.get(0))
            .map_db()?;
        assert_eq!(query_only, 0);
        // The open flags alone still make the connection read-only.
        let err = conn
            .execute(
                "INSERT INTO asset_fts(rowid, file_name, note, tags, people, place) \
                 VALUES (100, 'still forbidden', '', '', '', '')",
                [],
            )
            .expect_err("SQLITE_OPEN_READ_ONLY must reject writes even without query_only");
        assert!(err.to_string().to_lowercase().contains("read"));
        Ok(())
    })
    .expect("query_only assertions");
}

#[test]
fn fts5_match_and_bm25_work_under_query_only() {
    let tmp = TempDbDir::new("fts");
    seeded_db(&tmp.db_path());
    let pool = pool(&tmp.db_path(), ReadPoolConfig::default());

    pool.with_conn(|conn| {
        let mut stmt = conn
            .prepare(
                "SELECT rowid, file_name, bm25(asset_fts) AS score \
                 FROM asset_fts WHERE asset_fts MATCH 'sunset' ORDER BY score",
            )
            .map_db()?;
        let hits: Vec<(i64, String, f64)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;

        assert_eq!(hits.len(), 1, "MATCH must find exactly the seeded row");
        assert_eq!(hits[0].0, 0);
        assert!(hits[0].1.contains("sunset"));
        assert!(
            hits[0].2.is_finite() && hits[0].2 <= 0.0,
            "bm25 must return a finite non-positive rank, got {}",
            hits[0].2
        );

        let mut stmt = conn
            .prepare("SELECT COUNT(*) FROM asset_fts WHERE asset_fts MATCH 'mountains'")
            .map_db()?;
        let count: i64 = stmt.query_row([], |row| row.get(0)).map_db()?;
        assert_eq!(count, 1);
        Ok(())
    })
    .expect("FTS5 under query_only");
}

#[test]
fn invalidate_discards_idle_connections() {
    let tmp = TempDbDir::new("invalidate");
    seeded_db(&tmp.db_path());
    let pool = pool(
        &tmp.db_path(),
        ReadPoolConfig {
            size: 2,
            ..ReadPoolConfig::default()
        },
    );

    // Warm both connections and return them to the pool.
    drop(pool.checkout().expect("first"));
    drop(pool.checkout().expect("second"));
    assert_eq!(pool.stats().open, 2);
    assert_eq!(pool.stats().idle, 2);

    let discarded = pool.invalidate();
    assert_eq!(discarded, 2);
    let after = pool.stats();
    assert_eq!(after.open, 0, "idle connections must be closed");
    assert_eq!(after.idle, 0);

    // The next checkout transparently opens a fresh connection.
    let fresh = pool.checkout().expect("checkout after invalidate");
    assert_eq!(fts_count(&fresh), 2);
    assert_eq!(pool.stats().open, 1);
    drop(fresh);
    assert_eq!(pool.stats().idle, 1);
}

#[test]
fn invalidate_does_not_let_checked_out_connections_back_in() {
    let tmp = TempDbDir::new("invalidate_checked_out");
    seeded_db(&tmp.db_path());
    let pool = pool(
        &tmp.db_path(),
        ReadPoolConfig {
            size: 1,
            ..ReadPoolConfig::default()
        },
    );

    let held = pool.checkout().expect("hold the only connection");
    assert_eq!(pool.stats().open, 1);

    assert_eq!(pool.invalidate(), 0, "nothing idle to discard");
    drop(held);

    let after = pool.stats();
    assert_eq!(
        after.open, 0,
        "the stale connection must be closed on return"
    );
    assert_eq!(after.idle, 0);

    drop(pool.checkout().expect("fresh connection after invalidate"));
    assert_eq!(pool.stats().open, 1);
}

#[test]
fn checkout_times_out_when_pool_is_exhausted() {
    let tmp = TempDbDir::new("timeout");
    seeded_db(&tmp.db_path());
    let pool = Arc::new(pool(
        &tmp.db_path(),
        ReadPoolConfig {
            size: 1,
            checkout_timeout: Duration::from_millis(150),
            ..ReadPoolConfig::default()
        },
    ));

    let held = pool.checkout().expect("hold the only connection");

    let worker = Arc::clone(&pool);
    let started = Instant::now();
    let (done_tx, done_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let outcome = worker.checkout().map(|conn| fts_count(&conn));
        let _ = done_tx.send((outcome, started.elapsed()));
    });

    let (outcome, elapsed) = done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("a pool-exhausted checkout must not hang");
    handle.join().expect("checkout thread");

    match outcome {
        Err(UvError::Database(message)) => {
            assert!(
                message.contains("checkout timeout"),
                "unexpected error: {message}"
            );
        }
        other => panic!("expected a checkout timeout error, got {other:?}"),
    }
    assert!(
        elapsed >= Duration::from_millis(100),
        "checkout must actually wait, waited {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "checkout must honor the configured timeout, waited {elapsed:?}"
    );
    assert_eq!(pool.stats().waits, 1);
    assert_eq!(pool.stats().open, 1);

    // Returning the connection unblocks the pool without a deadlock.
    drop(held);
    let conn = pool.checkout().expect("checkout after the holder returns");
    assert_eq!(fts_count(&conn), 2);
    drop(conn);
}

#[test]
fn excess_checkouts_are_serialized_without_deadlock() {
    const THREADS: usize = 6;

    let tmp = TempDbDir::new("serialized");
    seeded_db(&tmp.db_path());
    let pool = Arc::new(pool(
        &tmp.db_path(),
        ReadPoolConfig {
            size: 2,
            checkout_timeout: Duration::from_secs(10),
            ..ReadPoolConfig::default()
        },
    ));

    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let mut workers = Vec::new();

    for _ in 0..THREADS {
        let pool = Arc::clone(&pool);
        let in_flight = Arc::clone(&in_flight);
        let max_in_flight = Arc::clone(&max_in_flight);
        let completed = Arc::clone(&completed);
        let ready_tx = ready_tx.clone();
        workers.push(thread::spawn(move || {
            let _ = ready_tx.send(());
            pool.with_conn(|conn| {
                let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_in_flight.fetch_max(now, Ordering::SeqCst);
                assert_eq!(fts_count(conn), 2);
                thread::sleep(Duration::from_millis(10));
                in_flight.fetch_sub(1, Ordering::SeqCst);
                completed.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .expect("every queued checkout must be served");
        }));
    }
    drop(ready_tx);
    for _ in 0..THREADS {
        ready_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("worker ready");
    }
    for worker in workers {
        worker.join().expect("serialized checkout thread");
    }

    assert_eq!(completed.load(Ordering::SeqCst), THREADS);
    assert!(
        max_in_flight.load(Ordering::SeqCst) <= 2,
        "more connections were in flight than the configured size"
    );
    let stats = pool.stats();
    assert_eq!(stats.open, 2, "the pool must never exceed its size");
    assert_eq!(stats.idle, 2);
    assert_eq!(stats.checkouts, THREADS as u64);
    assert!(
        stats.waits > 0,
        "requests above the pool size must be recorded as waits"
    );
}

#[test]
fn pooled_readers_work_while_writer_batches() {
    const TOTAL: usize = 120;

    let tmp = TempDbDir::new("readers_during_batch");
    let db_path = tmp.db_path();
    let handle = DbWriterActor::spawn(
        &db_path,
        WriterConfig {
            bulk_batch_max: 8,
            bulk_batch_window: Duration::from_millis(20),
            reader_pool_size: 2,
            ..WriterConfig::default()
        },
    )
    .expect("spawn writer actor");

    assert_eq!(handle.read_pool().size(), 2);
    assert_eq!(handle.read_pool().stats().open, 2);

    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let mut readers = Vec::new();
    for _ in 0..2 {
        let db = handle.clone();
        let stop = Arc::clone(&stop);
        let ready_tx = ready_tx.clone();
        readers.push(thread::spawn(move || {
            let _ = ready_tx.send(());
            let mut observed: Vec<i64> = Vec::new();
            while !stop.load(Ordering::SeqCst) {
                let count = db
                    .read_conn_pooled()
                    .expect("pooled checkout during the batch")
                    .query_row("SELECT COUNT(*) FROM asset_fts", [], |row| row.get(0))
                    .map_db()
                    .expect("pooled read must not fail while the writer batches");
                observed.push(count);
                thread::yield_now();
            }
            observed.push(
                db.read_pool()
                    .with_conn(|conn| {
                        conn.query_row("SELECT COUNT(*) FROM asset_fts", [], |row| row.get(0))
                            .map_db()
                    })
                    .expect("final pooled read"),
            );
            observed
        }));
    }
    drop(ready_tx);
    for _ in 0..2 {
        ready_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("reader ready");
    }

    for index in 0..TOTAL {
        handle
            .write_bulk(move |conn| {
                seed_fts(conn, index as i64, &format!("batch item {index}"));
                Ok(())
            })
            .expect("bulk insert");
    }
    stop.store(true, Ordering::SeqCst);

    for reader in readers {
        let observed = reader.join().expect("reader thread");
        assert!(
            observed.windows(2).all(|pair| pair[0] <= pair[1]),
            "pooled reads must be monotonic: {observed:?}"
        );
        assert!(
            observed.iter().all(|count| *count <= TOTAL as i64),
            "a pooled reader must never see uncommitted rows: {observed:?}"
        );
        assert_eq!(
            *observed.last().unwrap(),
            TOTAL as i64,
            "pooled readers must converge on the committed total"
        );
    }

    // The compatible fresh-connection path keeps working alongside the pool.
    let fresh = handle.read_conn().expect("read_conn");
    assert_eq!(fts_count(&fresh), TOTAL as i64);
    assert_eq!(handle.read_pool().stats().open, 2);

    handle.shutdown().expect("shutdown");
}

#[test]
fn pool_can_be_opened_directly_on_an_existing_database() {
    let tmp = TempDbDir::new("direct");
    seeded_db(&tmp.db_path());

    let pool = pool(&tmp.db_path(), ReadPoolConfig::default());
    assert_eq!(pool.path(), tmp.db_path().as_path());
    assert_eq!(fts_count(&pool.checkout().expect("read")), 2);

    // A standalone read-only opener must agree with the pooled connection.
    let ro = open_ro(&tmp.db_path()).expect("open_ro");
    assert_eq!(fts_count(&ro), 2);
}

#[test]
fn open_fails_for_a_missing_database_file() {
    let tmp = TempDbDir::new("missing");
    let missing = tmp.db_path();
    assert!(!missing.exists());

    let err = ReadPool::open(&missing, ReadPoolConfig::default())
        .expect_err("a missing database must fail eagerly");
    match err {
        UvError::Database(message) => assert!(!message.is_empty()),
        other => panic!("expected UvError::Database, got {other:?}"),
    }
}
