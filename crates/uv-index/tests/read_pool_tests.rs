//! UV2-36b — the read-only pool adopted by [`SqliteVecIndex`].
//!
//! These tests pin the observable contract of [`SqliteVecIndex::with_read_conn`]:
//!
//! - a file-backed index owns a [`ReadPool`]; `:memory:` and caller-owned connections do not;
//! - pooled reads return exactly the same rows/stamps as the single-connection path;
//! - reads keep completing while the [`DbWriterActor`] commits bulk inserts;
//! - pool exhaustion is a clear timeout error, never a panic.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use uv_core::{KnnQuery, RefKind, Space, UvError, VectorItem, i8_slice_to_bytes, model_ids};
use uv_db::{DbWriterActor, ReadPoolConfig, SqliteResultExt, WriterConfig};
use uv_index::{SqliteVecIndex, VectorMatrix};

struct TempDbDir(PathBuf);

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("uv_read_pool_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn db_path(&self) -> PathBuf {
        self.0.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn insert_volume(conn: &Connection) -> Result<(), UvError> {
    conn.execute(
        "INSERT OR IGNORE INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .map_db()?;
    Ok(())
}

fn insert_asset(conn: &Connection, rel_path: &str) -> Result<i64, UvError> {
    insert_volume(conn)?;
    conn.execute(
        "INSERT INTO assets
           (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
            created_at, updated_at)
         VALUES ('v1', ?1, ?1, 'photo', 1, 1, 'ready', 1, 1)",
        params![rel_path],
    )
    .map_db()?;
    Ok(conn.last_insert_rowid())
}

fn vector_item(asset: i64) -> VectorItem {
    VectorItem {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        dim: 4,
        data: i8_slice_to_bytes(&[127, 0, 0, 0]),
        ref_kind: RefKind::Photo,
        ref_id: Some(asset),
        asset,
        scene: None,
        frame: None,
        ts_ms: None,
    }
}

fn count_assets(conn: &Connection) -> Result<i64, UvError> {
    conn.query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .map_db()
}

fn assert_same_matrix(left: &VectorMatrix, right: &VectorMatrix) {
    assert_eq!(left.space, right.space);
    assert_eq!(left.dim, right.dim);
    assert_eq!(left.model_id, right.model_id);
    assert_eq!(left.row_ids, right.row_ids);
    assert_eq!(left.asset_ids, right.asset_ids);
    assert_eq!(left.skipped_rows, right.skipped_rows);
    assert_eq!(left.data.len(), right.data.len());
    for (a, b) in left.data.iter().zip(&right.data) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn in_memory_index_has_no_pool_and_reads_still_work() {
    let index = SqliteVecIndex::in_memory().unwrap();
    assert!(
        index.read_pool().is_none(),
        ":memory: cannot share a pooled reader"
    );

    index
        .with_conn(|conn| insert_asset(conn, "a.jpg").map(|_| ()))
        .unwrap();
    assert_eq!(index.with_read_conn(count_assets).unwrap(), 1);
}

#[test]
fn file_index_pooled_reads_match_the_single_connection_path() {
    let tmp = TempDbDir::new("parity");
    let path = tmp.db_path();
    let index = SqliteVecIndex::open(&path).unwrap();
    let pool = index.read_pool().expect("file-backed index owns a pool");
    assert_eq!(pool.size(), ReadPoolConfig::default().size);

    let asset = index.with_conn(|conn| insert_asset(conn, "a.jpg")).unwrap();
    index
        .upsert_with_full_blobs(&[(&vector_item(asset), None)])
        .unwrap();

    let pooled_count = index.with_read_conn(count_assets).unwrap();
    let single_count = index.with_conn(count_assets).unwrap();
    assert_eq!(pooled_count, single_count);
    assert!(
        pool.stats().checkouts > 0,
        "with_read_conn must check a connection out of the pool"
    );

    // Same matrix bytes through the pool and through a plain single-connection index.
    let reader = SqliteVecIndex::new(uv_db::open_ro(&path).unwrap());
    assert!(reader.read_pool().is_none());
    assert_same_matrix(
        &index.load_matrix(Space::Visual).unwrap(),
        &reader.load_matrix(Space::Visual).unwrap(),
    );

    // Same top-k through both paths.
    let query_bytes = i8_slice_to_bytes(&[127, 0, 0, 0]);
    let query = KnnQuery {
        space: Space::Visual,
        model: model_ids::EMBED_GEMMA2_VISION,
        vector: &query_bytes,
        dim: 4,
        k: 3,
        filter: None,
    };
    let pooled_knn = index.knn_with_full_query(&query, None).unwrap();
    let single_knn = reader.knn_with_full_query(&query, None).unwrap();
    assert_eq!(pooled_knn.len(), single_knn.len());
    for (a, b) in pooled_knn.iter().zip(&single_knn) {
        assert_eq!(a.vec_rowid, b.vec_rowid);
        assert_eq!(a.distance.to_bits(), b.distance.to_bits());
    }
}

#[test]
fn concurrent_pooled_reads_finish_while_the_actor_bulk_inserts() {
    const INSERTIONS: usize = 120;
    const READERS: usize = 4;
    const READS_PER_THREAD: usize = 25;

    let tmp = TempDbDir::new("concurrent");
    let path = tmp.db_path();
    let handle = DbWriterActor::spawn(
        &path,
        WriterConfig {
            bulk_batch_max: 8,
            bulk_batch_window: Duration::from_millis(1),
            reader_pool_size: 4,
            ..WriterConfig::default()
        },
    )
    .unwrap();

    // Seed one searchable vector before the concurrent phase.
    let seed_asset = handle
        .write_bulk(|conn| insert_asset(conn, "seed.jpg"))
        .unwrap();
    {
        let index = SqliteVecIndex::open(&path).unwrap();
        index
            .upsert_with_full_blobs(&[(&vector_item(seed_asset), None)])
            .unwrap();
    }

    let index = Arc::new(SqliteVecIndex::open(&path).unwrap());
    assert!(index.read_pool().is_some());

    let barrier = Arc::new(Barrier::new(READERS + 1));
    let reads_done = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel::<bool>();

    let reader_handles: Vec<_> = (0..READERS)
        .map(|_| {
            let index = Arc::clone(&index);
            let barrier = Arc::clone(&barrier);
            let reads_done = Arc::clone(&reads_done);
            let tx = tx.clone();
            std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..READS_PER_THREAD {
                    // A pure read: the count comes from the pooled read-only connection.
                    index
                        .with_read_conn(count_assets)
                        .expect("pooled read must not block on the writer");
                    // Exercise the matrix load through the pool too.
                    index
                        .load_matrix(Space::Visual)
                        .expect("pooled matrix load");
                    reads_done.fetch_add(1, Ordering::Relaxed);
                }
                let _ = tx.send(true);
            })
        })
        .collect();
    drop(tx);

    let writer_handle = handle.clone();
    let writer_barrier = Arc::clone(&barrier);
    let writer = std::thread::spawn(move || {
        writer_barrier.wait();
        for i in 0..INSERTIONS {
            writer_handle
                .write_bulk(move |conn| {
                    insert_asset(conn, &format!("bulk_{i}.jpg"))?;
                    Ok(())
                })
                .expect("bulk insert");
        }
    });

    for _ in 0..READERS {
        let ok = rx
            .recv_timeout(Duration::from_secs(120))
            .expect("reader threads must finish while the actor writes");
        assert!(ok);
    }
    writer.join().expect("writer thread");
    for reader in reader_handles {
        reader.join().expect("reader thread");
    }

    assert_eq!(
        reads_done.load(Ordering::Relaxed),
        READERS * READS_PER_THREAD
    );

    let stats = index.read_pool().unwrap().stats();
    assert!(
        stats.checkouts >= (READERS * READS_PER_THREAD) as u64,
        "hydration must have used the pool: {stats:?}"
    );

    // Every committed insert is visible, and both paths agree on the total.
    let pooled_total = index.with_read_conn(count_assets).unwrap();
    let single_total = index.with_conn(count_assets).unwrap();
    assert_eq!(pooled_total, single_total);
    assert_eq!(pooled_total, INSERTIONS as i64 + 1);

    // The seeded matrix is still identical to a fresh single-connection load.
    index.invalidate_matrix(Space::Visual).unwrap();
    let reader = SqliteVecIndex::new(uv_db::open_ro(&path).unwrap());
    assert_same_matrix(
        &index.load_matrix(Space::Visual).unwrap(),
        &reader.load_matrix(Space::Visual).unwrap(),
    );

    handle.shutdown().unwrap();
}

#[test]
fn exhausted_pool_times_out_without_panicking() {
    let tmp = TempDbDir::new("timeout");
    let path = tmp.db_path();
    let index = SqliteVecIndex::open_with_read_pool(
        &path,
        ReadPoolConfig {
            size: 1,
            checkout_timeout: Duration::from_millis(50),
            ..ReadPoolConfig::default()
        },
    )
    .unwrap();

    let pool = Arc::clone(index.read_pool().unwrap());
    let held = pool.checkout().unwrap();

    let err = index
        .with_read_conn(|_| Ok(()))
        .expect_err("an exhausted pool must time out");
    assert!(
        matches!(err, UvError::Database(ref message) if message.contains("timeout")),
        "expected a checkout timeout, got {err}"
    );

    // Returning the connection makes the pool usable again (and no guard panics on drop).
    drop(held);
    index.with_read_conn(|_| Ok(())).unwrap();
}
