//! Reusable read-only SQLite connection pool for concurrent readers (UV2-36a).
//!
//! A library is written by a single [`crate::actor::DbWriterActor`] thread while several readers
//! (UI thumbnails, search, metadata panes) query it concurrently. Opening a fresh `?mode=ro`
//! connection per query costs file handles and drops the page cache; this pool keeps a small,
//! bounded set of read-only connections warm and hands them out through a blocking
//! [`Condvar`]-based checkout, so the number of open readers never exceeds
//! [`ReadPoolConfig::size`].
//!
//! Every pooled connection is opened with [`OpenFlags::SQLITE_OPEN_READ_ONLY`], never runs
//! migrations, and (by default) also enables `PRAGMA query_only = ON` as a second line of defense
//! against accidental writes. `PRAGMA cache_size` defaults to 8 MiB per reader instead of the
//! writer's 64 MiB, and `mmap_size` to 64 MiB instead of 256 MiB, so a pool of readers stays cheap.

use crate::error::SqliteResultExt;
use rusqlite::{Connection, OpenFlags};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use uv_core::UvError;

/// `mmap_size` applied to every pooled reader.
///
/// Deliberately smaller than the writer's 256 MiB (`apply_rw_pragmas`): readers are short-lived and
/// numerous, and the WAL page cache already serves repeated scans.
pub const READER_MMAP_SIZE_BYTES: i64 = 64 * 1024 * 1024;

/// `busy_timeout` applied to every pooled reader, matching `apply_ro_pragmas`.
pub const READER_BUSY_TIMEOUT_MS: u32 = 5_000;

/// Configuration for [`ReadPool`].
#[derive(Clone, Copy, Debug)]
pub struct ReadPoolConfig {
    /// Maximum number of live read-only connections (idle + checked out). Defaults to 4.
    pub size: usize,
    /// How long [`ReadPool::checkout`] waits for a free connection before failing. Defaults to 5 s.
    pub checkout_timeout: Duration,
    /// Per-connection page-cache budget in KiB (`PRAGMA cache_size = -cache_kib`). Defaults to
    /// 8192 KiB (8 MiB).
    pub cache_kib: i32,
    /// Sets `PRAGMA query_only = ON` on every pooled connection. Defaults to `true`.
    pub query_only: bool,
}

impl Default for ReadPoolConfig {
    fn default() -> Self {
        Self {
            size: 4,
            checkout_timeout: Duration::from_secs(5),
            cache_kib: 8192,
            query_only: true,
        }
    }
}

/// Snapshot of [`ReadPool`] counters, useful for diagnostics and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadPoolStats {
    /// Connections currently sitting in the pool, ready for reuse.
    pub idle: usize,
    /// Live connections: `idle` plus connections currently checked out.
    pub open: usize,
    /// Cumulative number of successful checkouts since the pool was opened.
    pub checkouts: u64,
    /// Cumulative number of checkouts that had to wait because the pool was exhausted.
    pub waits: u64,
}

struct PoolInner {
    idle: Vec<Connection>,
    open: usize,
    generation: u64,
    checkouts: u64,
    waits: u64,
}

/// Bounded pool of reusable read-only SQLite connections.
///
/// Connections are opened eagerly by [`ReadPool::open`] so a missing/unreadable database fails at
/// startup rather than on the first query. A checkout blocks on a condition variable (never a
/// spin loop) and fails with `UvError::Database` once [`ReadPoolConfig::checkout_timeout`] expires.
/// Requests beyond [`ReadPoolConfig::size`] are therefore serialized instead of growing the pool.
///
/// A checked-out connection is returned to the pool when its [`ReadConn`] guard is dropped, so
/// callers cannot leak a connection unless they leak the guard itself.
pub struct ReadPool {
    path: PathBuf,
    size: usize,
    config: ReadPoolConfig,
    inner: Mutex<PoolInner>,
    available: Condvar,
}

impl ReadPool {
    /// Opens `size` read-only connections to the SQLite database at `path`.
    ///
    /// The file must already exist and carry the schema (the writer actor runs migrations before
    /// creating its pool). No migration is ever run here. A `size` of 0 is clamped to 1.
    pub fn open(path: impl AsRef<Path>, config: ReadPoolConfig) -> Result<Self, UvError> {
        let path = path.as_ref().to_path_buf();
        let size = config.size.max(1);
        let pool = Self {
            path,
            size,
            config,
            inner: Mutex::new(PoolInner {
                idle: Vec::with_capacity(size),
                open: 0,
                generation: 0,
                checkouts: 0,
                waits: 0,
            }),
            available: Condvar::new(),
        };

        let mut state = pool.lock()?;
        for _ in 0..size {
            let conn = open_reader(&pool.path, &pool.config)?;
            state.idle.push(conn);
            state.open += 1;
        }
        drop(state);
        Ok(pool)
    }

    /// Path to the database served by this pool.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Effective maximum number of live connections (`size.max(1)`).
    pub fn size(&self) -> usize {
        self.size
    }

    /// Configuration this pool was opened with.
    pub fn config(&self) -> &ReadPoolConfig {
        &self.config
    }

    /// Checks out a connection, creating one if the pool is below `size`.
    ///
    /// Blocks until a connection is returned by another [`ReadConn`] or, when the pool is already
    /// at capacity, until `checkout_timeout` elapses. The returned guard returns the connection to
    /// the pool on drop.
    pub fn checkout(&self) -> Result<ReadConn<'_>, UvError> {
        let mut state = self.lock()?;

        if let Some(conn) = state.idle.pop() {
            state.checkouts += 1;
            return Ok(ReadConn {
                pool: self,
                conn: Some(conn),
                generation: state.generation,
            });
        }

        if state.open < self.size {
            let conn = self.open_tracked(&mut state)?;
            state.checkouts += 1;
            return Ok(ReadConn {
                pool: self,
                conn: Some(conn),
                generation: state.generation,
            });
        }

        // Pool is exhausted: wait for a return instead of opening an extra connection.
        state.waits += 1;
        let started = Instant::now();
        loop {
            if let Some(conn) = state.idle.pop() {
                state.checkouts += 1;
                return Ok(ReadConn {
                    pool: self,
                    conn: Some(conn),
                    generation: state.generation,
                });
            }

            // `invalidate` may have closed idle connections while we waited, freeing capacity.
            if state.open < self.size {
                let conn = self.open_tracked(&mut state)?;
                state.checkouts += 1;
                return Ok(ReadConn {
                    pool: self,
                    conn: Some(conn),
                    generation: state.generation,
                });
            }

            let elapsed = started.elapsed();
            if elapsed >= self.config.checkout_timeout {
                return Err(self.checkout_timeout_error());
            }
            let (guard, _timed_out) = self
                .available
                .wait_timeout(state, self.config.checkout_timeout - elapsed)
                .map_err(|_| UvError::Database("read pool mutex poisoned".to_owned()))?;
            state = guard;
        }
    }

    /// Runs `op` with a pooled connection, returning it to the pool afterwards.
    pub fn with_conn<T>(
        &self,
        op: impl FnOnce(&Connection) -> Result<T, UvError>,
    ) -> Result<T, UvError> {
        let conn = self.checkout()?;
        op(&conn)
    }

    /// Closes every idle connection and bumps the pool generation.
    ///
    /// Checked-out connections are not interrupted, but they are closed instead of being returned
    /// when their guard drops, so no connection that saw the pre-invalidation state survives.
    /// Returns how many idle connections were discarded. The next checkout opens a fresh one.
    pub fn invalidate(&self) -> usize {
        let Ok(mut state) = self.inner.lock() else {
            return 0;
        };
        state.generation = state.generation.wrapping_add(1);
        let discarded = state.idle.len();
        state.idle.clear();
        state.open -= discarded;
        drop(state);
        // Connections were dropped above (outside the lock); wake every waiter so one of them can
        // open a replacement connection.
        self.available.notify_all();
        discarded
    }

    /// Current pool counters.
    pub fn stats(&self) -> ReadPoolStats {
        let state = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ReadPoolStats {
            idle: state.idle.len(),
            open: state.open,
            checkouts: state.checkouts,
            waits: state.waits,
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, PoolInner>, UvError> {
        self.inner
            .lock()
            .map_err(|_| UvError::Database("read pool mutex poisoned".to_owned()))
    }

    /// Opens a connection and records it as live. Must be called with the lock held.
    fn open_tracked(&self, state: &mut PoolInner) -> Result<Connection, UvError> {
        let conn = open_reader(&self.path, &self.config)?;
        state.open += 1;
        Ok(conn)
    }

    fn checkout_timeout_error(&self) -> UvError {
        UvError::Database(format!(
            "read pool checkout timeout after {:?} (size {})",
            self.config.checkout_timeout, self.size
        ))
    }
}

impl std::fmt::Debug for ReadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadPool")
            .field("path", &self.path)
            .field("size", &self.size)
            .field("stats", &self.stats())
            .finish()
    }
}

/// RAII guard for a pooled read-only connection; returns it to the [`ReadPool`] on drop.
#[must_use = "dropping the guard immediately returns the connection to the pool"]
pub struct ReadConn<'a> {
    pool: &'a ReadPool,
    conn: Option<Connection>,
    generation: u64,
}

impl ReadConn<'_> {
    /// Borrows the underlying read-only connection.
    pub fn connection(&self) -> &Connection {
        self.conn
            .as_ref()
            .expect("ReadConn must hold a connection until it is dropped")
    }
}

impl Deref for ReadConn<'_> {
    type Target = Connection;

    fn deref(&self) -> &Self::Target {
        self.connection()
    }
}

impl Drop for ReadConn<'_> {
    fn drop(&mut self) {
        let Some(conn) = self.conn.take() else {
            return;
        };
        match self.pool.inner.lock() {
            Ok(mut state) if state.generation == self.generation => {
                state.idle.push(conn);
                drop(state);
                self.pool.available.notify_one();
            }
            Ok(mut state) => {
                // The pool was invalidated while this connection was checked out: close it instead
                // of letting a stale connection back in.
                state.open -= 1;
                drop(state);
                drop(conn);
                // A waiter may now be able to open a replacement.
                self.pool.available.notify_one();
            }
            Err(_) => {
                // Poisoned pool: the connection simply closes with the guard.
            }
        }
    }
}

/// Opens and configures one strict read-only connection (no migrations, no write pragmas).
fn open_reader(path: &Path, config: &ReadPoolConfig) -> Result<Connection, UvError> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags).map_db()?;
    let cache_kib = config.cache_kib.max(1);
    let query_only = i32::from(config.query_only);
    conn.execute_batch(&format!(
        "
        PRAGMA busy_timeout = {READER_BUSY_TIMEOUT_MS};
        PRAGMA foreign_keys = ON;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -{cache_kib};
        PRAGMA mmap_size = {READER_MMAP_SIZE_BYTES};
        PRAGMA query_only = {query_only};
        "
    ))
    .map_db()?;
    Ok(conn)
}
