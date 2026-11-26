use crate::conn::{open_ro, open_rw};
use crate::error::SqliteResultExt;
use crate::read_pool::{ReadConn, ReadPool, ReadPoolConfig};
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use uv_core::UvError;

/// Reply handed back to a producer once the transaction that contains its write is settled.
///
/// The argument is the outcome of the *transaction* (`COMMIT`/`ROLLBACK`), not of the write itself:
/// `write_bulk` captures the write result inside this closure and combines both, so the producer only
/// receives `Ok` when its rows are durable.
type Reply = Box<dyn FnOnce(Result<(), UvError>) + Send>;

/// What a task reports to the writer thread once it has run against the connection.
///
/// The producer's typed result (including its error) travels inside [`TaskOutcome::reply`], because
/// the reply must only be delivered after the enclosing transaction commits. `failure` is a
/// log-only copy of the operation error; it never replaces the error the producer receives.
struct TaskOutcome {
    failure: Option<String>,
    reply: Option<Reply>,
}

impl TaskOutcome {
    /// The task ran and already answered (or never had a producer to answer).
    fn done() -> Self {
        Self {
            failure: None,
            reply: None,
        }
    }

    /// The task failed and nobody is waiting for a deferred reply (fire-and-forget bulk).
    fn failed(message: impl Into<String>) -> Self {
        Self {
            failure: Some(message.into()),
            reply: None,
        }
    }

    /// The task succeeded and its producer must be answered after the transaction settles.
    fn deferred(reply: impl FnOnce(Result<(), UvError>) + Send + 'static) -> Self {
        Self {
            failure: None,
            reply: Some(Box::new(reply)),
        }
    }

    /// The task failed and its producer must still be answered after the transaction settles.
    fn deferred_failure(
        message: impl Into<String>,
        reply: impl FnOnce(Result<(), UvError>) + Send + 'static,
    ) -> Self {
        Self {
            failure: Some(message.into()),
            reply: Some(Box::new(reply)),
        }
    }
}

type WriteTask = Box<dyn FnOnce(&mut Connection) -> TaskOutcome + Send>;

enum ActorMsg {
    Interactive(WriteTask),
    Bulk(WriteTask),
    Shutdown,
}

/// Configuration for [`DbWriterActor`].
#[derive(Clone, Copy, Debug)]
pub struct WriterConfig {
    /// Maximum number of `Bulk` writes grouped into a single SQLite micro-transaction.
    pub bulk_batch_max: usize,
    /// Maximum wall-clock duration for a single `Bulk` micro-transaction before committing.
    pub bulk_batch_window: Duration,
    /// Capacity of the `Interactive` queue. Producers block once it is full.
    pub interactive_queue_capacity: usize,
    /// Capacity of the `Bulk` queue. Producers block (or fail via
    /// [`DbHandle::try_enqueue_bulk`]) once it is full.
    pub bulk_queue_capacity: usize,
    /// Number of reusable read-only connections kept by the handle's [`ReadPool`], default 4.
    pub reader_pool_size: usize,
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            bulk_batch_max: 128,
            bulk_batch_window: Duration::from_millis(50),
            interactive_queue_capacity: 256,
            bulk_queue_capacity: 1024,
            reader_pool_size: 4,
        }
    }
}

/// Snapshot of the [`DbWriterActor`] queues, useful for diagnostics and backpressure tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriterQueueStats {
    /// Messages currently waiting in the high-priority interactive queue.
    pub interactive_queued: usize,
    /// Messages currently waiting in the bulk queue.
    pub bulk_queued: usize,
    /// Configured capacity of the interactive queue.
    pub interactive_capacity: usize,
    /// Configured capacity of the bulk queue.
    pub bulk_capacity: usize,
}

/// Single-writer SQLite WAL actor with strict `Interactive` priority over `Bulk` micro-batches.
///
/// Interactive UI mutations (`SetRating`, `ToggleFavorite`, `TagAssets`) never block behind
/// long-running ingestion transactions because bulk tasks commit in bounded micro-batches and
/// interactive commands are always drained first between batches: before each micro-batch starts
/// and before every extra task is appended to it, the loop yields as soon as the interactive queue
/// is non-empty.
///
/// Both queues are **bounded** ([`WriterConfig::interactive_queue_capacity`],
/// [`WriterConfig::bulk_queue_capacity`]). This provides natural backpressure: a producer calling
/// [`DbHandle::write_interactive`] or [`DbHandle::write_bulk`] blocks until the writer makes room,
/// so ingestion cannot grow the queue without bound while the single SQLite writer is busy.
/// [`DbHandle::enqueue_bulk`] also blocks (it is fire-and-forget only in the sense that it does not
/// wait for the write to be applied), whereas [`DbHandle::try_enqueue_bulk`] never blocks and
/// reports saturation with `UvError::Database("writer bulk queue full")`.
///
/// Replies are deferred until the micro-batch that contains the write is settled (F2.17): a
/// [`DbHandle::write_bulk`] caller only receives `Ok` after the `COMMIT`, and a failed
/// `COMMIT`/`ROLLBACK` reaches it as an error instead of being silently swallowed.
pub struct DbWriterActor;

impl DbWriterActor {
    /// Starts the writer actor on a dedicated background thread for the library DB at `path`.
    pub fn spawn(path: impl AsRef<Path>, config: WriterConfig) -> Result<DbHandle, UvError> {
        let db_path = path.as_ref().to_path_buf();
        let conn = open_rw(&db_path)?;
        // The writer has just migrated the schema, so the readers can be opened eagerly.
        let read_pool = Arc::new(ReadPool::open(
            &db_path,
            ReadPoolConfig {
                size: config.reader_pool_size,
                ..ReadPoolConfig::default()
            },
        )?);

        let interactive_capacity = config.interactive_queue_capacity.max(1);
        let bulk_capacity = config.bulk_queue_capacity.max(1);
        let (interactive_tx, interactive_rx) = flume::bounded::<ActorMsg>(interactive_capacity);
        let (bulk_tx, bulk_rx) = flume::bounded::<ActorMsg>(bulk_capacity);

        let join = std::thread::Builder::new()
            .name("uv-db-writer".to_owned())
            .spawn(move || {
                run_writer_loop(conn, interactive_rx, bulk_rx, config);
            })
            .map_err(UvError::Io)?;

        Ok(DbHandle {
            db_path,
            interactive_tx,
            bulk_tx,
            interactive_capacity,
            bulk_capacity,
            read_pool,
            join: Arc::new(Mutex::new(Some(join))),
        })
    }
}

/// Cloneable handle to the [`DbWriterActor`] and read-only SQLite connection opener.
#[derive(Clone)]
pub struct DbHandle {
    db_path: PathBuf,
    interactive_tx: flume::Sender<ActorMsg>,
    bulk_tx: flume::Sender<ActorMsg>,
    interactive_capacity: usize,
    bulk_capacity: usize,
    read_pool: Arc<ReadPool>,
    join: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl DbHandle {
    /// Path to the underlying SQLite database file.
    pub fn path(&self) -> &Path {
        &self.db_path
    }

    /// Executes a high-priority interactive write (e.g. UI favorite/rating/tag click).
    ///
    /// Blocks while the interactive queue is full (backpressure), then waits for the reply.
    /// Interactive tasks run in autocommit, so the reply is sent as soon as the operation returns.
    pub fn write_interactive<R: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<R, UvError> + Send + 'static,
    ) -> Result<R, UvError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let task: WriteTask = Box::new(move |conn| {
            let res = op(conn);
            let _ = reply_tx.send(res);
            TaskOutcome::done()
        });
        self.interactive_tx
            .send(ActorMsg::Interactive(task))
            .map_err(|_| UvError::Database("DbWriterActor channel closed".to_owned()))?;
        reply_rx
            .recv()
            .map_err(|_| UvError::Database("DbWriterActor dropped interactive reply".to_owned()))?
    }

    /// Executes a background/ingestion bulk write, coalesced into micro-batches.
    ///
    /// Blocks while the bulk queue is full (backpressure) and then waits for the reply. The reply is
    /// delivered only after the micro-batch that contains this write commits (F2.17): `Ok` means the
    /// rows are durable and visible to a new reader, and a failed `COMMIT`/`ROLLBACK` is reported to
    /// the producer instead of being lost.
    pub fn write_bulk<R: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<R, UvError> + Send + 'static,
    ) -> Result<R, UvError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let task: WriteTask = Box::new(move |conn| match op(conn) {
            Ok(value) => TaskOutcome::deferred(move |durability| {
                let _ = reply_tx.send(durability.map(|()| value));
            }),
            Err(err) => TaskOutcome::deferred_failure(err.to_string(), move |_durability| {
                // A failed write keeps its own error even when the micro-batch also fails to commit.
                let _ = reply_tx.send(Err(err));
            }),
        });
        self.bulk_tx
            .send(ActorMsg::Bulk(task))
            .map_err(|_| UvError::Database("DbWriterActor channel closed".to_owned()))?;
        reply_rx
            .recv()
            .map_err(|_| UvError::Database("DbWriterActor dropped bulk reply".to_owned()))?
    }

    /// Enqueues a fire-and-forget bulk write without waiting for completion.
    ///
    /// Still subject to backpressure: the call blocks while the bulk queue is full and returns once
    /// the task is queued. Use [`DbHandle::try_enqueue_bulk`] when the producer must never block.
    pub fn enqueue_bulk(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<(), UvError> + Send + 'static,
    ) -> Result<(), UvError> {
        let task: WriteTask = Box::new(move |conn| match op(conn) {
            Ok(()) => TaskOutcome::done(),
            Err(err) => TaskOutcome::failed(err.to_string()),
        });
        self.bulk_tx
            .send(ActorMsg::Bulk(task))
            .map_err(|_| UvError::Database("DbWriterActor channel closed".to_owned()))
    }

    /// Tries to enqueue a fire-and-forget bulk write without blocking.
    ///
    /// Returns `UvError::Database("writer bulk queue full")` when the bounded bulk queue is
    /// saturated, so the caller can shed load, retry later, or slow down explicitly.
    pub fn try_enqueue_bulk(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<(), UvError> + Send + 'static,
    ) -> Result<(), UvError> {
        let task: WriteTask = Box::new(move |conn| match op(conn) {
            Ok(()) => TaskOutcome::done(),
            Err(err) => TaskOutcome::failed(err.to_string()),
        });
        match self.bulk_tx.try_send(ActorMsg::Bulk(task)) {
            Ok(()) => Ok(()),
            Err(flume::TrySendError::Full(_)) => {
                Err(UvError::Database("writer bulk queue full".to_owned()))
            }
            Err(flume::TrySendError::Disconnected(_)) => {
                Err(UvError::Database("DbWriterActor channel closed".to_owned()))
            }
        }
    }

    /// Stable identity of the underlying writer thread.
    ///
    /// Two handles returned by the same [`DbWriterActor::spawn`] share the same id; clones of one
    /// handle do too. Diagnostics and tests use it to prove that the catalog store and the ingest
    /// pipeline write through a single actor (F2.12).
    #[must_use]
    pub fn writer_id(&self) -> usize {
        std::sync::Arc::as_ptr(&self.join) as usize
    }

    /// Returns how many messages are queued and the configured queue capacities.
    pub fn writer_queue_stats(&self) -> WriterQueueStats {
        WriterQueueStats {
            interactive_queued: self.interactive_tx.len(),
            bulk_queued: self.bulk_tx.len(),
            interactive_capacity: self.interactive_capacity,
            bulk_capacity: self.bulk_capacity,
        }
    }

    /// Opens a separate `?mode=ro` read-only connection for non-blocking UI/search queries.
    ///
    /// Kept for compatibility: this always opens a fresh connection. Prefer
    /// [`DbHandle::read_pool`] (or [`DbHandle::read_conn_pooled`]) for repeated queries so handles
    /// are reused and the total number of readers stays bounded.
    pub fn read_conn(&self) -> Result<Connection, UvError> {
        open_ro(&self.db_path)
    }

    /// Shared pool of reusable read-only connections for concurrent readers.
    ///
    /// The pool size comes from [`WriterConfig::reader_pool_size`]. Handles cloned from the same
    /// actor share one pool.
    pub fn read_pool(&self) -> &Arc<ReadPool> {
        &self.read_pool
    }

    /// Checks out a pooled read-only connection, returning it to the pool when the guard drops.
    pub fn read_conn_pooled(&self) -> Result<ReadConn<'_>, UvError> {
        self.read_pool.checkout()
    }

    /// Gracefully drains pending writes and joins the background writer thread.
    pub fn shutdown(&self) -> Result<(), UvError> {
        let _ = self.interactive_tx.send(ActorMsg::Shutdown);
        let mut guard = self
            .join
            .lock()
            .map_err(|_| UvError::Database("DbHandle join lock poisoned".to_owned()))?;
        if let Some(handle) = guard.take() {
            handle
                .join()
                .map_err(|_| UvError::Database("DbWriterActor thread panicked".to_owned()))?;
        }
        Ok(())
    }
}

fn run_writer_loop(
    mut conn: Connection,
    interactive_rx: flume::Receiver<ActorMsg>,
    bulk_rx: flume::Receiver<ActorMsg>,
    config: WriterConfig,
) {
    loop {
        // Always prioritize any queued interactive commands before looking at bulk work.
        while let Ok(msg) = interactive_rx.try_recv() {
            match msg {
                ActorMsg::Interactive(task) => {
                    execute_single(&mut conn, task);
                }
                ActorMsg::Shutdown => {
                    drain_remaining_bulk(&mut conn, &bulk_rx, config);
                    return;
                }
                ActorMsg::Bulk(_) => {}
            }
        }

        if let Ok(msg) = bulk_rx.try_recv() {
            if let ActorMsg::Bulk(first_task) = msg {
                execute_bulk_micro_batch(&mut conn, first_task, &interactive_rx, &bulk_rx, config);
            }
            continue;
        }

        // Both queues are empty; block without busy-polling until either receives a message.
        let selected = flume::Selector::new()
            .recv(&interactive_rx, |res| res.map(|m| (true, m)))
            .recv(&bulk_rx, |res| res.map(|m| (false, m)))
            .wait();

        match selected {
            Ok((true, ActorMsg::Interactive(task))) => execute_single(&mut conn, task),
            Ok((true, ActorMsg::Shutdown)) => {
                drain_remaining_bulk(&mut conn, &bulk_rx, config);
                return;
            }
            Ok((false, ActorMsg::Bulk(first_task))) => {
                execute_bulk_micro_batch(&mut conn, first_task, &interactive_rx, &bulk_rx, config);
            }
            Ok(_) => {}
            Err(_) => return,
        }
    }
}

fn execute_single(conn: &mut Connection, task: WriteTask) {
    let outcome = task(conn);
    if let Some(message) = &outcome.failure {
        tracing::error!(error = %message, "interactive db task failed");
    }
    // Interactive tasks run in autocommit: the statement is already committed, so answering now is
    // correct. `TaskOutcome::done` already answered inside the closure.
    if let Some(reply) = outcome.reply {
        reply(Ok(()));
    }
}

fn execute_bulk_micro_batch(
    conn: &mut Connection,
    first_task: WriteTask,
    interactive_rx: &flume::Receiver<ActorMsg>,
    bulk_rx: &flume::Receiver<ActorMsg>,
    config: WriterConfig,
) {
    let started = Instant::now();
    let max_items = config.bulk_batch_max.max(1);

    if let Err(err) = conn.execute_batch("BEGIN IMMEDIATE").map_db() {
        tracing::error!(error = %err, "failed to begin bulk micro-batch transaction");
        // Autocommit fallback: still run the task and answer its producer, otherwise a `write_bulk`
        // caller would block forever on a reply that never comes. Without a transaction there is
        // nothing to commit, so the reply reflects the operation alone.
        let outcome = first_task(conn);
        if let Some(message) = &outcome.failure {
            tracing::error!(error = %message, "bulk db task failed");
        }
        if let Some(reply) = outcome.reply {
            reply(Ok(()));
        }
        return;
    }

    // Replies are held back until the micro-batch is settled, so `Ok` always means "durable".
    let mut replies: Vec<Reply> = Vec::with_capacity(max_items);

    let outcome = first_task(conn);
    if let Some(message) = &outcome.failure {
        tracing::error!(error = %message, "bulk db task failed");
    }
    replies.extend(outcome.reply);

    let mut count = 1usize;
    while count < max_items && started.elapsed() < config.bulk_batch_window {
        // Yield immediately to pending interactive commands by committing early.
        if !interactive_rx.is_empty() {
            break;
        }
        match bulk_rx.try_recv() {
            Ok(ActorMsg::Bulk(task)) => {
                let outcome = task(conn);
                if let Some(message) = &outcome.failure {
                    tracing::error!(error = %message, "bulk db task failed");
                }
                replies.extend(outcome.reply);
                count += 1;
            }
            Ok(ActorMsg::Interactive(_)) | Ok(ActorMsg::Shutdown) => break,
            Err(_) => break,
        }
    }

    if let Err(err) = conn.execute_batch("COMMIT").map_db() {
        tracing::error!(error = %err, "failed to commit bulk micro-batch; rolling back");
        if let Err(rollback_err) = conn.execute_batch("ROLLBACK") {
            tracing::error!(error = %rollback_err, "failed to roll back bulk micro-batch");
        }
        // Every producer of this batch must learn that its rows are gone. A task that already
        // failed keeps its own error (captured in its reply); this only covers the rest.
        let failure = commit_failure_message(&err);
        for reply in replies {
            reply(Err(UvError::Database(failure.clone())));
        }
        return;
    }

    for reply in replies {
        reply(Ok(()));
    }
}

/// Message handed to each producer of a micro-batch whose `COMMIT` failed.
///
/// Several producers share the same failure and [`UvError`] is not `Clone` (it can carry an
/// `std::io::Error`), so the message is copied per producer while keeping the `Database` variant.
fn commit_failure_message(err: &UvError) -> String {
    match err {
        UvError::Database(message) => message.clone(),
        other => other.to_string(),
    }
}

/// Drains the bulk queue on shutdown using the same reply contract as the main loop.
///
/// Every task is executed inside a micro-batch and its producer is answered only after that batch
/// commits (or with the commit error), so a producer never observes `Ok` for rows that were rolled
/// back. Producers that are still blocked on a send once the receiver is dropped get a channel error
/// instead of hanging.
fn drain_remaining_bulk(
    conn: &mut Connection,
    bulk_rx: &flume::Receiver<ActorMsg>,
    config: WriterConfig,
) {
    let (_, dummy_rx) = flume::unbounded();
    while let Ok(msg) = bulk_rx.try_recv() {
        if let ActorMsg::Bulk(task) = msg {
            execute_bulk_micro_batch(conn, task, &dummy_rx, bulk_rx, config);
        }
    }
}
