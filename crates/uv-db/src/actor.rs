use crate::conn::{open_ro, open_rw};
use crate::error::SqliteResultExt;
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use uv_core::UvError;

type WriteTask = Box<dyn FnOnce(&mut Connection) -> Result<(), UvError> + Send>;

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
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            bulk_batch_max: 128,
            bulk_batch_window: Duration::from_millis(50),
        }
    }
}

/// Single-writer SQLite WAL actor with strict `Interactive` priority over `Bulk` micro-batches.
///
/// Interactive UI mutations (`SetRating`, `ToggleFavorite`, `TagAssets`) never block behind
/// long-running ingestion transactions because bulk tasks commit in bounded micro-batches and
/// interactive commands are always drained first between batches.
pub struct DbWriterActor;

impl DbWriterActor {
    /// Starts the writer actor on a dedicated background thread for the library DB at `path`.
    pub fn spawn(path: impl AsRef<Path>, config: WriterConfig) -> Result<DbHandle, UvError> {
        let db_path = path.as_ref().to_path_buf();
        let conn = open_rw(&db_path)?;

        let (interactive_tx, interactive_rx) = flume::unbounded::<ActorMsg>();
        let (bulk_tx, bulk_rx) = flume::unbounded::<ActorMsg>();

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
    join: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl DbHandle {
    /// Path to the underlying SQLite database file.
    pub fn path(&self) -> &Path {
        &self.db_path
    }

    /// Executes a high-priority interactive write (e.g. UI favorite/rating/tag click).
    pub fn write_interactive<R: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<R, UvError> + Send + 'static,
    ) -> Result<R, UvError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let task: WriteTask = Box::new(move |conn| {
            let res = op(conn);
            let _ = reply_tx.send(res);
            Ok(())
        });
        self.interactive_tx
            .send(ActorMsg::Interactive(task))
            .map_err(|_| UvError::Database("DbWriterActor channel closed".to_owned()))?;
        reply_rx
            .recv()
            .map_err(|_| UvError::Database("DbWriterActor dropped interactive reply".to_owned()))?
    }

    /// Executes a background/ingestion bulk write, coalesced into micro-batches.
    pub fn write_bulk<R: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<R, UvError> + Send + 'static,
    ) -> Result<R, UvError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let task: WriteTask = Box::new(move |conn| {
            let res = op(conn);
            let _ = reply_tx.send(res);
            Ok(())
        });
        self.bulk_tx
            .send(ActorMsg::Bulk(task))
            .map_err(|_| UvError::Database("DbWriterActor channel closed".to_owned()))?;
        reply_rx
            .recv()
            .map_err(|_| UvError::Database("DbWriterActor dropped bulk reply".to_owned()))?
    }

    /// Enqueues a fire-and-forget bulk write without waiting for completion.
    pub fn enqueue_bulk(
        &self,
        op: impl FnOnce(&mut Connection) -> Result<(), UvError> + Send + 'static,
    ) -> Result<(), UvError> {
        self.bulk_tx
            .send(ActorMsg::Bulk(Box::new(op)))
            .map_err(|_| UvError::Database("DbWriterActor channel closed".to_owned()))
    }

    /// Opens a separate `?mode=ro` read-only connection for non-blocking UI/search queries.
    pub fn read_conn(&self) -> Result<Connection, UvError> {
        open_ro(&self.db_path)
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
    if let Err(err) = task(conn) {
        tracing::error!(error = %err, "interactive db task failed");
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
        let _ = first_task(conn);
        return;
    }

    if let Err(err) = first_task(conn) {
        tracing::error!(error = %err, "bulk db task failed");
    }

    let mut count = 1usize;
    while count < max_items && started.elapsed() < config.bulk_batch_window {
        // Yield immediately to pending interactive commands by committing early.
        if !interactive_rx.is_empty() {
            break;
        }
        match bulk_rx.try_recv() {
            Ok(ActorMsg::Bulk(task)) => {
                if let Err(err) = task(conn) {
                    tracing::error!(error = %err, "bulk db task failed");
                }
                count += 1;
            }
            Ok(ActorMsg::Interactive(_)) | Ok(ActorMsg::Shutdown) => break,
            Err(_) => break,
        }
    }

    if let Err(err) = conn.execute_batch("COMMIT").map_db() {
        tracing::error!(error = %err, "failed to commit bulk micro-batch; rolling back");
        let _ = conn.execute_batch("ROLLBACK");
    }
}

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
