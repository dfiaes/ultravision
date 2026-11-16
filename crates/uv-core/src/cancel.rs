use crate::error::UvError;
use crate::ids::AssetId;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Thread-safe, cloneable cooperative cancellation token.
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Returns `Err(UvError::Cancelled)` if cancellation has been requested.
    pub fn check(&self) -> Result<(), UvError> {
        if self.is_cancelled() {
            Err(UvError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Sink for reporting incremental progress from long-running operations.
pub trait ProgressSink: Send + Sync {
    fn report(&self, done: u64, total: u64, message: Option<&str>);

    /// Receives the lifecycle of the ingest pipeline (F4.1/F4.2/F4.7).
    ///
    /// The default implementation ignores the event, so existing sinks keep working. The ingest
    /// orchestrator emits it from the worker that runs the job (never from the scheduler), which
    /// lets callers measure real concurrency and cancel a stage deterministically instead of
    /// sleeping.
    fn pipeline_event(&self, _event: PipelineEvent<'_>) {}
}

/// Lifecycle event emitted by the ingest pipeline (F4.1/F4.2/F4.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineEvent<'a> {
    /// A leased job started running on a worker.
    JobStarted {
        kind: &'a str,
        asset: Option<AssetId>,
    },
    /// The job reached a final state (done, skipped, failed or requeued by cancellation).
    JobFinished {
        kind: &'a str,
        asset: Option<AssetId>,
    },
    /// The fast pass (`probe` + `thumb` + `embed_visual`) of `asset` finished (F4.2).
    ///
    /// Emitted as soon as the asset has a preview and no fast job is pending, even when heavy
    /// stages are still queued: the grid can show it immediately.
    AssetReady { asset: AssetId, rel_path: &'a str },
}

/// No-op progress sink for tests or callers that ignore progress updates.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopProgressSink;

impl ProgressSink for NoopProgressSink {
    fn report(&self, _done: u64, _total: u64, _message: Option<&str>) {}
}
