use crate::error::UvError;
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
}

/// No-op progress sink for tests or callers that ignore progress updates.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopProgressSink;

impl ProgressSink for NoopProgressSink {
    fn report(&self, _done: u64, _total: u64, _message: Option<&str>) {}
}
