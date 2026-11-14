use crate::error::UvError;
use serde::{Deserialize, Serialize};

/// Execution slot managed under the GPU/VRAM budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelRole {
    EmbedText,
    EmbedVision,
    EmbedAudio,
    Vad,
    Asr,
    Ocr,
    Face,
    Rerank,
    Llm,
    Vlm,
}

/// Release hook invoked when a `ModelGuard` is dropped.
pub trait ModelRelease: Send + Sync {
    fn release(&self, role: ModelRole);
}

/// RAII lease keeping a model loaded while inference runs.
pub struct ModelGuard<'a> {
    role: ModelRole,
    releaser: Option<&'a dyn ModelRelease>,
}

impl<'a> ModelGuard<'a> {
    pub fn new(role: ModelRole, releaser: &'a dyn ModelRelease) -> Self {
        Self {
            role,
            releaser: Some(releaser),
        }
    }

    pub fn noop(role: ModelRole) -> Self {
        Self {
            role,
            releaser: None,
        }
    }

    pub fn role(&self) -> ModelRole {
        self.role
    }
}

impl Drop for ModelGuard<'_> {
    fn drop(&mut self) {
        if let Some(releaser) = self.releaser {
            releaser.release(self.role);
        }
    }
}

/// Snapshot of resident models and VRAM utilization.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStats {
    pub resident_roles: Vec<ModelRole>,
    pub resident_bytes: u64,
    pub vram_budget_bytes: u64,
    pub last_used_ms: Option<i64>,
}

/// VRAM-aware model lifecycle orchestrator with LRU eviction.
pub trait ModelManager: Send + Sync {
    /// Ensures the model for `role` is loaded within VRAM limits; dropping the guard releases it.
    fn acquire(&self, role: ModelRole) -> Result<ModelGuard<'_>, UvError>;
    fn unload_all(&self) -> Result<(), UvError>;
    fn stats(&self) -> ModelStats;
}
