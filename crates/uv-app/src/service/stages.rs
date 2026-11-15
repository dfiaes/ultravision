//! Per-stage AI status and provenance.

use super::*;

/// Status of a single AI/indexing stage for one asset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageStatus {
    #[default]
    Pending,
    Running,
    Done,
    Failed,
    Skipped,
    LegacyUnverified,
}

/// Provenance and outcome of one AI/indexing stage.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StageProvenance {
    pub status: StageStatus,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub updated_at_ms: Option<i64>,
}

impl StageProvenance {
    pub fn done() -> Self {
        Self {
            status: StageStatus::Done,
            updated_at_ms: Some(now_ms()),
            ..Default::default()
        }
    }

    pub fn failed(error: impl Into<String>) -> Self {
        Self {
            status: StageStatus::Failed,
            error: Some(error.into()),
            updated_at_ms: Some(now_ms()),
            ..Default::default()
        }
    }

    pub fn skipped(reason: impl Into<String>) -> Self {
        Self {
            status: StageStatus::Skipped,
            error: Some(reason.into()),
            updated_at_ms: Some(now_ms()),
            ..Default::default()
        }
    }

    pub fn legacy(error: impl Into<String>) -> Self {
        Self {
            status: StageStatus::LegacyUnverified,
            error: Some(error.into()),
            ..Default::default()
        }
    }

    pub fn is_done(&self) -> bool {
        self.status == StageStatus::Done
    }

    /// A stage is usable when it finished successfully or was deliberately skipped (no model / disabled).
    pub fn is_usable(&self) -> bool {
        matches!(self.status, StageStatus::Done | StageStatus::Skipped)
    }

    pub fn is_legacy(&self) -> bool {
        self.status == StageStatus::LegacyUnverified
    }
}

/// Per-stage indexing state for an asset.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AssetStages {
    pub visual_embedding: StageProvenance,
    pub caption: StageProvenance,
    pub tags: StageProvenance,
    pub ocr: StageProvenance,
    pub faces: StageProvenance,
    pub asr: StageProvenance,
    pub scenes: StageProvenance,
}

impl AssetStages {
    pub fn failures(&self) -> Vec<(&'static str, &StageProvenance)> {
        [
            ("Embedding visual", &self.visual_embedding),
            ("Legenda", &self.caption),
            ("Tags", &self.tags),
            ("OCR", &self.ocr),
            ("Rostos", &self.faces),
            ("Fala", &self.asr),
            ("Cenas", &self.scenes),
        ]
        .into_iter()
        .filter(|(_, stage)| stage.status == StageStatus::Failed)
        .collect()
    }

    pub fn has_legacy(&self) -> bool {
        [
            &self.visual_embedding,
            &self.caption,
            &self.tags,
            &self.ocr,
            &self.faces,
            &self.asr,
            &self.scenes,
        ]
        .into_iter()
        .any(StageProvenance::is_legacy)
    }

    pub fn mark_skipped(&mut self, reason: &str) {
        for stage in [
            &mut self.visual_embedding,
            &mut self.caption,
            &mut self.tags,
            &mut self.ocr,
            &mut self.faces,
            &mut self.asr,
            &mut self.scenes,
        ] {
            if stage.status == StageStatus::Pending {
                *stage = StageProvenance::skipped(reason);
            }
        }
    }

    pub fn downgrade_failures_to_skipped(&mut self, reason: &str) {
        for stage in [
            &mut self.visual_embedding,
            &mut self.caption,
            &mut self.tags,
            &mut self.ocr,
            &mut self.faces,
            &mut self.asr,
            &mut self.scenes,
        ] {
            if stage.status == StageStatus::Failed {
                *stage = StageProvenance::skipped(reason);
            }
        }
    }

    pub fn mark_ai_skipped(&mut self, reason: &str) {
        for stage in [
            &mut self.visual_embedding,
            &mut self.caption,
            &mut self.tags,
            &mut self.ocr,
            &mut self.faces,
            &mut self.asr,
        ] {
            *stage = StageProvenance::skipped(reason);
        }
    }
}

pub(super) fn stage_for(enabled: bool, ok: bool, what: &str) -> StageProvenance {
    if !enabled {
        StageProvenance::skipped("desabilitado")
    } else if ok {
        StageProvenance::done()
    } else {
        StageProvenance::failed(format!("{what}: etapa não produziu resultado"))
    }
}

pub(super) fn stamp_stage(
    stage: &mut StageProvenance,
    model: &str,
    provider: Option<&str>,
    mode: &str,
) {
    stage.model_id = Some(model.to_owned());
    stage.provider = provider.map(str::to_owned);
    stage.mode = Some(mode.to_owned());
}
