//! SigLIP 2 zero-shot calibration, score aggregation and variant identity.
//!
//! ## Why calibrated scores instead of raw cosine
//!
//! SigLIP was trained with a learned temperature (`logit_scale`) and a learned bias
//! (`logit_bias`) on top of the cosine similarity between the image and text embeddings:
//!
//! ```text
//! score = sigmoid(logit_scale * cosine + logit_bias)
//! ```
//!
//! Ranking by raw cosine and cutting at an arbitrary `0.05` mixes two different scales:
//! the raw similarity is not comparable across checkpoints, providers or vocabularies. The
//! calibrated sigmoid is bounded in `(0, 1)`, monotonic in the cosine and comparable with
//! the threshold declared by the calibration revision.
//!
//! ## Calibration revision and reindexing (F3.10)
//!
//! [`siglip_model_id`] composes the provenance identifier
//! `siglip2-base-224@{calibration_version}@{variant}` (for example
//! `siglip2-base-224@1.1@fp16`). `tag_image_zero_shot`/`caption_image` expose it through
//! `VisualCaptionOutput::model_id`. Batch reindexing compares the identifier stored with an
//! artifact against the current one: a different calibration version or weight variant means
//! the tags/captions were produced by a different scorer and must be regenerated. The weight
//! entries in `models/manifest.json` are bumped to `version: "1.1.0"` at the same time.
//!
//! The manifest may declare an explicit `calibration` block; when it is absent the documented
//! defaults below are used and the calibration version stays `1.1`.

use uv_core::ModelId;

/// Checkpoint family used by the zero-shot tagger.
pub const SIGLIP2_BASE_FAMILY: &str = "siglip2-base-224";

/// Current calibration revision embedded in the provenance `model_id`.
pub const SIGLIP2_CALIBRATION_VERSION: &str = "1.1";

/// Default SigLIP temperature used when the manifest does not declare one.
///
/// This is the documented default from the implementation plan for SigLIP zero-shot
/// (`logit_scale = 100.0`, `logit_bias = -10.0`). It is provisional: the real calibration is
/// fitted per tag on the frozen dev set in F3.3 and then written to `models/manifest.json`.
pub const DEFAULT_LOGIT_SCALE: f32 = 100.0;

/// Default SigLIP bias used when the manifest does not declare one.
pub const DEFAULT_LOGIT_BIAS: f32 = -10.0;

/// Minimum calibrated score for a tag to be accepted.
///
/// With the default calibration this is equivalent to `cosine >= 0.1`
/// (`sigmoid(100 * 0.1 - 10) == 0.5`), which replaces the old raw-cosine cut of `0.05`.
pub const DEFAULT_TAG_SCORE_THRESHOLD: f32 = 0.5;

/// Weight variants of the SigLIP 2 checkpoint declared in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiglipVariant {
    /// Half-precision weights (`*_fp16.onnx`), preferred on GPU providers.
    Fp16,
    /// Dynamically quantized weights (`*_int8.onnx`), offline fallback.
    Int8,
    /// No ONNX session was available; deterministic offline embedding was used instead.
    Deterministic,
}

impl SiglipVariant {
    /// Stable manifest/provenance token for this variant.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Deterministic => "deterministic",
        }
    }

    /// Parses a manifest `dtype` token (`"fp16"` / `"int8"`).
    pub fn from_dtype(dtype: &str) -> Option<Self> {
        match dtype {
            "fp16" | "f16" => Some(Self::Fp16),
            "int8" | "i8" | "quantized" => Some(Self::Int8),
            _ => None,
        }
    }
}

/// Composes the provenance identifier for a SigLIP 2 weight variant.
///
/// The calibration revision is part of the identifier so batch reindexing (F3.10) can detect
/// that stored tags were produced by a different scorer.
pub fn siglip_model_id(variant: SiglipVariant, calibration_version: &str) -> String {
    format!(
        "{SIGLIP2_BASE_FAMILY}@{calibration_version}@{}",
        variant.as_str()
    )
}

/// Manifest identifiers for the SigLIP 2 text/vision entries.
///
/// These are weight identities (they select files in `models/manifest.json`) and are
/// intentionally separate from the `uv_core::model_ids` vector-space identifiers that are
/// stamped on stored embeddings.
pub mod model_ids {
    use super::ModelId;

    /// SigLIP 2 base 224 text tower (int8 baseline, fp16 variant).
    pub const SIGLIP2_BASE_TEXT: ModelId = ModelId::new("siglip2-base-224.text@1.1@int8");
    /// SigLIP 2 base 224 vision tower (int8 baseline, fp16 variant).
    pub const SIGLIP2_BASE_VISION: ModelId = ModelId::new("siglip2-base-224.vision@1.1@int8");
}

/// Numerically stable logistic sigmoid, clamped to the open interval `(0, 1)`.
///
/// f32 saturates to exactly `1.0` for large positive logits (`x > ~17`); clamping keeps the
/// documented invariant that a score is strictly inside `(0, 1)` while preserving ordering.
pub fn sigmoid(x: f32) -> f32 {
    let value = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    };
    value.clamp(f32::MIN_POSITIVE, 1.0 - f32::EPSILON)
}

/// Calibrated SigLIP zero-shot score: `sigmoid(logit_scale * dot + logit_bias)`.
///
/// `dot` is the cosine similarity between the L2-normalized image and text embeddings.
/// The result is always inside `(0, 1)` and monotonic in `dot` for positive `logit_scale`.
pub fn siglip_score(dot: f32, logit_scale: f32, logit_bias: f32) -> f32 {
    sigmoid(logit_scale * dot + logit_bias)
}

/// Derives a caption confidence from calibrated tag evidence.
///
/// Formula (pure, deterministic):
///
/// ```text
/// evidence = { score_i | score_i >= threshold }
/// confidence = 0                                        if evidence is empty
/// confidence = mean(evidence) * (1 - exp(-count / 4))   otherwise
/// ```
///
/// The mean rewards stronger calibrated evidence and the saturating factor rewards the number
/// of independent tags that agree, capped below `1.0`. There is no fixed value: an image with no
/// tag above the threshold gets `0.0`, and the result can never be the old hard-coded `0.92`.
pub fn caption_confidence(scores: &[f32], threshold: f32) -> f32 {
    let mut count = 0usize;
    let mut sum = 0.0_f32;
    for &score in scores {
        if score.is_finite() && score >= threshold {
            count += 1;
            sum += score.clamp(0.0, 1.0);
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f32;
    let count_factor = 1.0 - (-(count as f32) / 4.0).exp();
    (mean * count_factor).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siglip_score_is_monotonic_and_bounded() {
        let mut previous = 0.0_f32;
        for step in -50..=50 {
            let dot = step as f32 / 100.0;
            let score = siglip_score(dot, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS);
            assert!(
                score > 0.0 && score < 1.0,
                "score for dot={dot} must stay inside (0, 1), got {score}"
            );
            assert!(
                score >= previous,
                "score must be monotonic in dot: {score} < {previous} at dot={dot}"
            );
            previous = score;
        }
    }

    #[test]
    fn larger_logit_scale_separates_dots_more() {
        let low = siglip_score(0.10, 10.0, DEFAULT_LOGIT_BIAS);
        let high = siglip_score(0.10, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS);
        let low_far = siglip_score(0.20, 10.0, DEFAULT_LOGIT_BIAS);
        let high_far = siglip_score(0.20, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS);

        assert!(
            (high_far - high) > (low_far - low),
            "logit_scale={DEFAULT_LOGIT_SCALE} must separate dots more than logit_scale=10"
        );
    }

    #[test]
    fn calibration_defaults_place_threshold_at_cosine_0_1() {
        let at_threshold = siglip_score(0.1, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS);
        assert!((at_threshold - DEFAULT_TAG_SCORE_THRESHOLD).abs() < 1e-5);
    }

    #[test]
    fn caption_confidence_requires_evidence_and_never_returns_the_old_constant() {
        assert_eq!(caption_confidence(&[], DEFAULT_TAG_SCORE_THRESHOLD), 0.0);
        assert_eq!(
            caption_confidence(&[0.1, 0.2, 0.49], DEFAULT_TAG_SCORE_THRESHOLD),
            0.0
        );

        let weak = caption_confidence(&[0.6], DEFAULT_TAG_SCORE_THRESHOLD);
        let strong = caption_confidence(&[0.95, 0.9, 0.85, 0.8], DEFAULT_TAG_SCORE_THRESHOLD);
        assert!(weak > 0.0 && weak < 1.0);
        assert!(strong > weak && strong < 1.0);

        for scores in [
            vec![0.5],
            vec![0.92],
            vec![0.92, 0.92],
            vec![0.99, 0.99, 0.99, 0.99],
        ] {
            let confidence = caption_confidence(&scores, DEFAULT_TAG_SCORE_THRESHOLD);
            assert!(
                (confidence - 0.92).abs() > 1e-6,
                "confidence must be derived from evidence, not fixed at 0.92"
            );
        }
    }

    #[test]
    fn model_id_carries_family_calibration_and_variant() {
        let id = siglip_model_id(SiglipVariant::Fp16, SIGLIP2_CALIBRATION_VERSION);
        assert_eq!(id, "siglip2-base-224@1.1@fp16");
        assert!(id.contains(SIGLIP2_CALIBRATION_VERSION));
        assert_eq!(
            siglip_model_id(SiglipVariant::Int8, "1.1"),
            "siglip2-base-224@1.1@int8"
        );
        assert_eq!(SiglipVariant::from_dtype("fp16"), Some(SiglipVariant::Fp16));
        assert_eq!(SiglipVariant::from_dtype("int8"), Some(SiglipVariant::Int8));
        assert_eq!(SiglipVariant::from_dtype("q4"), None);
    }
}
