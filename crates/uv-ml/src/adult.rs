//! Local adult-content score (F3.8).
//!
//! ## Why a score instead of a boolean
//!
//! A boolean "adult" flag hides uncertainty and cannot be recalibrated. The score here is a
//! pure, deterministic combination of evidence that already exists in the pipeline:
//!
//! ```text
//! adult_tag = max(score of every TagScore with is_adult == true), 0 if there is none
//! skin      = clamp(skin_ratio, 0, 1)                      // corroborating cue only
//! score     = clamp(adult_tag * (ADULT_TAG_WEIGHT + ADULT_SKIN_WEIGHT * skin), 0, 1)
//! ```
//!
//! `adult_tag` comes from the calibrated SigLIP 2 zero-shot scorer (see [`crate::siglip`]), so
//! it is comparable across checkpoints and providers and never a raw cosine cut. Skin
//! proportion can only *amplify* semantic evidence: with no adult tag the score is exactly `0`,
//! regardless of how much skin the frame contains. That keeps nudity-free images (beaches,
//! close-up portraits, warm lighting) from being flagged by a color heuristic alone.
//!
//! The formula is versioned by [`ADULT_SCORE_VERSION`]; the persisted provenance
//! (`adult_score_model`) embeds the version plus the scorer identity through
//! [`adult_score_model_id`], so a future formula change is detectable and reindexable.
//!
//! Nothing is censored: this module only produces a number. Indexing, tagging and search keep
//! adult content untouched; the filter is an opt-in user choice.

use crate::semantics::skin_ratio as compute_skin_ratio;
use crate::vlm::TagScore;
use uv_core::{ADULT_SCORE_THRESHOLD, RgbaImage};

/// Version of the [`adult_score`] formula, persisted in the provenance identifier.
pub const ADULT_SCORE_VERSION: &str = "1.0";

/// Weight of the calibrated adult-tag evidence (dominant term).
///
/// A tag scoring `1.0` alone yields `0.75`, already above [`ADULT_SCORE_THRESHOLD`].
pub const ADULT_TAG_WEIGHT: f32 = 0.75;

/// Weight of the skin-proportion corroboration (bounded bonus on top of the tag evidence).
///
/// Skin alone can never cross the threshold because it multiplies `adult_tag`.
pub const ADULT_SKIN_WEIGHT: f32 = 0.25;

/// Combines calibrated adult tag scores with a skin-proportion cue into `0.0..=1.0`.
///
/// `tag_scores` is the calibrated output of the zero-shot/hybrid tagger (only entries with
/// `is_adult == true` contribute) and `skin_ratio` is the fraction of skin pixels in the
/// central region (see [`crate::semantics::skin_ratio`]).
///
/// The function is pure and deterministic: no model, no clock, no I/O. An empty tag list
/// returns exactly `0.0`, a strong adult tag returns at least [`ADULT_TAG_WEIGHT`], and the
/// result is always clamped to `0.0..=1.0`.
pub fn adult_score(tag_scores: &[TagScore], skin_ratio: f32) -> f32 {
    let adult_tag = tag_scores
        .iter()
        .filter(|tag| tag.is_adult)
        .map(|tag| tag.score.clamp(0.0, 1.0))
        .fold(0.0_f32, f32::max);
    if adult_tag <= 0.0 {
        return 0.0;
    }
    let skin = if skin_ratio.is_finite() {
        skin_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (adult_tag * (ADULT_TAG_WEIGHT + ADULT_SKIN_WEIGHT * skin)).clamp(0.0, 1.0)
}

/// Convenience wrapper: computes [`crate::semantics::skin_ratio`] from the frame and scores it.
pub fn adult_score_for_image(image: &RgbaImage, tag_scores: &[TagScore]) -> f32 {
    adult_score(tag_scores, compute_skin_ratio(image))
}

/// Provenance identifier stored in `assets.adult_score_model`.
///
/// Example: `siglip2-base-224@1.1@fp16#adult-score@1.0`. The scorer part identifies the
/// calibrated SigLIP model that produced the tag evidence; the suffix pins the formula
/// version so batch reindexing (F3.10) can regenerate stale scores.
pub fn adult_score_model_id(scorer_model_id: &str) -> String {
    let scorer = scorer_model_id.trim();
    if scorer.is_empty() {
        format!("adult-score@{ADULT_SCORE_VERSION}")
    } else {
        format!("{scorer}#adult-score@{ADULT_SCORE_VERSION}")
    }
}

/// Builds a [`TagScore`] from a persisted AI tag name and its calibrated confidence.
///
/// Used by the app-side backfill (F3.8): `asset_tags.confidence` holds the fused calibrated
/// score written by the tagger, so the adult score can be reconstructed without re-running the
/// model. Returns `None` for empty names; unknown terms keep their spelling and are not adult.
pub fn adult_tag_score(tag: &str, score: f32) -> Option<TagScore> {
    let (tag_pt, tag_en, is_adult) = crate::vlm::classify_tag(tag)?;
    Some(TagScore {
        tag_pt,
        tag_en,
        score: if score.is_finite() {
            score.clamp(0.0, 1.0)
        } else {
            0.0
        },
        is_adult,
        evidence: crate::vlm::TagEvidence::Siglip,
    })
}

/// `true` when a persisted score is at/above the shared adult threshold.
///
/// `None` (no score yet) is never adult: the filter treats unscored assets as "not adult".
pub fn is_adult_score(score: Option<f32>) -> bool {
    score.is_some_and(|score| score >= ADULT_SCORE_THRESHOLD)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vlm::TagEvidence;

    fn tag(name: &str, score: f32, is_adult: bool) -> TagScore {
        TagScore {
            tag_pt: name.to_owned(),
            tag_en: String::new(),
            score,
            is_adult,
            evidence: TagEvidence::Siglip,
        }
    }

    #[test]
    fn no_evidence_scores_zero_even_with_skin() {
        assert_eq!(adult_score(&[], 0.0), 0.0);
        assert_eq!(adult_score(&[], 0.95), 0.0);
        // Non-adult tags never contribute, no matter how strong they are.
        let neutral = vec![tag("praia", 0.99, false), tag("pessoa", 0.98, false)];
        assert_eq!(adult_score(&neutral, 1.0), 0.0);
    }

    #[test]
    fn strong_adult_tag_scores_above_the_threshold() {
        let scores = vec![tag("lingerie", 0.9, true)];
        let without_skin = adult_score(&scores, 0.0);
        let with_skin = adult_score(&scores, 0.8);
        assert!(without_skin >= ADULT_SCORE_THRESHOLD);
        assert!(with_skin > without_skin);
        assert!(with_skin >= ADULT_SCORE_THRESHOLD);
    }

    #[test]
    fn result_is_clamped_to_one() {
        // Pathological inputs: a score above 1 and skin above 1 must still clamp to 1.
        let scores = vec![tag("nu", 4.0, true)];
        assert_eq!(adult_score(&scores, 7.5), 1.0);
        assert!(adult_score(&scores, -3.0) <= 1.0);
        assert!(adult_score(&scores, f32::NAN) <= 1.0);
    }

    #[test]
    fn score_is_deterministic() {
        let scores = vec![tag("sensual", 0.63, true), tag("praia", 0.8, false)];
        let first = adult_score(&scores, 0.42);
        let second = adult_score(&scores, 0.42);
        assert_eq!(first, second);
    }

    #[test]
    fn provenance_embeds_scorer_and_formula_version() {
        let id = adult_score_model_id("siglip2-base-224@1.1@fp16");
        assert_eq!(id, "siglip2-base-224@1.1@fp16#adult-score@1.0");
        assert!(id.contains(ADULT_SCORE_VERSION));
        assert_eq!(
            adult_score_model_id(""),
            format!("adult-score@{ADULT_SCORE_VERSION}")
        );
    }

    #[test]
    fn unscored_assets_are_not_adult() {
        assert!(!is_adult_score(None));
        assert!(!is_adult_score(Some(ADULT_SCORE_THRESHOLD - 0.01)));
        assert!(is_adult_score(Some(ADULT_SCORE_THRESHOLD)));
    }
}
