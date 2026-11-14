use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uv_core::AssetId;

/// User interaction signals recorded in `search_impressions.feedback`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedbackKind {
    Up,
    Down,
    Open,
    Save,
    Hide,
}

impl FeedbackKind {
    /// Target polarity in `[-1.0, +1.0]` for online linear SGD updates.
    pub fn target_polarity(&self) -> f32 {
        match self {
            Self::Up | Self::Save => 1.0,
            Self::Open => 0.6,
            Self::Down => -0.8,
            Self::Hide => -1.0,
        }
    }

    /// Click/affinity delta applied to the specific asset's `click_boost` prior.
    pub fn asset_boost_delta(&self) -> f32 {
        match self {
            Self::Up => 0.15,
            Self::Save => 0.25,
            Self::Open => 0.08,
            Self::Down => -0.20,
            Self::Hide => -0.50,
        }
    }
}

/// Feature vector extracted for a search candidate prior to personalized re-ranking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateFeatures {
    pub visual_score: f32,
    pub text_score: f32,
    pub audio_score: f32,
    pub person_match: f32,
    pub exact_match: f32,
    /// Normalized rating in `0.0..=1.0` (`stars / 5.0`).
    pub rating: f32,
    /// `1.0` if favorited, `0.0` otherwise.
    pub favorite: f32,
    pub click_boost: f32,
}

/// Linear weights for the lightweight personalizer (Section 8.4).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonalizerWeights {
    pub bias: f32,
    pub visual_score: f32,
    pub text_score: f32,
    pub audio_score: f32,
    pub person_match: f32,
    pub exact_match: f32,
    pub rating: f32,
    pub favorite: f32,
    pub click_boost: f32,
}

impl Default for PersonalizerWeights {
    fn default() -> Self {
        Self {
            bias: 0.0,
            visual_score: 0.35,
            text_score: 0.30,
            audio_score: 0.20,
            person_match: 0.25,
            exact_match: 0.30,
            rating: 0.12,
            favorite: 0.15,
            click_boost: 0.20,
        }
    }
}

impl PersonalizerWeights {
    pub fn score(&self, f: &CandidateFeatures) -> f32 {
        self.bias
            + self.visual_score * f.visual_score
            + self.text_score * f.text_score
            + self.audio_score * f.audio_score
            + self.person_match * f.person_match
            + self.exact_match * f.exact_match
            + self.rating * f.rating
            + self.favorite * f.favorite
            + self.click_boost * f.click_boost
    }
}

/// Lightweight local online linear probe that reorders candidates and learns from user feedback.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearPersonalizer {
    weights: PersonalizerWeights,
    learning_rate: f32,
    l2_reg: f32,
    asset_affinity: HashMap<AssetId, f32>,
}

impl Default for LinearPersonalizer {
    fn default() -> Self {
        Self::new(PersonalizerWeights::default(), 0.05, 0.001)
    }
}

impl LinearPersonalizer {
    pub fn new(weights: PersonalizerWeights, learning_rate: f32, l2_reg: f32) -> Self {
        Self {
            weights,
            learning_rate,
            l2_reg,
            asset_affinity: HashMap::new(),
        }
    }

    pub fn weights(&self) -> &PersonalizerWeights {
        &self.weights
    }

    /// Returns historical learned click boost for `asset_id` (bounded in `[-1.0, 1.0]`).
    pub fn asset_click_boost(&self, asset_id: AssetId) -> f32 {
        self.asset_affinity.get(&asset_id).copied().unwrap_or(0.0)
    }

    /// Scores a candidate combining `base_rrf_score` with the learned linear model and asset affinity.
    pub fn score_candidate(
        &self,
        asset_id: AssetId,
        base_rrf_score: f32,
        features: &CandidateFeatures,
    ) -> f32 {
        let mut enriched = *features;
        enriched.click_boost += self.asset_click_boost(asset_id);
        base_rrf_score + self.weights.score(&enriched)
    }

    /// Reorders `(item, asset_id, base_score, features)` descending by personalized score.
    pub fn rerank<T>(
        &self,
        candidates: Vec<(T, AssetId, f32, CandidateFeatures)>,
    ) -> Vec<(T, f32)> {
        let mut scored: Vec<(T, AssetId, f32)> = candidates
            .into_iter()
            .map(|(item, asset_id, base_score, feat)| {
                let s = self.score_candidate(asset_id, base_score, &feat);
                (item, asset_id, s)
            })
            .collect();

        scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        scored.into_iter().map(|(item, _, s)| (item, s)).collect()
    }

    /// Updates feature weights via online regularized SGD and updates per-asset click affinity.
    pub fn record_feedback(
        &mut self,
        asset_id: AssetId,
        features: &CandidateFeatures,
        feedback: FeedbackKind,
    ) {
        let mut enriched = *features;
        enriched.click_boost += self.asset_click_boost(asset_id);

        let pred = self.weights.score(&enriched).tanh();
        let target = feedback.target_polarity();
        let err = target - pred;
        let lr = self.learning_rate;
        let reg = self.l2_reg;

        self.weights.bias =
            clamp_weight(self.weights.bias + lr * err - lr * reg * self.weights.bias);
        self.weights.visual_score = clamp_weight(
            self.weights.visual_score
                + lr * (err * enriched.visual_score - reg * self.weights.visual_score),
        );
        self.weights.text_score = clamp_weight(
            self.weights.text_score
                + lr * (err * enriched.text_score - reg * self.weights.text_score),
        );
        self.weights.audio_score = clamp_weight(
            self.weights.audio_score
                + lr * (err * enriched.audio_score - reg * self.weights.audio_score),
        );
        self.weights.person_match = clamp_weight(
            self.weights.person_match
                + lr * (err * enriched.person_match - reg * self.weights.person_match),
        );
        self.weights.exact_match = clamp_weight(
            self.weights.exact_match
                + lr * (err * enriched.exact_match - reg * self.weights.exact_match),
        );
        self.weights.rating = clamp_weight(
            self.weights.rating + lr * (err * enriched.rating - reg * self.weights.rating),
        );
        self.weights.favorite = clamp_weight(
            self.weights.favorite + lr * (err * enriched.favorite - reg * self.weights.favorite),
        );
        self.weights.click_boost = clamp_weight(
            self.weights.click_boost
                + lr * (err * enriched.click_boost - reg * self.weights.click_boost),
        );

        let entry = self.asset_affinity.entry(asset_id).or_insert(0.0);
        *entry = (*entry + feedback.asset_boost_delta()).clamp(-1.0, 1.0);
    }
}

fn clamp_weight(w: f32) -> f32 {
    w.clamp(-2.0, 2.0)
}
