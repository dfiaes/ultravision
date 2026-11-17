use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use uv_core::{AssetId, Evidence, SceneId, TsMs};

/// Retrieval channel contributing ranked hits to Reciprocal Rank Fusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RrfChannel {
    Visual,
    Audio,
    Text,
    /// Lexical FTS5 over asset fields: file name, note, tags, people and place (`asset_fts`).
    FtsLexical,
    /// Lexical FTS5 over the verified AI caption (`assets.ai_caption` in `asset_fts`).
    Caption,
    /// Lexical FTS5 over recognized frame text (`ocr_fts`).
    Ocr,
    /// Lexical FTS5 over spoken ASR segments (`transcript_fts`).
    Speech,
    Face,
}

impl RrfChannel {
    /// True for every FTS5-backed channel (asset fields, caption, OCR and speech).
    pub fn is_lexical(self) -> bool {
        matches!(
            self,
            Self::FtsLexical | Self::Caption | Self::Ocr | Self::Speech
        )
    }
}

/// Single ranked hit produced by one retrieval channel.
#[derive(Clone, Debug)]
pub struct ChannelHit {
    pub channel: RrfChannel,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub ts_ms: Option<TsMs>,
    /// Zero-based rank within this channel (`0` = top hit).
    pub rank: usize,
    /// Normalized channel similarity/relevance in `0.0..=1.0`.
    pub raw_score: f32,
    pub evidence: Option<Evidence>,
    pub is_rare_fts_term: bool,
}

/// Lightweight asset metadata signals applied after RRF accumulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssetMetadataHint {
    pub favorite: bool,
    pub rating: i32,
}

/// Configuration for Reciprocal Rank Fusion (`k = 60` default) and composite boosts.
///
/// Defaults are documented starting points, not tuned values: `uv-cli eval calibrate` (F6.14)
/// sweeps them against a frozen, human-reviewed set. Until that set exists, every value here is a
/// documented prior, not a calibrated number.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RrfConfig {
    pub k: f32,
    pub visual_weight: f32,
    pub audio_weight: f32,
    pub text_weight: f32,
    /// Weight of the asset-field FTS channel (file name, note, tags, people, place).
    pub fts_weight: f32,
    /// Weight of the verified-caption FTS channel.
    ///
    /// Starts equal to [`RrfConfig::fts_weight`]: both are FTS5 `bm25`-ranked exact-text
    /// evidence, and at F3.6 there is no calibrated dev-set signal to justify a different
    /// weight. F3.1 tunes it.
    pub caption_weight: f32,
    /// Weight of the OCR FTS channel.
    ///
    /// Starts equal to [`RrfConfig::fts_weight`] for the same reason as
    /// [`RrfConfig::caption_weight`]: recognized text is exact lexical evidence.
    pub ocr_weight: f32,
    /// Weight of the speech/ASR FTS channel.
    ///
    /// Starts equal to [`RrfConfig::fts_weight`] for the same reason as
    /// [`RrfConfig::caption_weight`]: spoken text is exact lexical evidence.
    pub speech_weight: f32,
    pub face_weight: f32,
    /// Boost when >= 2 distinct channels agree on the same `(asset_id, scene_id)`.
    pub scene_intersection_boost: f32,
    /// Maximum time delta (ms) considered temporally coherent across channels (default 5000 ms).
    pub temporal_window_ms: TsMs,
    /// Boost when >= 2 distinct channels fall within `temporal_window_ms` on the same asset.
    pub temporal_intersection_boost: f32,
    /// Boost when a hit matches a rare term in any lexical FTS5 channel.
    pub rare_fts_boost: f32,
    /// Boost applied to favorited assets.
    pub favorite_boost: f32,
    /// Boost added per rating star (`0..=5`).
    pub rating_boost_per_star: f32,
}

impl Default for RrfConfig {
    fn default() -> Self {
        Self {
            k: 60.0,
            visual_weight: 1.0,
            audio_weight: 0.9,
            text_weight: 1.0,
            fts_weight: 1.15,
            caption_weight: 1.15,
            ocr_weight: 1.15,
            speech_weight: 1.15,
            face_weight: 1.1,
            scene_intersection_boost: 0.025,
            temporal_window_ms: 5_000,
            temporal_intersection_boost: 0.015,
            rare_fts_boost: 0.012,
            // F5.23: favorites/ratings are tie-breakers, not relevance signals. The old 0.008
            // boost was ~20% of a typical RRF score and made unrelated favorites outrank the
            // actual query match.
            favorite_boost: 0.0001,
            rating_boost_per_star: 0.00002,
        }
    }
}

impl RrfConfig {
    /// Weight applied to one channel's reciprocal-rank contribution.
    pub fn weight_for(&self, channel: RrfChannel) -> f32 {
        match channel {
            RrfChannel::Visual => self.visual_weight,
            RrfChannel::Audio => self.audio_weight,
            RrfChannel::Text => self.text_weight,
            RrfChannel::FtsLexical => self.fts_weight,
            RrfChannel::Caption => self.caption_weight,
            RrfChannel::Ocr => self.ocr_weight,
            RrfChannel::Speech => self.speech_weight,
            RrfChannel::Face => self.face_weight,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChannelBreakdown {
    pub visual_score: f32,
    pub audio_score: f32,
    pub text_score: f32,
    pub fts_score: f32,
    pub caption_score: f32,
    pub ocr_score: f32,
    pub speech_score: f32,
    pub face_score: f32,
    pub scene_intersection: bool,
    pub temporal_intersection: bool,
}

impl ChannelBreakdown {
    /// Best exact-text score across every lexical FTS5 channel.
    pub fn lexical_score(&self) -> f32 {
        self.fts_score
            .max(self.caption_score)
            .max(self.ocr_score)
            .max(self.speech_score)
    }

    /// True when the candidate was matched by a channel that carries text.
    ///
    /// Used to keep purely visual/audio candidates out of cross-encoder reranking.
    pub fn has_textual_evidence(&self) -> bool {
        self.lexical_score() > 0.0 || self.text_score > 0.0
    }
}

/// Fused candidate produced by [`fuse_rrf`].
#[derive(Clone, Debug)]
pub struct FusedCandidate {
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub ts_ms: Option<TsMs>,
    pub rrf_score: f32,
    pub breakdown: ChannelBreakdown,
    pub evidence: Vec<Evidence>,
}

struct AssetAccum {
    rrf_base: f32,
    best_scene: Option<SceneId>,
    best_ts: Option<TsMs>,
    best_hit_contribution: f32,
    breakdown: ChannelBreakdown,
    evidence: Vec<Evidence>,
    scene_channels: HashMap<SceneId, HashSet<RrfChannel>>,
    ts_points: Vec<(RrfChannel, TsMs)>,
    has_rare_fts: bool,
}

/// Fuses multi-channel ranked lists via Reciprocal Rank Fusion (`k = 60`) with composite
/// scene/temporal intersection boosts, rare lexical boosts, and favorite/rating priors.
///
/// Channels with no hits contribute nothing, so a missing channel never changes the relative
/// order of the candidates that are present. Output is fully deterministic: equal scores are
/// broken by `asset_id` ascending, and scene intersections by the lowest `scene_id`.
pub fn fuse_rrf(
    hits: &[ChannelHit],
    metadata: &HashMap<AssetId, AssetMetadataHint>,
    config: &RrfConfig,
) -> Vec<FusedCandidate> {
    let mut by_asset: HashMap<AssetId, AssetAccum> = HashMap::new();
    let k = config.k.max(1.0);

    for hit in hits {
        let contrib = config.weight_for(hit.channel) / (k + (hit.rank + 1) as f32);
        let acc = by_asset.entry(hit.asset_id).or_insert_with(|| AssetAccum {
            rrf_base: 0.0,
            best_scene: hit.scene_id,
            best_ts: hit.ts_ms,
            best_hit_contribution: -1.0,
            breakdown: ChannelBreakdown::default(),
            evidence: Vec::new(),
            scene_channels: HashMap::new(),
            ts_points: Vec::new(),
            has_rare_fts: false,
        });

        acc.rrf_base += contrib;
        if contrib > acc.best_hit_contribution {
            acc.best_hit_contribution = contrib;
            if hit.scene_id.is_some() {
                acc.best_scene = hit.scene_id;
            }
            if hit.ts_ms.is_some() {
                acc.best_ts = hit.ts_ms;
            }
        }

        match hit.channel {
            RrfChannel::Visual => {
                acc.breakdown.visual_score = acc.breakdown.visual_score.max(hit.raw_score);
            }
            RrfChannel::Audio => {
                acc.breakdown.audio_score = acc.breakdown.audio_score.max(hit.raw_score);
            }
            RrfChannel::Text => {
                acc.breakdown.text_score = acc.breakdown.text_score.max(hit.raw_score);
            }
            RrfChannel::FtsLexical => {
                acc.breakdown.fts_score = acc.breakdown.fts_score.max(hit.raw_score);
            }
            RrfChannel::Caption => {
                acc.breakdown.caption_score = acc.breakdown.caption_score.max(hit.raw_score);
            }
            RrfChannel::Ocr => {
                acc.breakdown.ocr_score = acc.breakdown.ocr_score.max(hit.raw_score);
            }
            RrfChannel::Speech => {
                acc.breakdown.speech_score = acc.breakdown.speech_score.max(hit.raw_score);
            }
            RrfChannel::Face => {
                acc.breakdown.face_score = acc.breakdown.face_score.max(hit.raw_score);
            }
        }

        if let Some(scene_id) = hit.scene_id {
            acc.scene_channels
                .entry(scene_id)
                .or_default()
                .insert(hit.channel);
        }
        if let Some(ts_ms) = hit.ts_ms {
            acc.ts_points.push((hit.channel, ts_ms));
        }
        if hit.is_rare_fts_term && hit.channel.is_lexical() {
            acc.has_rare_fts = true;
        }
        if let Some(ev) = &hit.evidence {
            acc.evidence.push(ev.clone());
        }
    }

    let mut out = Vec::with_capacity(by_asset.len());
    for (asset_id, mut acc) in by_asset {
        let mut score = acc.rrf_base;

        // Check exact `scene_id` intersection across >= 2 distinct channels (e.g. Face + Visual).
        // Ties are broken by the lowest `scene_id` so the result never depends on `HashMap` order.
        let intersecting_scene = acc
            .scene_channels
            .iter()
            .filter(|(_, channels)| channels.len() >= 2)
            .max_by(|(scene_a, channels_a), (scene_b, channels_b)| {
                channels_a
                    .len()
                    .cmp(&channels_b.len())
                    .then_with(|| scene_b.cmp(scene_a))
            })
            .map(|(scene_id, _)| *scene_id);

        if let Some(scene_id) = intersecting_scene {
            acc.breakdown.scene_intersection = true;
            acc.best_scene = Some(scene_id);
            score += config.scene_intersection_boost;
        } else if has_temporal_intersection(&acc.ts_points, config.temporal_window_ms) {
            acc.breakdown.temporal_intersection = true;
            score += config.temporal_intersection_boost;
        }

        if acc.has_rare_fts {
            score += config.rare_fts_boost;
        }

        if let Some(meta) = metadata.get(&asset_id) {
            if meta.favorite {
                score += config.favorite_boost;
            }
            if meta.rating > 0 {
                score += (meta.rating.clamp(0, 5) as f32) * config.rating_boost_per_star;
            }
        }

        out.push(FusedCandidate {
            asset_id,
            scene_id: acc.best_scene,
            ts_ms: acc.best_ts,
            rrf_score: score,
            breakdown: acc.breakdown,
            evidence: acc.evidence,
        });
    }

    out.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| a.asset_id.cmp(&b.asset_id))
    });
    out
}

fn has_temporal_intersection(points: &[(RrfChannel, TsMs)], window_ms: TsMs) -> bool {
    for (i, (c1, t1)) in points.iter().enumerate() {
        for (c2, t2) in points.iter().skip(i + 1) {
            if c1 != c2 && (t1 - t2).abs() <= window_ms {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(asset_id: AssetId, rank: usize) -> ChannelHit {
        ChannelHit {
            asset_id,
            scene_id: None,
            ts_ms: None,
            channel: RrfChannel::Visual,
            rank,
            raw_score: 0.9,
            evidence: None,
            is_rare_fts_term: false,
        }
    }

    #[test]
    fn favorite_is_a_tie_breaker_not_a_relevance_boost() {
        let hits = vec![hit(1, 1), hit(2, 0)];
        let metadata = HashMap::from([(
            1,
            AssetMetadataHint {
                favorite: true,
                rating: 5,
            },
        )]);
        let fused = fuse_rrf(&hits, &metadata, &RrfConfig::default());
        assert_eq!(
            fused[0].asset_id, 2,
            "the better-ranked non-favorite must win"
        );
    }
}
