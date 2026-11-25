//! Explicit search-pipeline controls used by evaluation ablations (UV2-107).
//!
//! The default is deliberately identical to the production pipeline. A channel is disabled by not
//! producing its hits; setting an RRF weight to zero is not equivalent because zero-weight hits
//! still create candidates, evidence and cross-encoder inputs.

use serde::{Deserialize, Serialize};
use uv_index::{RrfChannel, RrfConfig};

/// Channels that may produce candidates for one search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchChannels {
    pub visual: bool,
    pub audio: bool,
    pub text: bool,
    pub fts_lexical: bool,
    pub caption: bool,
    pub ocr: bool,
    pub speech: bool,
    pub face: bool,
}

impl Default for SearchChannels {
    fn default() -> Self {
        Self {
            visual: true,
            audio: true,
            text: true,
            fts_lexical: true,
            caption: true,
            ocr: true,
            speech: true,
            face: true,
        }
    }
}

impl SearchChannels {
    /// Current production channel set, including the dormant audio channel.
    pub fn all() -> Self {
        Self::default()
    }

    fn none() -> Self {
        Self {
            visual: false,
            audio: false,
            text: false,
            fts_lexical: false,
            caption: false,
            ocr: false,
            speech: false,
            face: false,
        }
    }

    /// Exact lexical retrieval only: asset fields, caption, OCR and speech.
    pub fn lexical() -> Self {
        Self {
            fts_lexical: true,
            caption: true,
            ocr: true,
            speech: true,
            ..Self::none()
        }
    }

    /// Exact visual retrieval only.
    pub fn visual() -> Self {
        Self {
            visual: true,
            ..Self::none()
        }
    }

    /// Union of exact lexical and exact visual retrieval, without dense text, audio or face.
    pub fn hybrid_exact() -> Self {
        Self {
            visual: true,
            ..Self::lexical()
        }
    }

    pub fn enables(self, channel: RrfChannel) -> bool {
        match channel {
            RrfChannel::Visual => self.visual,
            RrfChannel::Audio => self.audio,
            RrfChannel::Text => self.text,
            RrfChannel::FtsLexical => self.fts_lexical,
            RrfChannel::Caption => self.caption,
            RrfChannel::Ocr => self.ocr,
            RrfChannel::Speech => self.speech,
            RrfChannel::Face => self.face,
        }
    }

    pub fn any_dense(self) -> bool {
        self.visual || self.audio || self.text
    }

    pub fn any_lexical(self) -> bool {
        self.fts_lexical || self.caption || self.ocr || self.speech
    }
}

/// Pipeline switches that can be changed without rebuilding the index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchPipelineConfig {
    pub channels: SearchChannels,
    /// Enables both the linear personalizer and favorite/rating RRF priors.
    pub personalization: bool,
}

impl Default for SearchPipelineConfig {
    fn default() -> Self {
        Self {
            channels: SearchChannels::all(),
            personalization: true,
        }
    }
}

impl SearchPipelineConfig {
    /// Applies personalization policy to a request-local RRF configuration.
    ///
    /// Explicit filters such as `favorite_only` remain filters; only the ranking priors are removed.
    pub fn apply_to_rrf(self, config: &mut RrfConfig) {
        if !self.personalization {
            config.favorite_boost = 0.0;
            config.rating_boost_per_star = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_preserves_every_production_channel_and_personalization() {
        let config = SearchPipelineConfig::default();
        assert_eq!(config.channels, SearchChannels::all());
        assert!(config.personalization);
        for channel in [
            RrfChannel::Visual,
            RrfChannel::Audio,
            RrfChannel::Text,
            RrfChannel::FtsLexical,
            RrfChannel::Caption,
            RrfChannel::Ocr,
            RrfChannel::Speech,
            RrfChannel::Face,
        ] {
            assert!(config.channels.enables(channel), "{channel:?}");
        }
    }

    #[test]
    fn lexical_visual_and_hybrid_presets_are_disjoint_as_documented() {
        let lexical = SearchChannels::lexical();
        assert!(lexical.any_lexical());
        assert!(!lexical.any_dense());
        assert!(!lexical.face);
        for channel in [
            RrfChannel::FtsLexical,
            RrfChannel::Caption,
            RrfChannel::Ocr,
            RrfChannel::Speech,
        ] {
            assert!(lexical.enables(channel), "{channel:?}");
        }

        let visual = SearchChannels::visual();
        assert!(visual.visual);
        assert!(!visual.any_lexical());
        assert!(!visual.audio && !visual.text && !visual.face);

        let hybrid = SearchChannels::hybrid_exact();
        assert!(hybrid.visual && hybrid.any_lexical());
        assert!(!hybrid.audio && !hybrid.text && !hybrid.face);
    }

    #[test]
    fn personalization_off_removes_linear_and_metadata_priors_only() {
        let mut rrf = RrfConfig::default();
        SearchPipelineConfig {
            personalization: false,
            ..SearchPipelineConfig::default()
        }
        .apply_to_rrf(&mut rrf);
        assert_eq!(rrf.favorite_boost, 0.0);
        assert_eq!(rrf.rating_boost_per_star, 0.0);
        assert_eq!(rrf.visual_weight, RrfConfig::default().visual_weight);
        assert_eq!(rrf.fts_weight, RrfConfig::default().fts_weight);
    }
}
