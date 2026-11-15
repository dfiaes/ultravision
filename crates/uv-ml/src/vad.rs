use std::sync::Arc;

use uv_core::{
    AudioSamples, ModelId, ModelManager, ModelRole, SpeechSegment, TsMs, UvError, VadDetector,
    VadOptions, model_ids,
};

use crate::manager::{ModelManagerConfig, OrtModelManager};
use crate::ort_runtime::OrtSessionHandle;

const VAD_TARGET_SAMPLE_RATE_HZ: u32 = 16_000;
const VAD_WINDOW_SAMPLES: usize = 512; // 32 ms at 16 kHz (Silero VAD v5 window)
const VAD_CONTEXT_SAMPLES: usize = 64; // Required Silero VAD v5 lookback context at 16 kHz
const VAD_STATE_WIDTH: usize = 128;
/// Flattened Silero VAD v5 recurrent state, shaped `[2, 1, 128]` (layers x batch x width).
const VAD_STATE_LEN: usize = 2 * VAD_STATE_WIDTH;

/// Silero VAD v5 (`vad.silero@5.0@fp32`) adapter implementing [`uv_core::VadDetector`].
///
/// Runs ONNX inference when verified Silero VAD v5 weights are installed, and falls back to
/// deterministic RMS + zero-crossing frame activity detection for offline/smoke-test execution.
pub struct SileroVadDetector {
    manager: Arc<OrtModelManager>,
}

impl std::fmt::Debug for SileroVadDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SileroVadDetector").finish_non_exhaustive()
    }
}

impl Default for SileroVadDetector {
    fn default() -> Self {
        Self::new(Arc::new(
            OrtModelManager::new(ModelManagerConfig::default()),
        ))
    }
}

impl SileroVadDetector {
    pub fn new(manager: Arc<OrtModelManager>) -> Self {
        Self { manager }
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }

    fn frame_probabilities_onnx(
        &self,
        session: &OrtSessionHandle,
        pcm_16k: &[f32],
    ) -> Result<Vec<f32>, UvError> {
        let mut probs = Vec::new();
        let mut state = vec![0.0_f32; VAD_STATE_LEN];
        let mut context = [0.0_f32; VAD_CONTEXT_SAMPLES];
        for chunk in pcm_16k.chunks(VAD_WINDOW_SAMPLES) {
            let mut input = [0.0_f32; VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES];
            input[..VAD_CONTEXT_SAMPLES].copy_from_slice(&context);
            input[VAD_CONTEXT_SAMPLES..VAD_CONTEXT_SAMPLES + chunk.len()].copy_from_slice(chunk);
            let prob = session.run_silero_vad(&input, &mut state)?;
            probs.push(prob);
            context.copy_from_slice(
                &input[VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES - VAD_CONTEXT_SAMPLES..],
            );
        }
        Ok(probs)
    }

    fn frame_probabilities_deterministic(&self, pcm_16k: &[f32]) -> Vec<f32> {
        pcm_16k
            .chunks(VAD_WINDOW_SAMPLES)
            .map(|chunk| {
                if chunk.is_empty() {
                    return 0.0;
                }
                let rms = (chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
                    / (chunk.len() as f64))
                    .sqrt() as f32;
                let peak = chunk.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
                if peak < 0.01 {
                    return 0.0;
                }

                // Estimate zero-crossing rate (Hz) to boost speech-band (150..3500 Hz) modulation.
                let mut zc = 0usize;
                for pair in chunk.windows(2) {
                    if (pair[0] >= 0.0 && pair[1] < 0.0) || (pair[0] < 0.0 && pair[1] >= 0.0) {
                        zc += 1;
                    }
                }
                let zcr_hz = ((zc as f32) * (VAD_TARGET_SAMPLE_RATE_HZ as f32))
                    / (2.0 * (chunk.len() as f32));
                let speech_band_bonus = if (120.0..=3600.0).contains(&zcr_hz) {
                    0.18
                } else {
                    0.0
                };
                // Map speech-level RMS/peak into [0, 1] confidence smoothly.
                (rms * 3.5 + peak * 0.5 + speech_band_bonus).clamp(0.0, 1.0)
            })
            .collect()
    }
}

impl VadDetector for SileroVadDetector {
    fn model_id(&self) -> ModelId {
        model_ids::VAD_SILERO_V5
    }

    fn detect(
        &self,
        audio: &AudioSamples,
        opts: &VadOptions,
    ) -> Result<Vec<SpeechSegment>, UvError> {
        if audio.sample_rate_hz == 0 {
            return Err(UvError::InvalidInput(
                "audio sample_rate_hz must be positive".to_owned(),
            ));
        }
        if audio.samples.is_empty() {
            return Ok(Vec::new());
        }

        let _guard = self.manager.acquire(ModelRole::Vad)?;
        let pcm_16k = resample_mono_linear(
            &audio.samples,
            audio.sample_rate_hz,
            VAD_TARGET_SAMPLE_RATE_HZ,
        );
        let sessions = self.manager.sessions_for(ModelRole::Vad);
        let probs = match sessions.first() {
            Some(session) if !session.is_compact_model() => {
                self.frame_probabilities_onnx(session, &pcm_16k)?
            }
            _ => self.frame_probabilities_deterministic(&pcm_16k),
        };

        let total_ms = ((pcm_16k.len() as i64) * 1000) / i64::from(VAD_TARGET_SAMPLE_RATE_HZ);
        let frame_ms: TsMs = 32; // 512 / 16000 = 32 ms
        Ok(merge_speech_frames(&probs, frame_ms, total_ms, opts))
    }
}

pub(crate) fn resample_mono_linear(samples: &[f32], src_hz: u32, dst_hz: u32) -> Vec<f32> {
    if src_hz == dst_hz || samples.is_empty() {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u64 * u64::from(dst_hz)) / u64::from(src_hz)).max(1) as usize;
    let ratio = (src_hz as f64) / (dst_hz as f64);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (pos - (idx as f64)) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
    }
    out
}

fn merge_speech_frames(
    probs: &[f32],
    frame_ms: TsMs,
    total_ms: TsMs,
    opts: &VadOptions,
) -> Vec<SpeechSegment> {
    let mut raw_segments: Vec<(TsMs, TsMs, f32, usize)> = Vec::new();
    let mut active_start: Option<TsMs> = None;
    let mut prob_sum = 0.0_f32;
    let mut count = 0usize;

    for (idx, &prob) in probs.iter().enumerate() {
        let start = (idx as TsMs) * frame_ms;
        if prob >= opts.threshold {
            if active_start.is_none() {
                active_start = Some(start);
                prob_sum = 0.0;
                count = 0;
            }
            prob_sum += prob;
            count += 1;
        } else if let Some(seg_start) = active_start.take() {
            raw_segments.push((seg_start, start.min(total_ms), prob_sum, count));
        }
    }
    if let Some(seg_start) = active_start {
        raw_segments.push((seg_start, total_ms, prob_sum, count.max(1)));
    }

    // Merge spans separated by less than `min_silence_ms`.
    let min_silence = i64::from(opts.min_silence_ms);
    let mut merged: Vec<(TsMs, TsMs, f32, usize)> = Vec::new();
    for seg in raw_segments {
        if let Some(last) = merged.last_mut()
            && seg.0 - last.1 <= min_silence
        {
            last.1 = seg.1;
            last.2 += seg.2;
            last.3 += seg.3;
        } else {
            merged.push(seg);
        }
    }

    let min_speech = i64::from(opts.min_speech_ms);
    let pad = i64::from(opts.speech_pad_ms);
    merged
        .into_iter()
        .filter(|(s, e, _, _)| (e - s) >= min_speech)
        .map(|(s, e, sum, cnt)| SpeechSegment {
            start_ms: (s - pad).max(0),
            end_ms: (e + pad).min(total_ms),
            confidence: (sum / (cnt.max(1) as f32)).clamp(0.0, 1.0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{VAD_STATE_LEN, VAD_STATE_WIDTH};

    #[test]
    fn silero_vad_state_matches_declared_shape() {
        // Silero VAD v5 expects a flattened [2, 1, 128] state tensor.
        assert_eq!(VAD_STATE_WIDTH, 128);
        assert_eq!(VAD_STATE_LEN, 256);
    }
}
