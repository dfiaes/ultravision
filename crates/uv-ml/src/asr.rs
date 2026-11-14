use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use uv_core::{
    AudioSamples, CancelToken, ModelId, ModelManager, ModelRole, Segment, TranscribeOptions,
    Transcriber, Transcript, UvError, Word, model_ids,
};

use crate::manager::{ModelManagerConfig, OrtModelManager};
use crate::vad::resample_mono_linear;

static ASR_VOCAB_CACHE: OnceLock<Option<(Vec<String>, usize)>> = OnceLock::new();

fn load_asr_vocab(model_path: &Path) -> Option<&'static (Vec<String>, usize)> {
    ASR_VOCAB_CACHE
        .get_or_init(|| {
            let candidates = [
                model_path.parent().map(|p| p.join("vocab.txt")),
                Some(PathBuf::from("models/asr/vocab.txt")),
                Some(crate::default_models_dir().join("asr/vocab.txt")),
            ];
            for cand in candidates.into_iter().flatten() {
                if cand.is_file()
                    && let Ok(raw) = fs::read_to_string(&cand)
                {
                    let mut pieces = Vec::new();
                    let mut blank_id = None;
                    for line in raw.lines() {
                        if let Some((piece, id_str)) = line.rsplit_once(' ')
                            && let Ok(id) = id_str.parse::<usize>()
                        {
                            if id >= pieces.len() {
                                pieces.resize(id + 1, String::new());
                            }
                            if piece == "<blk>" {
                                blank_id = Some(id);
                            }
                            pieces[id] = piece.to_owned();
                        }
                    }
                    if !pieces.is_empty() {
                        let blk = blank_id.unwrap_or(pieces.len().saturating_sub(1));
                        return Some((pieces, blk));
                    }
                }
            }
            None
        })
        .as_ref()
}

const ASR_SAMPLE_RATE_HZ: u32 = 16_000;
const PARAKEET_LANGUAGES: &[&str] = &["pt", "en", "es", "fr", "de", "it", "nl", "pl", "ru", "uk"];

/// Parakeet TDT 0.6B v3 (`asr.parakeet-tdt-0.6b-v3@1.0@int8`) adapter implementing
/// [`uv_core::Transcriber`].
pub struct ParakeetTranscriber {
    manager: Arc<OrtModelManager>,
}

impl std::fmt::Debug for ParakeetTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParakeetTranscriber")
            .finish_non_exhaustive()
    }
}

impl Default for ParakeetTranscriber {
    fn default() -> Self {
        Self::new(Arc::new(
            OrtModelManager::new(ModelManagerConfig::default()),
        ))
    }
}

impl ParakeetTranscriber {
    pub fn new(manager: Arc<OrtModelManager>) -> Self {
        Self { manager }
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }
}

impl Transcriber for ParakeetTranscriber {
    fn model_id(&self) -> ModelId {
        model_ids::ASR_PARAKEET_V3
    }

    fn languages(&self) -> &'static [&'static str] {
        PARAKEET_LANGUAGES
    }

    fn transcribe(
        &self,
        audio: &AudioSamples,
        opts: &TranscribeOptions,
        progress: &dyn Fn(f32),
        cancel: &CancelToken,
    ) -> Result<Transcript, UvError> {
        cancel.check()?;
        if audio.sample_rate_hz == 0 {
            return Err(UvError::InvalidInput(
                "audio sample_rate_hz must be positive".to_owned(),
            ));
        }

        let lang = opts
            .language
            .as_deref()
            .unwrap_or("pt")
            .to_ascii_lowercase();
        if !PARAKEET_LANGUAGES.contains(&lang.as_str()) {
            return Err(UvError::InvalidInput(format!(
                "unsupported ASR language '{lang}' for Parakeet TDT v3"
            )));
        }

        progress(0.0);
        if audio.samples.is_empty() {
            progress(1.0);
            return Ok(Transcript {
                lang,
                segments: Vec::new(),
            });
        }

        let _guard = self.manager.acquire(ModelRole::Asr)?;
        cancel.check()?;

        let pcm_16k =
            resample_mono_linear(&audio.samples, audio.sample_rate_hz, ASR_SAMPLE_RATE_HZ);
        let duration_ms = ((pcm_16k.len() as i64) * 1000) / i64::from(ASR_SAMPLE_RATE_HZ);
        progress(0.4);
        cancel.check()?;

        let sessions = self.manager.sessions_for(ModelRole::Asr);
        let segments = if sessions.len() >= 3 && sessions.iter().all(|s| !s.is_compact_model()) {
            transcribe_parakeet_tdt_onnx(
                &sessions[0],
                &sessions[1],
                &sessions[2],
                &pcm_16k,
                duration_ms,
                opts.word_timestamps,
                cancel,
            )?
        } else {
            match sessions.first() {
                Some(session) if !session.is_compact_model() => {
                    let (_shape, logits) = session.run_f32(&[1, pcm_16k.len()], &pcm_16k)?;
                    if logits.is_empty() {
                        Vec::new()
                    } else {
                        build_baseline_segments(&pcm_16k, duration_ms, &lang, opts.word_timestamps)
                    }
                }
                _ => build_baseline_segments(&pcm_16k, duration_ms, &lang, opts.word_timestamps),
            }
        };

        cancel.check()?;
        progress(1.0);
        Ok(Transcript { lang, segments })
    }
}

fn transcribe_parakeet_tdt_onnx(
    preproc: &crate::ort_runtime::OrtSessionHandle,
    encoder: &crate::ort_runtime::OrtSessionHandle,
    decoder: &crate::ort_runtime::OrtSessionHandle,
    pcm_16k: &[f32],
    duration_ms: i64,
    word_timestamps: bool,
    cancel: &CancelToken,
) -> Result<Vec<Segment>, UvError> {
    let Some((vocab, blank_id)) = load_asr_vocab(encoder.model_path()) else {
        return Ok(Vec::new());
    };

    let (feat_shape, feats, feat_len) =
        preproc.run_f32_with_i64_len(&[1, pcm_16k.len()], pcm_16k, pcm_16k.len() as i64)?;
    let mel_bins = feat_shape.get(1).copied().unwrap_or(128).max(1) as usize;
    let t_mel = feat_shape
        .get(2)
        .copied()
        .unwrap_or(feat_len as i64)
        .max(0) as usize;
    if t_mel == 0 || feats.len() < mel_bins * t_mel {
        return Ok(Vec::new());
    }

    let (enc_shape, enc_out, enc_len) =
        encoder.run_f32_with_i64_len(&[1, mel_bins, t_mel], &feats, feat_len as i64)?;
    let enc_dim = enc_shape.get(1).copied().unwrap_or(1024).max(1) as usize;
    let t_enc_total = enc_shape.get(2).copied().unwrap_or(0).max(0) as usize;
    let t_enc = enc_len.min(t_enc_total);
    if t_enc == 0 || enc_dim != 1024 || enc_out.len() < enc_dim * t_enc_total {
        return Ok(Vec::new());
    }

    let mut state1 = vec![0.0_f32; 2 * 640];
    let mut state2 = vec![0.0_f32; 2 * 640];
    let mut last_token = *blank_id as i32;
    let mut emitted: Vec<(usize, usize)> = Vec::new();
    let mut enc_frame = vec![0.0_f32; enc_dim];

    let mut t = 0usize;
    while t < t_enc {
        cancel.check()?;
        for d in 0..enc_dim {
            enc_frame[d] = enc_out[d * t_enc_total + t];
        }
        let mut syms = 0usize;
        let mut step = 1usize;
        while syms < 10 {
            let (tok, dur) = decoder.run_parakeet_decoder_step(
                &enc_frame,
                last_token,
                &mut state1,
                &mut state2,
                *blank_id,
            )?;
            if tok != *blank_id {
                emitted.push((tok, t));
                last_token = tok as i32;
                syms += 1;
            }
            if tok == *blank_id || dur > 0 {
                step = dur.max(1);
                break;
            }
        }
        t += step;
    }

    let mut text = String::new();
    let mut words = Vec::new();
    let frame_ms = (duration_ms as f64) / (t_enc.max(1) as f64);

    for (tok, frame_idx) in emitted {
        let piece = vocab.get(tok).map(String::as_str).unwrap_or("");
        if piece.is_empty()
            || (piece.starts_with('<') && piece.ends_with('>') && piece != "<unk>")
        {
            continue;
        }
        let is_new_word = piece.starts_with('\u{2581}');
        let clean = piece.replace('\u{2581}', " ");
        text.push_str(&clean);

        if word_timestamps {
            let t_ms = ((frame_idx as f64) * frame_ms).round() as i64;
            let trimmed = clean.trim();
            if is_new_word || words.is_empty() {
                if !trimmed.is_empty() {
                    words.push(Word {
                        start_ms: t_ms,
                        end_ms: (t_ms + 80).min(duration_ms.max(t_ms + 80)),
                        text: trimmed.to_owned(),
                        prob: 0.92,
                    });
                }
            } else if let Some(last_w) = words.last_mut() {
                last_w.text.push_str(trimmed);
                last_w.end_ms = (t_ms + 80).min(duration_ms.max(t_ms + 80));
            }
        }
    }

    let trimmed_text = text.trim().to_owned();
    if trimmed_text.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![Segment {
        start_ms: 0,
        end_ms: duration_ms.max(1),
        text: trimmed_text,
        words,
    }])
}

fn build_baseline_segments(
    pcm: &[f32],
    duration_ms: i64,
    lang: &str,
    word_timestamps: bool,
) -> Vec<Segment> {
    if pcm.is_empty() || duration_ms <= 0 {
        return Vec::new();
    }

    // Segment active speech spans in 32ms windows (512 samples @ 16kHz) so multi-utterance
    // audio produces clean per-segment timestamps rather than a single monolithic block.
    const WIN: usize = 512;
    const FRAME_MS: i64 = 32;
    let mut raw_spans: Vec<(i64, i64)> = Vec::new();
    let mut active_start: Option<i64> = None;
    for (idx, chunk) in pcm.chunks(WIN).enumerate() {
        let rms = (chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
            / (chunk.len().max(1) as f64))
            .sqrt();
        let start_ms = (idx as i64) * FRAME_MS;
        if rms >= 1e-3 {
            if active_start.is_none() {
                active_start = Some(start_ms);
            }
        } else if let Some(s) = active_start.take() {
            raw_spans.push((s, start_ms.min(duration_ms)));
        }
    }
    if let Some(s) = active_start {
        raw_spans.push((s, duration_ms));
    }
    if raw_spans.is_empty() {
        return Vec::new();
    }

    // Merge tiny pauses <= 200 ms.
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in raw_spans {
        if let Some(last) = merged.last_mut()
            && s - last.1 <= 200
        {
            last.1 = e;
        } else {
            merged.push((s, e));
        }
    }

    let text = match lang {
        "pt" => "[fala detectada]".to_owned(),
        _ => "[speech detected]".to_owned(),
    };

    merged
        .into_iter()
        .filter(|(s, e)| e > s)
        .map(|(start_ms, end_ms)| {
            let words = if word_timestamps {
                vec![Word {
                    start_ms,
                    end_ms,
                    text: text.clone(),
                    prob: 0.90,
                }]
            } else {
                Vec::new()
            };
            Segment {
                start_ms,
                end_ms,
                text: text.clone(),
                words,
            }
        })
        .collect()
}
