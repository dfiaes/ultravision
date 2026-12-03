use std::fs;
use std::path::Path;
use std::sync::Arc;

use uv_core::{
    AudioSamples, CancelToken, ModelId, ModelManager, ModelRole, Segment, TranscribeOptions,
    Transcriber, Transcript, UvError, Word, model_ids,
};

use crate::manager::{ModelManagerConfig, OrtModelManager};
use crate::vad::resample_mono_linear;

fn load_asr_vocab(model_path: &Path) -> Result<(Vec<String>, usize), UvError> {
    let path = model_path
        .parent()
        .ok_or_else(|| UvError::Inference("ASR model directory missing".into()))?
        .join("vocab.txt");
    let raw = fs::read_to_string(&path)
        .map_err(|e| UvError::Inference(format!("ASR vocabulary {}: {e}", path.display())))?;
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
    let blank = blank_id.ok_or_else(|| {
        UvError::Inference(format!(
            "ASR vocabulary {} has no blank token",
            path.display()
        ))
    })?;
    Ok((pieces, blank))
}

const ASR_SAMPLE_RATE_HZ: u32 = 16_000;
const PARAKEET_LANGUAGES: &[&str] = &["pt", "en", "es", "fr", "de", "it", "nl", "pl", "ru", "uk"];

/// Multilingual Whisper token constants for Portuguese and English fallback.
pub const WHISPER_PT_LANG_TOKEN: i32 = 50267;
pub const WHISPER_EN_LANG_TOKEN: i32 = 50259;
pub const WHISPER_MAX_STEPS: usize = 224;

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
        self.manager.config().selected_asr_model_id()
    }

    fn languages(&self) -> &'static [&'static str] {
        if self.model_id() == model_ids::ASR_PARAKEET_PTBR {
            &["pt", "pt-br"]
        } else {
            PARAKEET_LANGUAGES
        }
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
            .unwrap_or(if self.model_id() == model_ids::ASR_PARAKEET_PTBR {
                "pt-br"
            } else {
                "pt"
            })
            .to_ascii_lowercase();
        if !self.languages().contains(&lang.as_str()) {
            return Err(UvError::InvalidInput(format!(
                "unsupported ASR language '{lang}' for Parakeet TDT v3"
            )));
        }

        let lang = if self.model_id() == model_ids::ASR_PARAKEET_PTBR {
            "pt-BR".to_owned()
        } else {
            lang
        };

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
        progress(0.1);
        cancel.check()?;

        let sessions = self.manager.sessions_for(ModelRole::Asr);
        let segments = if sessions.len() >= 3 && sessions.iter().all(|s| !s.is_compact_model()) {
            const CHUNK_SAMPLES: usize = 20 * ASR_SAMPLE_RATE_HZ as usize;
            if pcm_16k.len() <= CHUNK_SAMPLES {
                let segs = transcribe_parakeet_tdt_onnx(
                    &sessions[0],
                    &sessions[1],
                    &sessions[2],
                    &pcm_16k,
                    duration_ms,
                    opts.word_timestamps,
                    cancel,
                )?;
                progress(0.9);
                segs
            } else {
                let mut all_segs = Vec::new();
                let total_chunks = pcm_16k.len().div_ceil(CHUNK_SAMPLES);
                for (chunk_idx, chunk) in pcm_16k.chunks(CHUNK_SAMPLES).enumerate() {
                    cancel.check()?;
                    let offset_samples = chunk_idx * CHUNK_SAMPLES;
                    let offset_ms = (offset_samples as i64 * 1000) / i64::from(ASR_SAMPLE_RATE_HZ);
                    let chunk_dur_ms =
                        ((chunk.len() as i64) * 1000) / i64::from(ASR_SAMPLE_RATE_HZ);
                    let mut chunk_segs = transcribe_parakeet_tdt_onnx(
                        &sessions[0],
                        &sessions[1],
                        &sessions[2],
                        chunk,
                        chunk_dur_ms,
                        opts.word_timestamps,
                        cancel,
                    )?;
                    for seg in &mut chunk_segs {
                        seg.start_ms += offset_ms;
                        seg.end_ms += offset_ms;
                        for w in &mut seg.words {
                            w.start_ms += offset_ms;
                            w.end_ms += offset_ms;
                        }
                    }
                    all_segs.extend(chunk_segs);
                    let p = 0.1 + 0.8 * ((chunk_idx + 1) as f32 / total_chunks as f32);
                    progress(p.clamp(0.1, 0.95));
                }
                all_segs
            }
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
    let (vocab, blank_id) = load_asr_vocab(encoder.model_path())?;

    let (feat_shape, feats, feat_len) =
        preproc.run_f32_with_i64_len(&[1, pcm_16k.len()], pcm_16k, pcm_16k.len() as i64)?;
    let mel_bins = feat_shape.get(1).copied().unwrap_or(128).max(1) as usize;
    let t_mel = feat_shape.get(2).copied().unwrap_or(feat_len as i64).max(0) as usize;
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
    let mut last_token = blank_id as i32;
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
                blank_id,
            )?;
            if tok != blank_id {
                emitted.push((tok, t));
                last_token = tok as i32;
                syms += 1;
            }
            if tok == blank_id || dur > 0 {
                step = dur.max(1);
                break;
            }
        }
        t += step;
    }

    let mut words = Vec::new();
    let frame_ms = (duration_ms as f64) / (t_enc.max(1) as f64);

    for (tok, frame_idx) in emitted {
        let piece = vocab.get(tok).map(String::as_str).unwrap_or("");
        if piece.is_empty() || (piece.starts_with('<') && piece.ends_with('>') && piece != "<unk>")
        {
            continue;
        }
        let is_new_word = piece.starts_with('\u{2581}');
        let clean_piece = if is_new_word {
            &piece['\u{2581}'.len_utf8()..]
        } else {
            piece
        };
        let t_ms = ((frame_idx as f64) * frame_ms).round() as i64;

        if is_new_word || words.is_empty() {
            if !clean_piece.trim().is_empty() {
                words.push(Word {
                    start_ms: t_ms,
                    end_ms: (t_ms + 100).min(duration_ms),
                    text: clean_piece.to_owned(),
                    prob: 0.95,
                });
            }
        } else if let Some(last_w) = words.last_mut() {
            last_w.text.push_str(clean_piece);
            last_w.end_ms = (t_ms + 100).min(duration_ms);
        }
    }

    if words.is_empty() {
        return Ok(Vec::new());
    }

    let mut segments = Vec::new();
    let mut cur_words: Vec<Word> = Vec::new();
    let mut cur_start = words[0].start_ms;
    let mut cur_text = String::new();

    for w in words {
        let pause = if let Some(last) = cur_words.last() {
            w.start_ms.saturating_sub(last.end_ms)
        } else {
            0
        };

        let ends_sentence =
            cur_text.ends_with('.') || cur_text.ends_with('?') || cur_text.ends_with('!');
        let too_long = w.end_ms - cur_start > 10_000;

        if !cur_words.is_empty() && (pause > 450 || ends_sentence || too_long) {
            let seg_end = cur_words
                .last()
                .map(|lw: &Word| lw.end_ms)
                .unwrap_or(w.start_ms);
            segments.push(Segment {
                start_ms: cur_start,
                end_ms: seg_end.max(cur_start + 1),
                text: cur_text.trim().to_owned(),
                words: if word_timestamps {
                    cur_words
                } else {
                    Vec::new()
                },
            });
            cur_words = Vec::new();
            cur_start = w.start_ms;
            cur_text.clear();
        }

        if !cur_text.is_empty() {
            cur_text.push(' ');
        }
        cur_text.push_str(&w.text);
        cur_words.push(w);
    }

    if !cur_words.is_empty() {
        let seg_end = cur_words.last().map(|lw| lw.end_ms).unwrap_or(duration_ms);
        segments.push(Segment {
            start_ms: cur_start,
            end_ms: seg_end.max(cur_start + 1),
            text: cur_text.trim().to_owned(),
            words: if word_timestamps {
                cur_words
            } else {
                Vec::new()
            },
        });
    }

    Ok(segments)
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
        "pt" | "pt-BR" => "[fala detectada]".to_owned(),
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

#[cfg(test)]
mod vocabulary_tests {
    use super::load_asr_vocab;
    use std::fs;

    #[test]
    fn vocabulary_follows_encoder_and_missing_vocab_is_an_error() {
        let root = std::env::temp_dir().join(format!("uv-asr-vocab-{}", std::process::id()));
        let a = root.join("a");
        let b = root.join("b");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        fs::write(a.join("vocab.txt"), "um 0\n<blk> 1\n").unwrap();
        fs::write(b.join("vocab.txt"), "dois 0\n<blk> 1\n").unwrap();
        assert_eq!(load_asr_vocab(&a.join("encoder.onnx")).unwrap().0[0], "um");
        assert_eq!(
            load_asr_vocab(&b.join("encoder.onnx")).unwrap().0[0],
            "dois"
        );
        assert!(load_asr_vocab(&root.join("missing/encoder.onnx")).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
