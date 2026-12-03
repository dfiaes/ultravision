//! Experimental single-file ASR adapter for offline baseline evaluation.
//!
//! Reads `{clip_id,audio_path}` from stdin, decodes to mono 16 kHz float PCM using FFmpeg,
//! invokes the pinned Parakeet ONNX transcriber, and writes one JSON response to stdout. It does
//! not create a library, index media, or accept deterministic ASR execution.

use std::io::{self, Read};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use uv_core::{
    AudioSamples, CancelToken, ModelRole, SpeechSegment, TranscribeOptions, Transcriber,
    VadDetector, VadOptions,
};
use uv_ml::{
    ExecutionProviderPreference, ModelLoadPolicy, ModelManagerConfig, OrtModelManager,
    ParakeetTranscriber, SileroVadDetector,
};

use crate::cli::{AsrModel, AsrProvider, AsrTranscribeArgs, AsrVadArgs};

const SAMPLE_RATE_HZ: u32 = 16_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsrTranscribeIn {
    pub clip_id: String,
    pub audio_path: PathBuf,
}

#[derive(Debug, Serialize)]
pub struct AsrTranscribeOut {
    pub clip_id: String,
    pub hypothesis: String,
    pub provider: String,
    pub model_id: String,
}

/// Runs one experimental Parakeet transcription, requiring real ONNX sessions.
pub fn run_asr_transcribe(
    args: &AsrTranscribeArgs,
) -> Result<AsrTranscribeOut, Box<dyn std::error::Error>> {
    let request = read_request()?;
    let samples = decode_audio(&request.audio_path)?;

    let ep_preference = match args.provider {
        AsrProvider::Auto => ExecutionProviderPreference::Auto,
        AsrProvider::Cuda => ExecutionProviderPreference::Cuda,
        AsrProvider::Directml => ExecutionProviderPreference::DirectML,
        AsrProvider::Cpu => ExecutionProviderPreference::Cpu,
    };
    let config = ModelManagerConfig {
        load_policy: ModelLoadPolicy::StrictManifest,
        asr_model_id: Some(match args.model {
            AsrModel::Legacy => uv_core::model_ids::ASR_PARAKEET_V3,
            AsrModel::Ptbr => uv_core::model_ids::ASR_PARAKEET_PTBR,
        }),
        ep_preference,
        ..ModelManagerConfig::default()
    };
    let manager = if let Some(models_dir) = &args.models_dir {
        Arc::new(OrtModelManager::from_manifest_file(
            &models_dir.join("manifest.json"),
            models_dir.clone(),
            config,
        )?)
    } else {
        Arc::new(OrtModelManager::from_default_models(config))
    };
    let transcriber = ParakeetTranscriber::new(Arc::clone(&manager));
    let expected_model_id = transcriber.model_id().0;
    let manifest_model = manager
        .config()
        .manifest
        .as_ref()
        .and_then(|manifest| manifest.find(expected_model_id))
        .ok_or_else(|| {
            format!("ASR manifest must declare Parakeet model id '{expected_model_id}'")
        })?;
    if manifest_model.role != "asr" {
        return Err(format!(
            "manifest model '{expected_model_id}' has role '{}', expected 'asr'",
            manifest_model.role
        )
        .into());
    }
    {
        let _guard = manager.acquire_at(ModelRole::Asr, std::time::Instant::now())?;
        let sessions = manager.sessions_for(ModelRole::Asr);
        if sessions.len() < 3 || sessions.iter().any(|session| session.is_compact_model()) {
            return Err(
                "Parakeet real ONNX sessions unavailable; deterministic fallback refused".into(),
            );
        }
    }
    let provider = manager
        .backend_for(ModelRole::Asr)
        .filter(|provider| *provider != uv_ml::ExecutionProviderKind::DeterministicOffline)
        .ok_or("Parakeet ONNX execution provider unavailable")?
        .as_str()
        .to_owned();
    let required_provider = match args.provider {
        AsrProvider::Cuda => Some("cuda"),
        AsrProvider::Directml => Some("directml"),
        AsrProvider::Cpu => Some("cpu"),
        AsrProvider::Auto => None,
    };
    if required_provider.is_some_and(|required| provider != required) {
        return Err(format!(
            "requested ONNX provider '{}' but '{}' actually loaded",
            required_provider.unwrap_or_default(),
            provider
        )
        .into());
    }
    let transcript = transcriber.transcribe(
        &AudioSamples {
            sample_rate_hz: SAMPLE_RATE_HZ,
            samples,
        },
        &TranscribeOptions {
            language: Some("pt".to_owned()),
            word_timestamps: false,
        },
        &|_| {},
        &CancelToken::default(),
    )?;
    let hypothesis = transcript
        .segments
        .into_iter()
        .map(|segment| segment.text)
        .collect::<Vec<_>>()
        .join(" ");

    Ok(AsrTranscribeOut {
        clip_id: request.clip_id,
        hypothesis,
        provider,
        model_id: transcriber.model_id().0.to_owned(),
    })
}

fn read_request() -> Result<AsrTranscribeIn, Box<dyn std::error::Error>> {
    let mut request_json = String::new();
    io::stdin().read_to_string(&mut request_json)?;
    let request: AsrTranscribeIn = serde_json::from_str(&request_json)?;
    if request.clip_id.trim().is_empty() {
        return Err("clip_id must be a non-empty string".into());
    }
    if !request.audio_path.is_file() {
        return Err(format!("audio_path is not a file: {}", request.audio_path.display()).into());
    }

    Ok(request)
}

fn decode_audio(audio_path: &std::path::Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let ffmpeg = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(audio_path)
        .args([
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ])
        .output()?;
    if !ffmpeg.status.success() {
        return Err(format!(
            "ffmpeg could not decode audio: {}",
            String::from_utf8_lossy(&ffmpeg.stderr).trim()
        )
        .into());
    }
    let (sample_bytes, remainder) = ffmpeg.stdout.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err("ffmpeg emitted incomplete f32 PCM samples".into());
    }
    let samples: Vec<f32> = sample_bytes
        .iter()
        .map(|sample| f32::from_le_bytes(*sample))
        .collect();
    if samples.is_empty() {
        return Err("ffmpeg decoded no audio samples".into());
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err("decoded audio contains non-finite samples".into());
    }

    Ok(samples)
}

#[derive(Debug, Serialize)]
pub struct AsrVadOut {
    pub clip_id: String,
    pub model_id: String,
    pub provider: String,
    pub intervals: Vec<SpeechSegment>,
    pub options: VadOptions,
}

/// Runs real Silero VAD v5 on CPU; compact/deterministic sessions are rejected.
/// Defaults: threshold 0.5, speech 250 ms, silence 100 ms, padding 30 ms.
pub fn run_asr_vad(args: &AsrVadArgs) -> Result<AsrVadOut, Box<dyn std::error::Error>> {
    let request = read_request()?;
    let samples = decode_audio(&request.audio_path)?;
    let config = ModelManagerConfig {
        load_policy: ModelLoadPolicy::StrictManifest,
        ep_preference: ExecutionProviderPreference::Cpu,
        ..ModelManagerConfig::default()
    };
    let manager = if let Some(models_dir) = &args.models_dir {
        Arc::new(OrtModelManager::from_manifest_file(
            &models_dir.join("manifest.json"),
            models_dir.clone(),
            config,
        )?)
    } else {
        Arc::new(OrtModelManager::from_default_models(config))
    };
    let detector = SileroVadDetector::new(Arc::clone(&manager));
    let model_id = detector.model_id().0;
    let model = manager
        .config()
        .manifest
        .as_ref()
        .and_then(|m| m.find(model_id))
        .ok_or_else(|| format!("VAD manifest must declare Silero model id '{model_id}'"))?;
    if model.role != "vad" {
        return Err(format!(
            "manifest model '{model_id}' has role '{}', expected 'vad'",
            model.role
        )
        .into());
    }
    let _guard = manager.acquire_at(ModelRole::Vad, std::time::Instant::now())?;
    let sessions = manager.sessions_for(ModelRole::Vad);
    if sessions.len() != 1 || sessions.iter().any(|s| s.is_compact_model()) {
        return Err("Silero real ONNX session unavailable; deterministic fallback refused".into());
    }
    let provider = manager
        .backend_for(ModelRole::Vad)
        .ok_or("Silero ONNX execution provider unavailable")?
        .as_str();
    if provider != "cpu" {
        return Err(
            format!("requested ONNX provider 'cpu' but '{provider}' actually loaded").into(),
        );
    }
    let options = VadOptions::default();
    let intervals = detector.detect(
        &AudioSamples {
            sample_rate_hz: SAMPLE_RATE_HZ,
            samples,
        },
        &options,
    )?;
    Ok(AsrVadOut {
        clip_id: request.clip_id,
        model_id: model_id.to_owned(),
        provider: provider.to_owned(),
        intervals,
        options,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_json_contract_contains_intervals_and_effective_options() {
        let output = AsrVadOut {
            clip_id: "clip".into(),
            model_id: "vad.silero@5.0@fp32".into(),
            provider: "cpu".into(),
            intervals: vec![SpeechSegment {
                start_ms: 30,
                end_ms: 280,
                confidence: 0.75,
            }],
            options: VadOptions::default(),
        };
        let json = serde_json::to_value(output).unwrap();
        assert_eq!(json["clip_id"], "clip");
        assert_eq!(json["provider"], "cpu");
        assert_eq!(json["intervals"][0]["start_ms"], 30);
        assert_eq!(json["intervals"][0]["end_ms"], 280);
        assert_eq!(json["options"]["min_speech_ms"], 250);
        assert!(
            serde_json::from_str::<AsrTranscribeIn>(
                r#"{"clip_id":"a","audio_path":"x","extra":true}"#
            )
            .is_err()
        );
    }
}
