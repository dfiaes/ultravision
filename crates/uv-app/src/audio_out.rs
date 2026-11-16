//! Real audio output for the video player (F5.11, D21) backed by `cpal`, plus a deterministic
//! null sink used by tests/CI and by the player when the machine has no audio device.
//!
//! # Device negotiation
//!
//! [`CpalAudioSink::open`] asks the default output device for its supported configurations and
//! scores them in this order (best first):
//!
//! 1. sample format: `f32` > `i16` > `u16` (formats the sink can convert to);
//! 2. channels: stereo > mono > any other count (mono sources are duplicated);
//! 3. sample rate: 48 kHz > 44.1 kHz > 32 kHz > 16 kHz > device default.
//!
//! The chosen format is documented by [`CpalAudioSink::format`]. Source audio is mono `f32` at
//! 16 kHz (see `uv_media`); the sink resamples it linearly to the device rate, duplicates it to
//! every output channel and applies the volume in the audio callback.
//!
//! # No device
//!
//! [`open_audio_sink`] never panics: when CPAL cannot open a device/stream it logs a warning and
//! returns a [`NullAudioSink`], so playback continues silently (video + transcript still work).
//! The null sink keeps a virtual clock that tests advance explicitly with
//! [`AudioSink::advance_clock`], which makes A/V drift correction deterministic without hardware.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use uv_core::TsMs;

/// Maximum audio queued ahead of the playhead, in milliseconds (bounded latency).
const MAX_QUEUED_MS: u64 = 2_000;

/// Sample layouts the sink can convert from `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleFormatKind {
    F32,
    I16,
    U16,
}

impl SampleFormatKind {
    const fn rank(self) -> u8 {
        match self {
            Self::F32 => 3,
            Self::I16 => 2,
            Self::U16 => 1,
        }
    }
}

/// One candidate output configuration reported by a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFormat {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub sample_format: SampleFormatKind,
}

/// Picks the best configuration from the candidates reported by a device.
///
/// The ranking is format first, then channel count, then sample rate, so a stereo `f32` device is
/// always preferred over a mono `i16` one even when the latter has a nicer rate. Returns `None`
/// when the list is empty (the caller then falls back to [`NullAudioSink`]).
#[must_use]
pub fn negotiate_format(candidates: &[DeviceFormat]) -> Option<DeviceFormat> {
    candidates.iter().copied().max_by_key(|format| {
        let channels = match format.channels {
            2 => 3,
            1 => 2,
            _ => 1,
        };
        let rate = match format.sample_rate_hz {
            48_000 => 4,
            44_100 => 3,
            32_000 => 2,
            16_000 => 1,
            _ => 0,
        };
        (format.sample_format.rank(), channels, rate)
    })
}

/// Errors raised while opening the CPAL backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioOutError {
    /// The host reports no default output device.
    NoDevice,
    /// The device exposes no configuration this sink can convert to.
    UnsupportedFormat,
    /// The device or stream rejected the negotiated configuration.
    Stream(String),
}

impl fmt::Display for AudioOutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice => write!(f, "no default audio output device"),
            Self::UnsupportedFormat => write!(f, "audio device exposes no supported sample format"),
            Self::Stream(message) => write!(f, "audio stream error: {message}"),
        }
    }
}

impl std::error::Error for AudioOutError {}

/// Platform audio output consumed by the video player.
///
/// `position_ms` is the clock of already-played audio since the last [`AudioSink::flush`]. The
/// player adds its own seek base to obtain the media timeline. Implementations must never panic:
/// a broken device degrades to silence, not to a crash.
pub trait AudioSink {
    /// Queues interleaved `f32` samples (`channels` interleaved) for playback.
    fn play(&mut self, samples: &[f32], sample_rate_hz: u32, channels: u16);
    /// Stops consuming the queue without discarding it.
    fn pause(&mut self);
    /// Resumes consumption after [`AudioSink::pause`].
    fn resume(&mut self);
    /// Sets the output gain in `0.0..=1.0` (values outside are clamped).
    fn set_volume(&mut self, volume: f32);
    /// Current gain, after clamping.
    fn volume(&self) -> f32;
    /// Discards queued audio and resets [`AudioSink::position_ms`] to zero (seek).
    fn flush(&mut self);
    /// Milliseconds of audio played since the last flush.
    fn position_ms(&self) -> TsMs;
    /// Advances a virtual clock by `dt_ms`; hardware-backed sinks ignore this because their clock
    /// comes from the device callback.
    fn advance_clock(&mut self, _dt_ms: TsMs) {}
    /// Short backend identifier (`"cpal"` or `"null"`).
    fn backend_name(&self) -> &'static str;
}

impl dyn AudioSink {
    /// Opens the best available backend, falling back to [`NullAudioSink`] when no device exists.
    #[must_use]
    pub fn open() -> Box<dyn AudioSink> {
        open_audio_sink()
    }
}

/// Opens CPAL output, or a silent [`NullAudioSink`] with a warning when no device is available.
#[must_use]
pub fn open_audio_sink() -> Box<dyn AudioSink> {
    match CpalAudioSink::open() {
        Ok(sink) => Box::new(sink),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "audio output unavailable; continuing without sound (null audio sink)"
            );
            Box::new(NullAudioSink::new())
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Null sink (tests / CI / machines without a device)
// ---------------------------------------------------------------------------------------------

/// Silent [`AudioSink`] with a deterministic virtual clock.
///
/// The clock only moves when [`AudioSink::advance_clock`] is called while playing, so tests can
/// assert exact positions. It also tracks how much audio is still queued so tests can check that
/// [`AudioSink::flush`] dropped stale samples after a seek.
#[derive(Debug)]
pub struct NullAudioSink {
    playing: bool,
    volume: f32,
    position_ms: TsMs,
    queued_frames: usize,
    sample_rate_hz: u32,
    channels: u16,
}

impl Default for NullAudioSink {
    fn default() -> Self {
        Self::new()
    }
}

impl NullAudioSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            playing: false,
            volume: 1.0,
            position_ms: 0,
            queued_frames: 0,
            sample_rate_hz: 0,
            channels: 1,
        }
    }

    /// Audio still queued, in milliseconds (0 after [`AudioSink::flush`]).
    #[must_use]
    pub fn queued_ms(&self) -> TsMs {
        if self.sample_rate_hz == 0 {
            return 0;
        }
        ((self.queued_frames as u128 * 1000) / u128::from(self.sample_rate_hz)) as TsMs
    }
}

impl AudioSink for NullAudioSink {
    fn play(&mut self, samples: &[f32], sample_rate_hz: u32, channels: u16) {
        if samples.is_empty() || sample_rate_hz == 0 {
            return;
        }
        self.sample_rate_hz = sample_rate_hz;
        self.channels = channels.max(1);
        self.queued_frames = self
            .queued_frames
            .saturating_add(samples.len() / usize::from(self.channels));
    }

    fn pause(&mut self) {
        self.playing = false;
    }

    fn resume(&mut self) {
        self.playing = true;
    }

    fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
    }

    fn volume(&self) -> f32 {
        self.volume
    }

    fn flush(&mut self) {
        self.queued_frames = 0;
        self.position_ms = 0;
    }

    fn position_ms(&self) -> TsMs {
        self.position_ms
    }

    fn advance_clock(&mut self, dt_ms: TsMs) {
        if !self.playing {
            return;
        }
        let dt_ms = dt_ms.max(0);
        self.position_ms = self.position_ms.saturating_add(dt_ms);
        if self.sample_rate_hz > 0 {
            let consumed = ((dt_ms as u128 * u128::from(self.sample_rate_hz)) / 1000) as usize;
            self.queued_frames = self.queued_frames.saturating_sub(consumed);
        }
    }

    fn backend_name(&self) -> &'static str {
        "null"
    }
}

// ---------------------------------------------------------------------------------------------
// CPAL sink
// ---------------------------------------------------------------------------------------------

/// Shared state between the producer (`play`) and the CPAL audio callback.
struct Shared {
    queue: Mutex<VecDeque<f32>>,
    playing: AtomicBool,
    volume_bits: AtomicU32,
    frames_played: AtomicU64,
    device_rate_hz: u32,
    max_queued_samples: usize,
}

impl Shared {
    fn new(device_rate_hz: u32) -> Self {
        let max_queued_samples =
            ((u128::from(device_rate_hz) * u128::from(MAX_QUEUED_MS)) / 1000) as usize;
        Self {
            queue: Mutex::new(VecDeque::new()),
            playing: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0f32.to_bits()),
            frames_played: AtomicU64::new(0),
            device_rate_hz,
            max_queued_samples: max_queued_samples.max(1),
        }
    }

    fn lock_queue(&self) -> std::sync::MutexGuard<'_, VecDeque<f32>> {
        self.queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Linear resampler from a mono source rate to the device rate, preserving phase across calls.
#[derive(Debug, Clone)]
struct LinearResampler {
    ratio: f64,
    pos: f64,
    prev: f32,
    started: bool,
}

impl LinearResampler {
    fn new(source_rate_hz: u32, device_rate_hz: u32) -> Self {
        let ratio = if device_rate_hz == 0 {
            1.0
        } else {
            f64::from(source_rate_hz) / f64::from(device_rate_hz)
        };
        Self {
            ratio,
            pos: 0.0,
            prev: 0.0,
            started: false,
        }
    }

    fn reset(&mut self) {
        self.pos = 0.0;
        self.prev = 0.0;
        self.started = false;
    }

    fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if !self.started {
            self.prev = input[0];
            self.started = true;
        }
        while self.pos < input.len() as f64 {
            let index = self.pos.floor();
            let frac = (self.pos - index) as f32;
            let a = if index < 0.0 {
                self.prev
            } else {
                input[index as usize]
            };
            let b = input
                .get((index + 1.0) as usize)
                .copied()
                .unwrap_or_else(|| input[input.len() - 1]);
            out.push(a + (b - a) * frac);
            self.pos += self.ratio;
        }
        self.pos -= input.len() as f64;
        self.prev = input[input.len() - 1];
    }
}

/// Conversion from the sink's internal `f32` samples to the device sample type.
trait FromF32Sample: Copy {
    fn from_f32(sample: f32) -> Self;
}

impl FromF32Sample for f32 {
    fn from_f32(sample: f32) -> Self {
        sample
    }
}

impl FromF32Sample for i16 {
    fn from_f32(sample: f32) -> Self {
        (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16
    }
}

impl FromF32Sample for u16 {
    fn from_f32(sample: f32) -> Self {
        ((sample.clamp(-1.0, 1.0) * 0.5 + 0.5) * f32::from(u16::MAX)) as u16
    }
}

/// Real audio output backed by the platform default device through CPAL.
pub struct CpalAudioSink {
    shared: Arc<Shared>,
    _stream: cpal::Stream,
    format: DeviceFormat,
    resampler: LinearResampler,
    source_rate_hz: u32,
    volume: f32,
}

impl CpalAudioSink {
    /// Opens the default output device and a stream with the negotiated format.
    ///
    /// # Errors
    ///
    /// Returns [`AudioOutError`] when there is no device, no convertible format, or the device
    /// refuses the stream. Callers should fall back to [`NullAudioSink`] instead of panicking.
    pub fn open() -> Result<Self, AudioOutError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioOutError::NoDevice)?;
        let device_name = device
            .description()
            .map(|description| description.name().to_owned())
            .unwrap_or_else(|_| "default".to_owned());

        let supported = device
            .supported_output_configs()
            .map_err(|err| AudioOutError::Stream(err.to_string()))?
            .collect::<Vec<_>>();

        // Build candidates for every rate we prefer inside each supported range; a range without
        // any preferred rate still contributes its minimum and maximum so odd devices work.
        const PREFERRED_RATES: [u32; 4] = [48_000, 44_100, 32_000, 16_000];
        let mut candidates: Vec<(DeviceFormat, cpal::SupportedStreamConfigRange)> = Vec::new();
        for range in supported {
            let Some(sample_format) = map_sample_format(range.sample_format()) else {
                continue;
            };
            let min = range.min_sample_rate();
            let max = range.max_sample_rate();
            let mut rates: Vec<u32> = PREFERRED_RATES
                .iter()
                .copied()
                .filter(|rate| (min..=max).contains(rate))
                .collect();
            if rates.is_empty() {
                rates = vec![min, max];
            }
            for rate in rates {
                candidates.push((
                    DeviceFormat {
                        sample_rate_hz: rate,
                        channels: range.channels(),
                        sample_format,
                    },
                    range,
                ));
            }
        }

        // The device default is a strong hint; include it so a 48 kHz stereo f32 default wins.
        if let Ok(default) = device.default_output_config()
            && let Some(sample_format) = map_sample_format(default.sample_format())
        {
            candidates.push((
                DeviceFormat {
                    sample_rate_hz: default.sample_rate(),
                    channels: default.channels(),
                    sample_format,
                },
                cpal::SupportedStreamConfigRange::new(
                    default.channels(),
                    default.sample_rate(),
                    default.sample_rate(),
                    *default.buffer_size(),
                    default.sample_format(),
                ),
            ));
        }

        let formats: Vec<DeviceFormat> = candidates.iter().map(|(format, _)| *format).collect();
        let selected = negotiate_format(&formats).ok_or(AudioOutError::UnsupportedFormat)?;
        let (_, range) = candidates
            .iter()
            .find(|(format, _)| *format == selected)
            .ok_or(AudioOutError::UnsupportedFormat)?;
        let stream_config = range
            .try_with_sample_rate(selected.sample_rate_hz)
            .ok_or(AudioOutError::UnsupportedFormat)?
            .config();

        let shared = Arc::new(Shared::new(selected.sample_rate_hz));
        let stream = match selected.sample_format {
            SampleFormatKind::F32 => build_stream::<f32>(&device, stream_config, &shared),
            SampleFormatKind::I16 => build_stream::<i16>(&device, stream_config, &shared),
            SampleFormatKind::U16 => build_stream::<u16>(&device, stream_config, &shared),
        }?;
        stream
            .play()
            .map_err(|err| AudioOutError::Stream(err.to_string()))?;

        tracing::info!(
            device = %device_name,
            sample_rate_hz = selected.sample_rate_hz,
            channels = selected.channels,
            sample_format = ?selected.sample_format,
            "opened cpal audio output"
        );

        Ok(Self {
            shared,
            _stream: stream,
            format: selected,
            resampler: LinearResampler::new(48_000, selected.sample_rate_hz),
            source_rate_hz: 48_000,
            volume: 1.0,
        })
    }

    /// Negotiated device format (sample rate, channels, sample type).
    #[must_use]
    pub fn format(&self) -> DeviceFormat {
        self.format
    }
}

fn map_sample_format(format: cpal::SampleFormat) -> Option<SampleFormatKind> {
    match format {
        cpal::SampleFormat::F32 => Some(SampleFormatKind::F32),
        cpal::SampleFormat::I16 => Some(SampleFormatKind::I16),
        cpal::SampleFormat::U16 => Some(SampleFormatKind::U16),
        _ => None,
    }
}

fn build_stream<T: cpal::SizedSample + FromF32Sample>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    shared: &Arc<Shared>,
) -> Result<cpal::Stream, AudioOutError> {
    let channels = usize::from(config.channels).max(1);
    let callback_shared = Arc::clone(shared);
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
                fill_output(data, channels, &callback_shared);
            },
            |err| tracing::warn!(error = %err, "cpal output stream error"),
            None,
        )
        .map_err(|err| AudioOutError::Stream(err.to_string()))
}

/// Audio-thread callback: drains the queue, applies volume, and advances the played-frame clock.
fn fill_output<T: FromF32Sample>(data: &mut [T], channels: usize, shared: &Shared) {
    let playing = shared.playing.load(Ordering::Relaxed);
    let volume = f32::from_bits(shared.volume_bits.load(Ordering::Relaxed));
    let mut queue = shared.lock_queue();
    for frame in data.chunks_mut(channels) {
        let sample = if playing {
            queue.pop_front().unwrap_or(0.0) * volume
        } else {
            0.0
        };
        let converted = T::from_f32(sample);
        for slot in frame {
            *slot = converted;
        }
        if playing {
            shared.frames_played.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl AudioSink for CpalAudioSink {
    fn play(&mut self, samples: &[f32], sample_rate_hz: u32, channels: u16) {
        if samples.is_empty() || sample_rate_hz == 0 {
            return;
        }
        if sample_rate_hz != self.source_rate_hz {
            self.source_rate_hz = sample_rate_hz;
            self.resampler = LinearResampler::new(sample_rate_hz, self.format.sample_rate_hz);
        }

        // Downmix to mono (the decoder already delivers mono; this keeps the contract honest).
        let mono: Vec<f32> = if channels <= 1 {
            samples.to_vec()
        } else {
            let channels = usize::from(channels);
            samples
                .chunks(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32)
                .collect()
        };

        let mut converted = Vec::with_capacity(
            ((mono.len() as u128 * u128::from(self.format.sample_rate_hz))
                / u128::from(sample_rate_hz.max(1))) as usize
                + 2,
        );
        self.resampler.process(&mono, &mut converted);

        let mut queue = self.shared.lock_queue();
        queue.extend(converted);
        let overflow = queue.len().saturating_sub(self.shared.max_queued_samples);
        if overflow > 0 {
            queue.drain(..overflow);
        }
    }

    fn pause(&mut self) {
        self.shared.playing.store(false, Ordering::Relaxed);
    }

    fn resume(&mut self) {
        self.shared.playing.store(true, Ordering::Relaxed);
    }

    fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        self.shared
            .volume_bits
            .store(self.volume.to_bits(), Ordering::Relaxed);
    }

    fn volume(&self) -> f32 {
        self.volume
    }

    fn flush(&mut self) {
        self.shared.lock_queue().clear();
        self.shared.frames_played.store(0, Ordering::Relaxed);
        self.resampler.reset();
    }

    fn position_ms(&self) -> TsMs {
        let frames = self.shared.frames_played.load(Ordering::Relaxed);
        let rate = u128::from(self.shared.device_rate_hz.max(1));
        ((u128::from(frames) * 1000) / rate) as TsMs
    }

    fn backend_name(&self) -> &'static str {
        "cpal"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_format(rate: u32, channels: u16) -> DeviceFormat {
        DeviceFormat {
            sample_rate_hz: rate,
            channels,
            sample_format: SampleFormatKind::F32,
        }
    }

    #[test]
    fn null_sink_clock_pause_resume_flush_and_volume() {
        let mut sink = NullAudioSink::new();
        assert_eq!(sink.position_ms(), 0);
        assert_eq!(sink.volume(), 1.0);

        sink.set_volume(0.4);
        assert!((sink.volume() - 0.4).abs() < f32::EPSILON);
        sink.set_volume(3.0);
        assert!((sink.volume() - 1.0).abs() < f32::EPSILON);

        // Samples are only queued; the clock does not move until playback advances.
        sink.play(&[0.0; 1_600], 16_000, 1);
        assert_eq!(sink.queued_ms(), 100);
        assert_eq!(sink.position_ms(), 0);

        sink.resume();
        sink.advance_clock(40);
        assert_eq!(sink.position_ms(), 40);
        assert_eq!(sink.queued_ms(), 60);

        sink.pause();
        sink.advance_clock(1_000);
        assert_eq!(sink.position_ms(), 40);

        sink.resume();
        sink.advance_clock(10);
        assert_eq!(sink.position_ms(), 50);

        sink.play(&[0.0; 800], 16_000, 1);
        assert_eq!(sink.queued_ms(), 100);
        sink.flush();
        assert_eq!(sink.position_ms(), 0);
        assert_eq!(sink.queued_ms(), 0);
        assert_eq!(sink.backend_name(), "null");
    }

    #[test]
    fn null_sink_ignores_empty_or_invalid_audio() {
        let mut sink = NullAudioSink::new();
        sink.play(&[], 16_000, 1);
        sink.play(&[0.0; 4], 0, 1);
        assert_eq!(sink.queued_ms(), 0);
        assert_eq!(sink.position_ms(), 0);
    }

    #[test]
    fn format_negotiation_prefers_f32_stereo_48k() {
        let candidates = [
            DeviceFormat {
                sample_rate_hz: 48_000,
                channels: 2,
                sample_format: SampleFormatKind::U16,
            },
            f32_format(44_100, 2),
            DeviceFormat {
                sample_rate_hz: 48_000,
                channels: 1,
                sample_format: SampleFormatKind::I16,
            },
            f32_format(48_000, 2),
        ];
        assert_eq!(negotiate_format(&candidates), Some(f32_format(48_000, 2)));
    }

    #[test]
    fn format_negotiation_falls_back_to_i16_then_u16() {
        let candidates = [
            DeviceFormat {
                sample_rate_hz: 48_000,
                channels: 2,
                sample_format: SampleFormatKind::U16,
            },
            DeviceFormat {
                sample_rate_hz: 44_100,
                channels: 2,
                sample_format: SampleFormatKind::I16,
            },
        ];
        assert_eq!(
            negotiate_format(&candidates),
            Some(DeviceFormat {
                sample_rate_hz: 44_100,
                channels: 2,
                sample_format: SampleFormatKind::I16,
            })
        );
        assert_eq!(negotiate_format(&[]), None);
    }

    #[test]
    fn resampler_16k_to_48k_triples_the_frame_count() {
        let mut resampler = LinearResampler::new(16_000, 48_000);
        let mut out = Vec::new();
        let input: Vec<f32> = (0..160).map(|i| (i as f32) / 160.0).collect();
        resampler.process(&input, &mut out);
        // One 10 ms block at 16 kHz becomes ~30 ms at 48 kHz (allow one sample of phase slack).
        assert!((out.len() as i64 - 480).abs() <= 2, "len = {}", out.len());
        assert!((out[0] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn cpal_open_only_when_a_device_exists_and_never_panics() {
        let host = cpal::default_host();
        if host.default_output_device().is_none() {
            // Headless CI: opening must fail cleanly instead of panicking.
            assert!(CpalAudioSink::open().is_err());
        }
        // With a device we intentionally do not open hardware in unit tests; the fallback path
        // is covered by `open_audio_sink`, which is exercised by the player tests.
    }

    #[test]
    fn open_audio_sink_always_returns_a_usable_backend() {
        let mut sink = open_audio_sink();
        assert!(matches!(sink.backend_name(), "cpal" | "null"));
        sink.resume();
        sink.play(&[0.0; 16], 16_000, 1);
        sink.pause();
        sink.flush();
        assert_eq!(sink.position_ms(), 0);
    }
}
