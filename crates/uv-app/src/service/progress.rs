//! Live indexing progress: stage, rate and ETA (F4.6).
//!
//! The rate is measured over a sliding window of real observations, never extrapolated from a
//! fixed guess: until the window spans [`MIN_RATE_SPAN`] the rate and the ETA stay `None` and the
//! UI shows "calculando…". When the counter does not move (paused/stalled run) the rate is `None`
//! too, so a frozen estimate is never published.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Widest sliding window used to measure the rate.
///
/// Long enough to smooth per-asset cost (a 4K video next to a thumbnail) and short enough to react
/// when the pipeline moves from the fast pass to the heavy stages.
pub const RATE_WINDOW: Duration = Duration::from_secs(5);

/// Shortest span accepted as a sample; below it the measurement is noise, so no rate is published.
pub const MIN_RATE_SPAN: Duration = Duration::from_secs(1);

/// Ceiling for the published ETA (24 h): a wildly low rate must not produce an absurd number.
pub const MAX_ETA_MS: u64 = 24 * 60 * 60 * 1_000;

/// Hard cap on retained samples, so a burst of ticks cannot grow the window without bound.
const MAX_SAMPLES: usize = 64;

/// Live progress of the running background job (F4.6), mirrored into `UiSnapshot::progress`.
///
/// `rate_per_sec`/`eta_ms` are `None` whenever the service cannot measure them; `active` tells the
/// UI whether a scan/reindex/watcher batch is still running.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProgressView {
    pub done: u64,
    pub total: u64,
    /// Stage/class reported by the pipeline (`Rápido: thumb`, `Pesado: caption`, `Manutenção`, …).
    #[serde(default)]
    pub stage: Option<String>,
    /// Last path/message reported by the producer.
    #[serde(default)]
    pub current: Option<String>,
    #[serde(default)]
    pub rate_per_sec: Option<f32>,
    #[serde(default)]
    pub eta_ms: Option<u64>,
    #[serde(default)]
    pub elapsed_ms: u64,
    /// Assets whose fast pass (thumb + visual embedding) already finished and are usable in the
    /// grid while the heavy AI stages continue (F4.10).
    #[serde(default)]
    pub ready_assets: u64,
    /// True while a scan, reindex or watcher batch is running.
    #[serde(default)]
    pub active: bool,
}

impl ProgressView {
    /// Builds the published view from one measurement (F4.6).
    ///
    /// Shared by the actor and its tests, so the numbers shown by the UI are exactly the ones the
    /// estimator measured.
    pub fn from_estimate(
        stage: Option<&str>,
        done: u64,
        total: u64,
        current: Option<String>,
        estimate: ProgressEstimate,
    ) -> Self {
        Self {
            done,
            total,
            stage: stage.map(str::to_owned),
            current,
            rate_per_sec: estimate.rate_per_sec,
            eta_ms: estimate.eta_ms,
            elapsed_ms: estimate.elapsed_ms,
            ready_assets: 0,
            active: done < total,
        }
    }

    /// Marks the run as finished: rate/ETA are dropped and `active` is cleared, so the UI never
    /// shows a frozen estimate after `ScanCompleted`.
    pub fn finished(mut self) -> Self {
        self.rate_per_sec = None;
        self.eta_ms = None;
        self.active = false;
        self
    }

    /// "etapa · N/M · X arq/s · ETA mm:ss · decorrido mm:ss" for the sidebar.
    ///
    /// Rate and ETA are rendered as "calculando…" while they are unknown; no placeholder number is
    /// ever shown.
    pub fn summary_line(&self) -> String {
        let stage = self.stage.as_deref().unwrap_or("Indexando");
        let rate = match self.rate_per_sec {
            Some(rate) if rate > 0.0 => format!("{rate:.1} arq/s"),
            _ => "calculando…".to_owned(),
        };
        let eta = match self.eta_ms {
            Some(ms) => format_clock(ms),
            None => "calculando…".to_owned(),
        };
        format!(
            "{stage} · {}/{} · {} prontas · {rate} · ETA {eta} · decorrido {}",
            self.done,
            self.total,
            self.ready_assets,
            format_clock(self.elapsed_ms)
        )
    }
}

/// Progress of the heavy enrichment stages after the fast pass (F5.19).
///
/// The fast pass makes an asset visible; caption/tag/OCR/faces/ASR keep running in the background.
/// This view reports how many assets already finished every heavy stage, so the UI can show real
/// progress instead of looking idle.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HeavyProgressView {
    pub total_assets: u64,
    pub done_assets: u64,
    pub queued_jobs: u64,
    pub running_jobs: u64,
    pub failed_jobs: u64,
    #[serde(default)]
    pub active: bool,
}

impl HeavyProgressView {
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "Indexação pesada: {}/{} completas · {} na fila · {} em andamento{}",
            self.done_assets,
            self.total_assets,
            self.queued_jobs,
            self.running_jobs,
            if self.failed_jobs > 0 {
                format!(" · {} com falha", self.failed_jobs)
            } else {
                String::new()
            }
        )
    }
}

/// Formats milliseconds as `mm:ss` (or `h:mm:ss` past one hour).
pub fn format_clock(ms: u64) -> String {
    let total_secs = ms / 1_000;
    let hours = total_secs / 3_600;
    let minutes = (total_secs % 3_600) / 60;
    let seconds = total_secs % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes:02}:{seconds:02}")
    }
}

/// One `(instant, done)` observation of the progress counter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgressSample {
    pub at: Instant,
    pub done: u64,
}

/// Average rate (items per second) between the first and the last sample of the window.
///
/// `None` when there are fewer than two samples, when the window is shorter than
/// [`MIN_RATE_SPAN`], when the counter did not advance, or when the result is not finite/positive.
pub fn rate_per_sec(samples: &[ProgressSample]) -> Option<f32> {
    let first = samples.first()?;
    let last = samples.last()?;
    let span = last.at.saturating_duration_since(first.at);
    if span < MIN_RATE_SPAN {
        return None;
    }
    let advanced = last.done.saturating_sub(first.done);
    if advanced == 0 {
        return None;
    }
    let rate = advanced as f64 / span.as_secs_f64();
    if !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    Some(rate as f32)
}

/// Remaining time at `rate`, clamped to [`MAX_ETA_MS`].
///
/// `None` when the total is unknown/zero, when the run already finished, or when the rate is not
/// usable — the UI shows "calculando…" instead.
pub fn eta_ms(total: u64, done: u64, rate: Option<f32>) -> Option<u64> {
    let rate = rate?;
    if total == 0 || !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    let remaining = total.saturating_sub(done);
    if remaining == 0 {
        return None;
    }
    let ms = (remaining as f64 / f64::from(rate) * 1_000.0).round();
    if !ms.is_finite() || ms < 0.0 {
        return None;
    }
    let max = MAX_ETA_MS as f64;
    Some(ms.min(max) as u64)
}

/// Rate/ETA of one observation, as published by `AppEvent::ScanProgress`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProgressEstimate {
    pub rate_per_sec: Option<f32>,
    pub eta_ms: Option<u64>,
    pub elapsed_ms: u64,
}

/// Sliding-window estimator owned by the service actor (F4.6).
///
/// The actor only forwards ticks; every measurement happens here, with the `Instant` of the tick,
/// so the rate/ETA are deterministic and testable without sleeping.
#[derive(Debug, Default)]
pub struct ScanProgressTracker {
    samples: VecDeque<ProgressSample>,
    started_at: Option<Instant>,
}

impl ScanProgressTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a new run at `now`: drops every previous sample and restarts the elapsed clock.
    ///
    /// Called when a scan/reindex starts or the library changes, so the previous run's rate/ETA
    /// can never leak into the new one.
    pub fn begin(&mut self, now: Instant) {
        self.samples.clear();
        self.started_at = Some(now);
    }

    /// Stops tracking: rate/ETA are dropped and the next `observe` starts a fresh run.
    pub fn finish(&mut self) {
        self.samples.clear();
        self.started_at = None;
    }

    /// Whether a run is currently tracked.
    pub fn is_tracking(&self) -> bool {
        self.started_at.is_some()
    }

    /// Records one observation and returns the measured rate/ETA/elapsed.
    ///
    /// A counter that goes backwards means a new run started without an explicit `begin` (e.g. the
    /// resume path); the window is dropped instead of producing a negative rate.
    pub fn observe(&mut self, now: Instant, done: u64, total: u64) -> ProgressEstimate {
        let started = *self.started_at.get_or_insert(now);
        let restarted = self.samples.back().is_some_and(|last| done < last.done);
        if restarted {
            self.samples.clear();
        }
        self.samples.push_back(ProgressSample { at: now, done });
        // Keep the window at most `RATE_WINDOW` wide: drop the oldest sample while the second one
        // already sits outside the window (two samples are always kept).
        while self.samples.len() > 2 {
            let second = self.samples[1];
            if now.saturating_duration_since(second.at) >= RATE_WINDOW {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        while self.samples.len() > MAX_SAMPLES {
            self.samples.pop_front();
        }
        let samples: Vec<ProgressSample> = self.samples.iter().copied().collect();
        let rate = rate_per_sec(&samples);
        ProgressEstimate {
            rate_per_sec: rate,
            eta_ms: eta_ms(total, done, rate),
            elapsed_ms: u64::try_from(now.saturating_duration_since(started).as_millis())
                .unwrap_or(u64::MAX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(entries: &[(u64, u64)]) -> Vec<ProgressSample> {
        let base = Instant::now();
        entries
            .iter()
            .map(|(ms, done)| ProgressSample {
                at: base + Duration::from_millis(*ms),
                done: *done,
            })
            .collect()
    }

    #[test]
    fn rate_needs_a_window_and_movement() {
        // One sample is not a measurement.
        assert_eq!(rate_per_sec(&samples(&[(0, 10)])), None);
        assert_eq!(rate_per_sec(&[]), None);
        // Shorter than MIN_RATE_SPAN: noise.
        assert_eq!(rate_per_sec(&samples(&[(0, 0), (500, 40)])), None);
        // A stalled counter has no rate (and therefore no ETA).
        assert_eq!(
            rate_per_sec(&samples(&[(0, 7), (1_000, 7), (2_000, 7)])),
            None
        );
    }

    #[test]
    fn rate_is_stable_for_stable_progress() {
        let window = samples(&[(0, 0), (1_000, 10), (2_000, 20), (3_000, 30)]);
        let rate = rate_per_sec(&window).expect("a 3 s window is a valid sample");
        assert!((rate - 10.0).abs() < 0.01, "rate = {rate}");
        // Same measurement from any two points of the window.
        let tail = &window[1..];
        let tail_rate = rate_per_sec(tail).expect("tail window");
        assert!((tail_rate - 10.0).abs() < 0.01, "tail rate = {tail_rate}");
    }

    #[test]
    fn rate_grows_when_progress_accelerates() {
        let slow = samples(&[(0, 0), (1_000, 5), (2_000, 10)]);
        let fast = samples(&[(0, 0), (1_000, 5), (2_000, 25)]);
        let slow_rate = rate_per_sec(&slow).expect("slow window");
        let fast_rate = rate_per_sec(&fast).expect("fast window");
        assert!(fast_rate > slow_rate, "{fast_rate} <= {slow_rate}");
        assert!((fast_rate - 12.5).abs() < 0.01, "rate = {fast_rate}");
    }

    #[test]
    fn eta_is_none_without_a_usable_rate_or_total() {
        assert_eq!(eta_ms(100, 10, None), None);
        assert_eq!(eta_ms(100, 10, Some(0.0)), None);
        assert_eq!(eta_ms(100, 10, Some(f32::NAN)), None);
        // Unknown total: the producer could not count the work.
        assert_eq!(eta_ms(0, 0, Some(10.0)), None);
        // Already finished: no remaining time, so no frozen ETA.
        assert_eq!(eta_ms(100, 100, Some(10.0)), None);
    }

    #[test]
    fn eta_is_remaining_items_over_rate_and_is_clamped() {
        // 90 items left at 10/s = 9 s.
        assert_eq!(eta_ms(100, 10, Some(10.0)), Some(9_000));
        // Absurdly low rate: clamped to the 24 h ceiling instead of overflowing.
        assert_eq!(eta_ms(1_000_000, 0, Some(0.001)), Some(MAX_ETA_MS));
        // A rate high enough to finish sub-millisecond still yields a finite value.
        assert_eq!(eta_ms(100, 0, Some(1_000_000.0)), Some(0));
    }

    #[test]
    fn tracker_reports_rate_and_eta_then_drops_them_on_finish() {
        let base = Instant::now();
        let mut tracker = ScanProgressTracker::new();
        tracker.begin(base);
        assert!(tracker.is_tracking());

        // First tick: window too short, nothing measured.
        let first = tracker.observe(base, 0, 100);
        assert_eq!(first.rate_per_sec, None);
        assert_eq!(first.eta_ms, None);
        assert_eq!(first.elapsed_ms, 0);

        let second = tracker.observe(base + Duration::from_secs(2), 20, 100);
        let rate = second.rate_per_sec.expect("2 s of real samples");
        assert!((rate - 10.0).abs() < 0.01, "rate = {rate}");
        assert_eq!(second.eta_ms, Some(8_000));
        assert_eq!(second.elapsed_ms, 2_000);

        // The window slides: an old sample leaves, the rate reflects the newest work.
        let third = tracker.observe(base + Duration::from_secs(7), 70, 100);
        assert!(third.rate_per_sec.is_some());
        assert!(third.eta_ms.is_some_and(|ms| ms > 0));

        // Completed run: no rate/ETA left behind.
        let done = tracker.observe(base + Duration::from_secs(8), 100, 100);
        assert_eq!(done.eta_ms, None);
        tracker.finish();
        assert!(!tracker.is_tracking());
        assert_eq!(
            tracker
                .observe(base + Duration::from_secs(9), 100, 100)
                .rate_per_sec,
            None
        );
    }

    #[test]
    fn tracker_restarts_when_the_counter_goes_backwards() {
        let base = Instant::now();
        let mut tracker = ScanProgressTracker::new();
        tracker.begin(base);
        tracker.observe(base, 0, 50);
        let mid = tracker.observe(base + Duration::from_secs(2), 30, 50);
        assert!(mid.rate_per_sec.is_some());

        // A new run (counter reset) must not reuse the previous window.
        let restarted = tracker.observe(base + Duration::from_secs(3), 0, 80);
        assert_eq!(restarted.rate_per_sec, None);
        assert_eq!(restarted.eta_ms, None);
    }

    #[test]
    fn summary_line_never_invents_numbers() {
        let view = ProgressView {
            done: 3,
            total: 10,
            stage: Some("Rápido: thumb".to_owned()),
            elapsed_ms: 65_000,
            ..ProgressView::default()
        };
        let line = view.summary_line();
        assert!(line.contains("Rápido: thumb"), "{line}");
        assert!(line.contains("3/10"), "{line}");
        assert!(line.contains("calculando…"), "{line}");
        assert!(line.contains("decorrido 01:05"), "{line}");

        let measured = ProgressView {
            rate_per_sec: Some(12.34),
            eta_ms: Some(83_000),
            ..view
        };
        let line = measured.summary_line();
        assert!(line.contains("12.3 arq/s"), "{line}");
        assert!(line.contains("ETA 01:23"), "{line}");
    }

    #[test]
    fn summary_line_survives_an_empty_run() {
        // total == 0 (unknown) must not panic nor divide by zero.
        let line = ProgressView::default().summary_line();
        assert!(line.contains("0/0"), "{line}");
        assert!(line.contains("calculando…"), "{line}");
    }

    #[test]
    fn clock_formats_minutes_and_hours() {
        assert_eq!(format_clock(0), "00:00");
        assert_eq!(format_clock(59_999), "00:59");
        assert_eq!(format_clock(3_600_000), "1:00:00");
        assert_eq!(format_clock(7_445_000), "2:04:05");
    }

    #[test]
    fn heavy_progress_summary_reports_done_queue_and_running() {
        let view = HeavyProgressView {
            total_assets: 100,
            done_assets: 42,
            queued_jobs: 50,
            running_jobs: 1,
            failed_jobs: 0,
            active: true,
        };
        let line = view.summary_line();
        assert!(line.contains("42/100"), "{line}");
        assert!(line.contains("50 na fila"), "{line}");
        assert!(line.contains("1 em andamento"), "{line}");
        assert!(!line.contains("com falha"), "{line}");

        let with_failure = HeavyProgressView {
            failed_jobs: 3,
            ..view
        };
        assert!(with_failure.summary_line().contains("3 com falha"));
    }
}
