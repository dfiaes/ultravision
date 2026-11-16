//! UltraVision desktop application engine (`uv-app`).
//!
//! UI views strictly communicate with core crates through `AppService` (`flume` channels).
//! SQLite access (`uv-db`/`rusqlite`) is confined to `service/**` (ADR-0003); no UI module imports
//! it or writes SQL.

pub mod audio_out;
pub mod grid;
pub mod player;
pub mod review;
pub mod service;
pub mod shell_input;
pub mod theme;
pub mod ui;

use serde::{Deserialize, Serialize};
use uv_core::UvError;

use crate::grid::{GridSpikeReport, run_spike_grid_50k};
use crate::player::{VideoSpikeReport, run_spike_video_4k};
use crate::shell_input::{ShellSpikeReport, run_spike_shell_ptbr};

/// Aggregated Milestone 0 UI spike report (Spikes 8.1, 8.2, 8.3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullSpikeReport {
    pub grid_50k: GridSpikeReport,
    pub video_4k: VideoSpikeReport,
    pub shell_ptbr: ShellSpikeReport,
    pub all_passed: bool,
}

/// Runs Spikes 8.1 (50k grid), 8.2 (4K video seek/playback), and 8.3 (IME PT-BR/Shell/High-DPI).
pub fn run_all_spikes() -> Result<FullSpikeReport, UvError> {
    let grid_50k = run_spike_grid_50k(50_000);
    let video_4k = run_spike_video_4k()?;
    let shell_ptbr = run_spike_shell_ptbr();
    let all_passed = grid_50k.passed && video_4k.passed && shell_ptbr.passed;
    Ok(FullSpikeReport {
        grid_50k,
        video_4k,
        shell_ptbr,
        all_passed,
    })
}
