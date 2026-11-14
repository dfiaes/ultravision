//! UltraVision CLI binary entrypoint for M0 gate checks, indexing, search, and benchmarks.

use clap::Parser;
use tracing_subscriber::EnvFilter;
use uv_cli::{Cli, run_cli};

fn main() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();

    let cli = Cli::parse();
    if let Err(err) = run_cli(cli) {
        eprintln!("uv-cli error: {err}");
        std::process::exit(1);
    }
}
