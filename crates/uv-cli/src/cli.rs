use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    name = "uv-cli",
    about = "UltraVision CLI for M0 gate checks, indexing, search, benchmarks, and evaluation"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Database maintenance and integrity verification (D2).
    Db {
        #[command(subcommand)]
        action: DbCommand,
    },
    /// Index a media root folder into an UltraVision library.
    Index(IndexArgs),
    /// Search moments in an UltraVision library.
    Search(SearchArgs),
    /// Run performance benchmarks (ingest, search, thumbnails).
    Bench {
        #[command(subcommand)]
        action: BenchCommand,
    },
    /// Evaluate retrieval quality (Recall@10, MRR, nDCG@10) over labeled queries.
    Eval(EvalArgs),
    /// Provision and verify AI models, library DB/cache, FFmpeg, and system OCR.
    Setup(SetupArgs),
    /// List exact and near-duplicate media groups in an UltraVision library.
    Duplicates(DuplicatesArgs),
    /// List detected people and face/asset counts in an UltraVision library.
    People(PeopleArgs),
    /// Import a legacy `library.json` catalog into `library.db` (F2.3, D14).
    #[command(alias = "migrate-json")]
    ImportJson(ImportJsonArgs),
}

#[derive(Debug, Subcommand)]
pub enum DbCommand {
    /// Apply idempotent migrations and run integrity_check + foreign_key_check.
    Check(DbCheckArgs),
}

#[derive(Debug, Args)]
pub struct DbCheckArgs {
    #[arg(long)]
    pub library: PathBuf,
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum CliProfile {
    M0,
    #[default]
    Full,
}

#[derive(Debug, Args)]
pub struct IndexArgs {
    #[arg(long)]
    pub library: PathBuf,
    #[arg(long)]
    pub root: PathBuf,
    #[arg(long)]
    pub limit: Option<usize>,
    #[arg(long, value_enum, default_value_t = CliProfile::Full)]
    pub profile: CliProfile,
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum CliSearchMode {
    #[default]
    Fast,
    Deep,
}

#[derive(Debug, Args)]
pub struct SearchArgs {
    pub query: String,
    #[arg(long)]
    pub library: PathBuf,
    #[arg(long, value_enum, default_value_t = CliSearchMode::Fast)]
    pub mode: CliSearchMode,
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Benchmark full photo ingestion (Criterion D3: <= 10 min for 1,000 photos).
    Ingest(BenchIngestArgs),
    /// Benchmark cold and warm search latency (Criterion D4: p50 <= 60ms, p95 < 150ms).
    Search(BenchSearchArgs),
    /// Benchmark thumbnail generation and content-addressed cache throughput.
    Thumbs(BenchThumbsArgs),
    /// Run the full M0 gate benchmark suite (D2 db check, D3 ingest, D4 search, thumbs, eval).
    Suite(BenchSuiteArgs),
    /// Benchmark the desktop app path (JSON catalog + AppService) headlessly.
    App(BenchAppArgs),
}

#[derive(Debug, Args)]
pub struct BenchAppArgs {
    /// Library directory containing library.json; omitted creates a synthetic library.
    #[arg(long)]
    pub library: Option<PathBuf>,
    /// Number of synthetic assets when --library is omitted.
    #[arg(long, default_value_t = 10_000)]
    pub synthetic_assets: usize,
    /// Search repetitions over the standard query set.
    #[arg(long, default_value_t = 3)]
    pub search_reps: usize,
    /// Optional JSON output path.
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct BenchSuiteArgs {
    #[arg(long, default_value = "fixtures/photos-1k")]
    pub root: PathBuf,
    #[arg(long, default_value = "fixtures/queries.jsonl")]
    pub queries: PathBuf,
    #[arg(long, default_value = "fixtures/golden.jsonl")]
    pub golden: PathBuf,
    #[arg(long, default_value_t = 1000)]
    pub limit: usize,
    #[arg(long, default_value_t = 30)]
    pub repeat: usize,
    #[arg(long, default_value_t = 5)]
    pub warmup: usize,
    #[arg(long, default_value_t = 5000)]
    pub thumbs_count: usize,
    #[arg(long, default_value = "docs/benchmarks/2026-11-12-m0-bench.json")]
    pub out: PathBuf,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct BenchIngestArgs {
    #[arg(long, default_value = "fixtures/photos-1k")]
    pub root: PathBuf,
    #[arg(long, default_value_t = 1000)]
    pub limit: usize,
    #[arg(long)]
    pub library: Option<PathBuf>,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct BenchSearchArgs {
    #[arg(long, default_value = "fixtures/queries.jsonl")]
    pub queries: PathBuf,
    #[arg(long, default_value_t = 30)]
    pub repeat: usize,
    #[arg(long, default_value_t = 5)]
    pub warmup: usize,
    #[arg(long)]
    pub library: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = CliSearchMode::Fast)]
    pub mode: CliSearchMode,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct BenchThumbsArgs {
    #[arg(long, default_value_t = 5000)]
    pub count: usize,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct EvalArgs {
    #[arg(long, default_value = "fixtures/golden.jsonl")]
    pub queries: PathBuf,
    #[arg(long)]
    pub library: Option<PathBuf>,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = CliSearchMode::Fast)]
    pub mode: CliSearchMode,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct SetupArgs {
    #[arg(long)]
    pub library: Option<PathBuf>,
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    #[arg(long)]
    pub offline: bool,
    /// Download latest weights from remote Hugging Face URLs and refresh local manifest hashes.
    #[arg(long)]
    pub latest: bool,
    /// Fail instead of generating compact fallback stubs if a model cannot be downloaded.
    #[arg(long)]
    pub strict: bool,
    /// Auto-detect NVIDIA GPU and download CUDA 13 + cuDNN 9 ONNX Runtime when supported.
    #[arg(long)]
    pub auto_cuda: bool,
    /// Provision CUDA 13 + cuDNN 9 ONNX Runtime regardless of auto-detection.
    #[arg(long)]
    pub cuda: bool,
    /// Also bundle standalone CUDA 13 runtime/cuBLAS/cuFFT DLLs into models/cuda/ (for Offline CUDA installer).
    #[arg(long)]
    pub bundle_cuda: bool,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct DuplicatesArgs {
    #[arg(long)]
    pub library: PathBuf,
    #[arg(long, default_value_t = 6)]
    pub phash_max_distance: u32,
    #[arg(long, default_value_t = 0.92)]
    pub visual_threshold: f32,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct PeopleArgs {
    #[arg(long)]
    pub library: PathBuf,
    #[arg(long)]
    pub include_hidden: bool,
    #[arg(long)]
    pub cluster: bool,
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `library.json` -> `library.db` migration.
#[derive(Debug, Args)]
pub struct ImportJsonArgs {
    /// Legacy `library.json` file or the library directory that contains it.
    #[arg(long, value_name = "PATH")]
    pub json: PathBuf,
    /// Destination `library.db` file (a directory is resolved to `<dir>/library.db`).
    #[arg(long, value_name = "PATH")]
    pub db: PathBuf,
    /// Read the catalog and report counts without writing to the destination database.
    #[arg(long)]
    pub dry_run: bool,
    /// Print the import report as JSON.
    #[arg(long)]
    pub json_output: bool,
}
