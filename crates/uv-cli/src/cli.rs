use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use clap::{Args, Parser, Subcommand, ValueEnum};
use uv_core::{DateRange, Space};
use uv_search::days_from_civil;

use crate::reindex::IndexReindexArgs;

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
    /// Run the pinned Parakeet ASR model once without importing media into a library.
    Asr {
        #[command(subcommand)]
        action: AsrCommand,
    },
    /// Database maintenance and integrity verification (D2).
    Db {
        #[command(subcommand)]
        action: DbCommand,
    },
    /// Index a media root folder, or manage index generations (UV2-104).
    Index {
        #[command(subcommand)]
        action: Option<IndexAction>,
        #[command(flatten)]
        args: IndexArgs,
    },
    /// Search moments in an UltraVision library.
    Search(SearchArgs),
    /// Run performance benchmarks (ingest, search, thumbnails, synthetic scale).
    Bench {
        #[command(subcommand)]
        action: BenchCommand,
    },
    /// Evaluate retrieval quality (Recall@10, MRR, nDCG@10) over labeled queries.
    ///
    /// Without a subcommand it runs the legacy `golden.jsonl` evaluation. With a
    /// subcommand (`build`, `freeze`, `run`, `calibrate`, `audit`, `feedback`) it
    /// manages a real, frozen evaluation set (F3.1/F6.14).
    Eval {
        #[command(subcommand)]
        action: Option<EvalCommand>,
        #[command(flatten)]
        args: EvalArgs,
    },
    /// Provision and verify AI models, library DB/cache, FFmpeg, and system OCR.
    Setup(SetupArgs),
    /// Build and verify the persistent ANN (HNSW) index (G2).
    Ann {
        #[command(subcommand)]
        action: AnnCommand,
    },
    /// List exact and near-duplicate media groups in an UltraVision library.
    Duplicates(DuplicatesArgs),
    /// Report, apply, and undo exact-duplicate space reclamation (G6).
    Space {
        #[command(subcommand)]
        action: SpaceCommand,
    },
    /// List detected people and face/asset counts in an UltraVision library.
    People(PeopleArgs),
    /// Import a legacy `library.json` catalog into `library.db` (F2.3, D14).
    #[command(alias = "migrate-json")]
    ImportJson(ImportJsonArgs),
    /// Export the `library.db` catalog back to `library.json` (F2.9 backup/portability).
    #[command(alias = "library-export")]
    ExportJson(ExportJsonArgs),
}

#[derive(Debug, Subcommand)]
pub enum AsrCommand {
    /// Transcribe one audio file from a JSON request on stdin and write one JSON response.
    Transcribe(AsrTranscribeArgs),
    /// Detect speech intervals with the real Silero v5 model on CPU.
    Vad(AsrVadArgs),
}

#[derive(Debug, Args)]
pub struct AsrTranscribeArgs {
    /// Modelo ASR: baseline legado ou candidato PT-BR.
    #[arg(long, value_enum, default_value_t = AsrModel::Legacy)]
    pub model: AsrModel,
    /// ONNX execution provider preference. `cpu` forces CPU-only inference.
    #[arg(long, value_enum, default_value_t = AsrProvider::Auto)]
    pub provider: AsrProvider,
    /// Directory containing `manifest.json` and the pinned model files.
    #[arg(long, value_name = "DIR")]
    pub models_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct AsrVadArgs {
    /// Directory containing `manifest.json` and the pinned model files.
    #[arg(long, value_name = "DIR")]
    pub models_dir: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum AsrModel {
    #[default]
    Legacy,
    Ptbr,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum AsrProvider {
    #[default]
    Auto,
    Cuda,
    Directml,
    Cpu,
}

#[derive(Debug, Subcommand)]
pub enum DbCommand {
    /// Apply idempotent migrations and run integrity_check + foreign_key_check.
    Check(DbCheckArgs),
    /// Write a consistent, verified copy of `library.db` (F2.9).
    Backup(DbBackupArgs),
    /// Validate a backup file and atomically restore it into a library (F2.9).
    Restore(DbRestoreArgs),
    /// Delete the library database/export/cache and start from an empty catalog (F5.18).
    Reset(DbResetArgs),
}

#[derive(Debug, Args)]
pub struct DbResetArgs {
    #[arg(long)]
    pub library: PathBuf,
    /// Required: the reset permanently deletes the catalog, export and (by default) the cache.
    #[arg(long)]
    pub force: bool,
    /// Keep the content-addressed thumbnail cache on disk.
    #[arg(long)]
    pub keep_cache: bool,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct DbCheckArgs {
    #[arg(long)]
    pub library: PathBuf,
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `uv-cli db backup`.
#[derive(Debug, Args)]
pub struct DbBackupArgs {
    /// Library directory or the `library.db` file to back up.
    #[arg(long, value_name = "PATH", visible_alias = "db")]
    pub library: PathBuf,
    /// Destination file for the backup database.
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,
    /// Overwrite the destination file when it already exists.
    #[arg(long)]
    pub force: bool,
    /// Print the backup report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `uv-cli db restore`.
#[derive(Debug, Args)]
pub struct DbRestoreArgs {
    /// Library directory that receives `<dir>/library.db`.
    #[arg(long, value_name = "DIR", visible_alias = "db")]
    pub library: PathBuf,
    /// Backup database file to validate and restore.
    #[arg(long, value_name = "FILE")]
    pub backup: PathBuf,
    /// Replace an existing `<library>/library.db`.
    #[arg(long)]
    pub force: bool,
    /// Print the restore report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `library.db` -> `library.json` export.
#[derive(Debug, Args)]
pub struct ExportJsonArgs {
    /// Library directory or the `library.db` file to export.
    #[arg(long, value_name = "PATH", visible_alias = "library")]
    pub db: PathBuf,
    /// Destination `library.json` (defaults to `<library>/library.json`).
    #[arg(long, value_name = "FILE")]
    pub out: Option<PathBuf>,
    /// Overwrite the destination file when it already exists.
    #[arg(long)]
    pub force: bool,
    /// Print the export report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum CliProfile {
    M0,
    #[default]
    Full,
}

impl CliProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::M0 => "m0",
            Self::Full => "full",
        }
    }
}

/// Ingest profile used to rebuild the throwaway library of `eval run`/`eval calibrate`.
///
/// The product ships with [`Self::Full`], so evaluation defaults to it; [`Self::M0`] stays as an
/// explicit smoke profile for the reduced G0 baseline (no caption/OCR/faces on photos).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum EvalProfile {
    /// M0 smoke: photo caption/OCR/faces and text embeddings are skipped.
    M0,
    /// Production profile: every available stage, including caption, OCR, faces and tags.
    #[default]
    Full,
}

impl EvalProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::M0 => "m0",
            Self::Full => "full",
        }
    }
}

#[derive(Debug, Args)]
pub struct IndexArgs {
    #[arg(long)]
    pub library: Option<PathBuf>,
    #[arg(long)]
    pub root: Option<PathBuf>,
    #[arg(long)]
    pub limit: Option<usize>,
    #[arg(long, value_enum, default_value_t = CliProfile::Full)]
    pub profile: CliProfile,
    #[arg(long)]
    pub json: bool,
}

/// Nested `uv-cli index ...` subcommands that are not a media ingest.
#[derive(Debug, Subcommand)]
pub enum IndexAction {
    /// Inspect, publish or abandon index generations (UV2-104).
    Generation(IndexGenerationArgs),
    /// Re-embed vectors into a new generation; currently supports `--vectors-only`.
    Reindex(IndexReindexCliArgs),
}

/// Arguments for `uv-cli index reindex --vectors-only`.
///
/// `--ann` is an explicit opt-in: it reuses the published generation to rebuild and publish the
/// ANN (HNSW) index for every `(space, model)` that has vectors. Search keeps the exact path
/// unless it is passed `--ann` itself.
#[derive(Debug, Args)]
pub struct IndexReindexCliArgs {
    #[command(flatten)]
    pub reindex: IndexReindexArgs,
    /// After publishing the new SQLite generation, rebuild and publish the ANN index for every
    /// `(space, model)` with vectors in it, and report each space.
    #[arg(long)]
    pub ann: bool,
}

#[derive(Debug, Args)]
pub struct IndexGenerationArgs {
    #[command(subcommand)]
    pub action: IndexGenerationCommand,
}

#[derive(Debug, Subcommand)]
pub enum IndexGenerationCommand {
    /// List generations and the published/building pointers.
    List(IndexGenerationListArgs),
    /// Publish a building generation atomically (delta replay + pointer swap).
    Publish(IndexGenerationPublishArgs),
    /// Retire a building generation without publishing it.
    Abandon(IndexGenerationAbandonArgs),
}

#[derive(Debug, Args)]
pub struct IndexGenerationListArgs {
    /// Library directory or `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct IndexGenerationPublishArgs {
    /// Id of the `building` generation to publish.
    pub id: i64,
    /// Library directory or `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Expected manifest SHA-256; required when the build recorded one.
    #[arg(long, value_name = "SHA256")]
    pub manifest_sha256: Option<String>,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct IndexGenerationAbandonArgs {
    /// Id of the `building` generation to abandon.
    pub id: i64,
    /// Library directory or `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Embedding space of the `ann` subcommands.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum AnnSpace {
    #[default]
    Visual,
    Audio,
    Text,
    Face,
}

impl AnnSpace {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Visual => "visual",
            Self::Audio => "audio",
            Self::Text => "text",
            Self::Face => "face",
        }
    }

    pub const fn to_space(self) -> Space {
        match self {
            Self::Visual => Space::Visual,
            Self::Audio => Space::Audio,
            Self::Text => Space::Text,
            Self::Face => Space::Face,
        }
    }
}

/// Subcommands that build and validate the opt-in ANN (HNSW) index (G2).
#[derive(Debug, Subcommand)]
pub enum AnnCommand {
    /// Build and publish the ANN generation matching the published SQLite generation.
    Build(AnnBuildArgs),
    /// Measure ANN recall@k against the exact path on deterministic real-vector queries.
    Check(AnnCheckArgs),
}

#[derive(Debug, Args)]
pub struct AnnBuildArgs {
    /// Library directory or `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Embedding space to build.
    #[arg(long, value_enum)]
    pub space: AnnSpace,
    /// Model id; defaults to the dominant model published for the space.
    #[arg(long, value_name = "ID")]
    pub model: Option<String>,
    /// Print the build report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct AnnCheckArgs {
    /// Library directory or `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Embedding space whose published ANN index is checked.
    #[arg(long, value_enum)]
    pub space: AnnSpace,
    /// Model id; defaults to the dominant model published for the space.
    #[arg(long, value_name = "ID")]
    pub model: Option<String>,
    /// Minimum recall@k required for exit status 0.
    #[arg(long, default_value_t = 0.98)]
    pub recall: f64,
    /// Tie tolerance for the k-th distance quality check (near-duplicate corpora).
    #[arg(long, default_value_t = 0.001)]
    pub tie_eps: f32,
    /// Neighbours compared per query.
    #[arg(long, default_value_t = 10)]
    pub k: usize,
    /// Number of deterministic queries sampled from real published vectors.
    #[arg(long, default_value_t = 50)]
    pub queries: usize,
    /// Seed of the deterministic query sample.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Print the check report as JSON.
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
    /// Use the published ANN (HNSW) index. Fails with an `ann build` hint when the ANN index is
    /// missing or stale for the current SQLite generation.
    #[arg(long)]
    pub ann: bool,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Benchmark full photo ingestion (Criterion D3: <= 10 min for 1,000 photos).
    Ingest(BenchIngestArgs),
    /// Benchmark cold and warm search latency (Criterion D4 defaults: p50 <= 60 ms, p95 < 150 ms;
    /// override with `--p50-ms` and `--p95-ms`).
    Search(BenchSearchArgs),
    /// Benchmark thumbnail generation and content-addressed cache throughput.
    Thumbs(BenchThumbsArgs),
    /// Run the full M0 gate benchmark suite (D2 db check, D3 ingest, D4 search, thumbs, eval).
    Suite(BenchSuiteArgs),
    /// Benchmark the desktop app path (JSON catalog + AppService) headlessly.
    App(BenchAppArgs),
    /// Run the controlled synthetic scale harness (engineering complement to UV2-103).
    ///
    /// This measures exact SQLite kNN throughput and memory, not real-media behavior or
    /// semantic retrieval quality.
    Scale(BenchScaleArgs),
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

/// Arguments for `uv-cli bench scale`.
///
/// The corpus and queries are deterministic synthetic `int8` vectors. The harness exercises
/// `SqliteVecIndex` directly and never constructs an embedding model or an inference fallback.
#[derive(Debug, Args)]
pub struct BenchScaleArgs {
    /// Total synthetic assets/vectors, including vectors added by concurrent ingestion.
    #[arg(long, default_value_t = 100_000)]
    pub assets: usize,
    /// Vector dimension.
    #[arg(long, default_value_t = 256)]
    pub dim: usize,
    /// Number of deterministic synthetic query vectors.
    #[arg(long, default_value_t = 20)]
    pub queries: usize,
    /// Total search passes; the first `warmup` passes are discarded.
    #[arg(long, default_value_t = 5)]
    pub repeat: usize,
    /// Warmup passes discarded from latency statistics.
    #[arg(long, default_value_t = 2)]
    pub warmup: usize,
    /// Seed for the corpus and query vectors.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Number of exact nearest neighbors requested per query.
    #[arg(long, default_value_t = 10)]
    pub k: usize,
    /// Vectors written concurrently with measured searches; `0` disables that phase.
    #[arg(long, default_value_t = 1_000)]
    pub concurrent_assets: usize,
    /// JSON report destination.
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,
    /// Also print the full JSON report to stdout.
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

/// Lowest capture year accepted by [`BenchFilter::Date`].
pub const BENCH_FILTER_MIN_YEAR: i32 = 1900;
/// Highest capture year accepted by [`BenchFilter::Date`].
pub const BENCH_FILTER_MAX_YEAR: i32 = 2100;

const MILLIS_PER_DAY: i64 = 86_400_000;

/// Asset filter accepted by `bench search --filter`.
///
/// Values are `none`, `photo`, `video`, `favorite`, `date:YYYY..YYYY`, `date:YYYY..` and
/// `date:..YYYY`. The date form is an inclusive range over UTC capture years and is applied to
/// `assets.captured_at`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BenchFilter {
    #[default]
    None,
    Photo,
    Video,
    Favorite,
    /// Inclusive capture-year range; `None` leaves that side open.
    Date {
        start_year: Option<i32>,
        end_year: Option<i32>,
    },
}

impl BenchFilter {
    /// Inclusive UTC millisecond bounds for [`Self::Date`].
    ///
    /// Returns `Ok(None)` for the non-date variants and an actionable message when the year
    /// bounds are invalid. The end bound is the last millisecond of `end_year`.
    pub fn date_range_ms(self) -> Result<Option<DateRange>, String> {
        let Self::Date {
            start_year,
            end_year,
        } = self
        else {
            return Ok(None);
        };
        let start_year = start_year.map(validate_bench_year).transpose()?;
        let end_year = end_year.map(validate_bench_year).transpose()?;
        if start_year.is_none() && end_year.is_none() {
            return Err(
                "date filter needs at least one year bound (`date:YYYY..YYYY`, `date:YYYY..` or \
                 `date:..YYYY`)"
                    .to_owned(),
            );
        }
        if let (Some(start), Some(end)) = (start_year, end_year)
            && start > end
        {
            return Err(format!(
                "date filter start year {start} is greater than end year {end}"
            ));
        }
        let start_ms = start_year.map(|year| days_from_civil(year, 1, 1) * MILLIS_PER_DAY);
        let end_ms = end_year.map(|year| days_from_civil(year + 1, 1, 1) * MILLIS_PER_DAY - 1);
        Ok(Some(DateRange { start_ms, end_ms }))
    }
}

impl fmt::Display for BenchFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Photo => f.write_str("photo"),
            Self::Video => f.write_str("video"),
            Self::Favorite => f.write_str("favorite"),
            Self::Date {
                start_year,
                end_year,
            } => {
                f.write_str("date:")?;
                if let Some(year) = start_year {
                    write!(f, "{year}")?;
                }
                f.write_str("..")?;
                if let Some(year) = end_year {
                    write!(f, "{year}")?;
                }
                Ok(())
            }
        }
    }
}

impl FromStr for BenchFilter {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        match value.split_once(':') {
            Some((head, bounds)) if head.eq_ignore_ascii_case("date") => {
                parse_bench_date_filter(value, bounds)
            }
            _ => match value.to_ascii_lowercase().as_str() {
                "none" => Ok(Self::None),
                "photo" => Ok(Self::Photo),
                "video" => Ok(Self::Video),
                "favorite" => Ok(Self::Favorite),
                _ => Err(format!(
                    "invalid --filter `{value}`: expected none, photo, video, favorite, \
                     date:YYYY..YYYY, date:YYYY.. or date:..YYYY"
                )),
            },
        }
    }
}

fn validate_bench_year(year: i32) -> Result<i32, String> {
    if (BENCH_FILTER_MIN_YEAR..=BENCH_FILTER_MAX_YEAR).contains(&year) {
        Ok(year)
    } else {
        Err(format!(
            "date filter year {year} is outside the supported range \
             {BENCH_FILTER_MIN_YEAR}..={BENCH_FILTER_MAX_YEAR}"
        ))
    }
}

fn parse_bench_date_filter(input: &str, bounds: &str) -> Result<BenchFilter, String> {
    let Some((start, end)) = bounds.split_once("..") else {
        return Err(format!(
            "invalid --filter `{input}`: expected date:YYYY..YYYY, date:YYYY.. or date:..YYYY"
        ));
    };
    let filter = BenchFilter::Date {
        start_year: parse_bench_year_bound(input, start)?,
        end_year: parse_bench_year_bound(input, end)?,
    };
    // Reuse the conversion validation (open range, year bounds, start <= end).
    filter.date_range_ms()?;
    Ok(filter)
}

fn parse_bench_year_bound(input: &str, bound: &str) -> Result<Option<i32>, String> {
    let bound = bound.trim();
    if bound.is_empty() {
        return Ok(None);
    }
    if !bound.chars().all(|c| c.is_ascii_digit()) {
        return Err(format!(
            "invalid --filter `{input}`: year `{bound}` must be a 4-digit number between \
             {BENCH_FILTER_MIN_YEAR} and {BENCH_FILTER_MAX_YEAR}"
        ));
    }
    let year = bound.parse::<i32>().map_err(|_| {
        format!(
            "invalid --filter `{input}`: year `{bound}` must be a 4-digit number between \
             {BENCH_FILTER_MIN_YEAR} and {BENCH_FILTER_MAX_YEAR}"
        )
    })?;
    validate_bench_year(year)
        .map(Some)
        .map_err(|message| format!("invalid --filter `{input}`: {message}"))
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
    /// Require real ONNX weights for query embeddings (the effective default).
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow the deterministic offline fallback for tests without model weights.
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// Enable the per-orchestrator query cache (benchmark default is off).
    #[arg(long)]
    pub query_cache: bool,
    /// Moments requested per search.
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// Retrieval workers per search; `0` keeps the runtime default (4).
    #[arg(long, default_value_t = 0)]
    pub channel_parallelism: usize,
    /// Query-cache entry capacity; `0` keeps the orchestrator default of 128.
    #[arg(long, default_value_t = 0, requires = "query_cache")]
    pub query_cache_capacity: usize,
    /// Budget for the warm first-partial p95, in milliseconds.
    #[arg(long, default_value_t = 50.0)]
    pub first_card_ms: f64,
    /// Budget for the warm p50, in milliseconds; evaluated into `pass_p50_le_60ms`.
    #[arg(long, default_value_t = 60.0)]
    pub p50_ms: f64,
    /// Budget for the warm p95, in milliseconds; evaluated into `pass_p95_lt_150ms`.
    #[arg(long, default_value_t = 150.0)]
    pub p95_ms: f64,
    /// Use the published ANN (HNSW) index and report its query counters.
    ///
    /// Fails with an `ann build` hint when the ANN index is missing or stale for the current
    /// SQLite generation. Conflicting with `--during-ingest` because the temporary benchmark
    /// snapshot does not carry the `<library>/ann` store.
    #[arg(long, conflicts_with = "during_ingest")]
    pub ann: bool,
    /// Asset filter applied to every query: `none`, `photo`, `video`, `favorite`, or an
    /// inclusive UTC capture-year range `date:YYYY..YYYY` / `date:YYYY..` / `date:..YYYY`.
    #[arg(
        long,
        default_value = "none",
        value_name = "none|photo|video|favorite|date:YYYY..YYYY"
    )]
    pub filter: BenchFilter,
    /// Ingest real media from this directory into a temporary SQLite snapshot during measured searches.
    #[arg(long, value_name = "DIR")]
    pub during_ingest: Option<PathBuf>,
    /// Maximum real media files ingested by `--during-ingest` (M0 profile).
    #[arg(long, default_value_t = 32, requires = "during_ingest")]
    pub during_ingest_limit: usize,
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

/// Subcommands that manage a real, frozen evaluation set (F3.1).
#[derive(Debug, Subcommand)]
pub enum EvalCommand {
    /// Build a neutral, deterministic evaluation set from a library.
    Build(EvalBuildArgs),
    /// Freeze the set: hash `media/**` + label files and write `frozen.json`.
    Freeze(EvalFreezeArgs),
    /// Run a frozen split through the search orchestrator and write a baseline.
    Run(EvalRunArgs),
    /// Run stage ablations over an existing frozen index without re-ingesting media (UV2-107).
    Ablate(EvalAblateArgs),
    /// Explain the retrieval stages and candidate recall of a sample of queries (UV2-96).
    Explain(EvalExplainArgs),
    /// Sweep RRF weights and diversity thresholds against a frozen, human-labeled set (F6.14).
    Calibrate(EvalCalibrateArgs),
    /// Audit coverage, models and provenance of a recorded baseline (UV2-04, G0).
    Audit(EvalAuditArgs),
    /// Inspect or export the human feedback captured in the app (F6.20).
    Feedback(EvalFeedbackArgs),
}

/// `uv-cli eval feedback ...` (F6.20).
#[derive(Debug, Args)]
pub struct EvalFeedbackArgs {
    #[command(subcommand)]
    pub action: EvalFeedbackCommand,
}

#[derive(Debug, Subcommand)]
pub enum EvalFeedbackCommand {
    /// Count feedback by query and verdict.
    Stats(EvalFeedbackStatsArgs),
    /// Merge human feedback into a set's `labels.jsonl`.
    Export(EvalFeedbackExportArgs),
}

#[derive(Debug, Args)]
pub struct EvalFeedbackStatsArgs {
    /// Library directory or `library.db` with the `eval_feedback` table.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct EvalFeedbackExportArgs {
    /// Library directory or `library.db` with the `eval_feedback` table.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Evaluation set directory produced by `eval build` (not frozen).
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// Only export feedback for this split.
    #[arg(long, value_enum)]
    pub split: Option<EvalSplit>,
    /// Add feedback queries that are not in `queries.jsonl` as new queries.
    #[arg(long)]
    pub new_queries: bool,
    /// Print the export report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct EvalBuildArgs {
    /// Library directory (or `library.db`) to sample media from.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Media root used when the library was indexed. Needed when `library.db` only
    /// records drive volumes (the app records catalog roots in `settings`).
    #[arg(long, value_name = "DIR")]
    pub root: Option<PathBuf>,
    /// Destination directory of the evaluation set.
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Number of media files to select (deterministically, stratified by kind and year).
    #[arg(long, default_value_t = 200)]
    pub count: usize,
    /// Maximum number of positive query suggestions derived from real captions/tags.
    #[arg(long, default_value_t = 50)]
    pub queries: usize,
    /// Seed of the deterministic selection and query suggestions.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Overwrite an existing set directory.
    #[arg(long)]
    pub force: bool,
    /// Print the build report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct EvalFreezeArgs {
    /// Evaluation set directory produced by `eval build`.
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// Refreeze even when the content hash changed.
    #[arg(long)]
    pub force: bool,
    /// Promote `queries.draft.jsonl` and its AI prelabels to `queries.jsonl`/`labels.jsonl`
    /// when those files are absent or empty (human review in the app is still pending).
    #[arg(long)]
    pub accept_prelabels: bool,
    /// Print the freeze report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct EvalRunArgs {
    /// Frozen evaluation set directory.
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// Split to evaluate.
    #[arg(long, value_enum, default_value_t = EvalSplit::Dev)]
    pub split: EvalSplit,
    #[arg(long, value_enum, default_value_t = CliSearchMode::Fast)]
    pub mode: CliSearchMode,
    /// Ingest profile used to rebuild the eval library (default: `full`, the production profile).
    #[arg(long, value_enum, default_value_t = EvalProfile::Full)]
    pub profile: EvalProfile,
    /// Require real ONNX weights for query embeddings (default; named for the G0 command).
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow the deterministic offline fallback when weights are missing.
    ///
    /// Escape hatch for CI/tests without model weights; never use it to measure quality.
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// Print the baseline as JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `uv-cli eval ablate` (UV2-107).
#[derive(Debug, Args)]
pub struct EvalAblateArgs {
    /// Frozen evaluation set directory.
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// Existing library directory or `library.db` to snapshot; media is never re-ingested.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// JSON report destination. A Markdown table is written next to it (`<out>.md`).
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,
    /// Split to evaluate.
    #[arg(long, value_enum, default_value_t = EvalSplit::Dev)]
    pub split: EvalSplit,
    /// Profile recorded for the existing index; it does not trigger ingestion.
    #[arg(long, value_enum, default_value_t = EvalProfile::Full)]
    pub profile: EvalProfile,
    /// Require real ONNX weights and verify their files for the run manifest.
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow the deterministic offline fallback (tests only).
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// Print the report as JSON instead of the Markdown table.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `uv-cli eval explain` (UV2-96).
#[derive(Debug, Args)]
pub struct EvalExplainArgs {
    /// Frozen evaluation set directory.
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// Split to explain.
    #[arg(long, value_enum, default_value_t = EvalSplit::Dev)]
    pub split: EvalSplit,
    #[arg(long, value_enum, default_value_t = CliSearchMode::Fast)]
    pub mode: CliSearchMode,
    /// Ingest profile used to rebuild the eval library.
    #[arg(long, value_enum, default_value_t = EvalProfile::Full)]
    pub profile: EvalProfile,
    /// Maximum number of queries to explain.
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
    /// Require real ONNX weights for query embeddings.
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow the deterministic offline fallback when weights are missing.
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// Print the explanation as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum EvalSplit {
    #[default]
    Dev,
    Validation,
    Test,
}

impl EvalSplit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

/// Arguments for `uv-cli eval calibrate` (F6.14).
#[derive(Debug, Args)]
pub struct EvalCalibrateArgs {
    /// Frozen evaluation set directory with human-reviewed labels.
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// JSON report destination. A Markdown table is written next to it (`<out>.md`).
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,
    /// Split to calibrate.
    #[arg(long, value_enum, default_value_t = EvalSplit::Dev)]
    pub split: EvalSplit,
    #[arg(long, value_enum, default_value_t = CliSearchMode::Fast)]
    pub mode: CliSearchMode,
    /// Ingest profile used to rebuild the eval library (default: `full`, the production profile).
    #[arg(long, value_enum, default_value_t = EvalProfile::Full)]
    pub profile: EvalProfile,
    /// Channel weights to try, one channel at a time (CSV).
    #[arg(
        long,
        value_name = "CSV",
        value_delimiter = ',',
        default_value = "0.6,1.0,1.4"
    )]
    pub weight_values: Vec<f32>,
    /// pHash Hamming thresholds for near-duplicate suppression (CSV; `0` disables the pass).
    #[arg(
        long,
        value_name = "CSV",
        value_delimiter = ',',
        default_value = "0,4,6"
    )]
    pub diversity_phash: Vec<u32>,
    /// MMR lambda values (CSV; `1.0` keeps pure relevance order).
    #[arg(
        long,
        value_name = "CSV",
        value_delimiter = ',',
        default_value = "0.9,1.0"
    )]
    pub mmr_lambdas: Vec<f32>,
    /// Accept AI prelabels (`source = "ai_prelabel"`) and mark the report as `prelabels`.
    #[arg(long)]
    pub allow_prelabels: bool,
    /// Require real ONNX weights for query embeddings (default; named for the G0 command).
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow the deterministic offline fallback when weights are missing.
    ///
    /// Escape hatch for CI/tests without model weights; never use it to measure quality.
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// Print the report as JSON instead of the Markdown table.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `uv-cli eval audit` (UV2-04).
#[derive(Debug, Args)]
pub struct EvalAuditArgs {
    /// Evaluation set directory with a `baseline-<split>.json` (produced by `eval run`).
    #[arg(long, value_name = "DIR")]
    pub set: PathBuf,
    /// Split whose baseline is audited.
    #[arg(long, value_enum, default_value_t = EvalSplit::Test)]
    pub split: EvalSplit,
    /// Library database to audit; defaults to the `library_db` recorded in the baseline.
    #[arg(long, value_name = "DB")]
    pub library: Option<PathBuf>,
    /// Require real ONNX weights for the embedding roles and the visual/text indexes.
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow the deterministic offline fallback when weights are missing.
    ///
    /// Escape hatch for CI/tests without model weights; never use it to validate quality.
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// Fail when any provenance entry is not `onnx` or is compact (default: on).
    ///
    /// Accepts `--fail-on-deterministic` (on, the default) or `--fail-on-deterministic false`.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub fail_on_deterministic: bool,
    /// Fail when qrels contain AI prelabels or unknown sources (default: on).
    ///
    /// Accepts `--fail-on-ai-labels` (on, the default) or `--fail-on-ai-labels false`.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub fail_on_ai_labels: bool,
    /// Print the audit report as JSON.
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

#[derive(Debug, Subcommand)]
pub enum SpaceCommand {
    /// Report logical size, exact duplicates, reclaimable bytes, and risks (G6/UV2-70/UV2-79).
    Report(SpaceReportArgs),
    /// Plan a dry-run or replace exact duplicates with hardlinks (G6/UV2-72/UV2-76).
    Apply(SpaceApplyArgs),
    /// Restore every hardlink recorded in a `space apply` journal (G6/UV2-73).
    Undo(SpaceUndoArgs),
}

#[derive(Debug, Args)]
pub struct SpaceReportArgs {
    /// Library directory or the `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct SpaceApplyArgs {
    /// Library directory or the `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Verify and write the per-group report without touching any media file.
    #[arg(long)]
    pub dry_run: bool,
    /// Replace exact duplicates with hardlinks to the canonical copy (same volume only).
    #[arg(long)]
    pub hardlink: bool,
    /// JSON report written to this file (dry-run or hardlink).
    #[arg(long, value_name = "FILE")]
    pub report: Option<PathBuf>,
    /// JSONL journal appended by `--hardlink`; required to undo the run.
    #[arg(long, value_name = "FILE")]
    pub journal: Option<PathBuf>,
    /// Print the apply report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct SpaceUndoArgs {
    /// Library directory or the `library.db` file.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Journal written by `space apply --hardlink`.
    #[arg(long, value_name = "FILE")]
    pub journal: PathBuf,
    /// Print the undo report as JSON.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("uv-cli").chain(argv.iter().copied()))
    }

    fn audit_args(argv: &[&str]) -> EvalAuditArgs {
        match parse(argv).expect("parse").command {
            Command::Eval {
                action: Some(EvalCommand::Audit(args)),
                ..
            } => args,
            other => panic!("expected `eval audit`, got {other:?}"),
        }
    }

    #[test]
    fn asr_transcribe_parses_cpu_provider_and_model_directory() {
        let cli = parse(&[
            "asr",
            "transcribe",
            "--provider",
            "cpu",
            "--models-dir",
            "models",
        ])
        .expect("parse ASR transcribe");
        match cli.command {
            Command::Asr {
                action: AsrCommand::Transcribe(args),
            } => {
                assert!(matches!(args.provider, AsrProvider::Cpu));
                assert_eq!(args.models_dir, Some(PathBuf::from("models")));
            }
            other => panic!("expected `asr transcribe`, got {other:?}"),
        }
    }

    fn bench_search_args(extra: &[&str]) -> BenchSearchArgs {
        let mut argv = vec!["bench", "search"];
        argv.extend_from_slice(extra);
        match parse(&argv).expect("parse bench search").command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => args,
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn asr_vad_parses_model_directory() {
        let cli = parse(&["asr", "vad", "--models-dir", "models"]).expect("parse VAD");
        match cli.command {
            Command::Asr {
                action: AsrCommand::Vad(args),
            } => assert_eq!(args.models_dir, Some(PathBuf::from("models"))),
            other => panic!("expected `asr vad`, got {other:?}"),
        }
    }

    #[test]
    fn index_reindex_parses_vectors_only_and_resume() {
        let cli = parse(&[
            "index",
            "reindex",
            "--library",
            "lib",
            "--root",
            "media",
            "--vectors-only",
            "--resume",
        ])
        .expect("parse index reindex");
        match cli.command {
            Command::Index {
                action: Some(IndexAction::Reindex(args)),
                ..
            } => {
                assert_eq!(args.reindex.library, PathBuf::from("lib"));
                assert!(args.reindex.vectors_only);
                assert!(args.reindex.resume);
                assert!(!args.reindex.require_real);
                assert!(!args.reindex.allow_deterministic);
                assert!(!args.ann);
            }
            other => panic!("expected `index reindex`, got {other:?}"),
        }
    }

    #[test]
    fn index_reindex_parses_the_opt_in_ann_refresh() {
        let cli = parse(&[
            "index",
            "reindex",
            "--library",
            "lib",
            "--root",
            "media",
            "--vectors-only",
            "--ann",
        ])
        .expect("parse index reindex --ann");
        match cli.command {
            Command::Index {
                action: Some(IndexAction::Reindex(args)),
                ..
            } => assert!(args.ann),
            other => panic!("expected `index reindex`, got {other:?}"),
        }
    }

    #[test]
    fn index_reindex_rejects_real_and_deterministic_flags_together() {
        let error = parse(&[
            "index",
            "reindex",
            "--library",
            "lib",
            "--root",
            "media",
            "--vectors-only",
            "--require-real",
            "--allow-deterministic",
        ])
        .expect_err("model provenance flags must conflict");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn index_generation_parses_without_ingest_arguments() {
        let cli = parse(&["index", "generation", "list", "--library", "lib"]).expect("parse");
        match cli.command {
            Command::Index {
                action: Some(IndexAction::Generation(generation)),
                args,
            } => {
                assert!(args.library.is_none());
                assert!(args.root.is_none());
                match generation.action {
                    IndexGenerationCommand::List(list) => {
                        assert_eq!(list.library, PathBuf::from("lib"));
                    }
                    other => panic!("expected generation list, got {other:?}"),
                }
            }
            other => panic!("expected `index generation list`, got {other:?}"),
        }
    }

    #[test]
    fn plain_index_keeps_the_ingest_arguments_optional_at_parse_time() {
        let cli = parse(&["index", "--library", "lib", "--root", "photos"]).expect("parse");
        match cli.command {
            Command::Index { action: None, args } => {
                assert_eq!(args.library, Some(PathBuf::from("lib")));
                assert_eq!(args.root, Some(PathBuf::from("photos")));
            }
            other => panic!("expected plain `index`, got {other:?}"),
        }
    }

    #[test]
    fn eval_audit_defaults_to_test_split_and_strict_provenance() {
        let args = audit_args(&["eval", "audit", "--set", "E:\\avaliacao-uv"]);
        assert_eq!(args.set, PathBuf::from("E:\\avaliacao-uv"));
        assert_eq!(args.split, EvalSplit::Test);
        assert!(args.library.is_none());
        assert!(!args.require_real);
        assert!(!args.allow_deterministic);
        assert!(args.fail_on_deterministic);
        assert!(!args.json);
    }

    #[test]
    fn eval_audit_parses_require_real_and_json() {
        let args = audit_args(&[
            "eval",
            "audit",
            "--set",
            "E:\\avaliacao-uv",
            "--split",
            "dev",
            "--library",
            "E:\\tmp\\library.db",
            "--require-real",
            "--fail-on-deterministic",
            "--json",
        ]);
        assert_eq!(args.split, EvalSplit::Dev);
        assert_eq!(args.library, Some(PathBuf::from("E:\\tmp\\library.db")));
        assert!(args.require_real);
        assert!(!args.allow_deterministic);
        assert!(args.fail_on_deterministic);
        assert!(args.json);
    }

    #[test]
    fn eval_audit_fail_on_deterministic_can_be_disabled_explicitly() {
        let args = audit_args(&[
            "eval",
            "audit",
            "--set",
            "set",
            "--allow-deterministic",
            "--fail-on-deterministic",
            "false",
        ]);
        assert!(args.allow_deterministic);
        assert!(!args.fail_on_deterministic);
    }

    #[test]
    fn eval_audit_rejects_require_real_with_allow_deterministic() {
        let error = parse(&[
            "eval",
            "audit",
            "--set",
            "set",
            "--require-real",
            "--allow-deterministic",
        ])
        .expect_err("--require-real and --allow-deterministic must conflict");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn eval_explain_defaults_to_full_profile_and_twenty_queries() {
        let explain = match parse(&["eval", "explain", "--set", "set"])
            .expect("parse eval explain")
            .command
        {
            Command::Eval {
                action: Some(EvalCommand::Explain(args)),
                ..
            } => args,
            other => panic!("expected `eval explain`, got {other:?}"),
        };
        assert_eq!(explain.profile, EvalProfile::Full);
        assert_eq!(explain.limit, 20);
        assert_eq!(explain.split, EvalSplit::Dev);
    }

    #[test]
    fn eval_ablate_requires_an_existing_index_and_defaults_to_dev_full() {
        let args = match parse(&[
            "eval",
            "ablate",
            "--set",
            "set",
            "--library",
            "library.db",
            "--out",
            "ablation.json",
        ])
        .expect("parse eval ablate")
        .command
        {
            Command::Eval {
                action: Some(EvalCommand::Ablate(args)),
                ..
            } => args,
            other => panic!("expected `eval ablate`, got {other:?}"),
        };
        assert_eq!(args.set, PathBuf::from("set"));
        assert_eq!(args.library, PathBuf::from("library.db"));
        assert_eq!(args.out, PathBuf::from("ablation.json"));
        assert_eq!(args.split, EvalSplit::Dev);
        assert_eq!(args.profile, EvalProfile::Full);
        assert!(!args.require_real);
        assert!(!args.allow_deterministic);
    }

    #[test]
    fn eval_ablate_rejects_require_real_with_allow_deterministic() {
        let error = parse(&[
            "eval",
            "ablate",
            "--set",
            "set",
            "--library",
            "library.db",
            "--out",
            "ablation.json",
            "--require-real",
            "--allow-deterministic",
        ])
        .expect_err("--require-real and --allow-deterministic must conflict");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn eval_run_and_calibrate_default_to_the_full_profile() {
        let run = match parse(&["eval", "run", "--set", "set"])
            .expect("parse eval run")
            .command
        {
            Command::Eval {
                action: Some(EvalCommand::Run(args)),
                ..
            } => args,
            other => panic!("expected `eval run`, got {other:?}"),
        };
        assert_eq!(run.profile, EvalProfile::Full);
        assert_eq!(run.profile.as_str(), "full");

        let calibrate = match parse(&["eval", "calibrate", "--set", "set", "--out", "out.json"])
            .expect("parse eval calibrate")
            .command
        {
            Command::Eval {
                action: Some(EvalCommand::Calibrate(args)),
                ..
            } => args,
            other => panic!("expected `eval calibrate`, got {other:?}"),
        };
        assert_eq!(calibrate.profile, EvalProfile::Full);

        let m0 = match parse(&["eval", "run", "--set", "set", "--profile", "m0"])
            .expect("parse eval run --profile m0")
            .command
        {
            Command::Eval {
                action: Some(EvalCommand::Run(args)),
                ..
            } => args,
            other => panic!("expected `eval run`, got {other:?}"),
        };
        assert_eq!(m0.profile, EvalProfile::M0);
        assert_eq!(m0.profile.as_str(), "m0");
    }

    #[test]
    fn bench_scale_parses_the_controlled_engineering_harness() {
        let cli = parse(&[
            "bench",
            "scale",
            "--assets",
            "500000",
            "--dim",
            "256",
            "--queries",
            "20",
            "--repeat",
            "5",
            "--warmup",
            "2",
            "--seed",
            "7",
            "--concurrent-assets",
            "1000",
            "--out",
            "scale.json",
            "--json",
        ])
        .expect("parse bench scale");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Scale(args),
            } => {
                assert_eq!(args.assets, 500_000);
                assert_eq!(args.dim, 256);
                assert_eq!(args.queries, 20);
                assert_eq!(args.repeat, 5);
                assert_eq!(args.warmup, 2);
                assert_eq!(args.seed, 7);
                assert_eq!(args.k, 10);
                assert_eq!(args.concurrent_assets, 1_000);
                assert_eq!(args.out, PathBuf::from("scale.json"));
                assert!(args.json);
            }
            other => panic!("expected `bench scale`, got {other:?}"),
        }
    }

    #[test]
    fn bench_scale_requires_a_report_path() {
        let error = parse(&["bench", "scale"]).expect_err("--out must be required");
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
    }

    #[test]
    fn bench_search_defaults_to_effective_strict_model_provenance() {
        let cli = parse(&["bench", "search"]).expect("parse bench search");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => {
                assert!(!args.require_real);
                assert!(!args.allow_deterministic);
                assert!(!args.query_cache);
                assert_eq!(args.first_card_ms, 50.0);
                assert!(args.require_real || !args.allow_deterministic);
            }
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_rejects_real_and_deterministic_flags_together() {
        let error = parse(&["bench", "search", "--require-real", "--allow-deterministic"])
            .expect_err("model provenance flags must conflict");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn bench_search_parses_query_cache() {
        let cli = parse(&["bench", "search", "--query-cache"]).expect("parse bench search");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => assert!(args.query_cache),
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_parses_query_cache_capacity() {
        let cli = parse(&[
            "bench",
            "search",
            "--query-cache",
            "--query-cache-capacity",
            "256",
        ])
        .expect("parse bench search");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => assert_eq!(args.query_cache_capacity, 256),
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_parses_channel_parallelism() {
        let cli =
            parse(&["bench", "search", "--channel-parallelism", "1"]).expect("parse bench search");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => assert_eq!(args.channel_parallelism, 1),
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_parses_real_ingest_during_measured_samples() {
        let cli = parse(&[
            "bench",
            "search",
            "--library",
            "library",
            "--during-ingest",
            "media",
            "--during-ingest-limit",
            "8",
        ])
        .expect("parse bench search --during-ingest");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => {
                assert_eq!(args.during_ingest, Some(PathBuf::from("media")));
                assert_eq!(args.during_ingest_limit, 8);
            }
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn search_ann_is_opt_in() {
        let cli = parse(&["search", "cachorro", "--library", "lib"]).expect("parse search");
        match cli.command {
            Command::Search(args) => assert!(!args.ann),
            other => panic!("expected `search`, got {other:?}"),
        }
    }

    #[test]
    fn search_parses_ann() {
        let cli = parse(&["search", "cachorro", "--library", "lib", "--ann"])
            .expect("parse search --ann");
        match cli.command {
            Command::Search(args) => assert!(args.ann),
            other => panic!("expected `search`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_parses_ann() {
        let cli = parse(&["bench", "search", "--ann"]).expect("parse bench search --ann");
        match cli.command {
            Command::Bench {
                action: BenchCommand::Search(args),
            } => assert!(args.ann),
            other => panic!("expected `bench search`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_rejects_ann_with_during_ingest() {
        let error = parse(&["bench", "search", "--ann", "--during-ingest", "media"])
            .expect_err("--ann and --during-ingest must conflict");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn ann_build_parses_space_model_and_json() {
        let cli = parse(&[
            "ann",
            "build",
            "--library",
            "lib",
            "--space",
            "visual",
            "--model",
            "embed.test.visual@1.0@fp16",
            "--json",
        ])
        .expect("parse ann build");
        match cli.command {
            Command::Ann {
                action: AnnCommand::Build(args),
            } => {
                assert_eq!(args.library, PathBuf::from("lib"));
                assert_eq!(args.space, AnnSpace::Visual);
                assert_eq!(args.space.as_str(), "visual");
                assert_eq!(args.space.to_space(), Space::Visual);
                assert_eq!(args.model.as_deref(), Some("embed.test.visual@1.0@fp16"));
                assert!(args.json);
            }
            other => panic!("expected `ann build`, got {other:?}"),
        }
    }

    #[test]
    fn ann_build_requires_a_space() {
        let error = parse(&["ann", "build", "--library", "lib"]).expect_err("--space is required");
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
    }

    #[test]
    fn ann_check_defaults_to_the_g2_recall_floor() {
        let cli = parse(&["ann", "check", "--library", "lib", "--space", "text"])
            .expect("parse ann check");
        match cli.command {
            Command::Ann {
                action: AnnCommand::Check(args),
            } => {
                assert_eq!(args.library, PathBuf::from("lib"));
                assert_eq!(args.space, AnnSpace::Text);
                assert_eq!(args.space.to_space(), Space::Text);
                assert!(args.model.is_none());
                assert_eq!(args.recall, 0.98);
                assert_eq!(args.k, 10);
                assert_eq!(args.queries, 50);
                assert_eq!(args.seed, 42);
                assert!(!args.json);
            }
            other => panic!("expected `ann check`, got {other:?}"),
        }
    }

    #[test]
    fn ann_check_parses_an_explicit_budget() {
        let cli = parse(&[
            "ann",
            "check",
            "--library",
            "lib",
            "--space",
            "visual",
            "--recall",
            "0.9",
            "--k",
            "5",
            "--queries",
            "20",
            "--seed",
            "7",
            "--json",
        ])
        .expect("parse ann check");
        match cli.command {
            Command::Ann {
                action: AnnCommand::Check(args),
            } => {
                assert_eq!(args.recall, 0.9);
                assert_eq!(args.k, 5);
                assert_eq!(args.queries, 20);
                assert_eq!(args.seed, 7);
                assert!(args.json);
            }
            other => panic!("expected `ann check`, got {other:?}"),
        }
    }

    #[test]
    fn bench_search_keeps_the_legacy_filter_values() {
        for (value, expected) in [
            ("none", BenchFilter::None),
            ("photo", BenchFilter::Photo),
            ("video", BenchFilter::Video),
            ("favorite", BenchFilter::Favorite),
        ] {
            let args = bench_search_args(&["--filter", value]);
            assert_eq!(args.filter, expected, "--filter {value}");
            assert_eq!(args.filter.to_string(), value);
        }
        assert_eq!(bench_search_args(&[]).filter, BenchFilter::None);
    }

    #[test]
    fn bench_search_parses_date_filter_ranges() {
        let closed = bench_search_args(&["--filter", "date:2020..2025"]);
        assert_eq!(
            closed.filter,
            BenchFilter::Date {
                start_year: Some(2020),
                end_year: Some(2025),
            }
        );
        assert_eq!(closed.filter.to_string(), "date:2020..2025");
        let range = closed
            .filter
            .date_range_ms()
            .expect("valid date filter")
            .expect("date filter present");
        assert_eq!(
            range.start_ms,
            Some(days_from_civil(2020, 1, 1) * MILLIS_PER_DAY)
        );
        assert_eq!(
            range.end_ms,
            Some(days_from_civil(2026, 1, 1) * MILLIS_PER_DAY - 1)
        );

        let open_end = bench_search_args(&["--filter", "date:2020.."]);
        assert_eq!(
            open_end.filter,
            BenchFilter::Date {
                start_year: Some(2020),
                end_year: None,
            }
        );
        let range = open_end.filter.date_range_ms().unwrap().unwrap();
        assert_eq!(
            range.start_ms,
            Some(days_from_civil(2020, 1, 1) * MILLIS_PER_DAY)
        );
        assert_eq!(range.end_ms, None);

        let open_start = bench_search_args(&["--filter", "date:..2025"]);
        assert_eq!(
            open_start.filter,
            BenchFilter::Date {
                start_year: None,
                end_year: Some(2025),
            }
        );
        let range = open_start.filter.date_range_ms().unwrap().unwrap();
        assert_eq!(range.start_ms, None);
        assert_eq!(
            range.end_ms,
            Some(days_from_civil(2026, 1, 1) * MILLIS_PER_DAY - 1)
        );

        assert_eq!(
            bench_search_args(&["--filter", "date:2020..2020"]).filter,
            BenchFilter::Date {
                start_year: Some(2020),
                end_year: Some(2020),
            }
        );
    }

    #[test]
    fn bench_search_rejects_invalid_date_filters() {
        for value in [
            "date:20x0..2025",
            "date:2025..2020",
            "date:..",
            "date:2020",
            "date2020..2025",
            "date:1899..2025",
            "date:2020..2101",
            "date:2020...2025",
        ] {
            let error = parse(&["bench", "search", "--filter", value])
                .expect_err(&format!("--filter {value} must be rejected"));
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::ValueValidation,
                "--filter {value}"
            );
        }
    }

    #[test]
    fn bench_search_parses_custom_latency_budgets() {
        let defaults = bench_search_args(&[]);
        assert_eq!(defaults.p50_ms, 60.0);
        assert_eq!(defaults.p95_ms, 150.0);

        let custom = bench_search_args(&["--p50-ms", "40", "--p95-ms", "250"]);
        assert_eq!(custom.p50_ms, 40.0);
        assert_eq!(custom.p95_ms, 250.0);

        let combined = bench_search_args(&[
            "--filter",
            "date:2020..2025",
            "--p50-ms",
            "60",
            "--p95-ms",
            "120",
        ]);
        assert_eq!(
            combined.filter,
            BenchFilter::Date {
                start_year: Some(2020),
                end_year: Some(2025),
            }
        );
        assert_eq!(combined.p50_ms, 60.0);
        assert_eq!(combined.p95_ms, 120.0);
    }

    #[test]
    fn space_report_parses_library_and_json() {
        let cli =
            parse(&["space", "report", "--library", "lib", "--json"]).expect("parse space report");
        match cli.command {
            Command::Space {
                action: SpaceCommand::Report(args),
            } => {
                assert_eq!(args.library, PathBuf::from("lib"));
                assert!(args.json);
            }
            other => panic!("expected `space report`, got {other:?}"),
        }
    }

    #[test]
    fn space_apply_parses_dry_run_and_hardlink() {
        let cli = parse(&[
            "space",
            "apply",
            "--library",
            "lib",
            "--dry-run",
            "--report",
            "out/report.json",
        ])
        .expect("parse space apply --dry-run");
        match cli.command {
            Command::Space {
                action: SpaceCommand::Apply(args),
            } => {
                assert_eq!(args.library, PathBuf::from("lib"));
                assert!(args.dry_run);
                assert!(!args.hardlink);
                assert_eq!(args.report, Some(PathBuf::from("out/report.json")));
                assert_eq!(args.journal, None);
            }
            other => panic!("expected `space apply`, got {other:?}"),
        }

        let cli = parse(&[
            "space",
            "apply",
            "--library",
            "lib",
            "--hardlink",
            "--journal",
            "out/journal.jsonl",
        ])
        .expect("parse space apply --hardlink");
        match cli.command {
            Command::Space {
                action: SpaceCommand::Apply(args),
            } => {
                assert!(args.hardlink);
                assert!(!args.dry_run);
                assert_eq!(args.journal, Some(PathBuf::from("out/journal.jsonl")));
            }
            other => panic!("expected `space apply`, got {other:?}"),
        }
    }

    #[test]
    fn space_undo_parses_journal() {
        let cli = parse(&[
            "space",
            "undo",
            "--library",
            "lib",
            "--journal",
            "out/journal.jsonl",
            "--json",
        ])
        .expect("parse space undo");
        match cli.command {
            Command::Space {
                action: SpaceCommand::Undo(args),
            } => {
                assert_eq!(args.library, PathBuf::from("lib"));
                assert_eq!(args.journal, PathBuf::from("out/journal.jsonl"));
                assert!(args.json);
            }
            other => panic!("expected `space undo`, got {other:?}"),
        }
    }
}
