//! Controlled synthetic scale benchmark for the UV2-103 engineering harness.
//!
//! This is deliberately separate from real-media acceptance and semantic evaluation: the corpus
//! and queries are deterministic synthetic `int8` vectors. Unfiltered searches use the resident
//! matrix fast path; filtered searches use the exact SQLite row-scan path. No embedding model is
//! constructed and no inference fallback is involved.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params, types::Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uv_core::{AssetFilter, DateRange, KnnQuery, ModelId, Space, UvError, VectorIndex};
use uv_db::{
    IndexGenerationRepo, SqliteResultExt, append_asset_filter_clauses, db_check, open_ro, open_rw,
};
use uv_index::SqliteVecIndex;
use uv_ml::detect_nvidia_cuda_hardware;
use uv_platform::configure_no_window;

use crate::cli::BenchScaleArgs;
use crate::metrics::LatencySummary;
use crate::report::write_json_pretty;

/// Synthetic model namespace. It is not a production model and never triggers inference.
pub const BENCH_SCALE_MODEL_ID: &str = "bench.synthetic.visual@1.0@int8";
const BENCH_SCALE_MODEL: ModelId = ModelId::new(BENCH_SCALE_MODEL_ID);
const VOLUME_ID: &str = "bench-scale-synthetic";
const BASE_TIMESTAMP_MS: i64 = 1_700_000_000_000;
const SELECTIVITY_PERCENTS: [f64; 4] = [0.0, 0.1, 1.0, 10.0];
const UNFILTERED_SEARCH_PATH: &str = "SqliteVecIndex::knn_matrix/resident_fp16_matrix_exact_cosine";
const FILTERED_SEARCH_PATH: &str = "SqliteVecIndex::knn/filtered_sqlite_row_scan_exact_cosine";
static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleReport {
    pub schema_version: u32,
    pub run_id: String,
    pub started_at_unix_ms: i64,
    pub finished_at_unix_ms: i64,
    pub benchmark_kind: String,
    pub dataset_source: String,
    pub query_source: String,
    pub measurement_scope: String,
    pub real_media: bool,
    pub semantic_quality_measured: bool,
    pub search_path: String,
    pub git: BenchScaleGitInfo,
    pub hardware: BenchScaleHardware,
    pub config: BenchScaleConfig,
    pub manifest: BenchScaleManifest,
    pub timings: BenchScaleTimings,
    pub cold: BTreeMap<String, BenchScaleColdResult>,
    pub warm: BTreeMap<String, BenchScaleScenarioResult>,
    pub concurrent_ingest: Option<ConcurrentIngestReport>,
    pub memory: BenchScaleMemory,
    pub cleanup: BenchScaleCleanup,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchScaleGitInfo {
    pub commit: String,
    pub dirty: Option<bool>,
    pub git_available: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchScaleHardware {
    pub os: String,
    pub arch: String,
    pub build_profile: String,
    pub logical_cpus: usize,
    pub cpu: Option<String>,
    pub nvidia_gpu_present: bool,
    pub gpu_name: Option<String>,
    pub gpu_capacity_mb: Option<u64>,
    pub gpu_driver_version: Option<String>,
    pub gpu_detail: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleConfig {
    pub assets: usize,
    pub initial_assets: usize,
    pub concurrent_assets: usize,
    pub dim: usize,
    pub queries: usize,
    pub repeat: usize,
    pub warmup: usize,
    pub measured_repeat: usize,
    pub seed: u64,
    pub k: usize,
    pub selectivity_percent: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorSpaceModelDimCount {
    pub space: String,
    pub model_id: String,
    pub dim: usize,
    pub dtype: String,
    pub vector_count: usize,
    pub payload_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleManifest {
    pub db_bytes: u64,
    pub wal_bytes: u64,
    pub total_db_bytes: u64,
    pub journal_mode: String,
    pub schema_version: u32,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub asset_count: usize,
    pub total_vectors: usize,
    pub vector_payload_bytes: u64,
    pub vectors_by_space: BTreeMap<String, usize>,
    pub vectors_by_space_model_dim: Vec<VectorSpaceModelDimCount>,
    pub model_id: String,
    pub dtype: String,
    pub corpus_sha256: String,
    pub queries_sha256: String,
    pub hash_algorithm: String,
    pub query_source_asset_ids: Vec<i64>,
    pub cold_matrix_cache_loads: u64,
    pub warm_matrix_cache_loads: u64,
    pub concurrent_matrix_cache_loads: u64,
    pub cold_definition: String,
    pub warm_definition: String,
    pub concurrent_definition: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleTimings {
    pub generation_ms: f64,
    pub query_generation_ms: f64,
    pub cold_search_ms: f64,
    pub warm_matrix_load_ms: f64,
    pub warm_search_ms: f64,
    pub concurrent_search_ms: f64,
    pub concurrent_ingest_write_ms: f64,
    pub db_verification_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleColdResult {
    pub search_path: String,
    pub index_open_ms: f64,
    pub matrix_load_ms: f64,
    pub matrix_resident_bytes: usize,
    pub matrix_cache_loads: u64,
    pub first_query_ms_including_open: f64,
    pub candidate_count: usize,
    pub actual_selectivity_percent: f64,
    pub latency: LatencySummary,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleScenarioResult {
    pub target_percent: f64,
    pub filter: String,
    pub search_path: String,
    pub matrix_resident: bool,
    pub matrix_resident_bytes: usize,
    pub candidate_count: usize,
    pub actual_selectivity_percent: f64,
    pub latency: LatencySummary,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchScaleConcurrentScenarioResult {
    pub target_percent: f64,
    pub filter: String,
    pub search_path: String,
    pub candidate_count_before: usize,
    pub candidate_count_after: usize,
    pub actual_selectivity_before_percent: f64,
    pub actual_selectivity_after_percent: f64,
    pub latency: LatencySummary,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConcurrentIngestReport {
    pub assets: usize,
    pub batches: usize,
    pub min_batch_size: usize,
    pub max_batch_size: usize,
    pub overlap_wall_ms: f64,
    pub write_ms: f64,
    pub search_calls: usize,
    pub measured_samples: usize,
    pub measured_samples_with_concurrent_write: usize,
    pub scenarios: BTreeMap<String, BenchScaleConcurrentScenarioResult>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchScaleMemoryReading {
    pub bytes: u64,
    pub available: bool,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchScaleMemory {
    pub total_vectors: u64,
    pub rss_before: BenchScaleMemoryReading,
    pub rss_after_initial_generation: BenchScaleMemoryReading,
    pub rss_after_search: BenchScaleMemoryReading,
    pub ram_bytes_per_vector: u64,
    pub ram_positive_delta_bytes_per_vector: u64,
    pub ram_measurement: String,
    pub vram_before_bytes: u64,
    pub vram_after_search_bytes: u64,
    pub vram_peak_bytes: u64,
    pub vram_bytes_per_vector: u64,
    pub vram_reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchScaleCleanup {
    pub temporary_files_removed: bool,
}

#[derive(Clone, Copy, Debug)]
struct ValidatedConfig {
    assets: usize,
    initial_assets: usize,
    concurrent_assets: usize,
    dim: usize,
    queries: usize,
    repeat: usize,
    warmup: usize,
    seed: u64,
    k: usize,
    total_calls: usize,
    measured_calls: usize,
}

impl ValidatedConfig {
    fn from_args(args: &BenchScaleArgs) -> Result<Self, UvError> {
        if args.assets == 0 {
            return Err(invalid("--assets must be greater than zero"));
        }
        if args.dim == 0 {
            return Err(invalid("--dim must be greater than zero"));
        }
        i64::try_from(args.dim).map_err(|_| invalid("--dim exceeds SQLite integer range"))?;
        if args.queries == 0 {
            return Err(invalid("--queries must be greater than zero"));
        }
        if args.repeat == 0 {
            return Err(invalid("--repeat must be greater than zero"));
        }
        if args.warmup >= args.repeat {
            return Err(invalid("--warmup must be smaller than --repeat"));
        }
        if args.k == 0 {
            return Err(invalid("--k must be greater than zero"));
        }
        if args.concurrent_assets >= args.assets {
            return Err(invalid(
                "--concurrent-assets must be smaller than --assets so cold search has a corpus",
            ));
        }
        let initial_assets = args.assets - args.concurrent_assets;
        if args.queries > initial_assets {
            return Err(invalid(
                "--queries cannot exceed the initial corpus available to cold search",
            ));
        }
        let measured_repeat = args.repeat - args.warmup;
        let total_calls = args
            .repeat
            .checked_mul(args.queries)
            .and_then(|value| value.checked_mul(SELECTIVITY_PERCENTS.len()))
            .ok_or_else(|| invalid("benchmark search sample count overflow"))?;
        let measured_calls = measured_repeat
            .checked_mul(args.queries)
            .and_then(|value| value.checked_mul(SELECTIVITY_PERCENTS.len()))
            .ok_or_else(|| invalid("benchmark search sample count overflow"))?;
        Ok(Self {
            assets: args.assets,
            initial_assets,
            concurrent_assets: args.concurrent_assets,
            dim: args.dim,
            queries: args.queries,
            repeat: args.repeat,
            warmup: args.warmup,
            seed: args.seed,
            k: args.k,
            total_calls,
            measured_calls,
        })
    }

    fn corpus_spec(self) -> CorpusSpec {
        CorpusSpec {
            total_assets: self.assets,
            dim: self.dim,
            seed: self.seed,
        }
    }

    fn public(self) -> BenchScaleConfig {
        BenchScaleConfig {
            assets: self.assets,
            initial_assets: self.initial_assets,
            concurrent_assets: self.concurrent_assets,
            dim: self.dim,
            queries: self.queries,
            repeat: self.repeat,
            warmup: self.warmup,
            measured_repeat: self.repeat - self.warmup,
            seed: self.seed,
            k: self.k,
            selectivity_percent: SELECTIVITY_PERCENTS.to_vec(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CorpusSpec {
    total_assets: usize,
    dim: usize,
    seed: u64,
}

#[derive(Debug)]
struct CorpusHasher(Sha256);

impl CorpusHasher {
    fn new(spec: CorpusSpec) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"uv-bench-scale-corpus-v1\0");
        hasher.update((spec.total_assets as u64).to_le_bytes());
        hasher.update((spec.dim as u64).to_le_bytes());
        hasher.update(spec.seed.to_le_bytes());
        hasher.update(BENCH_SCALE_MODEL_ID.as_bytes());
        Self(hasher)
    }

    fn add(&mut self, asset_id: u64, vector: &[u8]) {
        self.0.update(asset_id.to_le_bytes());
        self.0.update(vector);
    }

    fn finish(&self) -> String {
        sha256_hex(&self.0)
    }
}

fn sha256_hex(hasher: &Sha256) -> String {
    hex::encode(hasher.clone().finalize())
}

#[derive(Clone, Debug, PartialEq)]
struct SyntheticQuery {
    source_asset_id: i64,
    vector: Vec<u8>,
    vector_f32: Vec<f32>,
}

#[derive(Clone, Debug)]
struct SelectivityScenario {
    label: String,
    target_percent: f64,
    filter: Option<AssetFilter>,
    target_candidates: usize,
}

#[derive(Debug)]
struct WarmPhaseOutcome {
    scenarios: BTreeMap<String, BenchScaleScenarioResult>,
    matrix_load_ms: f64,
    matrix_cache_loads: u64,
}

#[derive(Debug)]
struct WriterOutcome {
    hasher: CorpusHasher,
    error: Option<String>,
    overlap_wall: Duration,
    write_time: Duration,
}

struct ScaleTempDir {
    path: PathBuf,
    cleaned: bool,
}

impl ScaleTempDir {
    fn new() -> Result<Self, UvError> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let counter = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "uv-cli-bench-scale-{}-{stamp}-{counter}",
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self {
            path,
            cleaned: false,
        })
    }

    fn cleanup(&mut self) -> Result<(), UvError> {
        if !self.cleaned {
            fs::remove_dir_all(&self.path)?;
            self.cleaned = true;
        }
        Ok(())
    }
}

impl Drop for ScaleTempDir {
    fn drop(&mut self) {
        if !self.cleaned {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Runs the synthetic exact-kNN scale harness and writes its JSON report.
///
/// This is an engineering complement to UV2-103. It does not ingest real media, invoke an
/// embedder, or measure semantic quality.
pub fn run_bench_scale(args: &BenchScaleArgs) -> Result<BenchScaleReport, UvError> {
    let config = ValidatedConfig::from_args(args)?;
    let started_at = uv_db::now_unix_ms();
    let run_id = make_run_id(started_at);
    let total_started = Instant::now();
    let mut temp = ScaleTempDir::new()?;
    let mut report = run_scale_inner(
        config,
        run_id,
        started_at,
        &temp.path.join("library.db"),
        total_started,
    )?;
    temp.cleanup()?;
    report.cleanup.temporary_files_removed = true;
    write_json_pretty(&args.out, &report)?;
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn run_scale_inner(
    config: ValidatedConfig,
    run_id: String,
    started_at: i64,
    db_path: &Path,
    total_started: Instant,
) -> Result<BenchScaleReport, UvError> {
    let rss_before = read_process_memory();
    let git = capture_git_info();
    let hardware = capture_hardware();
    let spec = config.corpus_spec();
    let mut corpus_hasher = CorpusHasher::new(spec);

    let generation_started = Instant::now();
    let mut conn = open_rw(db_path)?;
    populate_range(
        &mut conn,
        1,
        config.initial_assets,
        spec,
        true,
        &mut corpus_hasher,
    )?;
    drop(conn);
    let generation_ms = generation_started.elapsed().as_secs_f64() * 1000.0;
    let rss_after_generation = read_process_memory();

    let query_started = Instant::now();
    let (queries, queries_sha256) = generate_queries(config)?;
    let query_generation_ms = query_started.elapsed().as_secs_f64() * 1000.0;

    let initial_scenarios = build_selectivity_scenarios(config.initial_assets);
    let cold_started = Instant::now();
    let (cold, cold_matrix_cache_loads) =
        run_cold_phase(db_path, config, &queries, &initial_scenarios)?;
    let cold_search_ms = cold_started.elapsed().as_secs_f64() * 1000.0;

    let warm_started = Instant::now();
    let warm_outcome = run_warm_phase(db_path, config, &queries, &initial_scenarios)?;
    let warm_search_ms = warm_started.elapsed().as_secs_f64() * 1000.0;

    let (concurrent_ingest, concurrent_matrix_cache_loads, concurrent_search_ms) =
        if config.concurrent_assets == 0 {
            (None, 0, 0.0)
        } else {
            let started = Instant::now();
            let (report, hasher, loads) =
                run_concurrent_phase(db_path, config, &queries, corpus_hasher)?;
            corpus_hasher = hasher;
            (
                Some(report),
                loads,
                started.elapsed().as_secs_f64() * 1000.0,
            )
        };

    let rss_after_search = read_process_memory();
    checkpoint_database(db_path)?;
    let (manifest, db_verification_ms) = collect_manifest(
        db_path,
        &queries,
        corpus_hasher.finish(),
        queries_sha256,
        cold_matrix_cache_loads,
        warm_outcome.matrix_cache_loads,
        concurrent_matrix_cache_loads,
    )?;
    let memory = build_memory_report(
        rss_before.clone(),
        rss_after_generation,
        rss_after_search,
        manifest.total_vectors,
    );
    let finished_at = uv_db::now_unix_ms();

    Ok(BenchScaleReport {
        schema_version: 2,
        run_id,
        started_at_unix_ms: started_at,
        finished_at_unix_ms: finished_at,
        benchmark_kind: "synthetic_controlled_scale".to_owned(),
        dataset_source: "synthetic_controlled_int8".to_owned(),
        query_source: "synthetic_exact".to_owned(),
        measurement_scope: "engineering_scale_only".to_owned(),
        real_media: false,
        semantic_quality_measured: false,
        search_path: "unfiltered=SqliteVecIndex::knn_matrix;filtered=SqliteVecIndex::knn"
            .to_owned(),
        git,
        hardware,
        config: config.public(),
        manifest,
        timings: BenchScaleTimings {
            generation_ms,
            query_generation_ms,
            cold_search_ms,
            warm_matrix_load_ms: warm_outcome.matrix_load_ms,
            warm_search_ms,
            concurrent_search_ms,
            concurrent_ingest_write_ms: concurrent_ingest
                .as_ref()
                .map_or(0.0, |report| report.write_ms),
            db_verification_ms,
            total_ms: total_started.elapsed().as_secs_f64() * 1000.0,
        },
        cold,
        warm: warm_outcome.scenarios,
        concurrent_ingest,
        memory,
        cleanup: BenchScaleCleanup {
            temporary_files_removed: false,
        },
    })
}

fn populate_range(
    conn: &mut Connection,
    start_id: u64,
    count: usize,
    spec: CorpusSpec,
    create_volume: bool,
    hasher: &mut CorpusHasher,
) -> Result<usize, UvError> {
    let end_id = start_id
        .checked_add(count as u64)
        .and_then(|value| value.checked_sub(1))
        .ok_or_else(|| invalid("synthetic asset id overflow"))?;
    if count > 0 {
        i64::try_from(end_id).map_err(|_| invalid("synthetic asset id exceeds SQLite i64"))?;
    }
    let generation = IndexGenerationRepo::current_write_generation(conn)?;
    let dim =
        i64::try_from(spec.dim).map_err(|_| invalid("vector dimension exceeds SQLite i64"))?;
    let tx = conn.transaction().map_db()?;
    if create_volume {
        tx.execute(
            "INSERT INTO volumes (id, label, kind, state)
             VALUES (?1, 'Synthetic scale benchmark', 'fixed', 'online')",
            params![VOLUME_ID],
        )
        .map_db()?;
    }

    let mut vector = Vec::with_capacity(spec.dim);
    let inserted = {
        let mut asset_stmt = tx
            .prepare(
                "INSERT INTO assets (
                   id, volume_id, rel_path, file_name, ext, kind, mime, size_bytes,
                   mtime_ns, width, height, captured_at, status, indexed_at, created_at, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, 'jpg', 'photo', 'image/jpeg', ?5,
                           ?6, 1, 1, ?7, 'ready', ?7, ?7, ?7)",
            )
            .map_db()?;
        let mut vector_stmt = tx
            .prepare("INSERT INTO vec_visual (embedding) VALUES (?1)")
            .map_db()?;
        let mut map_stmt = tx
            .prepare(
                "INSERT INTO vec_map (
                   space, vec_rowid, ref_kind, asset_id, model_id, dim, created_at, generation
                 ) VALUES ('visual', ?1, 'photo', ?2, ?3, ?4, ?5, ?6)",
            )
            .map_db()?;

        for offset in 0..count {
            let asset_u64 = start_id + offset as u64;
            let asset_id = i64::try_from(asset_u64)
                .map_err(|_| invalid("synthetic asset id exceeds SQLite i64"))?;
            let captured_at = BASE_TIMESTAMP_MS
                .checked_add(asset_id)
                .ok_or_else(|| invalid("synthetic capture timestamp overflow"))?;
            let rel_path = format!("synthetic/{asset_id:08}.jpg");
            asset_stmt
                .execute(params![
                    asset_id,
                    VOLUME_ID,
                    rel_path,
                    format!("{asset_id:08}.jpg"),
                    dim,
                    captured_at,
                    captured_at,
                ])
                .map_db()?;

            synthetic_vector_into(spec.seed, asset_u64, spec.dim, &mut vector);
            vector_stmt.execute(params![vector.as_slice()]).map_db()?;
            let vec_rowid = tx.last_insert_rowid();
            map_stmt
                .execute(params![
                    vec_rowid,
                    asset_id,
                    BENCH_SCALE_MODEL_ID,
                    dim,
                    captured_at,
                    generation,
                ])
                .map_db()?;
            hasher.add(asset_u64, &vector);
        }
        count
    };

    if inserted > 0 {
        let end_id =
            i64::try_from(end_id).map_err(|_| invalid("synthetic asset id exceeds SQLite i64"))?;
        tx.execute(
            "UPDATE index_generations
             SET asset_count = ?1, vector_count = ?1
             WHERE id = ?2 AND state = 'published'",
            params![end_id, generation],
        )
        .map_db()?;
    }
    tx.commit().map_db()?;
    Ok(inserted)
}

fn synthetic_vector_into(seed: u64, asset_id: u64, dim: usize, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(dim);
    let mut state = mix64(
        seed ^ asset_id.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32) ^ 0x243f_6a88_85a3_08d3,
    );
    while out.len() < dim {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = mix64(state);
        for _ in 0..8.min(dim - out.len()) {
            out.push(value as u8);
            value >>= 8;
        }
    }
}

fn synthetic_vector(seed: u64, asset_id: u64, dim: usize) -> Vec<u8> {
    let mut vector = Vec::with_capacity(dim);
    synthetic_vector_into(seed, asset_id, dim, &mut vector);
    vector
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn generate_queries(config: ValidatedConfig) -> Result<(Vec<SyntheticQuery>, String), UvError> {
    let mut queries = Vec::with_capacity(config.queries);
    let mut hasher = Sha256::new();
    hasher.update(b"uv-bench-scale-queries-v1\0");
    hasher.update(config.seed.to_le_bytes());
    hasher.update((config.dim as u64).to_le_bytes());
    for index in 0..config.queries {
        let source_asset_id = (index as u64 + 1)
            .checked_mul(config.initial_assets as u64)
            .and_then(|value| value.checked_div(config.queries as u64))
            .ok_or_else(|| invalid("query source asset id overflow"))?;
        let vector = synthetic_vector(config.seed, source_asset_id, config.dim);
        hasher.update(source_asset_id.to_le_bytes());
        hasher.update(&vector);
        let vector_f32 = vector.iter().map(|&byte| f32::from(byte as i8)).collect();
        queries.push(SyntheticQuery {
            source_asset_id: i64::try_from(source_asset_id)
                .map_err(|_| invalid("query source asset id exceeds SQLite i64"))?,
            vector,
            vector_f32,
        });
    }
    Ok((queries, sha256_hex(&hasher)))
}

fn build_selectivity_scenarios(total_vectors: usize) -> Vec<SelectivityScenario> {
    SELECTIVITY_PERCENTS
        .iter()
        .map(|&target_percent| {
            let target_candidates = selectivity_target(total_vectors, target_percent);
            let filter = if target_percent == 0.0 {
                None
            } else {
                let end_id = i64::try_from(target_candidates).unwrap_or(i64::MAX);
                Some(AssetFilter {
                    date: Some(DateRange {
                        start_ms: Some(BASE_TIMESTAMP_MS.saturating_add(1)),
                        end_ms: Some(BASE_TIMESTAMP_MS.saturating_add(end_id)),
                    }),
                    ..AssetFilter::default()
                })
            };
            SelectivityScenario {
                label: selectivity_label(target_percent),
                target_percent,
                filter,
                target_candidates,
            }
        })
        .collect()
}

fn selectivity_target(total_vectors: usize, percent: f64) -> usize {
    if percent == 0.0 {
        return total_vectors;
    }
    let rounded = (total_vectors as f64 * percent / 100.0).round() as usize;
    rounded.clamp(1, total_vectors)
}

fn selectivity_label(percent: f64) -> String {
    if percent == 0.0 {
        "all".to_owned()
    } else {
        format!("{percent}%")
    }
}

fn run_cold_phase(
    db_path: &Path,
    config: ValidatedConfig,
    queries: &[SyntheticQuery],
    scenarios: &[SelectivityScenario],
) -> Result<(BTreeMap<String, BenchScaleColdResult>, u64), UvError> {
    let mut reports = BTreeMap::new();
    let mut matrix_cache_loads = 0_u64;
    for scenario in scenarios {
        let open_started = Instant::now();
        let index = SqliteVecIndex::new(open_ro(db_path)?);
        let index_open_ms = open_started.elapsed().as_secs_f64() * 1000.0;
        let matrix_load_started = Instant::now();
        if scenario.filter.is_none() {
            let _ = index.load_matrix(Space::Visual)?;
        }
        let matrix_load_ms = matrix_load_started.elapsed().as_secs_f64() * 1000.0;
        let matrix_resident_bytes = index.matrix_bytes(Space::Visual)?;
        let candidate_count = index.with_conn(|conn| {
            let generation = IndexGenerationRepo::published_generation(conn)?;
            count_candidates(conn, generation, scenario.filter.as_ref())
        })?;
        let mut samples = Vec::with_capacity(queries.len());
        let mut first_query_ms = 0.0;
        for (query_index, query) in queries.iter().enumerate() {
            let started = Instant::now();
            let _ = execute_knn(&index, config, query, scenario.filter.as_ref())?;
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            if query_index == 0 {
                first_query_ms = index_open_ms + matrix_load_ms + elapsed;
            }
            samples.push(elapsed);
        }
        let stats = index.matrix_cache_stats()?;
        matrix_cache_loads += stats.loads;
        reports.insert(
            scenario.label.clone(),
            BenchScaleColdResult {
                search_path: search_path_for_filter(scenario.filter.as_ref()).to_owned(),
                index_open_ms,
                matrix_load_ms,
                matrix_resident_bytes,
                matrix_cache_loads: stats.loads,
                first_query_ms_including_open: first_query_ms,
                candidate_count,
                actual_selectivity_percent: percent_of(candidate_count, config.initial_assets),
                latency: LatencySummary::from_samples(&samples),
            },
        );
        if candidate_count != scenario.target_candidates {
            return Err(UvError::Database(format!(
                "synthetic selectivity {} expected {} candidates, found {candidate_count}",
                scenario.label, scenario.target_candidates
            )));
        }
    }
    Ok((reports, matrix_cache_loads))
}

fn run_warm_phase(
    db_path: &Path,
    config: ValidatedConfig,
    queries: &[SyntheticQuery],
    scenarios: &[SelectivityScenario],
) -> Result<WarmPhaseOutcome, UvError> {
    let index = SqliteVecIndex::new(open_ro(db_path)?);
    let matrix_load_started = Instant::now();
    let _ = index.load_matrix(Space::Visual)?;
    let matrix_load_ms = matrix_load_started.elapsed().as_secs_f64() * 1000.0;
    let matrix_resident_bytes = index.matrix_bytes(Space::Visual)?;
    let generation = index.with_conn(IndexGenerationRepo::published_generation)?;
    let mut reports = BTreeMap::new();
    let mut samples_by_scenario: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for scenario in scenarios {
        let candidate_count =
            index.with_conn(|conn| count_candidates(conn, generation, scenario.filter.as_ref()))?;
        let samples = samples_by_scenario
            .entry(scenario.label.clone())
            .or_default();
        samples.reserve(config.measured_calls / scenarios.len());
        reports.insert(
            scenario.label.clone(),
            BenchScaleScenarioResult {
                target_percent: scenario.target_percent,
                filter: filter_description(scenario.filter.as_ref()),
                search_path: search_path_for_filter(scenario.filter.as_ref()).to_owned(),
                matrix_resident: scenario.filter.is_none(),
                matrix_resident_bytes: if scenario.filter.is_none() {
                    matrix_resident_bytes
                } else {
                    0
                },
                candidate_count,
                actual_selectivity_percent: percent_of(candidate_count, config.initial_assets),
                latency: LatencySummary::default(),
            },
        );
    }

    for repeat in 0..config.repeat {
        for scenario in scenarios {
            for query in queries {
                let started = Instant::now();
                let _ = execute_knn(&index, config, query, scenario.filter.as_ref())?;
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                if repeat >= config.warmup {
                    samples_by_scenario
                        .get_mut(&scenario.label)
                        .expect("scenario samples were initialized")
                        .push(elapsed);
                }
            }
        }
    }

    for (label, samples) in samples_by_scenario {
        reports
            .get_mut(&label)
            .expect("scenario report was initialized")
            .latency = LatencySummary::from_samples(&samples);
    }
    Ok(WarmPhaseOutcome {
        scenarios: reports,
        matrix_load_ms,
        matrix_cache_loads: index.matrix_cache_stats()?.loads,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_concurrent_phase(
    db_path: &Path,
    config: ValidatedConfig,
    queries: &[SyntheticQuery],
    corpus_hasher: CorpusHasher,
) -> Result<(ConcurrentIngestReport, CorpusHasher, u64), UvError> {
    let final_scenarios = build_selectivity_scenarios(config.assets);
    let mut writer_conn = open_rw(db_path)?;
    let index = SqliteVecIndex::new(open_ro(db_path)?);
    let generation = index.with_conn(IndexGenerationRepo::published_generation)?;
    let before_counts = final_scenarios
        .iter()
        .map(|scenario| {
            index.with_conn(|conn| count_candidates(conn, generation, scenario.filter.as_ref()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let batch_count = config.concurrent_assets.min(config.measured_calls);
    let base_batch_size = config.concurrent_assets / batch_count;
    let remainder = config.concurrent_assets % batch_count;
    let start_barrier = Barrier::new(2);
    let finish_barrier = Barrier::new(2);
    let spec = config.corpus_spec();
    let mut samples_by_scenario: BTreeMap<String, Vec<f64>> = final_scenarios
        .iter()
        .map(|scenario| (scenario.label.clone(), Vec::new()))
        .collect();
    let mut search_error = None;
    let mut measured_call_index = 0_usize;
    let mut measured_samples_with_write = 0_usize;

    let writer_outcome = thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut hasher = corpus_hasher;
            let mut error = None;
            let mut write_time = Duration::ZERO;
            let mut overlap_start = None;
            let mut next_id = config.initial_assets as u64 + 1;
            for batch_index in 0..batch_count {
                start_barrier.wait();
                if overlap_start.is_none() {
                    overlap_start = Some(Instant::now());
                }
                let batch_size = base_batch_size + usize::from(batch_index < remainder);
                if error.is_none() {
                    let started = Instant::now();
                    match populate_range(
                        &mut writer_conn,
                        next_id,
                        batch_size,
                        spec,
                        false,
                        &mut hasher,
                    ) {
                        Ok(inserted) => next_id += inserted as u64,
                        Err(failure) => error = Some(failure.to_string()),
                    }
                    write_time += started.elapsed();
                }
                finish_barrier.wait();
            }
            WriterOutcome {
                hasher,
                error,
                overlap_wall: overlap_start.map_or(Duration::ZERO, |started| started.elapsed()),
                write_time,
            }
        });

        for repeat in 0..config.repeat {
            for scenario in &final_scenarios {
                for query in queries {
                    let measured = repeat >= config.warmup;
                    let has_batch = measured && measured_call_index < batch_count;
                    if has_batch {
                        start_barrier.wait();
                    }
                    if search_error.is_none() {
                        let started = Instant::now();
                        match execute_knn(&index, config, query, scenario.filter.as_ref()) {
                            Ok(_) => {
                                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                                if measured {
                                    samples_by_scenario
                                        .get_mut(&scenario.label)
                                        .expect("scenario samples were initialized")
                                        .push(elapsed);
                                    if has_batch {
                                        measured_samples_with_write += 1;
                                    }
                                }
                            }
                            Err(failure) => search_error = Some(failure),
                        }
                    }
                    if has_batch {
                        finish_barrier.wait();
                        if let Err(failure) = index.invalidate_matrix(Space::Visual) {
                            search_error = Some(failure);
                        }
                    }
                    if measured {
                        measured_call_index += 1;
                    }
                }
            }
        }
        writer.join().expect("concurrent ingest worker panicked")
    });

    if let Some(error) = writer_outcome.error {
        return Err(UvError::Database(format!(
            "synthetic concurrent ingest failed: {error}"
        )));
    }
    if let Some(error) = search_error {
        return Err(error);
    }

    let after_counts = final_scenarios
        .iter()
        .map(|scenario| {
            index.with_conn(|conn| count_candidates(conn, generation, scenario.filter.as_ref()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut scenario_reports = BTreeMap::new();
    for (scenario, (before, after)) in final_scenarios
        .iter()
        .zip(before_counts.into_iter().zip(after_counts))
    {
        let latency = LatencySummary::from_samples(
            samples_by_scenario
                .get(&scenario.label)
                .expect("scenario samples were initialized"),
        );
        scenario_reports.insert(
            scenario.label.clone(),
            BenchScaleConcurrentScenarioResult {
                target_percent: scenario.target_percent,
                filter: filter_description(scenario.filter.as_ref()),
                search_path: search_path_for_filter(scenario.filter.as_ref()).to_owned(),
                candidate_count_before: before,
                candidate_count_after: after,
                actual_selectivity_before_percent: percent_of(before, config.initial_assets),
                actual_selectivity_after_percent: percent_of(after, config.assets),
                latency,
            },
        );
    }
    let measured_samples = samples_by_scenario.values().map(Vec::len).sum();
    let report = ConcurrentIngestReport {
        assets: config.concurrent_assets,
        batches: batch_count,
        min_batch_size: base_batch_size,
        max_batch_size: base_batch_size + usize::from(remainder > 0),
        overlap_wall_ms: writer_outcome.overlap_wall.as_secs_f64() * 1000.0,
        write_ms: writer_outcome.write_time.as_secs_f64() * 1000.0,
        search_calls: config.total_calls,
        measured_samples,
        measured_samples_with_concurrent_write: measured_samples_with_write,
        scenarios: scenario_reports,
    };
    Ok((
        report,
        writer_outcome.hasher,
        index.matrix_cache_stats()?.loads,
    ))
}

fn execute_knn(
    index: &SqliteVecIndex,
    config: ValidatedConfig,
    query: &SyntheticQuery,
    filter: Option<&AssetFilter>,
) -> Result<usize, UvError> {
    if filter.is_none() {
        return Ok(index
            .knn_matrix(Space::Visual, &query.vector_f32, config.k)?
            .len());
    }
    let neighbors = index.knn(&KnnQuery {
        space: Space::Visual,
        model: BENCH_SCALE_MODEL,
        vector: &query.vector,
        dim: config.dim,
        k: config.k,
        filter,
    })?;
    Ok(neighbors.len())
}

fn search_path_for_filter(filter: Option<&AssetFilter>) -> &'static str {
    if filter.is_none() {
        UNFILTERED_SEARCH_PATH
    } else {
        FILTERED_SEARCH_PATH
    }
}

fn count_candidates(
    conn: &Connection,
    generation: i64,
    filter: Option<&AssetFilter>,
) -> Result<usize, UvError> {
    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.generation = ?3".to_owned(),
    ];
    let mut args: Vec<Value> = vec![
        Value::Text(Space::Visual.as_str().to_owned()),
        Value::Text(BENCH_SCALE_MODEL_ID.to_owned()),
        Value::Integer(generation),
    ];
    if let Some(filter) = filter {
        append_asset_filter_clauses(filter, &mut clauses, &mut args);
    }
    let sql = format!(
        "SELECT COUNT(*)
         FROM vec_map m
         JOIN vec_visual v ON v.rowid = m.vec_rowid
         JOIN assets a ON a.id = m.asset_id
         WHERE {}",
        clauses.join(" AND ")
    );
    let count: i64 = conn
        .query_row(&sql, rusqlite::params_from_iter(args), |row| row.get(0))
        .map_db()?;
    usize::try_from(count.max(0)).map_err(|_| invalid("negative synthetic vector count"))
}

fn filter_description(filter: Option<&AssetFilter>) -> String {
    if filter.is_some() {
        "captured_at_range".to_owned()
    } else {
        "none".to_owned()
    }
}

fn percent_of(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        part as f64 * 100.0 / total as f64
    }
}

fn checkpoint_database(db_path: &Path) -> Result<(), UvError> {
    let conn = open_rw(db_path)?;
    let _: (i64, i64, i64) = conn
        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .map_db()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_manifest(
    db_path: &Path,
    queries: &[SyntheticQuery],
    corpus_sha256: String,
    queries_sha256: String,
    cold_matrix_cache_loads: u64,
    warm_matrix_cache_loads: u64,
    concurrent_matrix_cache_loads: u64,
) -> Result<(BenchScaleManifest, f64), UvError> {
    let started = Instant::now();
    let conn = open_ro(db_path)?;
    let check = db_check(&conn)?;
    let generation = IndexGenerationRepo::published_generation(&conn)?;
    let asset_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM assets", [], |row| row.get(0))
        .map_db()?;
    let mut vectors_by_space: BTreeMap<String, usize> =
        [("visual", 0), ("audio", 0), ("text", 0), ("face", 0)]
            .into_iter()
            .map(|(space, count)| (space.to_owned(), count))
            .collect();
    let mut grouped: BTreeMap<(String, String, usize), (usize, u64)> = BTreeMap::new();
    for (space, table) in [
        (Space::Visual, "vec_visual"),
        (Space::Audio, "vec_audio"),
        (Space::Text, "vec_text"),
        (Space::Face, "vec_face"),
    ] {
        let sql = format!(
            "SELECT m.model_id, m.dim, COUNT(*), COALESCE(SUM(LENGTH(v.embedding)), 0)
             FROM vec_map m
             JOIN {table} v ON v.rowid = m.vec_rowid
             WHERE m.space = ?1 AND m.generation = ?2
             GROUP BY m.model_id, m.dim"
        );
        let mut stmt = conn.prepare(&sql).map_db()?;
        let mut rows = stmt.query(params![space.as_str(), generation]).map_db()?;
        while let Some(row) = rows.next().map_db()? {
            let model_id: String = row.get(0).map_db()?;
            let dim: i64 = row.get(1).map_db()?;
            let count: i64 = row.get(2).map_db()?;
            let payload_bytes: i64 = row.get(3).map_db()?;
            let dim = usize::try_from(dim.max(0))
                .map_err(|_| invalid("negative synthetic vector dimension"))?;
            let count = usize::try_from(count.max(0))
                .map_err(|_| invalid("negative synthetic vector count"))?;
            let payload_bytes = u64::try_from(payload_bytes.max(0))
                .map_err(|_| invalid("negative synthetic vector payload"))?;
            *vectors_by_space
                .get_mut(space.as_str())
                .expect("all vector spaces were initialized") += count;
            let entry = grouped
                .entry((space.as_str().to_owned(), model_id, dim))
                .or_insert((0, 0));
            entry.0 += count;
            entry.1 += payload_bytes;
        }
    }
    let vectors_by_space_model_dim: Vec<VectorSpaceModelDimCount> = grouped
        .into_iter()
        .map(
            |((space, model_id, dim), (vector_count, payload_bytes))| VectorSpaceModelDimCount {
                space,
                model_id,
                dim,
                dtype: "int8".to_owned(),
                vector_count,
                payload_bytes,
            },
        )
        .collect();
    let total_vectors = vectors_by_space.values().sum();
    let vector_payload_bytes = vectors_by_space_model_dim
        .iter()
        .map(|entry| entry.payload_bytes)
        .sum();
    let db_bytes = fs::metadata(db_path)?.len();
    let wal_path = PathBuf::from(format!("{}-wal", db_path.display()));
    let wal_bytes = fs::metadata(wal_path).map_or(0, |metadata| metadata.len());
    let manifest = BenchScaleManifest {
        db_bytes,
        wal_bytes,
        total_db_bytes: db_bytes + wal_bytes,
        journal_mode: check.journal_mode,
        schema_version: check.schema_version,
        integrity_ok: check.integrity_ok,
        foreign_keys_ok: check.foreign_keys_ok,
        asset_count: usize::try_from(asset_count.max(0))
            .map_err(|_| invalid("negative synthetic asset count"))?,
        total_vectors,
        vector_payload_bytes,
        vectors_by_space,
        vectors_by_space_model_dim,
        model_id: BENCH_SCALE_MODEL_ID.to_owned(),
        dtype: "int8".to_owned(),
        corpus_sha256,
        queries_sha256,
        hash_algorithm: "sha256".to_owned(),
        query_source_asset_ids: queries.iter().map(|query| query.source_asset_id).collect(),
        cold_matrix_cache_loads,
        warm_matrix_cache_loads,
        concurrent_matrix_cache_loads,
        cold_definition: "fresh_read_connection_per_scenario_os_cache_not_purged".to_owned(),
        warm_definition: "same_read_connection_after_discarded_warmup_passes".to_owned(),
        concurrent_definition:
            "writer_batch_and_knn_released_together_by_barrier_matrix_invalidated_after_each_batch"
                .to_owned(),
    };
    Ok((manifest, started.elapsed().as_secs_f64() * 1000.0))
}

fn build_memory_report(
    rss_before: BenchScaleMemoryReading,
    rss_after_generation: BenchScaleMemoryReading,
    rss_after_search: BenchScaleMemoryReading,
    total_vectors: usize,
) -> BenchScaleMemory {
    let total_vectors = total_vectors as u64;
    let ram_bytes_per_vector = rss_after_search
        .bytes
        .checked_div(total_vectors)
        .unwrap_or(0);
    let positive_delta = rss_after_search.bytes.saturating_sub(rss_before.bytes);
    BenchScaleMemory {
        total_vectors,
        rss_before,
        rss_after_initial_generation: rss_after_generation,
        rss_after_search,
        ram_bytes_per_vector,
        ram_positive_delta_bytes_per_vector: positive_delta.checked_div(total_vectors).unwrap_or(0),
        ram_measurement: "process_rss_after_search_div_total_vectors".to_owned(),
        vram_before_bytes: 0,
        vram_after_search_bytes: 0,
        vram_peak_bytes: 0,
        vram_bytes_per_vector: 0,
        vram_reason: "no_cuda_model_loaded_synthetic_cpu_exact_knn".to_owned(),
    }
}

fn read_process_memory() -> BenchScaleMemoryReading {
    if cfg!(windows) {
        if let Some(bytes) = read_windows_rss_bytes() {
            return BenchScaleMemoryReading {
                bytes,
                available: true,
                source: "tasklist".to_owned(),
            };
        }
    } else if let Some(bytes) = read_linux_rss_bytes() {
        return BenchScaleMemoryReading {
            bytes,
            available: true,
            source: "proc_self_status".to_owned(),
        };
    } else if let Some(bytes) = read_ps_rss_bytes() {
        return BenchScaleMemoryReading {
            bytes,
            available: true,
            source: "ps".to_owned(),
        };
    }
    BenchScaleMemoryReading {
        bytes: 0,
        available: false,
        source: "unavailable".to_owned(),
    }
}

fn read_windows_rss_bytes() -> Option<u64> {
    let filter = format!("PID eq {}", std::process::id());
    let output = run_command("tasklist", &["/FI", &filter, "/FO", "CSV", "/NH"])?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let field = text.lines().find(|line| !line.trim().is_empty())?;
    let value = field.rsplit(',').next()?.trim().trim_matches('"');
    let kilobytes = value
        .trim_end_matches(" K")
        .replace(['.', ','], "")
        .parse::<u64>()
        .ok()?;
    Some(kilobytes.saturating_mul(1024))
}

fn read_linux_rss_bytes() -> Option<u64> {
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(value) = line.strip_prefix("VmRSS:") {
                let kilobytes = value.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kilobytes.saturating_mul(1024));
            }
        }
    }
    None
}

fn read_ps_rss_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let output = run_command("ps", &["-o", "rss=", "-p", &pid])?;
    if !output.status.success() {
        return None;
    }
    let kilobytes = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kilobytes.saturating_mul(1024))
}

fn capture_hardware() -> BenchScaleHardware {
    let gpu = detect_nvidia_cuda_hardware();
    BenchScaleHardware {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        build_profile: if cfg!(debug_assertions) {
            "dev".to_owned()
        } else {
            "release".to_owned()
        },
        logical_cpus: std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(0),
        cpu: capture_cpu(),
        nvidia_gpu_present: gpu.nvidia_gpu_present,
        gpu_name: gpu.gpu_name,
        gpu_capacity_mb: gpu.vram_mb,
        gpu_driver_version: gpu.driver_version,
        gpu_detail: gpu.detail,
    }
}

fn capture_cpu() -> Option<String> {
    if cfg!(windows)
        && let Some(value) = std::env::var_os("PROCESSOR_IDENTIFIER")
    {
        let value = value.to_string_lossy().trim().to_owned();
        return (!value.is_empty()).then_some(value);
    }
    if !cfg!(windows)
        && let Ok(text) = fs::read_to_string("/proc/cpuinfo")
    {
        for line in text.lines() {
            if let Some(value) = line.strip_prefix("model name") {
                let value = value.split_once(':').map_or(value, |(_, value)| value);
                let value = value.trim();
                if !value.is_empty() {
                    return Some(value.to_owned());
                }
            }
        }
    }
    run_command("sysctl", &["-n", "machdep.cpu.brand_string"])
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn capture_git_info() -> BenchScaleGitInfo {
    let code_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")));
    capture_git_info_at(code_root)
}

fn capture_git_info_at(code_root: &Path) -> BenchScaleGitInfo {
    let repository_root = run_git_at(code_root, &["rev-parse", "--show-toplevel"])
        .as_ref()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout.clone()).ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let commit_output = repository_root
        .as_deref()
        .and_then(|root| run_git_at(root, &["rev-parse", "HEAD"]));
    let commit = commit_output
        .as_ref()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout.clone()).ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let dirty = repository_root
        .as_deref()
        .and_then(|root| run_git_at(root, &["status", "--porcelain", "--untracked-files=normal"]))
        .filter(|output| output.status.success())
        .map(|output| !output.stdout.is_empty());
    BenchScaleGitInfo {
        commit: commit.unwrap_or_else(|| "unknown".to_owned()),
        git_available: commit_output.is_some_and(|output| output.status.success()),
        dirty,
    }
}

fn run_git_at(code_root: &Path, args: &[&str]) -> Option<Output> {
    let mut command = Command::new("git");
    command.args(args);
    command.current_dir(code_root);
    configure_no_window(&mut command);
    command.output().ok()
}

fn run_command(program: &str, args: &[&str]) -> Option<Output> {
    let mut command = Command::new(program);
    command.args(args);
    configure_no_window(&mut command);
    command.output().ok()
}

fn make_run_id(timestamp_unix_ms: i64) -> String {
    let counter = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "uv-scale-{timestamp_unix_ms}-{}-{counter}",
        std::process::id()
    )
}

fn invalid(message: &str) -> UvError {
    UvError::InvalidInput(message.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use uv_db::open_in_memory;

    fn test_config(assets: usize, concurrent_assets: usize) -> ValidatedConfig {
        ValidatedConfig {
            assets,
            initial_assets: assets - concurrent_assets,
            concurrent_assets,
            dim: 32,
            queries: 4,
            repeat: 2,
            warmup: 1,
            seed: 42,
            k: 5,
            total_calls: 2 * 4 * 4,
            measured_calls: 4 * 4,
        }
    }

    #[test]
    fn synthetic_vectors_and_queries_are_deterministic() {
        let first = synthetic_vector(42, 17, 256);
        let second = synthetic_vector(42, 17, 256);
        assert_eq!(first, second);
        assert_eq!(first.len(), 256);
        assert_ne!(first, synthetic_vector(43, 17, 256));
        assert_ne!(first, synthetic_vector(42, 18, 256));

        let config = test_config(2_000, 0);
        let (queries, hash) = generate_queries(config).expect("generate queries");
        let (again, again_hash) = generate_queries(config).expect("generate queries again");
        assert_eq!(hash, again_hash);
        assert_eq!(queries, again);
        assert_eq!(queries.len(), config.queries);
        for query in &queries {
            assert_eq!(
                query.vector,
                synthetic_vector(config.seed, query.source_asset_id as u64, config.dim)
            );
        }
    }

    #[test]
    fn sqlite_generation_has_expected_counts_selectivity_and_exact_self_match() {
        let config = test_config(2_000, 0);
        let spec = config.corpus_spec();
        let mut conn = open_in_memory().expect("migrated in-memory database");
        let mut hasher = CorpusHasher::new(spec);
        assert_eq!(
            populate_range(&mut conn, 1, config.assets, spec, true, &mut hasher).unwrap(),
            2_000
        );
        let index = SqliteVecIndex::new(conn);
        let stats = index.stats().unwrap();
        assert_eq!(stats.visual_count, 2_000);
        assert_eq!(stats.audio_count, 0);
        assert_eq!(stats.text_count, 0);
        assert_eq!(stats.face_count, 0);

        let generation = index
            .with_conn(IndexGenerationRepo::published_generation)
            .unwrap();
        let expected = [("all", 2_000), ("0.1%", 2), ("1%", 20), ("10%", 200)];
        for scenario in build_selectivity_scenarios(config.assets) {
            let count = index
                .with_conn(|conn| count_candidates(conn, generation, scenario.filter.as_ref()))
                .unwrap();
            assert_eq!(
                count,
                expected
                    .iter()
                    .find(|(label, _)| *label == scenario.label)
                    .unwrap()
                    .1
            );
        }

        let query = synthetic_vector(config.seed, 1, config.dim);
        let neighbors = index
            .knn(&KnnQuery {
                space: Space::Visual,
                model: BENCH_SCALE_MODEL,
                vector: &query,
                dim: config.dim,
                k: 5,
                filter: None,
            })
            .unwrap();
        assert_eq!(neighbors[0].vec_rowid, 1);
        assert!(neighbors[0].distance < 1e-5);
        assert_eq!(index.matrix_cache_stats().unwrap().loads, 0);

        let _ = index.load_matrix(Space::Visual).unwrap();
        let query_f32: Vec<f32> = query.iter().map(|&byte| f32::from(byte as i8)).collect();
        let matrix_neighbors = index.knn_matrix(Space::Visual, &query_f32, 5).unwrap();
        assert_eq!(matrix_neighbors[0].0, 1);
        assert!((matrix_neighbors[0].1 - 1.0).abs() < 1e-5);
        assert_eq!(index.matrix_cache_stats().unwrap().loads, 1);
        assert!(index.matrix_bytes(Space::Visual).unwrap() > 0);
    }

    #[test]
    fn corpus_hash_is_stable_for_the_same_seed_and_layout() {
        let config = test_config(1_000, 0);
        let spec = config.corpus_spec();
        let mut first = open_in_memory().unwrap();
        let mut second = open_in_memory().unwrap();
        let mut first_hash = CorpusHasher::new(spec);
        let mut second_hash = CorpusHasher::new(spec);
        populate_range(&mut first, 1, 500, spec, true, &mut first_hash).unwrap();
        populate_range(&mut first, 501, 500, spec, false, &mut first_hash).unwrap();
        populate_range(&mut second, 1, 1_000, spec, true, &mut second_hash).unwrap();
        assert_eq!(first_hash.finish(), second_hash.finish());
    }

    #[test]
    fn corpus_and_query_hashes_are_known_sha256_values() {
        let mut standard = Sha256::new();
        standard.update(b"abc");
        assert_eq!(
            sha256_hex(&standard),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let config = test_config(1_000, 0);
        let spec = config.corpus_spec();
        let mut corpus = CorpusHasher::new(spec);
        for asset_id in 1..=spec.total_assets as u64 {
            corpus.add(asset_id, &synthetic_vector(spec.seed, asset_id, spec.dim));
        }
        assert_eq!(
            corpus.finish(),
            "7c3ade3f6c7dc5cd646ec5361e63516079558ec6c1713b151d86d1dd63b62e08"
        );

        let (_, queries_hash) = generate_queries(test_config(2_000, 0)).expect("generate queries");
        assert_eq!(
            queries_hash,
            "a888b85b393cbc4b6889045f4679ac4583db093a56ac79e7ac2c1d069e1e5596"
        );
    }

    #[test]
    fn git_capture_uses_the_code_root_and_requires_a_successful_command() {
        let code_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .expect("workspace root");
        if code_root.join(".git").exists() {
            let info = capture_git_info_at(code_root);
            assert!(info.git_available);
            assert_ne!(info.commit, "unknown");
            assert!(info.dirty.is_some());
        }

        let temp = ScaleTempDir::new().expect("temp directory");
        let unavailable = capture_git_info_at(&temp.path.join("missing-code-root"));
        assert!(!unavailable.git_available);
        assert_eq!(unavailable.commit, "unknown");
        assert_eq!(unavailable.dirty, None);
    }

    #[test]
    fn invalid_concurrent_configuration_is_rejected_before_creating_files() {
        let args = BenchScaleArgs {
            assets: 1_000,
            dim: 32,
            queries: 4,
            repeat: 2,
            warmup: 1,
            seed: 42,
            k: 5,
            concurrent_assets: 1_000,
            out: PathBuf::from("unused.json"),
            json: false,
        };
        assert!(matches!(
            ValidatedConfig::from_args(&args),
            Err(UvError::InvalidInput(_))
        ));
    }
}
