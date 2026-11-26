//! Small integration coverage for the synthetic engineering scale harness.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use uv_cli::{BENCH_SCALE_MODEL_ID, BenchScaleArgs, BenchScaleReport, run_bench_scale};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "uv-cli-bench-scale-test-{name}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn args(
    out: &Path,
    assets: usize,
    concurrent_assets: usize,
    dim: usize,
    queries: usize,
) -> BenchScaleArgs {
    BenchScaleArgs {
        assets,
        dim,
        queries,
        repeat: 2,
        warmup: 1,
        seed: 42,
        k: 5,
        concurrent_assets,
        out: out.to_path_buf(),
        json: false,
    }
}

#[test]
fn scale_report_counts_vectors_selectivity_concurrency_and_memory() {
    let temp = TempDirGuard::new("report");
    let out = temp.path().join("scale.json");
    let report = run_bench_scale(&args(&out, 2_000, 200, 32, 4)).expect("run scale");

    assert_eq!(report.benchmark_kind, "synthetic_controlled_scale");
    assert_eq!(report.schema_version, 2);
    assert_eq!(report.manifest.hash_algorithm, "sha256");
    assert_eq!(report.manifest.corpus_sha256.len(), 64);
    assert_eq!(report.manifest.queries_sha256.len(), 64);
    assert_eq!(report.query_source, "synthetic_exact");
    assert_eq!(report.measurement_scope, "engineering_scale_only");
    assert!(!report.real_media);
    assert!(!report.semantic_quality_measured);
    assert!(report.cleanup.temporary_files_removed);
    assert_eq!(report.config.initial_assets, 1_800);
    assert_eq!(report.config.concurrent_assets, 200);
    assert_eq!(report.config.measured_repeat, 1);

    assert_eq!(report.manifest.asset_count, 2_000);
    assert_eq!(report.manifest.total_vectors, 2_000);
    assert_eq!(report.manifest.vector_payload_bytes, 64_000);
    assert_eq!(report.manifest.vectors_by_space["visual"], 2_000);
    assert_eq!(report.manifest.vectors_by_space["audio"], 0);
    assert_eq!(report.manifest.vectors_by_space["text"], 0);
    assert_eq!(report.manifest.vectors_by_space["face"], 0);
    assert!(report.manifest.integrity_ok);
    assert!(report.manifest.foreign_keys_ok);
    assert_eq!(report.manifest.vectors_by_space_model_dim.len(), 1);
    let vectors = &report.manifest.vectors_by_space_model_dim[0];
    assert_eq!(vectors.space, "visual");
    assert_eq!(vectors.model_id, BENCH_SCALE_MODEL_ID);
    assert_eq!(vectors.dim, 32);
    assert_eq!(vectors.dtype, "int8");
    assert_eq!(vectors.vector_count, 2_000);
    assert_eq!(report.manifest.cold_matrix_cache_loads, 1);
    assert_eq!(report.manifest.warm_matrix_cache_loads, 1);
    assert!(report.manifest.concurrent_matrix_cache_loads > 0);
    assert!(report.cold["all"].search_path.contains("knn_matrix"));
    assert!(report.cold["all"].matrix_resident_bytes > 0);
    assert_eq!(report.cold["0.1%"].matrix_resident_bytes, 0);
    assert!(report.warm["all"].search_path.contains("knn_matrix"));
    assert!(report.warm["all"].matrix_resident);
    assert!(report.warm["all"].matrix_resident_bytes > 0);
    assert_eq!(report.warm["0.1%"].matrix_resident_bytes, 0);
    assert!(report.warm["0.1%"].search_path.contains("::knn/"));
    assert!(!report.warm["0.1%"].matrix_resident);

    assert_eq!(report.cold.len(), 4);
    assert_eq!(report.warm.len(), 4);
    for cold in report.cold.values() {
        assert_eq!(cold.latency.count, 4);
    }
    assert_eq!(report.cold["all"].candidate_count, 1_800);
    assert_eq!(report.cold["0.1%"].candidate_count, 2);
    assert_eq!(report.cold["1%"].candidate_count, 18);
    assert_eq!(report.cold["10%"].candidate_count, 180);
    for warm in report.warm.values() {
        assert_eq!(warm.latency.count, 4);
    }
    assert_eq!(report.warm["all"].candidate_count, 1_800);
    assert_eq!(report.warm["0.1%"].candidate_count, 2);
    assert_eq!(report.warm["1%"].candidate_count, 18);
    assert_eq!(report.warm["10%"].candidate_count, 180);
    assert!((report.warm["0.1%"].actual_selectivity_percent - 2.0 / 18.0).abs() < 1e-9);
    assert!((report.warm["1%"].actual_selectivity_percent - 1.0).abs() < 1e-9);
    assert!((report.warm["10%"].actual_selectivity_percent - 10.0).abs() < 1e-9);

    let concurrent = report
        .concurrent_ingest
        .as_ref()
        .expect("concurrent ingest report");
    assert_eq!(concurrent.assets, 200);
    assert_eq!(concurrent.batches, 16);
    assert_eq!(concurrent.measured_samples, 16);
    assert_eq!(concurrent.measured_samples_with_concurrent_write, 16);
    assert_eq!(concurrent.scenarios.len(), 4);
    assert_eq!(concurrent.scenarios["all"].candidate_count_before, 1_800);
    assert_eq!(concurrent.scenarios["all"].candidate_count_after, 2_000);
    assert_eq!(concurrent.scenarios["0.1%"].candidate_count_after, 2);
    assert_eq!(concurrent.scenarios["1%"].candidate_count_after, 20);
    assert_eq!(concurrent.scenarios["10%"].candidate_count_after, 200);

    assert_eq!(report.memory.total_vectors, 2_000);
    assert_eq!(report.memory.vram_before_bytes, 0);
    assert_eq!(report.memory.vram_after_search_bytes, 0);
    assert_eq!(report.memory.vram_peak_bytes, 0);
    assert_eq!(report.memory.vram_bytes_per_vector, 0);
    assert_eq!(
        report.memory.ram_bytes_per_vector,
        report.memory.rss_after_search.bytes / 2_000
    );

    let json = fs::read_to_string(&out).expect("JSON report");
    let decoded: BenchScaleReport = serde_json::from_str(&json).expect("decode report");
    assert_eq!(decoded.run_id, report.run_id);
    assert_eq!(
        decoded.manifest.corpus_sha256,
        report.manifest.corpus_sha256
    );
    assert_eq!(
        decoded.manifest.total_vectors,
        report.manifest.total_vectors
    );
    assert_eq!(decoded.query_source, report.query_source);
    assert!(decoded.cleanup.temporary_files_removed);
}

#[test]
fn scale_corpus_and_queries_are_reproducible_for_the_same_seed() {
    let temp = TempDirGuard::new("determinism");
    let first = run_bench_scale(&BenchScaleArgs {
        assets: 1_000,
        dim: 16,
        queries: 3,
        repeat: 1,
        warmup: 0,
        seed: 7,
        k: 5,
        concurrent_assets: 0,
        out: temp.path().join("first.json"),
        json: false,
    })
    .expect("first run");
    let second = run_bench_scale(&BenchScaleArgs {
        assets: 1_000,
        dim: 16,
        queries: 3,
        repeat: 1,
        warmup: 0,
        seed: 7,
        k: 5,
        concurrent_assets: 0,
        out: temp.path().join("second.json"),
        json: false,
    })
    .expect("second run");

    assert_eq!(first.manifest.corpus_sha256, second.manifest.corpus_sha256);
    assert_eq!(
        first.manifest.queries_sha256,
        second.manifest.queries_sha256
    );
    assert_eq!(
        first.manifest.query_source_asset_ids,
        second.manifest.query_source_asset_ids
    );
    assert_eq!(first.manifest.total_vectors, 1_000);
    assert_eq!(second.manifest.total_vectors, 1_000);
    assert!(first.concurrent_ingest.is_none());
    assert!(second.concurrent_ingest.is_none());
    assert_ne!(first.run_id, second.run_id);
}

#[test]
fn cli_bench_scale_writes_the_json_engineering_report() {
    let temp = TempDirGuard::new("cli");
    let out = temp.path().join("cli-scale.json");
    let output = Command::new(env!("CARGO_BIN_EXE_uv-cli"))
        .arg("bench")
        .arg("scale")
        .args(["--assets", "1000"])
        .args(["--dim", "16"])
        .args(["--queries", "3"])
        .args(["--repeat", "2"])
        .args(["--warmup", "1"])
        .args(["--concurrent-assets", "100"])
        .arg("--out")
        .arg(&out)
        .arg("--json")
        .output()
        .expect("run uv-cli bench scale");
    assert!(
        output.status.success(),
        "uv-cli bench scale failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout: BenchScaleReport =
        serde_json::from_slice(&output.stdout).expect("stdout JSON report");
    let file: BenchScaleReport =
        serde_json::from_str(&fs::read_to_string(&out).expect("report file")).expect("file JSON");
    assert_eq!(stdout, file);
    assert_eq!(file.manifest.total_vectors, 1_000);
    assert_eq!(file.query_source, "synthetic_exact");
    assert!(!file.semantic_quality_measured);
}
