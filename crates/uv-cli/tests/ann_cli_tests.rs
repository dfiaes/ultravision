//! G2: `uv-cli ann build` / `ann check` over a seeded temporary library.
//!
//! The corpus is deterministic synthetic `int8` data written through `uv-index`; no embedder,
//! model weights or sleeps are involved.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use uv_cli::{CliProfile, IndexArgs, ensure_photos_fixture, run_index};
use uv_core::{AssetId, RefKind, Space, VectorItem, i8_slice_to_bytes, model_ids};
use uv_index::SqliteVecIndex;

const DIM: usize = 32;
/// Production query dimension; the deterministic query embedder returns this width, so ANN
/// serving through the real search path requires vectors at the same Matryoshka element size.
const SEARCH_DIM: usize = 256;
/// Full-precision dimension carried by `vec_full_blobs` and used as the ANN namespace dimension.
const FULL_DIM: usize = 768;
const COUNT: usize = 512;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv-cli-ann-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn next_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) | 0x3f80_0000;
    f32::from_bits(bits) - 1.5
}

fn normalize(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum::<f64>()
        .sqrt();
    for value in vector {
        *value = (*value as f64 / norm) as f32;
    }
}

fn random_unit_vectors(count: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            let mut vector: Vec<f32> = (0..dim).map(|_| next_f32(&mut state)).collect();
            normalize(&mut vector);
            vector
        })
        .collect()
}

/// Deterministic clustered corpus: well-separated directions, small per-vector noise.
fn clustered_vectors(
    count: usize,
    dim: usize,
    centers: &[Vec<f32>],
    noise: f32,
    seed: u64,
) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..count)
        .map(|index| {
            let center = &centers[index % centers.len()];
            debug_assert_eq!(center.len(), dim);
            let mut vector: Vec<f32> = center
                .iter()
                .map(|value| *value + noise * next_f32(&mut state))
                .collect();
            normalize(&mut vector);
            vector
        })
        .collect()
}

fn quantize(vector: &[f32]) -> Vec<i8> {
    vector
        .iter()
        .map(|value| (value * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

fn seed_library(temp: &TempDir) -> PathBuf {
    seed_library_with(temp, DIM, None)
}

/// Seeds a library the real search path can ANN-serve: `SEARCH_DIM` `i8` rows plus the
/// `FULL_DIM` `f16` blobs that the query embedder also produces.
fn seed_search_library(temp: &TempDir) -> PathBuf {
    seed_library_with(temp, SEARCH_DIM, Some(FULL_DIM))
}

/// Seeds `COUNT` visual vectors at `dim` (plus optional full-precision blobs) and catalog rows.
fn seed_library_with(temp: &TempDir, dim: usize, full_dim: Option<usize>) -> PathBuf {
    let library = temp.path().join("library");
    let db_path = library.join("library.db");
    let index = SqliteVecIndex::open(&db_path).expect("open seeded library");

    index
        .with_conn(|conn| {
            conn.execute(
                "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
                [],
            )
            .map_err(uv_db::db_err)?;
            for id in 1..=COUNT {
                conn.execute(
                    "INSERT INTO assets
                       (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status, created_at, updated_at)
                     VALUES (?1, 'v1', ?2, ?2, 'photo', 1024, 1000, 'ready', 1000, 1000)",
                    rusqlite::params![id as i64, format!("asset-{id}.jpg")],
                )
                .map_err(uv_db::db_err)?;
            }
            Ok(())
        })
        .expect("seed catalog rows");

    let centers = random_unit_vectors(16, dim, 0x5eed_1234);
    let corpus = clustered_vectors(COUNT, dim, &centers, 0.15, 0x1111_2222);
    let full_corpus = full_dim.map(|full_dim| {
        let centers = random_unit_vectors(16, full_dim, 0x5eed_1234);
        clustered_vectors(COUNT, full_dim, &centers, 0.15, 0x1111_2222)
    });
    let items: Vec<VectorItem> = corpus
        .iter()
        .enumerate()
        .map(|(row, vector)| {
            let asset: AssetId = row as AssetId + 1;
            VectorItem {
                space: Space::Visual,
                model: model_ids::EMBED_GEMMA2_VISION,
                dim,
                data: i8_slice_to_bytes(&quantize(vector)),
                ref_kind: RefKind::Photo,
                ref_id: Some(asset),
                asset,
                scene: None,
                frame: None,
                ts_ms: None,
            }
        })
        .collect();
    let paired: Vec<(&VectorItem, Option<&[f32]>)> = items
        .iter()
        .enumerate()
        .map(|(row, item)| {
            (
                item,
                full_corpus.as_ref().map(|corpus| corpus[row].as_slice()),
            )
        })
        .collect();
    index
        .upsert_with_full_blobs(&paired)
        .expect("write seeded vectors");
    drop(index);

    library
}

fn run_ann(library: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_uv-cli"))
        .arg("ann")
        .arg("check")
        .arg("--library")
        .arg(library)
        .args(args)
        .output()
        .expect("run uv-cli ann")
}

#[test]
fn ann_build_then_check_meets_recall_and_fails_above_one() {
    let temp = TempDir::new();
    let library = seed_library(&temp);
    let bin = env!("CARGO_BIN_EXE_uv-cli");

    // Before `ann build`, `ann check` must point the operator at the build command.
    let missing = run_ann(&library, &["--space", "visual", "--json"]);
    assert!(
        !missing.status.success(),
        "check must fail without an ANN index"
    );
    let missing_stderr = String::from_utf8_lossy(&missing.stderr);
    assert!(
        missing_stderr.contains("ann build"),
        "expected an `ann build` hint, got: {missing_stderr}"
    );

    let build = Command::new(bin)
        .arg("ann")
        .arg("build")
        .arg("--library")
        .arg(&library)
        .args(["--space", "visual", "--json"])
        .output()
        .expect("run uv-cli ann build");
    assert!(
        build.status.success(),
        "uv-cli ann build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let report: Value = serde_json::from_slice(&build.stdout).expect("build JSON report");
    assert_eq!(report["status"], "published");
    assert_eq!(report["published"], Value::Bool(true));
    assert_eq!(report["space"], "visual");
    assert_eq!(report["model"], model_ids::EMBED_GEMMA2_VISION.as_str());
    assert_eq!(report["generation"].as_i64(), Some(1));
    assert_eq!(report["dim"].as_u64(), Some(DIM as u64));
    assert_eq!(report["vectors"].as_u64(), Some(COUNT as u64));
    assert_eq!(report["skipped"].as_u64(), Some(0));
    let ann_dir = report["ann_dir"].as_str().expect("ann_dir in report");
    assert!(Path::new(ann_dir).is_dir(), "ann_dir missing: {ann_dir}");

    let check = run_ann(
        &library,
        &[
            "--space",
            "visual",
            "--recall",
            "0.98",
            "--k",
            "10",
            "--queries",
            "50",
            "--seed",
            "42",
            "--json",
        ],
    );
    assert!(
        check.status.success(),
        "uv-cli ann check failed: {}",
        String::from_utf8_lossy(&check.stderr)
    );
    let out: Value = serde_json::from_slice(&check.stdout).expect("check JSON report");
    assert_eq!(out["passed"], Value::Bool(true));
    assert_eq!(out["k"].as_u64(), Some(10));
    assert_eq!(out["requested_queries"].as_u64(), Some(50));
    assert_eq!(out["queries"].as_u64(), Some(50));
    assert_eq!(out["compared"].as_u64(), Some(500));
    assert_eq!(out["sqlite_generation"].as_i64(), Some(1));
    assert_eq!(out["ann_generation"].as_i64(), Some(1));
    assert_eq!(out["stats"]["fallbacks"].as_u64(), Some(0));
    assert!(out["stats"]["served"].as_u64().unwrap() > 0);
    let recall = out["recall"].as_f64().expect("recall");
    assert!(recall >= 0.98, "recall@10 = {recall}, expected >= 0.98");

    // An impossible threshold must fail the command while still reporting the measured recall.
    let impossible = run_ann(
        &library,
        &[
            "--space",
            "visual",
            "--recall",
            "1.01",
            "--k",
            "10",
            "--queries",
            "50",
            "--json",
        ],
    );
    assert!(
        !impossible.status.success(),
        "recall gate above 1.0 must fail the command"
    );
    let failed: Value = serde_json::from_slice(&impossible.stdout).expect("failure JSON report");
    assert_eq!(failed["passed"], Value::Bool(false));
    assert!(failed["recall"].as_f64().unwrap() <= 1.0);
    assert!(
        failed["failure"]
            .as_str()
            .unwrap()
            .contains("below the required 1.0100"),
        "failure={}",
        failed["failure"]
    );
    let failed_stderr = String::from_utf8_lossy(&impossible.stderr);
    assert!(
        failed_stderr.contains("ann check visual failed"),
        "stderr={failed_stderr}"
    );
}

#[test]
fn ann_build_rejects_in_memory_databases() {
    let output = Command::new(env!("CARGO_BIN_EXE_uv-cli"))
        .args([
            "ann",
            "build",
            "--library",
            ":memory:",
            "--space",
            "visual",
            "--json",
        ])
        .output()
        .expect("run uv-cli ann build :memory:");
    assert!(!output.status.success(), ":memory: must be rejected");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("in-memory") && stderr.contains("file-backed"),
        "stderr={stderr}"
    );
}

#[test]
fn bench_search_ann_serves_the_measured_queries_and_explains_a_missing_index() {
    let temp = TempDir::new();
    let library = seed_search_library(&temp);
    let bin = env!("CARGO_BIN_EXE_uv-cli");

    let bench = |repeat: &str| {
        let mut command = Command::new(bin);
        command
            .current_dir(temp.path())
            .args(["bench", "search", "--library"])
            .arg(&library)
            .args([
                "--ann",
                "--allow-deterministic",
                "--queries",
                "fixtures/queries.jsonl",
                "--repeat",
                repeat,
                "--warmup",
                "0",
                "--json",
            ]);
        command.output().expect("run uv-cli bench search")
    };

    // No published ANN: `--ann` must refuse to measure an exact-path benchmark.
    let missing = bench("1");
    assert!(
        !missing.status.success(),
        "--ann must fail without an ANN index"
    );
    let missing_stderr = String::from_utf8_lossy(&missing.stderr);
    assert!(
        missing_stderr.contains("ann build"),
        "expected an `ann build` hint, got: {missing_stderr}"
    );

    let build = Command::new(bin)
        .args(["ann", "build", "--library"])
        .arg(&library)
        .args(["--space", "visual", "--json"])
        .output()
        .expect("run uv-cli ann build");
    assert!(
        build.status.success(),
        "uv-cli ann build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let output = bench("2");
    assert!(
        output.status.success(),
        "uv-cli bench search --ann failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).expect("bench search JSON report");
    let ann = report["ann"]
        .as_object()
        .expect("ann counters in the report");
    assert!(ann["queries"].as_u64().unwrap() > 0, "ann={ann:?}");
    assert!(ann["served"].as_u64().unwrap() > 0, "ann={ann:?}");
    assert_eq!(ann["fallbacks"].as_u64(), Some(0), "ann={ann:?}");

    // The same opt-in works on the user-facing search command.
    let search = Command::new(bin)
        .args(["search", "cachorro na praia", "--library"])
        .arg(&library)
        .args(["--ann", "--json"])
        .output()
        .expect("run uv-cli search --ann");
    assert!(
        search.status.success(),
        "uv-cli search --ann failed: {}",
        String::from_utf8_lossy(&search.stderr)
    );
}

#[test]
fn reindex_ann_publishes_the_new_sqlite_generation() {
    let temp = TempDir::new();
    let photos = temp.path().join("photos");
    ensure_photos_fixture(&photos, 2).expect("photos fixture");
    let library = temp.path().join("library");
    run_index(&IndexArgs {
        library: Some(library.clone()),
        root: Some(photos.clone()),
        limit: None,
        profile: CliProfile::M0,
        json: true,
    })
    .expect("index fixture photos");

    let output = Command::new(env!("CARGO_BIN_EXE_uv-cli"))
        .args(["index", "reindex", "--library"])
        .arg(&library)
        .arg("--root")
        .arg(&photos)
        .args(["--vectors-only", "--allow-deterministic", "--ann", "--json"])
        .output()
        .expect("run uv-cli index reindex --ann");
    assert!(
        output.status.success(),
        "uv-cli index reindex --ann failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let report: Value = serde_json::from_slice(&output.stdout).expect("reindex JSON report");
    assert_eq!(report["published_generation"].as_i64(), Some(2));
    assert_eq!(report["ann"]["published_generation"].as_i64(), Some(2));
    let spaces = report["ann"]["spaces"]
        .as_array()
        .expect("per-space ANN reports");
    let visual = spaces
        .iter()
        .find(|space| space["space"] == "visual")
        .expect("visual ANN report");
    assert_eq!(visual["status"], "published");
    assert_eq!(visual["published"], Value::Bool(true));
    assert_eq!(visual["generation"].as_i64(), Some(2));
    assert!(
        report["ann"]["failures"].as_array().unwrap().is_empty(),
        "ann failures: {}",
        report["ann"]["failures"]
    );

    let index = SqliteVecIndex::open(library.join("library.db")).expect("open reindexed library");
    assert_eq!(
        index
            .ann_published_generation(Space::Visual, model_ids::EMBED_GEMMA2_VISION)
            .expect("read published ANN generation"),
        Some(2)
    );
}
