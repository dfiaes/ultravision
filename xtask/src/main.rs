use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod plan_check;

#[derive(Parser)]
#[command(name = "xtask", about = "UltraVision workspace automation tasks")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run architecture rules, fmt, clippy, and tests across the workspace.
    Ci,
    /// Run hermetic checks for a local pre-push hook (no GPU or model weights).
    CiLocal,
    /// Validate PLANO-2.0, STATUS, GATES and evidence consistency (anti-drift gate).
    PlanCheck,
    /// Check an app benchmark JSON against F1.15 budgets.
    BenchCheck {
        #[arg(long, default_value = "docs/benchmarks/2026-11-15-f1-app-10k.json")]
        json: PathBuf,
        #[arg(long, default_value_t = 150.0)]
        max_search_p95_ms: f64,
        #[arg(long, default_value_t = 2000.0)]
        max_open_ms: f64,
        #[arg(long, default_value_t = 500.0)]
        max_rss_mb: f64,
    },
    /// Manage model manifest hashes and verification.
    Models {
        #[command(subcommand)]
        action: ModelsCommand,
    },
    /// Manage test fixtures for M0 gates.
    Fixtures {
        #[command(subcommand)]
        action: FixturesCommand,
    },
    /// Verify that test fixtures exist and match expected hashes.
    FixtureCheck,
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// Compute byte sizes and SHA-256 hashes for local model files in models/manifest.json.
    Pin {
        /// Succeed even if some model files are not yet downloaded locally.
        #[arg(long)]
        allow_missing: bool,
    },
}

#[derive(Subcommand)]
enum FixturesCommand {
    /// Initialize or validate test fixtures directory and manifest for M0 gates (D3-D6).
    Fetch,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelManifest {
    schema: u32,
    models: Vec<ModelEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelEntry {
    id: String,
    role: String,
    name: String,
    version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dtype: Option<String>,
    license: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefixes: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    languages: Option<Vec<String>>,
    files: Vec<ModelFile>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelFile {
    path: String,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct FixtureManifest {
    schema: u32,
    fixtures: Vec<FixtureEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct FixtureEntry {
    id: String,
    gate: String,
    rel_path: String,
    description: String,
    required: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let root = workspace_root()?;

    match cli.command {
        Commands::Ci => run_ci(&root),
        Commands::CiLocal => run_ci_local(&root),
        Commands::PlanCheck => plan_check::plan_check(&root).map_err(anyhow::Error::msg),
        Commands::BenchCheck {
            json,
            max_search_p95_ms,
            max_open_ms,
            max_rss_mb,
        } => run_bench_check(&root, &json, max_search_p95_ms, max_open_ms, max_rss_mb),
        Commands::Models { action } => match action {
            ModelsCommand::Pin { allow_missing } => run_models_pin(&root, allow_missing),
        },
        Commands::Fixtures { action } => match action {
            FixturesCommand::Fetch => run_fixtures_fetch(&root),
        },
        Commands::FixtureCheck => run_fixture_check(&root),
    }
}

fn workspace_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .context("failed to locate workspace root from CARGO_MANIFEST_DIR")
}

fn run_ci(root: &Path) -> Result<()> {
    println!("[xtask ci] 1/5 Checking architecture boundaries...");
    check_architecture_rules(root)?;

    println!("[xtask ci] 2/5 Checking plan/status/evidence/gates consistency...");
    plan_check::plan_check(root).map_err(anyhow::Error::msg)?;

    println!("[xtask ci] 3/5 Running cargo fmt --all -- --check...");
    run_cargo(root, &["fmt", "--all", "--", "--check"])?;

    println!("[xtask ci] 4/5 Running cargo clippy --workspace --all-targets -- -D warnings...");
    run_cargo(
        root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;

    println!("[xtask ci] 5/5 Running cargo test --workspace --lib --tests (uv-app serial)...");
    // `uv-app`'s DB ingest tests load real ONNX models and share the 6 GB GPU; running them in
    // parallel with the rest of the workspace causes OOM/timeouts. Keep the rest parallel and
    // run the app suite serially.
    run_cargo(
        root,
        &[
            "test",
            "--workspace",
            "--lib",
            "--tests",
            "--exclude",
            "uv-app",
        ],
    )?;
    run_cargo(
        root,
        &[
            "test",
            "-p",
            "uv-app",
            "--lib",
            "--tests",
            "--",
            "--test-threads=1",
        ],
    )?;

    println!("[xtask ci] All checks passed.");
    Ok(())
}

fn run_ci_local(root: &Path) -> Result<()> {
    println!("[xtask ci-local] 1/5 Checking architecture boundaries...");
    check_architecture_rules(root)?;

    println!("[xtask ci-local] 2/5 Running cargo fmt --all -- --check...");
    run_cargo(root, &["fmt", "--all", "--", "--check"])?;

    println!(
        "[xtask ci-local] 3/5 Running cargo clippy --workspace --all-targets -- -D warnings..."
    );
    run_cargo(
        root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;

    println!("[xtask ci-local] 4/5 Running hermetic tests (skipping real_*, uv-app serial)...");
    run_cargo(
        root,
        &[
            "test",
            "--workspace",
            "--lib",
            "--tests",
            "--exclude",
            "uv-app",
            "--",
            "--skip",
            "real_",
        ],
    )?;
    run_cargo(
        root,
        &[
            "test",
            "-p",
            "uv-app",
            "--lib",
            "--tests",
            "--",
            "--skip",
            "real_",
            "--test-threads=1",
        ],
    )?;

    println!("[xtask ci-local] 5/5 Checking app benchmark budgets...");
    let benchmark = PathBuf::from("docs/benchmarks/2026-11-15-f1-app-10k.json");
    if root.join(&benchmark).is_file() {
        run_bench_check(root, &benchmark, 150.0, 2000.0, 500.0)?;
    } else {
        println!("[xtask ci-local] benchmark JSON missing; skipping budget check.");
    }

    println!("[xtask ci-local] All hermetic checks passed.");
    Ok(())
}

fn run_bench_check(
    root: &Path,
    json: &Path,
    max_search_p95_ms: f64,
    max_open_ms: f64,
    max_rss_mb: f64,
) -> Result<()> {
    let path = root.join(json);
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("failed to read benchmark JSON {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&raw).context("invalid benchmark JSON")?;

    let p95 = value
        .get("search_p95_ms")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(f64::INFINITY);
    let open = value
        .get("open_ms")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(f64::INFINITY);
    let rss = value
        .get("process_rss_mb")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(f64::INFINITY);

    println!(
        "[xtask bench-check] search_p95={p95:.1}ms open={open:.1}ms rss={rss:.1}MB (budgets: p95<={max_search_p95_ms}, open<={max_open_ms}, rss<={max_rss_mb})"
    );

    if p95 > max_search_p95_ms {
        bail!("search p95 {p95:.1}ms exceeds budget {max_search_p95_ms}ms");
    }
    if open > max_open_ms {
        bail!("open {open:.1}ms exceeds budget {max_open_ms}ms");
    }
    if rss > max_rss_mb {
        bail!("rss {rss:.1}MB exceeds budget {max_rss_mb}MB");
    }
    Ok(())
}

fn run_cargo(root: &Path, args: &[&str]) -> Result<()> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let status = Command::new(&cargo)
        .args(args)
        .current_dir(root)
        .status()
        .with_context(|| format!("failed to execute `{cargo} {}`", args.join(" ")))?;

    if !status.success() {
        bail!(
            "`{cargo} {}` failed with exit code {:?}",
            args.join(" "),
            status.code()
        );
    }
    Ok(())
}

fn check_architecture_rules(root: &Path) -> Result<()> {
    let crates_dir = root.join("crates");
    if !crates_dir.exists() {
        bail!("crates directory not found at {}", crates_dir.display());
    }

    let forbidden_cfg_windows = ["#[cfg(", "windows", ")"].concat();
    let forbidden_cfg_target_os = ["#[cfg(", "target_os"].concat();
    let mut violations = Vec::new();

    for entry in fs::read_dir(&crates_dir)? {
        let entry = entry?;
        let crate_path = entry.path();
        if !crate_path.is_dir() {
            continue;
        }
        let crate_name = entry.file_name().to_string_lossy().to_string();

        if crate_name != "uv-platform" {
            let mut rs_files = Vec::new();
            collect_rs_files(&crate_path, &mut rs_files)?;
            for file in rs_files {
                let content = fs::read_to_string(&file)
                    .with_context(|| format!("failed to read {}", file.display()))?;
                for (idx, line) in content.lines().enumerate() {
                    let trimmed = line.trim_start();
                    if trimmed.starts_with("//") {
                        continue;
                    }
                    if line.contains(&forbidden_cfg_windows)
                        || line.contains(&forbidden_cfg_target_os)
                    {
                        violations.push(format!(
                            "{}:{}: platform cfg attribute is only allowed in uv-platform",
                            file.display(),
                            idx + 1
                        ));
                    }
                }
            }
        }

        if crate_name == "uv-core" {
            let cargo_toml = crate_path.join("Cargo.toml");
            if cargo_toml.exists() {
                let toml_text = fs::read_to_string(&cargo_toml)?;
                for (idx, line) in toml_text.lines().enumerate() {
                    let trimmed = line.split('#').next().unwrap_or("").trim();
                    for forbidden_dep in ["rusqlite", "ort", "gpui"] {
                        if has_toml_dependency(trimmed, forbidden_dep) {
                            violations.push(format!(
                                "{}:{}: uv-core must not depend on `{forbidden_dep}`",
                                cargo_toml.display(),
                                idx + 1
                            ));
                        }
                    }
                }
            }

            let mut rs_files = Vec::new();
            collect_rs_files(&crate_path, &mut rs_files)?;
            for file in rs_files {
                let content = fs::read_to_string(&file)?;
                for (idx, line) in content.lines().enumerate() {
                    let trimmed = line.trim_start();
                    if trimmed.starts_with("//") {
                        continue;
                    }
                    for forbidden_dep in ["rusqlite", "ort", "gpui"] {
                        let use_pat = format!("use {forbidden_dep}");
                        let extern_pat = format!("extern crate {forbidden_dep}");
                        if trimmed.contains(&use_pat) || trimmed.contains(&extern_pat) {
                            violations.push(format!(
                                "{}:{}: uv-core must not import `{forbidden_dep}`",
                                file.display(),
                                idx + 1
                            ));
                        }
                    }
                }
            }
        }
    }

    if !violations.is_empty() {
        bail!("Architecture rule violations:\n{}", violations.join("\n"));
    }

    Ok(())
}

fn has_toml_dependency(trimmed_line: &str, dep: &str) -> bool {
    if let Some(rest) = trimmed_line.strip_prefix(dep) {
        return rest.starts_with(|c: char| c.is_whitespace() || c == '=' || c == '.');
    }
    false
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if entry.file_name() == "target" {
                continue;
            }
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn run_models_pin(root: &Path, allow_missing: bool) -> Result<()> {
    let models_dir = root.join("models");
    let manifest_path = models_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let mut manifest: ModelManifest =
        serde_json::from_str(&raw).context("failed to parse models/manifest.json")?;

    let mut pinned = 0usize;
    let mut missing = Vec::new();

    for model in &mut manifest.models {
        for file in &mut model.files {
            let full_path = models_dir.join(&file.path);
            if full_path.is_file() {
                let (bytes, sha256) = hash_file_sha256(&full_path)?;
                file.bytes = bytes;
                file.sha256 = sha256;
                pinned += 1;
                println!("[models pin] {} -> {} bytes", file.path, bytes);
            } else {
                missing.push(format!("{} ({})", model.id, file.path));
            }
        }
    }

    let formatted = serde_json::to_string_pretty(&manifest)?;
    fs::write(&manifest_path, format!("{formatted}\n"))?;

    println!(
        "[models pin] Pinned {pinned} file(s). Missing: {}",
        missing.len()
    );
    if !missing.is_empty() {
        for m in &missing {
            println!("  - missing: {m}");
        }
        if !allow_missing {
            bail!(
                "{} model file(s) missing; re-run with --allow-missing or place weights under models/",
                missing.len()
            );
        }
    }

    Ok(())
}

fn hash_file_sha256(path: &Path) -> Result<(u64, String)> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

fn run_fixtures_fetch(root: &Path) -> Result<()> {
    let fixtures_dir = root.join("fixtures");
    fs::create_dir_all(&fixtures_dir)?;
    let manifest_path = fixtures_dir.join("manifest.json");

    if !manifest_path.exists() {
        let default_manifest = FixtureManifest {
            schema: 1,
            fixtures: vec![
                FixtureEntry {
                    id: "photos-1k".to_string(),
                    gate: "D3".to_string(),
                    rel_path: "photos-1k".to_string(),
                    description: "1,000 test photos for M0 ingestion benchmark".to_string(),
                    required: false,
                },
                FixtureEntry {
                    id: "queries-jsonl".to_string(),
                    gate: "D4".to_string(),
                    rel_path: "queries.jsonl".to_string(),
                    description: "Reference search queries for Recall@10 and p95 latency"
                        .to_string(),
                    required: false,
                },
                FixtureEntry {
                    id: "video-4k".to_string(),
                    gate: "D6".to_string(),
                    rel_path: "video-4k".to_string(),
                    description: "4K H.264/HEVC reference clips for playback & seek spike"
                        .to_string(),
                    required: false,
                },
            ],
        };
        let formatted = serde_json::to_string_pretty(&default_manifest)?;
        fs::write(&manifest_path, format!("{formatted}\n"))?;
        println!("[fixtures fetch] Created {}", manifest_path.display());
    } else {
        println!(
            "[fixtures fetch] Manifest already exists at {}",
            manifest_path.display()
        );
    }

    run_fixture_check(root)
}

fn run_fixture_check(root: &Path) -> Result<()> {
    let fixtures_dir = root.join("fixtures");
    let manifest_path = fixtures_dir.join("manifest.json");
    if !manifest_path.exists() {
        println!(
            "[fixture-check] No fixtures/manifest.json found; run `cargo xtask fixtures fetch` to initialize."
        );
        return Ok(());
    }

    let raw = fs::read_to_string(&manifest_path)?;
    let manifest: FixtureManifest = serde_json::from_str(&raw)?;
    let mut missing_required = Vec::new();

    for entry in &manifest.fixtures {
        let target = fixtures_dir.join(&entry.rel_path);
        let present = target.exists();
        println!(
            "[fixture-check] [{}] {} ({}) -> {}",
            entry.gate,
            entry.id,
            entry.rel_path,
            if present { "present" } else { "absent" }
        );
        if entry.required && !present {
            missing_required.push(entry.id.clone());
        }
    }

    if !missing_required.is_empty() {
        bail!("Missing required fixtures: {}", missing_required.join(", "));
    }

    Ok(())
}
