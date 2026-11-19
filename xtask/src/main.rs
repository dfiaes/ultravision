use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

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
        Commands::PlanCheck => plan_check(&root).map_err(anyhow::Error::msg),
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
    plan_check(root).map_err(anyhow::Error::msg)?;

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

/// Minimum evidence file size for a task marked as done or partially done.
const MIN_EVIDENCE_BYTES: u64 = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlanTaskRow {
    id: String,
    line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StatusEntry {
    id: String,
    status: String,
    evidence: String,
    line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GateEntry {
    gate: String,
    status: String,
    date: String,
    commit: String,
    implementador: String,
    revisor: String,
    comando: String,
    evidencia: String,
    line: usize,
}

struct PlanDocs<'a> {
    plan: &'a str,
    status: &'a str,
    gates: &'a str,
    agents: &'a str,
}

#[derive(Debug, Clone, Copy)]
struct StatusColumns {
    status: usize,
    evidence: usize,
}

impl StatusColumns {
    fn from_header(cells: &[String]) -> Option<Self> {
        let status = cells
            .iter()
            .position(|cell| cell.eq_ignore_ascii_case("Status"))?;
        let evidence = cells
            .iter()
            .position(|cell| cell.to_ascii_lowercase().starts_with("evid"))?;
        Some(Self { status, evidence })
    }
}

#[derive(Debug, Clone, Copy)]
struct GateColumns {
    status: usize,
    date: usize,
    commit: usize,
    implementador: usize,
    revisor: usize,
    comando: usize,
    evidencia: usize,
}

impl GateColumns {
    fn from_header(cells: &[String]) -> Option<Self> {
        fn find(cells: &[String], name: &str) -> Option<usize> {
            cells
                .iter()
                .position(|cell| cell.eq_ignore_ascii_case(name))
        }

        Some(Self {
            status: find(cells, "Status")?,
            date: find(cells, "Data")?,
            commit: find(cells, "Commit")?,
            implementador: find(cells, "Implementador")?,
            revisor: find(cells, "Revisor")?,
            comando: find(cells, "Comando")?,
            evidencia: cells
                .iter()
                .position(|cell| cell.to_ascii_lowercase().starts_with("evid"))?,
        })
    }

    fn widest_index(&self) -> usize {
        [
            self.status,
            self.date,
            self.commit,
            self.implementador,
            self.revisor,
            self.comando,
            self.evidencia,
        ]
        .into_iter()
        .max()
        .unwrap_or_default()
    }
}

/// Validate the plan, execution status, gate ledger and agent memory without relying on
/// external tooling. The evidence lookup is injected so the checks are unit-testable.
fn plan_check(root: &Path) -> std::result::Result<(), String> {
    let progress_dir = root.join("docs/plano/progresso/2.0");
    let plan_path = root.join("docs/plano/PLANO-2.0.md");
    let status_path = progress_dir.join("STATUS.md");
    let gates_path = progress_dir.join("GATES.md");
    let agents_path = root.join("AGENTS.md");

    let plan = read_doc(&plan_path)?;
    let status = read_doc(&status_path)?;
    let gates = read_doc(&gates_path)?;
    let agents = read_doc(&agents_path)?;

    let docs = PlanDocs {
        plan: &plan,
        status: &status,
        gates: &gates,
        agents: &agents,
    };
    let evidence_size = |rel_path: &str| -> Option<u64> {
        fs::metadata(progress_dir.join(rel_path))
            .ok()
            .filter(fs::Metadata::is_file)
            .map(|meta| meta.len())
    };

    let errors = check_plan_docs(&docs, evidence_size);
    if !errors.is_empty() {
        return Err(format!(
            "plan-check found {} issue(s):\n{}",
            errors.len(),
            errors.join("\n")
        ));
    }

    println!(
        "[xtask plan-check] {} plan task(s), {} status row(s), {} gate row(s); evidence links resolve.",
        parse_plan_task_rows(&plan).len(),
        parse_status_entries(&status).len(),
        parse_gate_entries(&gates).len()
    );
    Ok(())
}

fn read_doc(path: &Path) -> std::result::Result<String, String> {
    fs::read_to_string(path).map_err(|err| format!("failed to read {}: {err}", path.display()))
}

fn check_plan_docs<F>(docs: &PlanDocs<'_>, evidence_size: F) -> Vec<String>
where
    F: Fn(&str) -> Option<u64>,
{
    let mut errors = Vec::new();

    let mut plan_ids = BTreeMap::new();
    for row in parse_plan_task_rows(docs.plan) {
        if let Some(first_line) = plan_ids.insert(row.id.clone(), row.line) {
            errors.push(format!(
                "PLANO-2.0.md:{}: duplicate task ID {} (first declared at line {first_line})",
                row.line, row.id
            ));
        }
    }

    check_status_doc(docs.status, &plan_ids, &evidence_size, &mut errors);
    check_gates_doc(docs.gates, &evidence_size, &mut errors);
    check_agents_doc(docs.agents, &mut errors);

    errors
}

fn check_status_doc<F>(
    status_md: &str,
    plan_ids: &BTreeMap<String, usize>,
    evidence_size: &F,
    errors: &mut Vec<String>,
) where
    F: Fn(&str) -> Option<u64>,
{
    let mut status_ids = BTreeMap::new();

    for entry in parse_status_entries(status_md) {
        if let Some(first_line) = status_ids.insert(entry.id.clone(), entry.line) {
            errors.push(format!(
                "STATUS.md:{}: duplicate task ID {} (first declared at line {first_line})",
                entry.line, entry.id
            ));
        }
        if !plan_ids.contains_key(entry.id.as_str()) {
            errors.push(format!(
                "STATUS.md:{}: task {} does not exist in PLANO-2.0.md",
                entry.line, entry.id
            ));
        }

        // Every evidence link declared by a status row must resolve.
        for path in evidence_paths_in(&entry.evidence) {
            if evidence_size(&path).is_none() {
                errors.push(format!(
                    "STATUS.md:{}: evidence link {path} does not exist",
                    entry.line
                ));
            }
        }

        match entry.status.as_str() {
            "FEITO" => require_own_evidence(&entry, evidence_size, errors),
            "PARCIAL" => {
                if has_own_evidence(&entry.id, evidence_size) {
                    continue;
                }
                // A partial task may point at the task that carries its evidence
                // (e.g. "coberto por UV2-02"), but the cited file must be real and non-trivial.
                let covered = evidence_candidates(&entry.evidence, &entry.id)
                    .iter()
                    .any(|path| is_valid_evidence(path, evidence_size));
                if !covered {
                    errors.push(format!(
                        "STATUS.md:{}: task {} is PARCIAL but {} is missing or <= {} bytes and no cited evidence is usable",
                        entry.line,
                        entry.id,
                        own_evidence_path(&entry.id),
                        MIN_EVIDENCE_BYTES
                    ));
                }
            }
            "PENDENTE" | "EM ANDAMENTO" | "BLOQUEADO" => {}
            other => errors.push(format!(
                "STATUS.md:{}: task {} has unknown status `{other}`",
                entry.line, entry.id
            )),
        }
    }
}

fn check_gates_doc<F>(gates_md: &str, evidence_size: &F, errors: &mut Vec<String>)
where
    F: Fn(&str) -> Option<u64>,
{
    let entries = parse_gate_entries(gates_md);
    let mut seen = BTreeMap::new();

    for entry in &entries {
        if let Some(first_line) = seen.insert(entry.gate.clone(), entry.line) {
            errors.push(format!(
                "GATES.md:{}: duplicate gate {} (first declared at line {first_line})",
                entry.line, entry.gate
            ));
        }
    }
    for number in 0..=7 {
        let gate = format!("G{number}");
        if !seen.contains_key(&gate) {
            errors.push(format!("GATES.md: missing required gate row {gate}"));
        }
    }

    for entry in &entries {
        let links = evidence_paths_in(&entry.evidencia);
        for path in &links {
            if evidence_size(path).is_none() {
                errors.push(format!(
                    "GATES.md:{}: evidence link {path} does not exist",
                    entry.line
                ));
            }
        }

        match entry.status.as_str() {
            "PASS" => {
                for (field, value) in [
                    ("Data", &entry.date),
                    ("Commit", &entry.commit),
                    ("Implementador", &entry.implementador),
                    ("Revisor", &entry.revisor),
                    ("Comando", &entry.comando),
                ] {
                    if is_placeholder(value) {
                        errors.push(format!(
                            "GATES.md:{}: gate {} is PASS but {} is empty",
                            entry.line, entry.gate, field
                        ));
                    }
                }
                if links.is_empty() {
                    errors.push(format!(
                        "GATES.md:{}: gate {} is PASS but has no evidence link",
                        entry.line, entry.gate
                    ));
                }
            }
            "EM ANDAMENTO" => {
                if links.is_empty() {
                    errors.push(format!(
                        "GATES.md:{}: gate {} is EM ANDAMENTO but has no evidence link",
                        entry.line, entry.gate
                    ));
                }
            }
            "BLOQUEADO" | "FAIL" | "FALHOU" => {}
            other => errors.push(format!(
                "GATES.md:{}: gate {} has unknown status `{other}`",
                entry.line, entry.gate
            )),
        }
    }
}

fn check_agents_doc(agents: &str, errors: &mut Vec<String>) {
    const CANONICAL_PATH: &str = r"E:\projetos\ultavision-max";
    const WRONG_PATH: &str = r"E:\projetos\ultravision-max";

    if !agents.contains(CANONICAL_PATH) {
        errors.push(format!(
            "AGENTS.md: missing canonical path {CANONICAL_PATH}"
        ));
    }
    if !agents.contains(WRONG_PATH) {
        errors.push(format!(
            "AGENTS.md: missing warning about the wrong path {WRONG_PATH}"
        ));
    }
}

fn parse_plan_task_rows(plan_md: &str) -> Vec<PlanTaskRow> {
    plan_md
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let cells = parse_table_cells(line)?;
            let first = cells.first()?.trim();
            if !first.starts_with("UV2-") {
                return None;
            }
            let id = task_ids_in(first).into_iter().next()?;
            Some(PlanTaskRow { id, line: idx + 1 })
        })
        .collect()
}

fn parse_status_entries(status_md: &str) -> Vec<StatusEntry> {
    let mut entries = Vec::new();
    let mut columns: Option<StatusColumns> = None;

    for (idx, line) in status_md.lines().enumerate() {
        let Some(cells) = parse_table_cells(line) else {
            columns = None;
            continue;
        };
        if cells.iter().any(|cell| cell.eq_ignore_ascii_case("Status"))
            && cells
                .iter()
                .any(|cell| cell.to_ascii_lowercase().starts_with("evid"))
        {
            columns = StatusColumns::from_header(&cells);
            continue;
        }
        let Some(cols) = columns else {
            continue;
        };
        let Some(first) = cells.first() else {
            continue;
        };
        let Some(id) = task_ids_in(first).into_iter().next() else {
            continue;
        };
        if cells.len() <= cols.status || cells.len() <= cols.evidence {
            continue;
        }
        entries.push(StatusEntry {
            id,
            status: normalize_status(&cells[cols.status]),
            evidence: cells[cols.evidence].clone(),
            line: idx + 1,
        });
    }

    entries
}

fn parse_gate_entries(gates_md: &str) -> Vec<GateEntry> {
    let mut entries = Vec::new();
    let mut columns: Option<GateColumns> = None;

    for (idx, line) in gates_md.lines().enumerate() {
        let Some(cells) = parse_table_cells(line) else {
            columns = None;
            continue;
        };
        if cells
            .first()
            .is_some_and(|cell| cell.eq_ignore_ascii_case("Gate"))
        {
            columns = GateColumns::from_header(&cells);
            continue;
        }
        let Some(cols) = columns else {
            continue;
        };
        if cells
            .iter()
            .all(|cell| cell.chars().all(|ch| ch == '-' || ch == ':'))
        {
            continue;
        }
        let Some(gate) = cells.first().and_then(|cell| gate_name(cell)) else {
            continue;
        };
        if cells.len() <= cols.widest_index() {
            continue;
        }
        entries.push(GateEntry {
            gate,
            status: normalize_status(&cells[cols.status]),
            date: cells[cols.date].clone(),
            commit: cells[cols.commit].clone(),
            implementador: cells[cols.implementador].clone(),
            revisor: cells[cols.revisor].clone(),
            comando: cells[cols.comando].clone(),
            evidencia: cells[cols.evidencia].clone(),
            line: idx + 1,
        });
    }

    entries
}

fn parse_table_cells(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    let inner = trimmed.strip_prefix('|')?;
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    Some(
        inner
            .split('|')
            .map(|cell| cell.trim().to_string())
            .collect(),
    )
}

fn task_ids_in(text: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for (idx, _) in text.match_indices("UV2-") {
        let rest = &text[idx + "UV2-".len()..];
        let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
        if digits.len() != 2 && digits.len() != 3 {
            continue;
        }
        ids.push(format!("UV2-{digits}"));
    }
    ids
}

fn normalize_status(value: &str) -> String {
    value
        .trim()
        .trim_matches(|ch: char| ch == '`' || ch == '*')
        .trim()
        .to_ascii_uppercase()
}

fn gate_name(cell: &str) -> Option<String> {
    let rest = cell.trim().strip_prefix('G')?;
    let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    Some(format!("G{digits}"))
}

fn is_placeholder(value: &str) -> bool {
    let trimmed = value.trim().trim_matches('`').trim();
    trimmed.is_empty()
        || matches!(trimmed, "—" | "–" | "-" | "...")
        || trimmed.eq_ignore_ascii_case("pendente")
        || trimmed.eq_ignore_ascii_case("tbd")
        || trimmed.eq_ignore_ascii_case("n/a")
}

fn own_evidence_path(id: &str) -> String {
    format!("evidence/{id}.md")
}

fn has_own_evidence<F>(id: &str, evidence_size: &F) -> bool
where
    F: Fn(&str) -> Option<u64>,
{
    is_valid_evidence(&own_evidence_path(id), evidence_size)
}

fn is_valid_evidence<F>(path: &str, evidence_size: &F) -> bool
where
    F: Fn(&str) -> Option<u64>,
{
    evidence_size(path).is_some_and(|size| size > MIN_EVIDENCE_BYTES)
}

fn require_own_evidence<F>(entry: &StatusEntry, evidence_size: &F, errors: &mut Vec<String>)
where
    F: Fn(&str) -> Option<u64>,
{
    let path = own_evidence_path(&entry.id);
    match evidence_size(&path) {
        Some(size) if size > MIN_EVIDENCE_BYTES => {}
        Some(size) => errors.push(format!(
            "STATUS.md:{}: task {} is {} but {} has only {size} bytes (minimum > {MIN_EVIDENCE_BYTES})",
            entry.line, entry.id, entry.status, path
        )),
        None => errors.push(format!(
            "STATUS.md:{}: task {} is {} but {} is missing",
            entry.line, entry.id, entry.status, path
        )),
    }
}

fn evidence_candidates(cell: &str, self_id: &str) -> Vec<String> {
    let mut paths = evidence_paths_in(cell);
    for id in task_ids_in(cell) {
        if id == self_id {
            continue;
        }
        let path = own_evidence_path(&id);
        if !paths.iter().any(|candidate| candidate == &path) {
            paths.push(path);
        }
    }
    paths
}

fn evidence_paths_in(text: &str) -> Vec<String> {
    let mut paths = Vec::new();

    // Markdown link target: `[label](evidence/UV2-00.md)`.
    let mut rest = text;
    while let Some(start) = rest.find("](") {
        let after = &rest[start + 2..];
        let Some(end) = after.find(')') else {
            break;
        };
        let target = after[..end].trim();
        if is_evidence_path(target) && !paths.iter().any(|path| path == target) {
            paths.push(target.to_string());
        }
        rest = &after[end + 1..];
    }

    // Bare or backticked paths.
    for (idx, _) in text.match_indices("evidence/") {
        let tail = &text[idx..];
        let end = tail
            .find(|ch: char| ch.is_whitespace() || matches!(ch, ')' | ']' | '`' | '|' | ',' | ';'))
            .unwrap_or(tail.len());
        let candidate = &tail[..end];
        if is_evidence_path(candidate) && !paths.iter().any(|path| path == candidate) {
            paths.push(candidate.to_string());
        }
    }

    paths
}

fn is_evidence_path(value: &str) -> bool {
    let Some(name) = value.strip_prefix("evidence/") else {
        return false;
    };
    !name.is_empty()
        && name.ends_with(".md")
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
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

#[cfg(test)]
mod plan_check_tests {
    use super::*;

    const VALID_PLAN: &str = r#"
| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-00 | Runtime único | a | b | `evidence/UV2-00.md` |
| UV2-01 | Proveniência | a | b | `evidence/UV2-01.md` |
| UV2-02 | Corrigir eval | a | b | `evidence/UV2-02.md` |
"#;

    const VALID_STATUS: &str = r#"
| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-00 — Runtime único | `FEITO` | [`evidence/UV2-00.md`](evidence/UV2-00.md) | ok |
| UV2-01 — Proveniência | `PARCIAL` | coberto por UV2-00 | parcial |
| UV2-02 — Corrigir eval | `PENDENTE` | — | — |
"#;

    const VALID_GATES: &str = r#"
| Gate | Onda | Status | Data | Commit | Implementador | Revisor | Comando | Evidência |
|---|---|---|---|---|---|---|---|---|
| G0 — Verdade | 0 | `EM ANDAMENTO` | 2026-11-18 | `b7fc0c8` + worktree | agente OpenCode | pendente | parcial: `xtask ci` verde | [UV2-00](evidence/UV2-00.md) `FEITO` |
| G1 — Fundação de qualidade | 1 | `PASS` | 2026-11-18 | `abc1234` | agente OpenCode | revisor | `cargo xtask ci` | [G1](evidence/G1.md) |
| G2 — Qualidade e latência | 2 | `BLOQUEADO` | — | — | — | — | comando | — |
| G3 — Throughput | 2 | `BLOQUEADO` | — | — | — | — | comando | — |
| G4 — Distribuição | 2 | `BLOQUEADO` | — | — | — | — | comando | — |
| G5 — macOS | 3 | `BLOQUEADO` | — | — | — | — | comando | — |
| G6 — Liberar espaço | 3 | `BLOQUEADO` | — | — | — | — | comando | — |
| G7 — Anti-drift | 4 | `BLOQUEADO` | — | — | — | — | `cargo xtask plan-check` | — |

## Assinaturas

| Gate | Implementador | Data | Revisor | Data |
|---|---|---|---|---|
| G0 | | | | |
| G1 | | | | |
"#;

    const VALID_AGENTS: &str = r#"
- Raiz do projeto: `E:\projetos\ultavision-max`
- Pasta errada: `E:\projetos\ultravision-max`
"#;

    fn evidence_map(entries: &[(&str, u64)]) -> BTreeMap<String, u64> {
        entries
            .iter()
            .map(|(path, size)| ((*path).to_string(), *size))
            .collect()
    }

    fn valid_evidence() -> BTreeMap<String, u64> {
        evidence_map(&[("evidence/UV2-00.md", 500), ("evidence/G1.md", 500)])
    }

    #[test]
    fn valid_docs_pass() {
        let evidence = valid_evidence();
        let docs = PlanDocs {
            plan: VALID_PLAN,
            status: VALID_STATUS,
            gates: VALID_GATES,
            agents: VALID_AGENTS,
        };

        let errors = check_plan_docs(&docs, |path| evidence.get(path).copied());
        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
        assert_eq!(parse_plan_task_rows(VALID_PLAN).len(), 3);
        assert_eq!(parse_status_entries(VALID_STATUS).len(), 3);
        assert_eq!(parse_gate_entries(VALID_GATES).len(), 8);
    }

    #[test]
    fn three_digit_task_ids_are_parsed() {
        let plan = r#"
| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-99 | Limite antigo | a | b | `evidence/UV2-99.md` |
| UV2-100 | Fast path | a | b | `evidence/UV2-100.md` |
| UV2-108 | plan-check v2 | a | b | `evidence/UV2-108.md` |
"#;
        let ids: Vec<String> = parse_plan_task_rows(plan)
            .into_iter()
            .map(|row| row.id)
            .collect();
        assert_eq!(ids, vec!["UV2-99", "UV2-100", "UV2-108"]);
        assert_eq!(
            task_ids_in("UV2-100 e UV2-99 e UV2-1234 e UV2-1"),
            vec!["UV2-100", "UV2-99"]
        );
    }

    #[test]
    fn status_feito_without_evidence_fails() {
        let evidence = evidence_map(&[("evidence/G1.md", 500)]);
        let docs = PlanDocs {
            plan: VALID_PLAN,
            status: VALID_STATUS,
            gates: VALID_GATES,
            agents: VALID_AGENTS,
        };

        let errors = check_plan_docs(&docs, |path| evidence.get(path).copied());
        assert!(
            errors.iter().any(|error| error.contains("UV2-00")
                && error.contains("FEITO")
                && error.contains("missing")),
            "expected missing evidence error, got: {errors:#?}"
        );
    }

    #[test]
    fn gate_pass_without_commit_or_reviewer_fails() {
        let gates = VALID_GATES.replace(
            "| G1 — Fundação de qualidade | 1 | `PASS` | 2026-11-18 | `abc1234` | agente OpenCode | revisor |",
            "| G1 — Fundação de qualidade | 1 | `PASS` | 2026-11-18 | — | agente OpenCode | pendente |",
        );
        assert_ne!(gates, VALID_GATES, "gate fixture replacement failed");
        let evidence = valid_evidence();
        let docs = PlanDocs {
            plan: VALID_PLAN,
            status: VALID_STATUS,
            gates: &gates,
            agents: VALID_AGENTS,
        };

        let errors = check_plan_docs(&docs, |path| evidence.get(path).copied());
        assert!(
            errors
                .iter()
                .any(|error| error.contains("gate G1 is PASS but Commit is empty")),
            "expected empty commit error, got: {errors:#?}"
        );
        assert!(
            errors
                .iter()
                .any(|error| error.contains("gate G1 is PASS but Revisor is empty")),
            "expected empty reviewer error, got: {errors:#?}"
        );
    }

    #[test]
    fn duplicate_plan_ids_fail() {
        let plan =
            format!("{VALID_PLAN}| UV2-00 | Runtime duplicado | a | b | `evidence/UV2-00.md` |\n");
        let evidence = valid_evidence();
        let docs = PlanDocs {
            plan: &plan,
            status: VALID_STATUS,
            gates: VALID_GATES,
            agents: VALID_AGENTS,
        };

        let errors = check_plan_docs(&docs, |path| evidence.get(path).copied());
        assert!(
            errors
                .iter()
                .any(|error| error.contains("duplicate task ID UV2-00")),
            "expected duplicate ID error, got: {errors:#?}"
        );
    }

    #[test]
    fn status_task_missing_from_plan_fails() {
        let status = format!("{VALID_STATUS}| UV2-99 — Fantasma | `PENDENTE` | — | — |\n");
        let evidence = valid_evidence();
        let docs = PlanDocs {
            plan: VALID_PLAN,
            status: &status,
            gates: VALID_GATES,
            agents: VALID_AGENTS,
        };

        let errors = check_plan_docs(&docs, |path| evidence.get(path).copied());
        assert!(
            errors
                .iter()
                .any(|error| error.contains("UV2-99") && error.contains("does not exist")),
            "expected orphan task error, got: {errors:#?}"
        );
    }
}
