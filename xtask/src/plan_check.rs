//! `plan-check` v2: anti-drift validation for the 2.0 plan documents.
//!
//! The checks are deterministic and hermetic: they read local documents only and, when the
//! workspace is a git repository, ask git whether an evidence commit is an ancestor of
//! `HEAD`. Every external lookup (evidence files, artifacts, git history) goes through
//! [`PlanEnvironment`] so unit tests can fake it without touching the real repository.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Minimum evidence file size for a task marked as done or partially done.
const MIN_EVIDENCE_BYTES: u64 = 200;

/// Dependency cue parsed inside a task row. Kept lowercase: matching is ASCII-case-insensitive.
const DEPENDENCY_CUE: &str = "depende de";

/// Clauses that stop a dependency list (negations and exceptions).
const NEGATION_MARKERS: [&str; 6] = [
    "não de",
    "nao de",
    "não em",
    "nao em",
    "exceto",
    "sem depender",
];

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

/// The four markdown documents validated by `plan-check`.
pub struct PlanDocs<'a> {
    pub plan: &'a str,
    pub status: &'a str,
    pub gates: &'a str,
    pub agents: &'a str,
}

/// Result of asking git whether a commit exists and is reachable from `HEAD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitStatus {
    /// The commit exists and is an ancestor of `HEAD`.
    Ancestor,
    /// The commit exists but is not an ancestor of `HEAD`.
    NotAncestor,
    /// The commit does not exist in the repository.
    Missing,
    /// The workspace is not a git repository (or git is unavailable): skip the check.
    Unavailable,
}

/// External lookups used by the checks. Implemented for the real filesystem/git in
/// [`FsEnvironment`] and by an in-memory fake in the unit tests.
pub trait PlanEnvironment {
    /// Read an evidence file addressed relative to `docs/plano/progresso/2.0/`.
    fn read_evidence(&self, rel_path: &str) -> Option<String>;
    /// Whether an artifact exists, addressed relative to `docs/plano/progresso/2.0/`.
    fn artifact_exists(&self, rel_path: &str) -> bool;
    /// Git reachability of a commit SHA.
    fn commit_status(&self, sha: &str) -> CommitStatus;

    /// Whether an ADR file whose name starts with `ADR-<number>` exists under `docs/adr/`.
    ///
    /// Defaults to `true` so minimal test environments do not have to model ADR files; the real
    /// environment and the dedicated test override it.
    fn adr_exists(&self, _prefix: &str) -> bool {
        true
    }
}

/// Real filesystem + git environment rooted at the workspace.
pub struct FsEnvironment {
    root: PathBuf,
    progress_dir: PathBuf,
    is_git_repo: bool,
}

impl FsEnvironment {
    pub fn new(root: &Path) -> Self {
        let is_git_repo =
            run_git(root, &["rev-parse", "--is-inside-work-tree"]).is_some_and(|code| code == 0);
        Self {
            root: root.to_path_buf(),
            progress_dir: root.join("docs/plano/progresso/2.0"),
            is_git_repo,
        }
    }
}

impl PlanEnvironment for FsEnvironment {
    fn read_evidence(&self, rel_path: &str) -> Option<String> {
        fs::read_to_string(self.progress_dir.join(rel_path)).ok()
    }

    fn artifact_exists(&self, rel_path: &str) -> bool {
        self.progress_dir.join(rel_path).is_file()
    }

    fn adr_exists(&self, prefix: &str) -> bool {
        let dir = self.root.join("docs/adr");
        let Ok(entries) = fs::read_dir(dir) else {
            return false;
        };
        entries.filter_map(Result::ok).any(|entry| {
            entry.file_name().to_string_lossy().starts_with(prefix)
                && entry.path().extension().is_some_and(|ext| ext == "md")
        })
    }

    fn commit_status(&self, sha: &str) -> CommitStatus {
        if !self.is_git_repo {
            return CommitStatus::Unavailable;
        }
        let rev = format!("{sha}^{{commit}}");
        match run_git(&self.root, &["cat-file", "-e", &rev]) {
            None => CommitStatus::Unavailable,
            Some(code) if code != 0 => CommitStatus::Missing,
            Some(_) => match run_git(&self.root, &["merge-base", "--is-ancestor", sha, "HEAD"]) {
                Some(0) => CommitStatus::Ancestor,
                Some(1) => CommitStatus::NotAncestor,
                _ => CommitStatus::Unavailable,
            },
        }
    }
}

/// Run `git -C <dir>` with output suppressed, returning the exit code if git ran.
fn run_git(dir: &Path, args: &[&str]) -> Option<i32> {
    Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()
        .and_then(|status| status.code())
}

/// Validate the plan, execution status, gate ledger and agent memory.
pub fn plan_check(root: &Path) -> std::result::Result<(), String> {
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

    let errors = check_plan_docs(&docs, &FsEnvironment::new(root));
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

fn evidence_size<E: PlanEnvironment>(env: &E, path: &str) -> Option<u64> {
    env.read_evidence(path).map(|content| content.len() as u64)
}

fn check_plan_docs<E: PlanEnvironment>(docs: &PlanDocs<'_>, env: &E) -> Vec<String> {
    let mut errors = Vec::new();

    let plan_rows = parse_plan_task_rows(docs.plan);
    let mut plan_ids = BTreeMap::new();
    for row in &plan_rows {
        if let Some(first_line) = plan_ids.insert(row.id.clone(), row.line) {
            errors.push(format!(
                "PLANO-2.0.md:{}: duplicate task ID {} (first declared at line {first_line})",
                row.line, row.id
            ));
        }
    }

    let status_entries = parse_status_entries(docs.status);
    let gate_entries = parse_gate_entries(docs.gates);

    check_status_doc(&status_entries, &plan_ids, env, &mut errors);
    check_gates_doc(&gate_entries, env, &mut errors);
    check_agents_doc(docs.agents, &mut errors);
    check_dependencies(
        docs.plan,
        docs.status,
        &plan_ids,
        &status_entries,
        &mut errors,
    );
    check_evidence_commits(&status_entries, env, &mut errors);
    check_implementador(&status_entries, env, &mut errors);
    check_adr_references(&status_entries, env, &mut errors);
    check_artifacts(&status_entries, &gate_entries, env, &mut errors);

    errors
}

fn check_status_doc<E: PlanEnvironment>(
    entries: &[StatusEntry],
    plan_ids: &BTreeMap<String, usize>,
    env: &E,
    errors: &mut Vec<String>,
) {
    let mut status_ids = BTreeMap::new();

    for entry in entries {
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
            if evidence_size(env, &path).is_none() {
                errors.push(format!(
                    "STATUS.md:{}: evidence link {path} does not exist",
                    entry.line
                ));
            }
        }

        match entry.status.as_str() {
            "FEITO" => require_own_evidence(entry, env, errors),
            "PARCIAL" => {
                if has_own_evidence(&entry.id, env) {
                    continue;
                }
                // A partial task may point at the task that carries its evidence
                // (e.g. "coberto por UV2-02"), but the cited file must be real and non-trivial.
                let covered = evidence_candidates(&entry.evidence, &entry.id)
                    .iter()
                    .any(|path| is_valid_evidence(path, env));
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

fn check_gates_doc<E: PlanEnvironment>(entries: &[GateEntry], env: &E, errors: &mut Vec<String>) {
    let mut seen = BTreeMap::new();

    for entry in entries {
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

    for entry in entries {
        let links = evidence_paths_in(&entry.evidencia);
        for path in &links {
            if evidence_size(env, path).is_none() {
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
            "FORA DE ESCOPO" => {
                if links.is_empty() {
                    errors.push(format!(
                        "GATES.md:{}: gate {} is FORA DE ESCOPO but has no ADR/evidence link",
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

/// One parsed dependency edge: `source` depends on `target`, declared at `doc:line`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DependencyEdge {
    doc: &'static str,
    line: usize,
    source: String,
    target: String,
}

fn check_dependencies(
    plan: &str,
    status: &str,
    plan_ids: &BTreeMap<String, usize>,
    status_entries: &[StatusEntry],
    errors: &mut Vec<String>,
) {
    let mut edges = parse_dependencies("PLANO-2.0.md", plan);
    edges.extend(parse_dependencies("STATUS.md", status));
    edges.sort();
    edges.dedup();

    for edge in &edges {
        if !plan_ids.contains_key(edge.target.as_str()) {
            errors.push(format!(
                "{}:{}: task {} depends on {}, which does not exist in PLANO-2.0.md",
                edge.doc, edge.line, edge.source, edge.target
            ));
        } else if edge.source == edge.target {
            errors.push(format!(
                "{}:{}: task {} depends on itself",
                edge.doc, edge.line, edge.source
            ));
        }
    }

    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for edge in &edges {
        if edge.source == edge.target || !plan_ids.contains_key(edge.target.as_str()) {
            continue;
        }
        graph
            .entry(edge.source.clone())
            .or_default()
            .insert(edge.target.clone());
    }
    for cycle in find_cycles(&graph) {
        errors.push(format!("dependency cycle: {}", cycle.join(" -> ")));
    }

    // A task marked FEITO cannot depend on something still PENDENTE/PARCIAL in STATUS.md.
    let statuses: BTreeMap<&str, (&str, usize)> = status_entries
        .iter()
        .map(|entry| (entry.id.as_str(), (entry.status.as_str(), entry.line)))
        .collect();
    for edge in &edges {
        let Some((source_status, source_line)) = statuses.get(edge.source.as_str()) else {
            continue;
        };
        if *source_status != "FEITO" {
            continue;
        }
        let Some((target_status, _)) = statuses.get(edge.target.as_str()) else {
            continue;
        };
        if matches!(*target_status, "PENDENTE" | "PARCIAL") {
            errors.push(format!(
                "STATUS.md:{source_line}: task {} is FEITO but depends on {} which is {target_status} in STATUS.md",
                edge.source, edge.target
            ));
        }
    }
}

/// Extract `Depende de ...` clauses from task table rows of `doc`.
///
/// Only rows whose first cell is a task ID are considered, and each clause is scoped to the
/// cell that contains it so evidence links in adjacent cells are never read as dependencies.
fn parse_dependencies(doc: &'static str, text: &str) -> Vec<DependencyEdge> {
    let mut edges = Vec::new();

    for (idx, line) in text.lines().enumerate() {
        let Some(cells) = parse_table_cells(line) else {
            continue;
        };
        let Some(source) = cells
            .first()
            .and_then(|cell| task_ids_in(cell).into_iter().next())
        else {
            continue;
        };
        for cell in &cells {
            for clause in dependency_clauses(cell) {
                for target in dependency_ids_in(&clause) {
                    edges.push(DependencyEdge {
                        doc,
                        line: idx + 1,
                        source: source.clone(),
                        target,
                    });
                }
            }
        }
    }

    edges.sort();
    edges.dedup();
    edges
}

/// Return the text that follows each `depende de` cue, truncated at a negation marker.
fn dependency_clauses(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut clauses = Vec::new();
    let mut from = 0;

    while let Some(offset) = lower[from..].find(DEPENDENCY_CUE) {
        let start = from + offset;
        let body_start = start + DEPENDENCY_CUE.len();
        let prefix = &lower[..start];
        let negated = prefix.ends_with("não ") || prefix.ends_with("nao ");
        if !negated {
            let tail = &lower[body_start..];
            let end = NEGATION_MARKERS
                .iter()
                .filter_map(|marker| tail.find(marker))
                .min()
                .unwrap_or(tail.len());
            clauses.push(text[body_start..body_start + end].to_string());
        }
        from = body_start;
        if from >= lower.len() {
            break;
        }
    }

    clauses
}

/// Parse task IDs from a dependency clause, expanding slash lists (`UV2-95/96`) and
/// numeric ranges (`UV2-95..99`).
fn dependency_ids_in(text: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();

    for (idx, _) in text.match_indices("UV2-") {
        let rest = &text[idx + "UV2-".len()..];
        let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
        if digits.len() != 2 && digits.len() != 3 {
            continue;
        }
        let after = &rest[digits.len()..];
        let mut candidates = vec![format!("UV2-{digits}")];

        let mut remainder = after;
        while let Some(tail) = remainder.strip_prefix('/') {
            let more: String = tail.chars().take_while(|ch| ch.is_ascii_digit()).collect();
            if more.len() != 2 && more.len() != 3 {
                break;
            }
            candidates.push(format!("UV2-{more}"));
            remainder = &tail[more.len()..];
        }

        if let Some(tail) = after.strip_prefix("..") {
            let end_digits: String = tail.chars().take_while(|ch| ch.is_ascii_digit()).collect();
            if let (Ok(start), Ok(end)) = (digits.parse::<u32>(), end_digits.parse::<u32>())
                && end > start
                && end - start <= 50
            {
                for number in start..=end {
                    candidates.push(format!("UV2-{number:02}"));
                }
            }
        }

        for id in candidates {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }

    ids
}

fn find_cycles(graph: &BTreeMap<String, BTreeSet<String>>) -> Vec<Vec<String>> {
    let mut state: BTreeMap<String, u8> = BTreeMap::new();
    let mut stack = Vec::new();
    let mut cycles = Vec::new();
    let mut seen = BTreeSet::new();

    for node in graph.keys() {
        if state.get(node).copied().unwrap_or(0) == 0 {
            visit(node, graph, &mut state, &mut stack, &mut cycles, &mut seen);
        }
    }
    cycles
}

fn visit(
    node: &str,
    graph: &BTreeMap<String, BTreeSet<String>>,
    state: &mut BTreeMap<String, u8>,
    stack: &mut Vec<String>,
    cycles: &mut Vec<Vec<String>>,
    seen: &mut BTreeSet<String>,
) {
    state.insert(node.to_string(), 1);
    stack.push(node.to_string());

    if let Some(neighbors) = graph.get(node) {
        for next in neighbors {
            match state.get(next).copied().unwrap_or(0) {
                0 => visit(next, graph, state, stack, cycles, seen),
                1 => {
                    if let Some(position) = stack.iter().position(|name| name == next) {
                        let mut cycle = stack[position..].to_vec();
                        cycle.push(next.clone());
                        if seen.insert(canonical_cycle(&cycle)) {
                            cycles.push(cycle);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    stack.pop();
    state.insert(node.to_string(), 2);
}

/// Canonical form of a cycle (smallest member first) used to dedupe reports.
fn canonical_cycle(cycle: &[String]) -> String {
    if cycle.len() < 2 {
        return String::new();
    }
    let nodes = &cycle[..cycle.len() - 1];
    let mut min_pos = 0;
    for (idx, node) in nodes.iter().enumerate() {
        if node < &nodes[min_pos] {
            min_pos = idx;
        }
    }
    nodes[min_pos..]
        .iter()
        .chain(nodes[..min_pos].iter())
        .cloned()
        .collect::<Vec<_>>()
        .join("->")
}

/// Fail when a task marked FEITO/PARCIAL links evidence that never declares a commit, or
/// declares a commit that does not exist / is not an ancestor of HEAD.
fn check_evidence_commits<E: PlanEnvironment>(
    entries: &[StatusEntry],
    env: &E,
    errors: &mut Vec<String>,
) {
    let mut checked: BTreeSet<(String, String)> = BTreeSet::new();

    for entry in entries {
        if !matches!(entry.status.as_str(), "FEITO" | "PARCIAL") {
            continue;
        }
        for path in evidence_paths_in(&entry.evidence) {
            if !is_task_evidence_path(&path) {
                continue;
            }
            if !checked.insert((entry.id.clone(), path.clone())) {
                continue;
            }
            let Some(content) = env.read_evidence(&path) else {
                continue;
            };
            let shas = commit_shas_in_evidence(&content);
            if shas.is_empty() {
                errors.push(format!(
                    "STATUS.md:{}: task {} is {} but {} declares no commit SHA",
                    entry.line, entry.id, entry.status, path
                ));
                continue;
            }
            for sha in shas {
                match env.commit_status(&sha) {
                    CommitStatus::Ancestor | CommitStatus::Unavailable => {}
                    CommitStatus::Missing => errors.push(format!(
                        "STATUS.md:{}: task {} cites commit {sha} in {path}, which does not exist in the repository",
                        entry.line, entry.id
                    )),
                    CommitStatus::NotAncestor => errors.push(format!(
                        "STATUS.md:{}: task {} cites commit {sha} in {path}, which is not an ancestor of HEAD",
                        entry.line, entry.id
                    )),
                }
            }
        }
    }
}

/// Fail when a FEITO row's evidence has no `Implementador:` value. A reviewer is optional.
fn check_implementador<E: PlanEnvironment>(
    entries: &[StatusEntry],
    env: &E,
    errors: &mut Vec<String>,
) {
    for entry in entries {
        if entry.status != "FEITO" {
            continue;
        }
        let mut paths = evidence_paths_in(&entry.evidence);
        if paths.is_empty() {
            paths.push(own_evidence_path(&entry.id));
        }
        for path in paths {
            let Some(content) = env.read_evidence(&path) else {
                continue;
            };
            if implementador_value(&content).is_none() {
                errors.push(format!(
                    "STATUS.md:{}: task {} is FEITO but {path} has no Implementador",
                    entry.line, entry.id
                ));
            }
        }
    }
}

/// Fail when a FEITO task's evidence cites an ADR that does not exist under `docs/adr/`.
///
/// The check matches `ADR-<1..4 digits>` anywhere in the evidence of a done task. A placeholder
/// such as `ADR-00X` (the template) is not a numeric reference and is ignored.
fn check_adr_references<E: PlanEnvironment>(
    entries: &[StatusEntry],
    env: &E,
    errors: &mut Vec<String>,
) {
    for entry in entries {
        if entry.status != "FEITO" {
            continue;
        }
        let mut paths = evidence_paths_in(&entry.evidence);
        if paths.is_empty() {
            paths.push(own_evidence_path(&entry.id));
        }
        for path in paths {
            let Some(content) = env.read_evidence(&path) else {
                continue;
            };
            for adr in adr_references(&content) {
                if !env.adr_exists(&adr) {
                    errors.push(format!(
                        "STATUS.md:{}: task {} is FEITO but {path} cites {adr}, which does not exist under docs/adr",
                        entry.line, entry.id
                    ));
                }
            }
        }
    }
}

/// Collect `ADR-<number>` references (1-4 digits) from free text.
fn adr_references(content: &str) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    let bytes = content.as_bytes();
    let mut i = 0;
    while i + 4 <= bytes.len() {
        if &bytes[i..i + 4] != b"ADR-" {
            i += 1;
            continue;
        }
        let start = i + 4;
        let mut end = start;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end > start && end - start <= 4 {
            refs.insert(format!("ADR-{}", &content[start..end]));
        }
        i = end.max(i + 4);
    }
    refs
}

/// Check that referenced artifacts exist and are uniquely owned.
///
/// Existence is checked for every evidence file, including gate rollups. Duplicate ownership
/// is only enforced between task evidence files (`evidence/UV2-*.md`): a gate rollup such as
/// `evidence/G0.md` legitimately re-cites the artifacts of the tasks it aggregates.
fn check_artifacts<E: PlanEnvironment>(
    status_entries: &[StatusEntry],
    gate_entries: &[GateEntry],
    env: &E,
    errors: &mut Vec<String>,
) {
    let mut files = BTreeSet::new();
    for entry in status_entries {
        for path in evidence_paths_in(&entry.evidence) {
            files.insert(path);
        }
    }
    for entry in gate_entries {
        for path in evidence_paths_in(&entry.evidencia) {
            files.insert(path);
        }
    }

    let mut owners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for file in files {
        let Some(content) = env.read_evidence(&file) else {
            continue;
        };
        for artifact in artifacts_in(&content) {
            if !env.artifact_exists(&artifact) {
                errors.push(format!(
                    "{file}: artifact {artifact} does not exist under docs/plano/progresso/2.0/artifacts/"
                ));
            }
            if is_task_evidence_path(&file) {
                owners.entry(artifact).or_default().insert(file.clone());
            }
        }

        let mut sha_paths: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (artifact, sha) in artifact_sha_pairs(&content) {
            sha_paths.entry(sha).or_default().insert(artifact);
        }
        for (sha, artifacts) in sha_paths {
            if artifacts.len() > 1 {
                errors.push(format!(
                    "{file}: SHA-256 {sha} is declared for multiple artifacts: {}",
                    artifacts.into_iter().collect::<Vec<_>>().join(", ")
                ));
            }
        }
    }

    for (artifact, files) in owners {
        if files.len() > 1 {
            errors.push(format!(
                "artifact {artifact} is referenced by multiple task evidence files: {}",
                files.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
    }
}

fn is_task_evidence_path(value: &str) -> bool {
    value
        .strip_prefix("evidence/")
        .is_some_and(|name| name.starts_with("UV2-") && name.ends_with(".md"))
}

/// Extract commit SHAs from the header/`Identificação`/`Commit:` lines of an evidence file.
fn commit_shas_in_evidence(content: &str) -> Vec<String> {
    let mut shas: Vec<String> = Vec::new();
    let mut in_identification = false;

    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            in_identification = trimmed.to_ascii_lowercase().contains("identifica");
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if !in_identification && !lower.contains("commit") {
            continue;
        }
        for sha in hex_tokens(line, 7, 40) {
            if !shas.iter().any(|known| known.eq_ignore_ascii_case(&sha)) {
                shas.push(sha);
            }
        }
    }

    shas
}

/// Contiguous runs of ASCII hex digits with `min_len..=max_len` characters. Longer runs
/// (for example a 64-character SHA-256) are ignored as a whole.
fn hex_tokens(line: &str, min_len: usize, max_len: usize) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;

    while index < bytes.len() {
        if bytes[index].is_ascii_hexdigit() {
            let start = index;
            while index < bytes.len() && bytes[index].is_ascii_hexdigit() {
                index += 1;
            }
            let run = &line[start..index];
            if run.len() >= min_len && run.len() <= max_len {
                tokens.push(run.to_string());
            }
        } else {
            index += 1;
        }
    }

    tokens
}

fn implementador_value(content: &str) -> Option<String> {
    for line in content.lines() {
        let lower = line.to_ascii_lowercase();
        let Some(position) = lower.find("implementador") else {
            continue;
        };
        let after_label = &line[position + "implementador".len()..];
        let after_stars = after_label
            .trim_start()
            .trim_start_matches('*')
            .trim_start();
        let Some(value) = after_stars.strip_prefix(':') else {
            continue;
        };
        let value = value.trim().trim_matches(|ch: char| ch == '`' || ch == '*');
        if !value.is_empty() && !is_placeholder(value) {
            return Some(value.to_string());
        }
    }
    None
}

/// `artifacts/<name>` references in a document, normalized to `artifacts/<name>`.
fn artifacts_in(content: &str) -> Vec<String> {
    let mut artifacts = Vec::new();

    for (idx, _) in content.match_indices("artifacts/") {
        let tail = &content[idx + "artifacts/".len()..];
        let end = tail
            .find(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.')))
            .unwrap_or(tail.len());
        let name = tail[..end].trim_end_matches('.');
        if name.is_empty() {
            continue;
        }
        let path = format!("artifacts/{name}");
        if !artifacts.contains(&path) {
            artifacts.push(path);
        }
    }

    artifacts
}

/// Pair each artifact path with SHA-256 literals declared on it or on the following lines
/// (up to the next artifact path, max three lines ahead).
fn artifact_sha_pairs(content: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = content.lines().collect();
    let mut pairs = Vec::new();
    let mut index = 0;

    while index < lines.len() {
        let artifacts = artifacts_in(lines[index]);
        if artifacts.is_empty() {
            index += 1;
            continue;
        }

        let mut shas = hex_tokens(lines[index], 64, 64);
        let mut next = index + 1;
        while next < lines.len() && next <= index + 3 && artifacts_in(lines[next]).is_empty() {
            shas.extend(hex_tokens(lines[next], 64, 64));
            next += 1;
        }

        for artifact in &artifacts {
            for sha in &shas {
                let pair = (artifact.clone(), sha.clone());
                if !pairs.contains(&pair) {
                    pairs.push(pair);
                }
            }
        }
        index = next;
    }

    pairs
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

fn has_own_evidence<E: PlanEnvironment>(id: &str, env: &E) -> bool {
    is_valid_evidence(&own_evidence_path(id), env)
}

fn is_valid_evidence<E: PlanEnvironment>(path: &str, env: &E) -> bool {
    evidence_size(env, path).is_some_and(|size| size > MIN_EVIDENCE_BYTES)
}

fn require_own_evidence<E: PlanEnvironment>(
    entry: &StatusEntry,
    env: &E,
    errors: &mut Vec<String>,
) {
    let path = own_evidence_path(&entry.id);
    match evidence_size(env, &path) {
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

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_PLAN: &str = r#"
| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-00 | Runtime único | a | b | `evidence/UV2-00.md` |
| UV2-01 | Proveniência | a | depende de UV2-00 | `evidence/UV2-01.md` |
| UV2-02 | Corrigir eval | a | b | `evidence/UV2-02.md` |
"#;

    const VALID_STATUS: &str = r#"
| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-00 — Runtime único | `FEITO` | [`evidence/UV2-00.md`](evidence/UV2-00.md) | ok |
| UV2-01 — Proveniência | `PARCIAL` | coberto por UV2-00 | Depende de UV2-00 |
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

    const SHA_A: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    const SHA_B: &str = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";

    struct FakeEnvironment {
        evidence: BTreeMap<String, String>,
        artifacts: BTreeSet<String>,
        commits: BTreeMap<String, CommitStatus>,
        default_commit: CommitStatus,
    }

    impl PlanEnvironment for FakeEnvironment {
        fn read_evidence(&self, rel_path: &str) -> Option<String> {
            self.evidence.get(rel_path).cloned()
        }

        fn artifact_exists(&self, rel_path: &str) -> bool {
            self.artifacts.contains(rel_path)
        }

        fn commit_status(&self, sha: &str) -> CommitStatus {
            self.commits
                .get(sha)
                .copied()
                .unwrap_or(self.default_commit)
        }
    }

    fn evidence_doc(commit: Option<&str>, implementador: Option<&str>, extra: &str) -> String {
        let mut text = String::from(
            "# UV2-00 — Evidência\n\n> **Status:** `FEITO`\n\n## Identificação\n\n- **Tarefa:** UV2-00\n",
        );
        if let Some(commit) = commit {
            text.push_str(&format!("- **Commit:** `{commit}`\n"));
        }
        if let Some(implementador) = implementador {
            text.push_str(&format!("- **Implementador:** {implementador}\n"));
        }
        text.push_str("\n## Saída\n\n```text\n");
        while text.len() < 300 {
            text.push_str("evidência hermética de teste.\n");
        }
        text.push_str("```\n");
        text.push_str(extra);
        text
    }

    fn artifact_section(paths: &[&str], sha: &str) -> String {
        let mut section = String::from("\n## Artefato\n\n");
        for path in paths {
            section.push_str(&format!(
                "- **Caminho:** `docs/plano/progresso/2.0/{path}`\n- **SHA-256:** `{sha}`\n"
            ));
        }
        section
    }

    fn base_environment() -> FakeEnvironment {
        let mut evidence = BTreeMap::new();
        evidence.insert(
            "evidence/UV2-00.md".to_string(),
            evidence_doc(
                Some("abc1234"),
                Some("agente OpenCode"),
                &artifact_section(&["artifacts/UV2-00.json"], SHA_A),
            ),
        );
        evidence.insert(
            "evidence/G1.md".to_string(),
            evidence_doc(Some("abc1234"), Some("agente OpenCode"), ""),
        );

        let mut artifacts = BTreeSet::new();
        artifacts.insert("artifacts/UV2-00.json".to_string());

        let mut commits = BTreeMap::new();
        commits.insert("abc1234".to_string(), CommitStatus::Ancestor);

        FakeEnvironment {
            evidence,
            artifacts,
            commits,
            default_commit: CommitStatus::Unavailable,
        }
    }

    fn docs<'a>(plan: &'a str, status: &'a str) -> PlanDocs<'a> {
        PlanDocs {
            plan,
            status,
            gates: VALID_GATES,
            agents: VALID_AGENTS,
        }
    }

    #[test]
    fn valid_docs_pass() {
        let env = base_environment();
        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);

        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
        assert_eq!(parse_plan_task_rows(VALID_PLAN).len(), 3);
        assert_eq!(parse_status_entries(VALID_STATUS).len(), 3);
        assert_eq!(parse_gate_entries(VALID_GATES).len(), 8);
    }

    struct MissingAdrEnvironment(FakeEnvironment);

    impl PlanEnvironment for MissingAdrEnvironment {
        fn read_evidence(&self, rel_path: &str) -> Option<String> {
            self.0.read_evidence(rel_path)
        }

        fn artifact_exists(&self, rel_path: &str) -> bool {
            self.0.artifact_exists(rel_path)
        }

        fn commit_status(&self, sha: &str) -> CommitStatus {
            self.0.commit_status(sha)
        }

        fn adr_exists(&self, _prefix: &str) -> bool {
            false
        }
    }

    #[test]
    fn evidence_citing_missing_adr_fails() {
        let mut env = base_environment();
        env.evidence
            .get_mut("evidence/UV2-00.md")
            .expect("base evidence")
            .push_str("\nVer ADR-777 para a decisão.\n");
        let env = MissingAdrEnvironment(env);

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors.iter().any(|error| error.contains("ADR-777")),
            "expected missing ADR error, got: {errors:#?}"
        );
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
        let mut env = base_environment();
        env.evidence.remove("evidence/UV2-00.md");

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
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
        let env = base_environment();
        let plan_docs = PlanDocs {
            plan: VALID_PLAN,
            status: VALID_STATUS,
            gates: &gates,
            agents: VALID_AGENTS,
        };

        let errors = check_plan_docs(&plan_docs, &env);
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
        let env = base_environment();

        let errors = check_plan_docs(&docs(&plan, VALID_STATUS), &env);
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
        let env = base_environment();

        let errors = check_plan_docs(&docs(VALID_PLAN, &status), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("UV2-99") && error.contains("does not exist")),
            "expected orphan task error, got: {errors:#?}"
        );
    }

    #[test]
    fn dependency_syntax_variants_parse() {
        let plan = r#"
| ID | Tarefa | Aceite |
|---|---|---|
| UV2-01 | A | Depende de UV2-95/96 |
| UV2-02 | B | depende de UV2-95..97 |
| UV2-03 | C | DEPENDE DE UV2-10 + UV2-11, não de UV2-12 |
| UV2-04 | D | não depende de UV2-13 |
"#;
        let edges = parse_dependencies("PLANO-2.0.md", plan);
        let targets = |source: &str| -> Vec<String> {
            edges
                .iter()
                .filter(|edge| edge.source == source)
                .map(|edge| edge.target.clone())
                .collect()
        };

        assert_eq!(targets("UV2-01"), vec!["UV2-95", "UV2-96"]);
        assert_eq!(targets("UV2-02"), vec!["UV2-95", "UV2-96", "UV2-97"]);
        assert_eq!(targets("UV2-03"), vec!["UV2-10", "UV2-11"]);
        assert!(targets("UV2-04").is_empty(), "negated dependency parsed");
    }

    #[test]
    fn orphan_dependency_fails() {
        let plan = VALID_PLAN.replace(
            "| UV2-02 | Corrigir eval | a | b |",
            "| UV2-02 | Corrigir eval | a | depende de UV2-99 |",
        );
        assert_ne!(plan, VALID_PLAN, "plan fixture replacement failed");
        let env = base_environment();

        let errors = check_plan_docs(&docs(&plan, VALID_STATUS), &env);
        assert!(
            errors.iter().any(|error| error.contains("UV2-02")
                && error.contains("UV2-99")
                && error.contains("does not exist in PLANO-2.0.md")),
            "expected orphan dependency error, got: {errors:#?}"
        );
    }

    #[test]
    fn self_dependency_fails() {
        let plan = VALID_PLAN.replace(
            "| UV2-00 | Runtime único | a | b |",
            "| UV2-00 | Runtime único | a | depende de UV2-00 |",
        );
        assert_ne!(plan, VALID_PLAN, "plan fixture replacement failed");
        let env = base_environment();

        let errors = check_plan_docs(&docs(&plan, VALID_STATUS), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("UV2-00") && error.contains("depends on itself")),
            "expected self-dependency error, got: {errors:#?}"
        );
    }

    #[test]
    fn dependency_cycle_fails() {
        let plan = VALID_PLAN
            .replace(
                "| UV2-00 | Runtime único | a | b |",
                "| UV2-00 | Runtime único | a | depende de UV2-02 |",
            )
            .replace(
                "| UV2-02 | Corrigir eval | a | b |",
                "| UV2-02 | Corrigir eval | a | depende de UV2-00 |",
            );
        let status = VALID_STATUS.replace(
            "| UV2-02 — Corrigir eval | `PENDENTE` | — | — |",
            "| UV2-02 — Corrigir eval | `PENDENTE` | — | Depende de UV2-00 |",
        );
        let env = base_environment();

        let errors = check_plan_docs(&docs(&plan, &status), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("dependency cycle") && error.contains("UV2-00"))
                && errors
                    .iter()
                    .any(|error| error.contains("dependency cycle") && error.contains("UV2-02")),
            "expected dependency cycle error, got: {errors:#?}"
        );
    }

    #[test]
    fn feito_depending_on_parcial_fails() {
        let plan = VALID_PLAN.replace(
            "| UV2-00 | Runtime único | a | b |",
            "| UV2-00 | Runtime único | a | depende de UV2-01 |",
        );
        assert_ne!(plan, VALID_PLAN, "plan fixture replacement failed");
        let env = base_environment();

        let errors = check_plan_docs(&docs(&plan, VALID_STATUS), &env);
        assert!(
            errors.iter().any(|error| error.contains("UV2-00")
                && error.contains("FEITO")
                && error.contains("UV2-01")
                && error.contains("PARCIAL")),
            "expected FEITO-depends-on-PARCIAL error, got: {errors:#?}"
        );
    }

    #[test]
    fn evidence_commit_not_ancestor_of_head_fails() {
        let mut env = base_environment();
        env.evidence.insert(
            "evidence/UV2-00.md".to_string(),
            evidence_doc(
                Some("deadbee"),
                Some("agente OpenCode"),
                &artifact_section(&["artifacts/UV2-00.json"], SHA_A),
            ),
        );
        env.commits
            .insert("deadbee".to_string(), CommitStatus::NotAncestor);

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors.iter().any(|error| error.contains("deadbee")
                && error.contains("not an ancestor of HEAD")),
            "expected stale commit error, got: {errors:#?}"
        );
    }

    #[test]
    fn evidence_commit_missing_from_repo_fails() {
        let mut env = base_environment();
        env.evidence.insert(
            "evidence/UV2-00.md".to_string(),
            evidence_doc(
                Some("0ddba11"),
                Some("agente OpenCode"),
                &artifact_section(&["artifacts/UV2-00.json"], SHA_A),
            ),
        );
        env.commits
            .insert("0ddba11".to_string(), CommitStatus::Missing);

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors.iter().any(|error| error.contains("0ddba11")
                && error.contains("does not exist in the repository")),
            "expected missing commit error, got: {errors:#?}"
        );
    }

    #[test]
    fn evidence_without_commit_fails() {
        let mut env = base_environment();
        env.evidence.insert(
            "evidence/UV2-00.md".to_string(),
            evidence_doc(
                None,
                Some("agente OpenCode"),
                &artifact_section(&["artifacts/UV2-00.json"], SHA_A),
            ),
        );

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("declares no commit SHA")),
            "expected missing SHA error, got: {errors:#?}"
        );
    }

    #[test]
    fn commit_check_skipped_when_not_a_git_repo() {
        let mut env = base_environment();
        env.commits.clear();
        env.default_commit = CommitStatus::Unavailable;

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(errors.is_empty(), "unexpected errors: {errors:#?}");
    }

    #[test]
    fn missing_implementador_fails() {
        let mut env = base_environment();
        env.evidence.insert(
            "evidence/UV2-00.md".to_string(),
            evidence_doc(
                Some("abc1234"),
                None,
                &artifact_section(&["artifacts/UV2-00.json"], SHA_A),
            ),
        );

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("has no Implementador")),
            "expected missing Implementador error, got: {errors:#?}"
        );
    }

    #[test]
    fn duplicate_artifact_reference_fails() {
        let status = VALID_STATUS.replace(
            "| UV2-02 — Corrigir eval | `PENDENTE` | — | — |",
            "| UV2-02 — Corrigir eval | `FEITO` | [`evidence/UV2-02.md`](evidence/UV2-02.md) | ok |",
        );
        let mut env = base_environment();
        env.evidence.insert(
            "evidence/UV2-02.md".to_string(),
            evidence_doc(
                Some("abc1234"),
                Some("agente OpenCode"),
                &artifact_section(&["artifacts/UV2-00.json"], SHA_B),
            ),
        );

        let errors = check_plan_docs(&docs(VALID_PLAN, &status), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("artifacts/UV2-00.json")
                    && error.contains("multiple task evidence files")),
            "expected duplicate artifact error, got: {errors:#?}"
        );
    }

    #[test]
    fn duplicate_sha_for_two_artifacts_fails() {
        let mut env = base_environment();
        env.artifacts.insert("artifacts/a.json".to_string());
        env.artifacts.insert("artifacts/b.json".to_string());
        env.evidence.insert(
            "evidence/UV2-00.md".to_string(),
            evidence_doc(
                Some("abc1234"),
                Some("agente OpenCode"),
                &artifact_section(&["artifacts/a.json", "artifacts/b.json"], SHA_A),
            ),
        );

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains(SHA_A) && error.contains("multiple artifacts")),
            "expected duplicate SHA error, got: {errors:#?}"
        );
    }

    #[test]
    fn artifact_references_are_parsed() {
        let section = artifact_section(&["artifacts/a.json", "artifacts/b.json"], SHA_A);
        assert_eq!(
            artifacts_in(&section),
            vec!["artifacts/a.json", "artifacts/b.json"]
        );
        assert_eq!(
            artifact_sha_pairs(&section),
            vec![
                ("artifacts/a.json".to_string(), SHA_A.to_string()),
                ("artifacts/b.json".to_string(), SHA_A.to_string()),
            ]
        );
    }

    #[test]
    fn missing_artifact_fails() {
        let mut env = base_environment();
        env.artifacts.clear();

        let errors = check_plan_docs(&docs(VALID_PLAN, VALID_STATUS), &env);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("artifacts/UV2-00.json")
                    && error.contains("does not exist under")),
            "expected missing artifact error, got: {errors:#?}"
        );
    }
}
