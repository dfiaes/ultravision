use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use uv_core::UvError;

use crate::commands::{BenchIngestOut, BenchSearchOut, BenchThumbsOut, DbCheckOut, EvalOut};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildEnvInfo {
    pub os: String,
    pub arch: String,
    pub build_profile: String,
    pub git_commit: String,
    pub rust_edition: String,
    pub timestamp_unix_ms: i64,
}

impl BuildEnvInfo {
    pub fn capture() -> Self {
        let build_profile = if cfg!(debug_assertions) {
            "dev"
        } else {
            "release"
        }
        .to_owned();

        let git_commit = Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "uncommitted".to_owned());

        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            build_profile,
            git_commit,
            rust_edition: "2024".to_owned(),
            timestamp_unix_ms: uv_db::now_unix_ms(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct M0BenchmarkSuiteReport {
    pub env: BuildEnvInfo,
    pub db_check: DbCheckOut,
    pub bench_ingest: BenchIngestOut,
    pub bench_search: BenchSearchOut,
    pub bench_thumbs: BenchThumbsOut,
    pub eval: EvalOut,
}

pub fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), UvError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(value)
        .map_err(|e| UvError::InvalidInput(format!("failed to serialize JSON report: {e}")))?;
    fs::write(path, format!("{json}\n"))?;
    Ok(())
}

pub fn render_eval_markdown(eval: &EvalOut) -> String {
    format!(
        "# UltraVision M0 Evaluation Report\n\n\
        - **OS / Arch:** `{os}` / `{arch}`\n\
        - **Build Profile:** `{profile}` (`git:{commit}`)\n\
        - **Queries File:** `{qpath}` ({n} queries, mode `{mode}`)\n\
        - **Background Indexing During Bench:** `disabled`\n\n\
        ## Quality Metrics\n\n\
        | Metric | Measured | Target | Status |\n\
        |---|---:|---:|---|\n\
        | Recall@10 | {r10:.4} | >= 0.75 | {r10_ok} |\n\
        | Recall normalizado@10 | {rnorm:.4} | reportar | - |\n\
        | Success@10 | {success:.4} | reportar | - |\n\
        | MRR@10 | {mrr10:.4} | > 0.65 | {mrr_ok} |\n\
        | MRR@100 | {mrr100:.4} | reportar | - |\n\
        | nDCG@10 | {ndcg:.4} | > 0.70 | {ndcg_ok} |\n\n\
        ## Eval Latency\n\n\
        - `p50`: {p50:.2} ms\n\
        - `p95`: {p95:.2} ms\n\
        - `p99`: {p99:.2} ms\n\
        - `max`: {max:.2} ms\n",
        os = eval.env.os,
        arch = eval.env.arch,
        profile = eval.env.build_profile,
        commit = eval.env.git_commit,
        qpath = eval.queries_path,
        n = eval.summary.queries_evaluated,
        mode = eval.mode,
        r10 = eval.summary.recall_at_10,
        r10_ok = if eval.summary.pass_recall_ge_0_75 {
            "PASS"
        } else {
            "FAIL"
        },
        rnorm = eval.summary.recall_normalized_at_10,
        success = eval.summary.success_at_10,
        mrr10 = eval.summary.mrr_at_10,
        mrr_ok = if eval.summary.pass_mrr_gt_0_65 {
            "PASS"
        } else {
            "FAIL"
        },
        mrr100 = eval.summary.mrr_at_100,
        ndcg = eval.summary.ndcg_at_10,
        ndcg_ok = if eval.summary.pass_ndcg_gt_0_70 {
            "PASS"
        } else {
            "FAIL"
        },
        p50 = eval.summary.latency.p50_ms,
        p95 = eval.summary.latency.p95_ms,
        p99 = eval.summary.latency.p99_ms,
        max = eval.summary.latency.max_ms,
    )
}

pub fn render_suite_markdown(suite: &M0BenchmarkSuiteReport) -> String {
    format!(
        "# UltraVision M0 Benchmark Report (2026-11-12)\n\n\
        - **OS / Arch:** `{os}` / `{arch}`\n\
        - **Build Profile:** `{profile}` (`git:{commit}`)\n\
        - **Background Indexing During Search Benchmarks:** `disabled`\n\n\
        ## Gate Acceptance Summary (D2, D3, D4)\n\n\
        | Criterion | Metric | Measured | Target | Status |\n\
        |---|---|---|---|---|\n\
        | **D2** (`db check`) | SQLite integrity & FK check | integrity={int_ok}, fk={fk_ok}, v{ver}, {jm} | ok, v1, WAL | {d2_ok} |\n\
        | **D3** (`bench ingest`) | {ing_n} photos full ingest | {ing_s:.2} s ({ing_rate:.1} img/s) | <= 600 s | {d3_ok} |\n\
        | **D4** (`bench search`) | Warm search latency (p50 / p95 / p99) | {w_p50:.2} ms / {w_p95:.2} ms / {w_p99:.2} ms | p50 <= 60 ms, p95 < 150 ms | {d4_ok} |\n\
        | **D4** (`bench search`) | Cold search latency (open + 1st pass) | first={c_first:.2} ms, pass p50={c_p50:.2} ms | reported | MEASURED |\n\
        | **M-02** (`bench thumbs`) | {th_n} thumbnails throughput | {th_rate:.0} thumbs/min ({th_ms:.0} ms) | >= 5000/min | {th_ok} |\n\
        | **Eval** (`eval`) | Recall@10 / MRR@10 / nDCG@10 ({ev_n} queries) | {r10:.4} / {mrr:.4} / {ndcg:.4} | >=0.75 / >0.65 / >0.70 | {ev_ok} |\n\n\
        ## Detailed Results\n\n\
        ### D3: Ingestion (`uv-cli bench ingest`)\n\
        - Root: `{ing_root}`\n\
        - Photos ingested: `{ing_n}` (`thumbs={ing_th}`, `embeddings={ing_emb}`, `jobs={ing_jobs}`)\n\
        - Elapsed: `{ing_ms} ms` (`{ing_s:.2} s`), Throughput: `{ing_rate:.2} img/s`\n\n\
        ### D4: Search Latency (`uv-cli bench search`)\n\
        - Queries: `{q_n}` (`repeat={repeat}`, `warmup_discarded={warmup}`, `warm_samples={w_samples}`)\n\
        - Cold first query (`\"cachorro na praia\"` incl. index open): `{c_first:.2} ms`\n\
        - Cold pass (`count={c_n}`): `p50={c_p50:.2} ms`, `p95={c_p95:.2} ms`, `p99={c_p99:.2} ms`\n\
        - Warm (`count={w_samples}`): `min={w_min:.2} ms`, `p50={w_p50:.2} ms`, `p95={w_p95:.2} ms`, `p99={w_p99:.2} ms`, `max={w_max:.2} ms`\n\n\
        ### Evaluation (`uv-cli eval`)\n\
        - Queries evaluated: `{ev_n}`\n\
        - `Recall@10 = {r10:.4}`, `MRR@10 = {mrr:.4}`, `nDCG@10 = {ndcg:.4}`\n",
        os = suite.env.os,
        arch = suite.env.arch,
        profile = suite.env.build_profile,
        commit = suite.env.git_commit,
        int_ok = suite.db_check.integrity_ok,
        fk_ok = suite.db_check.foreign_keys_ok,
        ver = suite.db_check.schema_version,
        jm = suite.db_check.journal_mode,
        d2_ok = if suite.db_check.integrity_ok && suite.db_check.foreign_keys_ok {
            "PASS"
        } else {
            "FAIL"
        },
        ing_n = suite.bench_ingest.photos_ingested,
        ing_s = suite.bench_ingest.elapsed_secs,
        ing_rate = suite.bench_ingest.throughput_img_s,
        d3_ok = if suite.bench_ingest.pass_le_600s {
            "PASS"
        } else {
            "FAIL"
        },
        w_p50 = suite.bench_search.warm.p50_ms,
        w_p95 = suite.bench_search.warm.p95_ms,
        w_p99 = suite.bench_search.warm.p99_ms,
        d4_ok = if suite.bench_search.pass_p50_le_60ms && suite.bench_search.pass_p95_lt_150ms {
            "PASS"
        } else {
            "FAIL"
        },
        c_first = suite.bench_search.cold_first_query_ms,
        c_p50 = suite.bench_search.cold_pass.p50_ms,
        th_n = suite.bench_thumbs.count,
        th_rate = suite.bench_thumbs.thumbs_per_min,
        th_ms = suite.bench_thumbs.elapsed_ms,
        th_ok = if suite.bench_thumbs.thumbs_per_min >= 5000.0 {
            "PASS"
        } else {
            "FAIL"
        },
        ev_n = suite.eval.summary.queries_evaluated,
        r10 = suite.eval.summary.recall_at_10,
        mrr = suite.eval.summary.mrr_at_10,
        ndcg = suite.eval.summary.ndcg_at_10,
        ev_ok = if suite.eval.summary.pass_recall_ge_0_75
            && suite.eval.summary.pass_mrr_gt_0_65
            && suite.eval.summary.pass_ndcg_gt_0_70
        {
            "PASS"
        } else {
            "FAIL"
        },
        ing_root = suite.bench_ingest.root,
        ing_th = suite.bench_ingest.thumbs_generated,
        ing_emb = suite.bench_ingest.embeddings_computed,
        ing_jobs = suite.bench_ingest.jobs_executed,
        ing_ms = suite.bench_ingest.elapsed_ms,
        q_n = suite.bench_search.queries_count,
        repeat = suite.bench_search.repeat,
        warmup = suite.bench_search.warmup,
        w_samples = suite.bench_search.warm.count,
        c_n = suite.bench_search.cold_pass.count,
        c_p95 = suite.bench_search.cold_pass.p95_ms,
        c_p99 = suite.bench_search.cold_pass.p99_ms,
        w_min = suite.bench_search.warm.min_ms,
        w_max = suite.bench_search.warm.max_ms,
    )
}
