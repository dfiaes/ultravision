use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uv_core::{
    AssetFilter, AssetId, AssetKind, CancelToken, Evidence, RgbaImage, SearchMode, SearchRequest,
    SearchToken, ThumbRequest, ThumbVariant, UvError,
};
use uv_db::{DbWriterActor, PersonFaceRepo, PersonSummary, WriterConfig, db_check, open_rw};
use uv_index::{DuplicateGroup, DuplicateOptions, SqliteVecIndex, find_duplicates};
use uv_ingest::{
    FaceClusterOptions, IngestConfig, IngestOrchestrator, IngestProfile, IngestStats,
    cluster_faces, scan_directory,
};
use uv_media::{DefaultThumbnailer, content_addressed_rel_path};
use uv_ml::{
    BgeReranker, EmbeddingGemma2Embedder, ProvisionOptions, SystemOcrEngine,
    check_system_ocr_available, detect_nvidia_cuda_hardware, ensure_cuda_runtime_provisioned,
    ensure_directml_runtime_provisioned, ensure_models_provisioned, inspect_cuda_runtime,
};
use uv_search::SearchOrchestrator;

use crate::cli::{
    BenchCommand, BenchIngestArgs, BenchSearchArgs, BenchSuiteArgs, BenchThumbsArgs, Cli,
    CliProfile, CliSearchMode, Command, DbCheckArgs, DbCommand, DuplicatesArgs, EvalArgs,
    IndexArgs, PeopleArgs, SearchArgs, SetupArgs,
};
use crate::fixtures::{
    ensure_photos_fixture, ensure_queries_and_golden, load_labeled_queries, resolve_library_paths,
};
use crate::metrics::{EvalSummary, LatencySummary, QueryEvalResult, score_query_ranking};
use crate::report::{
    BuildEnvInfo, M0BenchmarkSuiteReport, render_eval_markdown, render_suite_markdown,
    write_json_pretty,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbCheckOut {
    pub library_db: String,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub schema_version: u32,
    pub journal_mode: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexOut {
    pub library_db: String,
    pub root: String,
    pub scanned: usize,
    pub added: usize,
    pub skipped_unchanged: usize,
    pub moved_or_renamed: usize,
    pub modified: usize,
    pub missing_marked: usize,
    pub restored: usize,
    pub jobs_executed: usize,
    pub jobs_skipped: usize,
    pub jobs_failed: usize,
    pub thumbs_generated: usize,
    pub embeddings_computed: usize,
    pub elapsed_ms: u128,
    pub throughput_img_s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchMomentOut {
    pub asset_id: AssetId,
    pub rel_path: String,
    pub kind: AssetKind,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub score: f32,
    pub thumbnail: Option<String>,
    pub evidence: Vec<Evidence>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchOut {
    pub query: String,
    pub mode: String,
    pub took_ms: u64,
    pub visual_hits: usize,
    pub audio_hits: usize,
    pub text_hits: usize,
    pub fts_hits: usize,
    pub face_hits: usize,
    pub reranked: usize,
    pub moments: Vec<SearchMomentOut>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchIngestOut {
    pub env: BuildEnvInfo,
    pub root: String,
    pub library_db: String,
    pub photos_ingested: usize,
    pub thumbs_generated: usize,
    pub embeddings_computed: usize,
    pub jobs_executed: usize,
    pub elapsed_ms: u128,
    pub elapsed_secs: f64,
    pub throughput_img_s: f64,
    pub pass_le_600s: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchSearchOut {
    pub env: BuildEnvInfo,
    pub queries_path: String,
    pub library_db: String,
    pub mode: String,
    pub queries_count: usize,
    pub repeat: usize,
    pub warmup: usize,
    pub cold_first_query_ms: f64,
    pub cold_pass: LatencySummary,
    pub warm: LatencySummary,
    pub pass_p50_le_60ms: bool,
    pub pass_p95_lt_150ms: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchThumbsOut {
    pub env: BuildEnvInfo,
    pub count: usize,
    pub cache_hits_verified: usize,
    pub elapsed_ms: f64,
    pub thumbs_per_sec: f64,
    pub thumbs_per_min: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalOut {
    pub env: BuildEnvInfo,
    pub queries_path: String,
    pub library_db: String,
    pub mode: String,
    pub summary: EvalSummary,
    pub per_query: Vec<QueryEvalResult>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupOut {
    pub library_db: Option<String>,
    pub cache_dir: Option<String>,
    pub integrity_ok: Option<bool>,
    pub foreign_keys_ok: Option<bool>,
    pub models_dir: String,
    pub manifest_path: String,
    pub verified_models: usize,
    pub downloaded_count: usize,
    pub generated_count: usize,
    pub already_verified_count: usize,
    pub ffmpeg_available: bool,
    pub ffprobe_available: bool,
    pub system_ocr_available: bool,
    pub system_ocr_engine: String,
    pub nvidia_gpu_detected: bool,
    pub nvidia_gpu_detail: String,
    pub cuda_runtime_ready: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicatesOut {
    pub library_db: String,
    pub total_groups: usize,
    pub total_duplicate_assets: usize,
    pub groups: Vec<DuplicateGroup>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeopleOut {
    pub library_db: String,
    pub total_people: usize,
    pub people: Vec<PersonSummary>,
}

pub fn run_cli(cli: Cli) -> Result<(), UvError> {
    match cli.command {
        Command::Db {
            action: DbCommand::Check(args),
        } => {
            let out = run_db_check(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out)
                        .map_err(|e| UvError::InvalidInput(e.to_string()))?
                );
            } else {
                println!(
                    "db check {}: integrity={} foreign_keys={} schema_v={} journal={}",
                    out.library_db,
                    out.integrity_ok,
                    out.foreign_keys_ok,
                    out.schema_version,
                    out.journal_mode
                );
            }
            if !out.integrity_ok || !out.foreign_keys_ok {
                return Err(UvError::Database("database check failed".to_owned()));
            }
        }
        Command::Index(args) => {
            let out = run_index(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out)
                        .map_err(|e| UvError::InvalidInput(e.to_string()))?
                );
            } else {
                println!(
                    "indexed {} files ({} added, {} unchanged, {} thumbs, {} embeddings) in {} ms ({:.1} img/s)",
                    out.scanned,
                    out.added,
                    out.skipped_unchanged,
                    out.thumbs_generated,
                    out.embeddings_computed,
                    out.elapsed_ms,
                    out.throughput_img_s
                );
            }
        }
        Command::Search(args) => {
            let out = run_search(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out)
                        .map_err(|e| UvError::InvalidInput(e.to_string()))?
                );
            } else {
                println!(
                    "search {:?} [{}] returned {} moments in {} ms (visual={}, fts={}, face={})",
                    out.query,
                    out.mode,
                    out.moments.len(),
                    out.took_ms,
                    out.visual_hits,
                    out.fts_hits,
                    out.face_hits
                );
                for (rank, m) in out.moments.iter().enumerate() {
                    println!(
                        "  #{:<2} score={:.4} asset={} ({:?}) {:?}..{:?} evidence={:?}",
                        rank + 1,
                        m.score,
                        m.rel_path,
                        m.kind,
                        m.start_ms,
                        m.end_ms,
                        m.evidence
                    );
                }
            }
        }
        Command::Bench { action } => match action {
            BenchCommand::Ingest(args) => {
                let out = run_bench_ingest(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench ingest: {} photos in {:.2} s ({:.1} img/s) [target <=600s: {}]",
                        out.photos_ingested,
                        out.elapsed_secs,
                        out.throughput_img_s,
                        if out.pass_le_600s { "PASS" } else { "FAIL" }
                    );
                }
            }
            BenchCommand::Search(args) => {
                let out = run_bench_search(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench search ({} queries x {} reps, {} warmup discarded): cold_first={:.2}ms | warm p50={:.2}ms p95={:.2}ms p99={:.2}ms [p50<=60ms: {}, p95<150ms: {}]",
                        out.queries_count,
                        out.repeat,
                        out.warmup,
                        out.cold_first_query_ms,
                        out.warm.p50_ms,
                        out.warm.p95_ms,
                        out.warm.p99_ms,
                        if out.pass_p50_le_60ms { "PASS" } else { "FAIL" },
                        if out.pass_p95_lt_150ms {
                            "PASS"
                        } else {
                            "FAIL"
                        }
                    );
                }
            }
            BenchCommand::Thumbs(args) => {
                let out = run_bench_thumbs(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "bench thumbs ({} thumbs): {:.1} ms ({:.0} thumbs/min, {:.1} thumbs/s)",
                        out.count, out.elapsed_ms, out.thumbs_per_min, out.thumbs_per_sec
                    );
                }
            }
            BenchCommand::Suite(args) => {
                let out = run_bench_suite(&args)?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out)
                            .map_err(|e| UvError::InvalidInput(e.to_string()))?
                    );
                } else {
                    println!(
                        "suite written to {} & {} | D2={} D3={:.2}s D4_p50={:.2}ms D4_p95={:.2}ms Recall@10={:.4}",
                        args.out.display(),
                        args.out.with_extension("md").display(),
                        out.db_check.integrity_ok && out.db_check.foreign_keys_ok,
                        out.bench_ingest.elapsed_secs,
                        out.bench_search.warm.p50_ms,
                        out.bench_search.warm.p95_ms,
                        out.eval.summary.recall_at_10
                    );
                }
            }
        },
        Command::Eval(args) => {
            let out = run_eval(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out)
                        .map_err(|e| UvError::InvalidInput(e.to_string()))?
                );
            } else {
                println!(
                    "eval ({} queries): Recall@10={:.4} MRR={:.4} nDCG@10={:.4} (p50={:.2}ms p95={:.2}ms)",
                    out.summary.queries_evaluated,
                    out.summary.recall_at_10,
                    out.summary.mrr,
                    out.summary.ndcg_at_10,
                    out.summary.latency.p50_ms,
                    out.summary.latency.p95_ms
                );
            }
        }
        Command::Setup(args) => {
            let out = run_setup(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!(
                    "setup complete: models={} verified={} (downloaded={}, generated={}, cached={}), ffmpeg={}, ffprobe={}, system_ocr={}",
                    out.models_dir,
                    out.verified_models,
                    out.downloaded_count,
                    out.generated_count,
                    out.already_verified_count,
                    out.ffmpeg_available,
                    out.ffprobe_available,
                    out.system_ocr_available
                );
            }
        }
        Command::Duplicates(args) => {
            let out = run_duplicates(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!(
                    "duplicates ({} groups, {} assets) in {}",
                    out.total_groups, out.total_duplicate_assets, out.library_db
                );
                for g in &out.groups {
                    println!(
                        "  [{}] kind={:?} sim={:.3} keep={} members={}",
                        g.group_id,
                        g.match_kind,
                        g.similarity,
                        g.recommended_keep_id,
                        g.assets
                            .iter()
                            .map(|a| a.rel_path.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
            }
        }
        Command::People(args) => {
            let out = run_people(&args)?;
            if args.json {
                print_json_pretty(&out)?;
            } else {
                println!("people ({}) in {}", out.total_people, out.library_db);
                for p in &out.people {
                    println!(
                        "  #{} {} (assets={}, faces={}, cover_face={:?})",
                        p.id, p.name, p.asset_count, p.face_count, p.cover_face_id
                    );
                }
            }
        }
    }
    Ok(())
}

fn print_json_pretty<T: Serialize>(value: &T) -> Result<(), UvError> {
    println!(
        "{}",
        serde_json::to_string_pretty(value).map_err(|e| UvError::InvalidInput(e.to_string()))?
    );
    Ok(())
}

pub fn run_db_check(args: &DbCheckArgs) -> Result<DbCheckOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    let conn = open_rw(&db_path)?;
    let report = db_check(&conn)?;
    Ok(DbCheckOut {
        library_db: db_path.to_string_lossy().into_owned(),
        integrity_ok: report.integrity_ok,
        foreign_keys_ok: report.foreign_keys_ok,
        schema_version: report.schema_version,
        journal_mode: report.journal_mode,
    })
}

pub fn run_setup(args: &SetupArgs) -> Result<SetupOut, UvError> {
    let (library_db, cache_dir_str, integrity_ok, foreign_keys_ok) =
        if let Some(lib) = args.library.as_ref() {
            let (db_path, cache_dir) = resolve_library_paths(lib);
            fs::create_dir_all(&cache_dir)?;
            let conn = open_rw(&db_path)?;
            let report = db_check(&conn)?;
            if !report.integrity_ok || !report.foreign_keys_ok {
                return Err(UvError::Database(
                    "library database failed integrity/foreign_key check during setup".to_owned(),
                ));
            }
            (
                Some(db_path.to_string_lossy().into_owned()),
                Some(cache_dir.to_string_lossy().into_owned()),
                Some(report.integrity_ok),
                Some(report.foreign_keys_ok),
            )
        } else {
            (None, None, None, None)
        };

    let prov_opts = ProvisionOptions {
        allow_download: !args.offline,
        generate_compact_fallback: !args.strict,
        force_redownload: args.latest && !args.offline,
        ignore_pinned_checksum_for_remote: args.latest && !args.offline,
        ..ProvisionOptions::default()
    };
    let report = ensure_models_provisioned(args.models_dir.as_deref(), None, &prov_opts)?;

    if !args.offline {
        let _ = ensure_directml_runtime_provisioned(Some(&report.models_dir), true, &|msg| {
            eprintln!("[uv-cli setup] {msg}")
        });
    }

    let hw = detect_nvidia_cuda_hardware();
    if (args.cuda || args.bundle_cuda || (args.auto_cuda && hw.nvidia_gpu_present)) && !args.offline
    {
        if let Err(err) = ensure_cuda_runtime_provisioned(
            Some(&report.models_dir),
            args.bundle_cuda,
            true,
            &|msg| eprintln!("[uv-cli setup] {msg}"),
        ) {
            if args.cuda || args.bundle_cuda {
                return Err(err);
            }
            eprintln!(
                "[uv-cli setup] aviso: falha ao baixar runtime CUDA ({err}); DirectML/CPU ativo como fallback."
            );
        }
    }
    let cuda_status = inspect_cuda_runtime(Some(&report.models_dir));

    let ocr_engine = check_system_ocr_available();

    Ok(SetupOut {
        library_db,
        cache_dir: cache_dir_str,
        integrity_ok,
        foreign_keys_ok,
        models_dir: report.models_dir.to_string_lossy().into_owned(),
        manifest_path: report.manifest_path.to_string_lossy().into_owned(),
        verified_models: report.verified_models,
        downloaded_count: report.downloaded_count,
        generated_count: report.generated_count,
        already_verified_count: report.already_verified_count,
        ffmpeg_available: probe_cli_tool("ffmpeg"),
        ffprobe_available: probe_cli_tool("ffprobe"),
        system_ocr_available: ocr_engine != SystemOcrEngine::Unavailable,
        system_ocr_engine: ocr_engine.as_str().to_owned(),
        nvidia_gpu_detected: hw.nvidia_gpu_present,
        nvidia_gpu_detail: hw.detail,
        cuda_runtime_ready: cuda_status.ready,
    })
}

pub fn run_duplicates(args: &DuplicatesArgs) -> Result<DuplicatesOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    let conn = open_rw(&db_path)?;
    let groups = find_duplicates(
        &conn,
        &DuplicateOptions {
            phash_max_distance: args.phash_max_distance,
            visual_cosine_threshold: args.visual_threshold,
        },
    )?;
    let total_duplicate_assets = groups.iter().map(|g| g.assets.len()).sum();
    Ok(DuplicatesOut {
        library_db: db_path.to_string_lossy().into_owned(),
        total_groups: groups.len(),
        total_duplicate_assets,
        groups,
    })
}

pub fn run_people(args: &PeopleArgs) -> Result<PeopleOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    if args.cluster {
        let db = DbWriterActor::spawn(&db_path, WriterConfig::default())?;
        let res = cluster_faces(&db, &FaceClusterOptions::default());
        let shutdown_res = db.shutdown();
        let _ = res?;
        shutdown_res?;
    }
    let conn = open_rw(&db_path)?;
    let people = PersonFaceRepo::list_people_with_counts(&conn, args.include_hidden)?;
    Ok(PeopleOut {
        library_db: db_path.to_string_lossy().into_owned(),
        total_people: people.len(),
        people,
    })
}

fn probe_cli_tool(name: &str) -> bool {
    ProcessCommand::new(name)
        .arg("-version")
        .output()
        .is_ok_and(|out| out.status.success())
}

pub fn run_index(args: &IndexArgs) -> Result<IndexOut, UvError> {
    let (db_path, cache_dir) = resolve_library_paths(&args.library);
    let profile = match args.profile {
        CliProfile::M0 => IngestProfile::M0Default,
        CliProfile::Full => IngestProfile::Full,
    };

    let cancel = CancelToken::new();
    let (effective_root, temp_stage) = prepare_limited_root(&args.root, args.limit, &cancel)?;

    let start = Instant::now();
    let stats = ingest_directory_into_library(&db_path, &cache_dir, &effective_root, profile)?;
    let elapsed = start.elapsed();

    if let Some(stage_dir) = temp_stage {
        let _ = fs::remove_dir_all(stage_dir);
    }

    let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
    let processed = (stats.added + stats.modified + stats.skipped_unchanged).max(1);
    Ok(IndexOut {
        library_db: db_path.to_string_lossy().into_owned(),
        root: args.root.to_string_lossy().into_owned(),
        scanned: stats.scanned,
        added: stats.added,
        skipped_unchanged: stats.skipped_unchanged,
        moved_or_renamed: stats.moved_or_renamed,
        modified: stats.modified,
        missing_marked: stats.missing_marked,
        restored: stats.restored,
        jobs_executed: stats.jobs_executed,
        jobs_skipped: stats.jobs_skipped,
        jobs_failed: stats.jobs_failed,
        thumbs_generated: stats.thumbs_generated,
        embeddings_computed: stats.embeddings_computed,
        elapsed_ms: elapsed.as_millis(),
        throughput_img_s: (processed as f64) / elapsed_secs,
    })
}

pub fn run_search(args: &SearchArgs) -> Result<SearchOut, UvError> {
    let (db_path, _) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }
    let index = Arc::new(SqliteVecIndex::open(&db_path)?);
    let manager = Arc::new(uv_ml::OrtModelManager::from_default_models(
        uv_ml::ModelManagerConfig::default(),
    ));
    let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
    let reranker = match args.mode {
        CliSearchMode::Deep => {
            Some(Arc::new(BgeReranker::new(manager)) as Arc<dyn uv_core::Reranker>)
        }
        CliSearchMode::Fast => None,
    };
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), embedder, reranker);

    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let req = SearchRequest {
        query: args.query.clone(),
        mode,
        filters: AssetFilter::default(),
        limit: args.limit,
        group_into_moments: true,
    };
    let cancel = CancelToken::new();
    let out = orchestrator.search(&req, SearchToken(1), &cancel, &mut |_| {})?;
    let rel_map = load_asset_rel_map(&index)?;

    let moments = out
        .moments
        .into_iter()
        .map(|m| SearchMomentOut {
            asset_id: m.asset,
            rel_path: rel_map
                .get(&m.asset)
                .cloned()
                .unwrap_or_else(|| format!("asset:{}", m.asset)),
            kind: m.kind,
            start_ms: m.start_ms,
            end_ms: m.end_ms,
            score: m.score,
            thumbnail: m.thumbnail,
            evidence: m.evidence,
        })
        .collect();

    Ok(SearchOut {
        query: args.query.clone(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        took_ms: out.took_ms,
        visual_hits: out.channels.visual_hits,
        audio_hits: out.channels.audio_hits,
        text_hits: out.channels.text_hits,
        fts_hits: out.channels.fts_hits,
        face_hits: out.channels.face_hits,
        reranked: out.channels.reranked,
        moments,
    })
}

pub fn run_bench_ingest(args: &BenchIngestArgs) -> Result<BenchIngestOut, UvError> {
    ensure_photos_fixture(&args.root, args.limit)?;

    let lib_root = args
        .library
        .clone()
        .unwrap_or_else(|| PathBuf::from("target/uv-cli-bench/ingest-bench"));
    let (db_path, cache_dir) = resolve_library_paths(&lib_root);

    // Start from scratch so D3 measures full cold ingestion of `limit` photos.
    if db_path.exists() {
        let _ = fs::remove_file(&db_path);
    }
    let wal = PathBuf::from(format!("{}-wal", db_path.display()));
    let shm = PathBuf::from(format!("{}-shm", db_path.display()));
    let _ = fs::remove_file(wal);
    let _ = fs::remove_file(shm);
    if cache_dir.exists() {
        let _ = fs::remove_dir_all(&cache_dir);
    }

    let cancel = CancelToken::new();
    let (effective_root, temp_stage) = prepare_limited_root(&args.root, Some(args.limit), &cancel)?;

    let start = Instant::now();
    let stats = ingest_directory_into_library(
        &db_path,
        &cache_dir,
        &effective_root,
        IngestProfile::M0Default,
    )?;
    let elapsed = start.elapsed();

    if let Some(stage_dir) = temp_stage {
        let _ = fs::remove_dir_all(stage_dir);
    }

    let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
    let photos_ingested = stats.added + stats.modified;
    let out = BenchIngestOut {
        env: BuildEnvInfo::capture(),
        root: args.root.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        photos_ingested,
        thumbs_generated: stats.thumbs_generated,
        embeddings_computed: stats.embeddings_computed,
        jobs_executed: stats.jobs_executed,
        elapsed_ms: elapsed.as_millis(),
        elapsed_secs,
        throughput_img_s: (photos_ingested as f64) / elapsed_secs,
        pass_le_600s: elapsed_secs <= 600.0,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
    }
    Ok(out)
}

pub fn run_bench_search(args: &BenchSearchArgs) -> Result<BenchSearchOut, UvError> {
    let queries_path = &args.queries;
    let golden_path = queries_path
        .parent()
        .unwrap_or_else(|| Path::new("fixtures"))
        .join("golden.jsonl");
    if !queries_path.is_file() {
        ensure_queries_and_golden(queries_path, &golden_path)?;
    }
    let queries = load_labeled_queries(queries_path)?;
    if queries.is_empty() {
        return Err(UvError::InvalidInput("queries file is empty".to_owned()));
    }

    let (db_path, _) = resolve_or_ensure_bench_library(args.library.as_deref())?;

    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let cancel = CancelToken::new();

    // Cold single first query including fresh `SqliteVecIndex::open` + first embedding/query run.
    let first_q = queries
        .iter()
        .find(|q| q.query == "cachorro na praia")
        .unwrap_or(&queries[0]);
    let cold_first_start = Instant::now();
    {
        let cold_idx = Arc::new(SqliteVecIndex::open(&db_path)?);
        let cold_emb = Arc::new(EmbeddingGemma2Embedder::default());
        let cold_rerank = match args.mode {
            CliSearchMode::Deep => {
                Some(Arc::new(BgeReranker::default()) as Arc<dyn uv_core::Reranker>)
            }
            CliSearchMode::Fast => None,
        };
        let cold_orch = SearchOrchestrator::new(cold_idx, cold_emb, cold_rerank);
        let _ = cold_orch.search(
            &SearchRequest {
                query: first_q.query.clone(),
                mode,
                filters: AssetFilter::default(),
                limit: 10,
                group_into_moments: true,
            },
            SearchToken(1),
            &cancel,
            &mut |_| {},
        )?;
    }
    let cold_first_query_ms = cold_first_start.elapsed().as_secs_f64() * 1000.0;

    // Cold pass across all benchmark queries on a fresh connection before warmup.
    let index = Arc::new(SqliteVecIndex::open(&db_path)?);
    let manager = Arc::new(uv_ml::OrtModelManager::from_default_models(
        uv_ml::ModelManagerConfig::default(),
    ));
    let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
    let reranker = match args.mode {
        CliSearchMode::Deep => {
            Some(Arc::new(BgeReranker::new(manager)) as Arc<dyn uv_core::Reranker>)
        }
        CliSearchMode::Fast => None,
    };
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), embedder, reranker);

    let mut cold_samples = Vec::with_capacity(queries.len());
    for (idx, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let _ = orchestrator.search(
            &SearchRequest {
                query: q.query.clone(),
                mode,
                filters: AssetFilter::default(),
                limit: 10,
                group_into_moments: true,
            },
            SearchToken((idx + 10) as u64),
            &cancel,
            &mut |_| {},
        )?;
        cold_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // Warm runs: `repeat` passes over the query suite, discarding first `warmup` passes.
    let repeat = args.repeat.max(1);
    let warmup = args.warmup.min(repeat.saturating_sub(1));
    let mut warm_samples = Vec::with_capacity((repeat - warmup) * queries.len());
    let mut tok_id = 1000_u64;
    for rep in 0..repeat {
        for q in &queries {
            tok_id += 1;
            let t0 = Instant::now();
            let _ = orchestrator.search(
                &SearchRequest {
                    query: q.query.clone(),
                    mode,
                    filters: AssetFilter::default(),
                    limit: 10,
                    group_into_moments: true,
                },
                SearchToken(tok_id),
                &cancel,
                &mut |_| {},
            )?;
            if rep >= warmup {
                warm_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    let cold_pass = LatencySummary::from_samples(&cold_samples);
    let warm = LatencySummary::from_samples(&warm_samples);
    let out = BenchSearchOut {
        env: BuildEnvInfo::capture(),
        queries_path: queries_path.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        queries_count: queries.len(),
        repeat,
        warmup,
        cold_first_query_ms,
        cold_pass,
        pass_p50_le_60ms: warm.p50_ms <= 60.0,
        pass_p95_lt_150ms: warm.p95_ms < 150.0,
        warm,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
    }
    Ok(out)
}

pub fn run_bench_thumbs(args: &BenchThumbsArgs) -> Result<BenchThumbsOut, UvError> {
    let count = args.count.max(1);
    let thumb_dir = PathBuf::from("target/uv-cli-bench/thumb-cache");
    if thumb_dir.exists() {
        let _ = fs::remove_dir_all(&thumb_dir);
    }
    fs::create_dir_all(&thumb_dir)?;

    let pool_size = 16usize;
    let pool: Vec<RgbaImage> = (0..pool_size)
        .map(|seed| make_test_rgba(640, 480, seed as u8))
        .collect();

    let thumbnailer = DefaultThumbnailer::with_ffmpeg(None);
    let mut cache_keys = Vec::with_capacity(count);
    let t0 = Instant::now();

    for i in 0..count {
        let src = &pool[i % pool_size];
        let digest = blake3::hash(format!("thumb-{i}").as_bytes());
        let hash16: [u8; 16] = digest.as_bytes()[..16]
            .try_into()
            .map_err(|_| UvError::InvalidInput("hash slice length mismatch".to_owned()))?;
        let rel = content_addressed_rel_path(&hash16, ThumbVariant::Thumb256, None, "jpg");
        let out_path = thumb_dir.join(&rel);
        let _res = thumbnailer.thumbnail_from_rgba(
            src,
            ThumbRequest {
                variant: ThumbVariant::Thumb256,
                max_edge_px: 256,
                ts_ms: None,
                out_path: out_path.clone(),
            },
        )?;
        cache_keys.push(out_path);
    }

    let elapsed = t0.elapsed();
    let cache_hits_verified = cache_keys.iter().filter(|p| p.is_file()).count();
    let _ = fs::remove_dir_all(&thumb_dir);

    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
    let thumbs_per_sec = (count as f64) / elapsed_secs;
    let out = BenchThumbsOut {
        env: BuildEnvInfo::capture(),
        count,
        cache_hits_verified,
        elapsed_ms,
        thumbs_per_sec,
        thumbs_per_min: thumbs_per_sec * 60.0,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
    }
    Ok(out)
}

pub fn run_eval(args: &EvalArgs) -> Result<EvalOut, UvError> {
    let queries_path = &args.queries;
    let std_queries = queries_path
        .parent()
        .unwrap_or_else(|| Path::new("fixtures"))
        .join("queries.jsonl");
    if !queries_path.is_file() {
        ensure_queries_and_golden(&std_queries, queries_path)?;
    }
    let queries = load_labeled_queries(queries_path)?;
    if queries.is_empty() {
        return Err(UvError::InvalidInput(
            "eval queries file is empty".to_owned(),
        ));
    }

    let (db_path, _) = resolve_or_ensure_bench_library(args.library.as_deref())?;

    let index = Arc::new(SqliteVecIndex::open(&db_path)?);
    let rel_map = load_asset_rel_map(&index)?;
    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let reranker = match args.mode {
        CliSearchMode::Deep => Some(Arc::new(BgeReranker::default()) as Arc<dyn uv_core::Reranker>),
        CliSearchMode::Fast => None,
    };
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), embedder, reranker);

    let mode = match args.mode {
        CliSearchMode::Fast => SearchMode::Fast,
        CliSearchMode::Deep => SearchMode::Deep,
    };
    let cancel = CancelToken::new();

    let mut per_query = Vec::with_capacity(queries.len());
    let mut sum_recall = 0.0;
    let mut sum_mrr = 0.0;
    let mut sum_ndcg = 0.0;
    let mut lat_samples = Vec::with_capacity(queries.len());

    for (idx, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let out = orchestrator.search(
            &SearchRequest {
                query: q.query.clone(),
                mode,
                filters: AssetFilter::default(),
                limit: 20,
                group_into_moments: true,
            },
            SearchToken((idx + 1) as u64),
            &cancel,
            &mut |_| {},
        )?;
        let took_ms = t0.elapsed().as_secs_f64() * 1000.0;
        lat_samples.push(took_ms);

        let ranked_paths: Vec<String> = out
            .moments
            .iter()
            .filter_map(|m| rel_map.get(&m.asset).cloned())
            .collect();
        let rel_set: HashSet<String> = q.relevant_rel_paths.iter().cloned().collect();
        let (r10, mrr, ndcg) = score_query_ranking(&ranked_paths, &rel_set);

        sum_recall += r10;
        sum_mrr += mrr;
        sum_ndcg += ndcg;

        per_query.push(QueryEvalResult {
            id: q.id.clone(),
            query: q.query.clone(),
            recall_at_10: r10,
            mrr,
            ndcg_at_10: ndcg,
            took_ms,
            returned_top10: ranked_paths.into_iter().take(10).collect(),
            expected_count: rel_set.len(),
        });
    }

    let n = queries.len() as f64;
    let recall_at_10 = sum_recall / n;
    let mrr = sum_mrr / n;
    let ndcg_at_10 = sum_ndcg / n;

    let out = EvalOut {
        env: BuildEnvInfo::capture(),
        queries_path: queries_path.to_string_lossy().into_owned(),
        library_db: db_path.to_string_lossy().into_owned(),
        mode: match args.mode {
            CliSearchMode::Fast => "fast".to_owned(),
            CliSearchMode::Deep => "deep".to_owned(),
        },
        summary: EvalSummary {
            queries_evaluated: queries.len(),
            recall_at_10,
            mrr,
            ndcg_at_10,
            pass_recall_ge_0_75: recall_at_10 >= 0.75,
            pass_mrr_gt_0_65: mrr > 0.65,
            pass_ndcg_gt_0_70: ndcg_at_10 > 0.70,
            latency: LatencySummary::from_samples(&lat_samples),
        },
        per_query,
    };

    if let Some(out_path) = &args.out {
        write_json_pretty(out_path, &out)?;
        let md_path = out_path.with_extension("md");
        fs::write(&md_path, render_eval_markdown(&out))?;
    }
    Ok(out)
}

pub fn run_bench_suite(args: &BenchSuiteArgs) -> Result<M0BenchmarkSuiteReport, UvError> {
    ensure_photos_fixture(&args.root, args.limit)?;
    ensure_queries_and_golden(&args.queries, &args.golden)?;

    let suite_lib = PathBuf::from("target/uv-cli-bench/suite-library");
    let bench_ingest = run_bench_ingest(&BenchIngestArgs {
        root: args.root.clone(),
        limit: args.limit,
        library: Some(suite_lib.clone()),
        out: None,
        json: false,
    })?;

    let db_check = run_db_check(&DbCheckArgs {
        library: suite_lib.clone(),
        json: false,
    })?;
    if !db_check.integrity_ok || !db_check.foreign_keys_ok {
        return Err(UvError::Database("D2 db check failed in suite".to_owned()));
    }

    let bench_search = run_bench_search(&BenchSearchArgs {
        queries: args.queries.clone(),
        repeat: args.repeat,
        warmup: args.warmup,
        library: Some(suite_lib.clone()),
        mode: CliSearchMode::Fast,
        out: None,
        json: false,
    })?;

    let bench_thumbs = run_bench_thumbs(&BenchThumbsArgs {
        count: args.thumbs_count,
        out: None,
        json: false,
    })?;

    let eval = run_eval(&EvalArgs {
        queries: args.golden.clone(),
        library: Some(suite_lib),
        out: None,
        mode: CliSearchMode::Fast,
        json: false,
    })?;

    let report = M0BenchmarkSuiteReport {
        env: BuildEnvInfo::capture(),
        db_check,
        bench_ingest,
        bench_search,
        bench_thumbs,
        eval,
    };

    write_json_pretty(&args.out, &report)?;
    let md_path = args.out.with_extension("md");
    fs::write(&md_path, render_suite_markdown(&report))?;
    Ok(report)
}

fn ingest_directory_into_library(
    db_path: &Path,
    cache_dir: &Path,
    root: &Path,
    profile: IngestProfile,
) -> Result<IngestStats, UvError> {
    let db = DbWriterActor::spawn(db_path, WriterConfig::default())?;
    let vec_index = Arc::new(SqliteVecIndex::open(db_path)?);
    let config = IngestConfig::with_profile(cache_dir, profile);
    let orchestrator = IngestOrchestrator::new(db.clone(), vec_index, config);
    let cancel = CancelToken::new();
    let res = orchestrator.ingest_root(root, &cancel, None);
    let shutdown_res = db.shutdown();
    let stats = res?;
    shutdown_res?;
    Ok(stats)
}

fn resolve_or_ensure_bench_library(
    explicit_library: Option<&Path>,
) -> Result<(PathBuf, PathBuf), UvError> {
    if let Some(lib) = explicit_library {
        let (db_path, cache_dir) = resolve_library_paths(lib);
        if !db_path.is_file() {
            return Err(UvError::InvalidInput(format!(
                "library database not found: {}",
                db_path.display()
            )));
        }
        return Ok((db_path, cache_dir));
    }

    let default_root = PathBuf::from("target/uv-cli-bench/eval-library");
    ensure_benchmark_library(&default_root, Path::new("fixtures/photos-1k"), 1000)
}

fn ensure_benchmark_library(
    lib_root: &Path,
    photos_root: &Path,
    expected_min_assets: usize,
) -> Result<(PathBuf, PathBuf), UvError> {
    let (db_path, cache_dir) = resolve_library_paths(lib_root);
    let ready_count = if db_path.is_file() {
        let conn = open_rw(&db_path)?;
        conn.query_row(
            "SELECT COUNT(*) FROM assets WHERE status = 'ready'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0) as usize
    } else {
        0
    };

    if ready_count < expected_min_assets {
        ensure_photos_fixture(photos_root, expected_min_assets)?;
        let _ = ingest_directory_into_library(
            &db_path,
            &cache_dir,
            photos_root,
            IngestProfile::M0Default,
        )?;
    }

    Ok((db_path, cache_dir))
}

fn load_asset_rel_map(index: &SqliteVecIndex) -> Result<HashMap<AssetId, String>, UvError> {
    index.with_conn(|conn| {
        let mut stmt = conn
            .prepare("SELECT id, rel_path FROM assets")
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, AssetId>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| UvError::Database(e.to_string()))?;
        let mut map = HashMap::new();
        for row in rows {
            let (id, rel) = row.map_err(|e| UvError::Database(e.to_string()))?;
            map.insert(id, rel);
        }
        Ok(map)
    })
}

fn prepare_limited_root(
    root: &Path,
    limit: Option<usize>,
    cancel: &CancelToken,
) -> Result<(PathBuf, Option<PathBuf>), UvError> {
    let Some(max_files) = limit else {
        return Ok((root.to_path_buf(), None));
    };
    let discovered = scan_directory(root, cancel)?;
    if discovered.len() <= max_files {
        return Ok((root.to_path_buf(), None));
    }

    let stamp = uv_db::now_unix_ms();
    let stage = std::env::temp_dir().join(format!("uv-cli-stage-{stamp}"));
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    fs::create_dir_all(&stage)?;

    for item in discovered.into_iter().take(max_files) {
        let dst = stage.join(&item.rel_path);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::hard_link(&item.abs_path, &dst).is_err() {
            fs::copy(&item.abs_path, &dst)?;
        }
    }
    Ok((stage.clone(), Some(stage)))
}

fn make_test_rgba(width: u32, height: u32, seed: u8) -> RgbaImage {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(((x as u8).wrapping_add(seed)).wrapping_mul(3));
            data.push(((y as u8).wrapping_add(seed)).wrapping_mul(5));
            data.push(((x ^ y) as u8).wrapping_add(seed));
            data.push(255);
        }
    }
    RgbaImage {
        width,
        height,
        data,
    }
}
