//! Resumable vector-only reindex into an unpublished index generation (UV2-104 follow-up).
//!
//! Full artifact reindexing is intentionally not claimed here: OCR, transcripts, faces, scenes and
//! FTS are shared tables and are not generation-scoped. This command re-embeds only visual/audio/text
//! vectors, preserves the published generation until the final atomic swap, and verifies a stable
//! model/profile manifest when resuming a building generation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::Args;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uv_core::{AssetId, AssetKind, CancelToken, PipelineEvent, ProgressSink, UvError, model_ids};
use uv_db::{
    AssetRecord, DbWriterActor, IndexGeneration, IndexGenerationRepo, SpaceJournalRepo,
    SqliteResultExt, VolumeRepo, WriterConfig, db_check,
};
use uv_index::SqliteVecIndex;
use uv_ingest::{IngestConfig, IngestOrchestrator, IngestProfile, IngestStats, job_kinds};
use uv_ml::{
    ModelLoadPolicy, ModelManagerConfig, OrtModelManager, default_models_dir,
    embedded_default_manifest_json,
};

use crate::cli::CliProfile;
use crate::fixtures::resolve_library_paths;
use crate::report::write_json_pretty;

const REINDEX_KIND: &str = "uv-index-reindex-vectors-v1";

/// Arguments for `uv-cli index reindex --vectors-only`.
#[derive(Debug, Args)]
pub struct IndexReindexArgs {
    /// Library directory or `library.db` to reindex.
    #[arg(long, value_name = "PATH")]
    pub library: PathBuf,
    /// Media root used to resolve asset `rel_path` values.
    #[arg(long, value_name = "DIR")]
    pub root: Option<PathBuf>,
    /// Re-embed only vector spaces; non-vector artifacts stay published and untouched.
    #[arg(long)]
    pub vectors_only: bool,
    /// Reuse an existing building generation instead of retiring it.
    #[arg(long)]
    pub resume: bool,
    /// Embedding profile to use for the new generation.
    #[arg(long, value_enum, default_value_t = CliProfile::Full)]
    pub profile: CliProfile,
    /// Require real ONNX weights (default; conflicts with `--allow-deterministic`).
    #[arg(long, conflicts_with = "allow_deterministic")]
    pub require_real: bool,
    /// Explicitly allow deterministic offline embeddings (tests only).
    #[arg(long, conflicts_with = "require_real")]
    pub allow_deterministic: bool,
    /// JSON report destination; defaults to `<library>/reindex-report.json`.
    #[arg(long, value_name = "FILE")]
    pub out: Option<PathBuf>,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexReindexStatsOut {
    pub selected: usize,
    pub reprocessed: usize,
    pub skipped_missing: usize,
    pub failed: usize,
    pub jobs_executed: usize,
    pub jobs_failed: usize,
    pub jobs_pending: usize,
    pub embeddings_computed: usize,
    pub failures: Vec<String>,
    pub missing_files: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
struct ReindexProgressSink {
    enabled: bool,
}

impl ReindexProgressSink {
    fn new(json: bool) -> Self {
        Self { enabled: !json }
    }
}

impl ProgressSink for ReindexProgressSink {
    fn report(&self, done: u64, total: u64, message: Option<&str>) {
        if !self.enabled {
            return;
        }
        match message {
            Some(message) => eprintln!("[reindex] progresso {done}/{total}: {message}"),
            None => eprintln!("[reindex] progresso {done}/{total}"),
        }
    }

    fn pipeline_event(&self, event: PipelineEvent<'_>) {
        if !self.enabled {
            return;
        }
        let asset_label = |asset: Option<AssetId>| {
            asset.map_or_else(String::new, |asset| format!(" (asset {asset})"))
        };
        match event {
            PipelineEvent::JobStarted { kind, asset } => {
                eprintln!("[reindex] iniciado {kind}{}", asset_label(asset));
            }
            PipelineEvent::JobFinished { kind, asset } => {
                eprintln!("[reindex] concluído {kind}{}", asset_label(asset));
            }
            PipelineEvent::AssetReady { .. } => {}
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexReindexOut {
    pub library_db: String,
    pub profile: String,
    pub require_real: bool,
    pub deterministic_fallback_allowed: bool,
    pub vectors_only: bool,
    pub resumed: bool,
    pub previous_generation: i64,
    pub generation: i64,
    pub published_generation: i64,
    pub manifest_sha256: String,
    pub model_manifest_path: String,
    pub media_root: Option<String>,
    pub target_vector_count: i64,
    pub elapsed_ms: u128,
    pub integrity_ok: bool,
    pub foreign_keys_ok: bool,
    pub schema_version: u32,
    pub stats: IndexReindexStatsOut,
}

/// Re-embeds vector spaces into a building generation and publishes only after a clean drain,
/// complete vector coverage, no pending reindex jobs, and a clean database check.
pub fn run_index_reindex(args: &IndexReindexArgs) -> Result<IndexReindexOut, UvError> {
    if !args.vectors_only {
        return Err(UvError::InvalidInput(
            "full artifact reindex is not generation-isolated yet; use --vectors-only".to_owned(),
        ));
    }
    let require_real = args.require_real || !args.allow_deterministic;
    let deterministic_fallback_allowed = !require_real;
    let (db_path, cache_dir) = resolve_library_paths(&args.library);
    if !db_path.is_file() {
        return Err(UvError::InvalidInput(format!(
            "library database not found: {}",
            db_path.display()
        )));
    }

    let started = Instant::now();
    let index = Arc::new(SqliteVecIndex::open(&db_path)?);
    let previous_generation = index.published_generation()?;
    let (manifest_sha256, model_manifest_path) = reindex_manifest(args.profile, require_real)?;
    let existing_building = if args.resume {
        index.with_conn(IndexGenerationRepo::building_generation)?
    } else {
        None
    };
    let (generation, resumed) = match existing_building {
        Some(generation) => {
            let record = index
                .with_conn(|conn| IndexGenerationRepo::get(conn, generation))?
                .ok_or_else(|| {
                    UvError::Database(format!("building generation {generation} is missing"))
                })?;
            verify_manifest(&record, &manifest_sha256)?;
            (generation, true)
        }
        None => {
            let build = index.start_build(Some(&manifest_sha256))?;
            (build.generation(), false)
        }
    };

    let manager = Arc::new(OrtModelManager::from_default_models(ModelManagerConfig {
        load_policy: if require_real {
            ModelLoadPolicy::StrictManifest
        } else {
            ModelLoadPolicy::DeterministicFallback
        },
        ..ModelManagerConfig::default()
    }));
    let db = DbWriterActor::spawn(&db_path, WriterConfig::default())?;
    let profile = match args.profile {
        CliProfile::M0 => IngestProfile::M0Default,
        CliProfile::Full => IngestProfile::Full,
    };
    let config = IngestConfig::with_profile(cache_dir, profile);
    let orchestrator =
        IngestOrchestrator::with_model_manager(db.clone(), Arc::clone(&index), config, manager)
            .with_target_generation(Some(generation));

    let assets = orchestrator.select_reindex_candidates(false, None)?;
    let volumes = {
        let conn = db.read_conn()?;
        VolumeRepo::list(&conn)?
    };
    let roots: HashMap<String, PathBuf> = volumes
        .into_iter()
        .filter_map(|volume| {
            let root = volume
                .mount_path
                .map(PathBuf::from)
                .or_else(|| volume.id.strip_prefix("root:").map(PathBuf::from))?;
            Some((volume.id, root))
        })
        .collect();

    let mut stats = IndexReindexStatsOut {
        selected: assets.len(),
        ..IndexReindexStatsOut::default()
    };
    let mut known_paths = HashMap::new();
    let mut present_assets = Vec::new();
    for asset in &assets {
        let Some(path) = asset_path(asset, &roots, args.root.as_deref()) else {
            stats.skipped_missing += 1;
            stats
                .missing_files
                .push(format!("{}:{}", asset.volume_id, asset.rel_path));
            continue;
        };
        known_paths.insert(asset.id, path);
        present_assets.push(asset.clone());
    }
    let present_ids: Vec<AssetId> = present_assets.iter().map(|asset| asset.id).collect();
    // This batch API also restarts running/leased vector rows left by a previous CLI process,
    // while leaving non-vector jobs and unselected assets untouched.
    let active_assets = if present_ids.is_empty() {
        Vec::new()
    } else {
        match orchestrator.requeue_vector_artifacts_for_assets(&present_ids) {
            Ok(_) => present_assets,
            Err(error) => {
                stats.failed += 1;
                stats.failures.push(format!("requeue: {error}"));
                Vec::new()
            }
        }
    };
    let active_groups = group_assets_by_job_kinds(&active_assets, args.profile);
    let progress = ReindexProgressSink::new(args.json);

    let mut ingest = IngestStats::default();
    for (kinds, asset_ids) in &active_groups {
        let drain_result = orchestrator.drain_vector_queue_for_assets(
            Path::new(""),
            &known_paths,
            asset_ids,
            kinds.as_slice(),
            &CancelToken::new(),
            Some(&progress),
            &mut ingest,
        );
        if let Err(error) = drain_result {
            stats.failed += 1;
            stats.failures.push(format!("drain: {error}"));
        }
        if let Err(error) = orchestrator.verify_vector_scope_drained(asset_ids, kinds.as_slice()) {
            stats.failed += 1;
            stats.failures.push(format!("drain verification: {error}"));
        }
    }
    stats.jobs_executed = ingest.jobs_executed;
    stats.jobs_failed = ingest.jobs_failed;
    stats.embeddings_computed = ingest.embeddings_computed;
    for failure in ingest.failed_jobs {
        stats.failed += 1;
        stats.failures.push(failure);
    }
    stats.reprocessed = active_assets.len().saturating_sub(stats.failed);
    db.shutdown()?;

    if stats.failed > 0 || stats.skipped_missing > 0 {
        return Err(UvError::Inference(format!(
            "vector reindex left generation {generation} building for --resume: {} failure(s), {} missing media file(s)",
            stats.failed, stats.skipped_missing
        )));
    }

    // Keep the queue/coverage checks, database check, and swap in one write transaction: a
    // concurrent writer cannot invalidate a validation between the check and the publish. Any
    // error rolls back the swap and leaves the building generation available to --resume.
    let (check, jobs_pending, target_vector_count) = index.with_conn(|conn| {
        let tx =
            rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)
                .map_db()?;
        let missing_at_publish = known_paths
            .values()
            .filter(|path| !path.is_file())
            .count();
        if missing_at_publish > 0 {
            return Err(UvError::Inference(format!(
                "vector reindex left generation {generation} building for --resume: {missing_at_publish} media file(s) disappeared before publish"
            )));
        }
        let mut jobs_pending = 0_usize;
        for (kinds, asset_ids) in &active_groups {
            jobs_pending =
                jobs_pending.saturating_add(pending_reindex_jobs(&tx, asset_ids, kinds)?);
        }
        if jobs_pending > 0 {
            return Err(UvError::Inference(format!(
                "vector reindex left generation {generation} building for --resume: {jobs_pending} pending/running job(s) for reindexed assets/kinds"
            )));
        }
        validate_vector_coverage(&tx, generation, args.profile, &active_assets)?;
        let check = db_check(&tx)?;
        if !check.integrity_ok || !check.foreign_keys_ok {
            return Err(UvError::Database(
                "database integrity/foreign-key check failed; publish blocked".to_owned(),
            ));
        }
        let pre_publish_count = count_generation_vectors(&tx, generation)?;
        IndexGenerationRepo::record_counts(
            &tx,
            generation,
            i64::try_from(assets.len())
                .map_err(|_| UvError::InvalidInput("asset count exceeds i64".to_owned()))?,
            pre_publish_count,
        )?;
        IndexGenerationRepo::publish_with_manifest(&tx, generation, Some(&manifest_sha256))?;
        // Publish replays vectors written to the previous generation while this build was
        // running. Read the final count after that replay, not from the progress counter.
        let target_vector_count = count_generation_vectors(&tx, generation)?;
        tx.commit().map_db()?;
        Ok((check, jobs_pending, target_vector_count))
    })?;
    stats.jobs_pending = jobs_pending;
    index.clear_matrix_cache()?;

    let published_generation = index.published_generation()?;
    if published_generation != generation {
        return Err(UvError::Database(format!(
            "published generation changed during reindex: expected {generation}, found {published_generation}"
        )));
    }
    let out = IndexReindexOut {
        library_db: db_path.display().to_string(),
        profile: args.profile.as_str().to_owned(),
        require_real,
        deterministic_fallback_allowed,
        vectors_only: true,
        resumed,
        previous_generation,
        generation,
        published_generation,
        manifest_sha256,
        model_manifest_path,
        media_root: args.root.as_ref().map(|path| path.display().to_string()),
        target_vector_count,
        elapsed_ms: started.elapsed().as_millis(),
        integrity_ok: check.integrity_ok,
        foreign_keys_ok: check.foreign_keys_ok,
        schema_version: check.schema_version,
        stats,
    };
    let report_path = args.out.clone().unwrap_or_else(|| {
        db_path
            .parent()
            .unwrap_or(Path::new("."))
            .join("reindex-report.json")
    });
    write_json_pretty(&report_path, &out)?;
    Ok(out)
}

fn asset_path(
    asset: &AssetRecord,
    roots: &HashMap<String, PathBuf>,
    explicit_root: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(root) = explicit_root {
        // An explicit --root is authoritative. Falling back to a stale volume mount here would
        // silently reindex different media than the operator selected.
        let path = root.join(&asset.rel_path);
        return path.is_file().then_some(path);
    }
    let path = roots.get(&asset.volume_id)?.join(&asset.rel_path);
    path.is_file().then_some(path)
}

fn verify_manifest(generation: &IndexGeneration, expected: &str) -> Result<(), UvError> {
    match generation.manifest_sha256.as_deref() {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(UvError::InvalidInput(format!(
            "building generation {} manifest mismatch: expected {expected}, found {found}",
            generation.id
        ))),
        None => Err(UvError::InvalidInput(format!(
            "building generation {} has no manifest hash; cannot resume safely",
            generation.id
        ))),
    }
}

fn reindex_manifest(profile: CliProfile, require_real: bool) -> Result<(String, String), UvError> {
    let models_dir = default_models_dir();
    let path = models_dir.join("manifest.json");
    let (bytes, display) = if path.is_file() {
        (fs::read(&path)?, path.display().to_string())
    } else {
        (
            embedded_default_manifest_json().as_bytes().to_vec(),
            "<embedded>/models/manifest.json".to_owned(),
        )
    };
    let mut hasher = Sha256::new();
    hasher.update(REINDEX_KIND.as_bytes());
    hasher.update([0]);
    hasher.update(profile.as_str().as_bytes());
    hasher.update([0]);
    // A building generation cannot be resumed under a different execution policy. Hash both
    // report fields explicitly so strict-real and deterministic-fallback builds never mix.
    hasher.update([u8::from(require_real)]);
    hasher.update([u8::from(!require_real)]);
    hasher.update([0]);
    hasher.update(&bytes);
    Ok((hex(hasher.finalize()), display))
}

fn count_generation_vectors(conn: &rusqlite::Connection, generation: i64) -> Result<i64, UvError> {
    let live = live_vector_clause(conn, "m")?;
    conn.query_row(
        &format!("SELECT COUNT(*) FROM vec_map m WHERE m.generation = ?1{live}"),
        [generation],
        |row| row.get(0),
    )
    .map_db()
}

fn reindex_job_kinds(asset: &AssetRecord, profile: CliProfile) -> Vec<&'static str> {
    let mut kinds = Vec::with_capacity(3);
    match asset.kind {
        AssetKind::Photo => kinds.push(job_kinds::EMBED_VISUAL),
        AssetKind::Video => kinds.extend([job_kinds::EMBED_VISUAL, job_kinds::EMBED_AUDIO]),
        AssetKind::Audio => kinds.push(job_kinds::EMBED_AUDIO),
        AssetKind::Other => {}
    }
    if matches!(profile, CliProfile::Full) {
        kinds.push(job_kinds::EMBED_TEXT);
    }
    kinds
}

/// Groups assets so a selective `(asset_ids, kinds)` drain never crosses media/profile boundaries.
fn group_assets_by_job_kinds(
    assets: &[AssetRecord],
    profile: CliProfile,
) -> BTreeMap<Vec<&'static str>, Vec<AssetId>> {
    let mut groups: BTreeMap<Vec<&'static str>, Vec<AssetId>> = BTreeMap::new();
    for asset in assets {
        let kinds = reindex_job_kinds(asset, profile);
        if !kinds.is_empty() {
            groups.entry(kinds).or_default().push(asset.id);
        }
    }
    groups
}

/// Vector spaces each asset must actually produce in the target generation. A video explicitly
/// probed without audio has no audio vector to produce. Text is required only when a shared
/// caption/OCR/transcript artifact exists; a filename alone is not a textual source.
fn required_vector_spaces(
    asset: &AssetRecord,
    profile: CliProfile,
    has_text_source: bool,
) -> Vec<(&'static str, &'static str)> {
    reindex_job_kinds(asset, profile)
        .into_iter()
        .filter_map(|kind| match kind {
            job_kinds::EMBED_VISUAL => Some(("visual", model_ids::EMBED_GEMMA2_VISION.as_str())),
            job_kinds::EMBED_AUDIO
                if asset.kind != AssetKind::Video || asset.has_audio != Some(false) =>
            {
                Some(("audio", model_ids::EMBED_GEMMA2_AUDIO.as_str()))
            }
            job_kinds::EMBED_TEXT if has_text_source => {
                Some(("text", model_ids::EMBED_GEMMA2_TEXT.as_str()))
            }
            _ => None,
        })
        .collect()
}

fn validate_vector_coverage(
    conn: &rusqlite::Connection,
    generation: i64,
    profile: CliProfile,
    assets: &[AssetRecord],
) -> Result<(), UvError> {
    let by_id: HashMap<AssetId, &AssetRecord> =
        assets.iter().map(|asset| (asset.id, asset)).collect();
    let text_source_assets = if matches!(profile, CliProfile::Full) {
        assets_with_text_sources(conn, assets)?
    } else {
        HashSet::new()
    };
    let expected: HashMap<AssetId, Vec<(&'static str, &'static str)>> = assets
        .iter()
        .map(|asset| {
            (
                asset.id,
                required_vector_spaces(asset, profile, text_source_assets.contains(&asset.id)),
            )
        })
        .collect();
    let mut missing = Vec::new();

    for (space, model) in [
        ("visual", model_ids::EMBED_GEMMA2_VISION.as_str()),
        ("audio", model_ids::EMBED_GEMMA2_AUDIO.as_str()),
        ("text", model_ids::EMBED_GEMMA2_TEXT.as_str()),
    ] {
        let ids: Vec<AssetId> = expected
            .iter()
            .filter_map(|(asset_id, spaces)| {
                spaces
                    .iter()
                    .any(|(expected_space, expected_model)| {
                        *expected_space == space && *expected_model == model
                    })
                    .then_some(*asset_id)
            })
            .collect();
        for chunk in ids.chunks(200) {
            let counts = count_vectors_for_assets(conn, generation, space, model, chunk)?;
            for asset_id in chunk {
                if counts.get(asset_id).copied().unwrap_or(0) == 0 {
                    let asset = by_id.get(asset_id).copied().ok_or_else(|| {
                        UvError::Database(format!("coverage asset {asset_id} is missing"))
                    })?;
                    missing.push(format!("{}:{space}:{model}", asset.rel_path));
                }
            }
        }
    }

    if missing.is_empty() {
        Ok(())
    } else {
        missing.sort();
        missing.dedup();
        Err(UvError::Inference(format!(
            "vector coverage validation failed for generation {generation}; left building for --resume: {}",
            missing.join(", ")
        )))
    }
}

fn assets_with_text_sources(
    conn: &rusqlite::Connection,
    assets: &[AssetRecord],
) -> Result<HashSet<AssetId>, UvError> {
    let mut found = HashSet::new();
    for chunk in assets.chunks(200) {
        let placeholders = (1..=chunk.len())
            .map(|index| format!("?{index}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut stmt = conn
            .prepare(&format!(
                "SELECT a.id FROM assets a
                 WHERE a.id IN ({placeholders})
                   AND (
                     (a.ai_caption IS NOT NULL AND TRIM(a.ai_caption) <> '')
                     OR EXISTS (
                       SELECT 1 FROM ocr_blocks o
                       WHERE o.asset_id = a.id AND TRIM(o.text) <> ''
                     )
                     OR EXISTS (
                       SELECT 1 FROM transcript_segments t
                       WHERE t.asset_id = a.id AND TRIM(t.text) <> ''
                     )
                   )"
            ))
            .map_db()?;
        let rows = stmt
            .query_map(
                rusqlite::params_from_iter(chunk.iter().map(|asset| asset.id)),
                |row| row.get::<_, AssetId>(0),
            )
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        found.extend(rows);
    }
    Ok(found)
}

fn count_vectors_for_assets(
    conn: &rusqlite::Connection,
    generation: i64,
    space: &str,
    model: &str,
    asset_ids: &[AssetId],
) -> Result<HashMap<AssetId, i64>, UvError> {
    if asset_ids.is_empty() {
        return Ok(HashMap::new());
    }
    let table = match space {
        "visual" => "vec_visual",
        "audio" => "vec_audio",
        "text" => "vec_text",
        _ => {
            return Err(UvError::InvalidInput(format!(
                "unsupported reindex vector space: {space}"
            )));
        }
    };
    let live = live_vector_clause(conn, "m")?;
    let mut args: Vec<rusqlite::types::Value> = vec![
        rusqlite::types::Value::Integer(generation),
        rusqlite::types::Value::Text(space.to_owned()),
        rusqlite::types::Value::Text(model.to_owned()),
    ];
    let placeholders = asset_ids
        .iter()
        .map(|asset_id| {
            args.push(rusqlite::types::Value::Integer(*asset_id));
            format!("?{}", args.len())
        })
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT m.asset_id, COUNT(v.rowid)
         FROM vec_map m JOIN {table} v ON v.rowid = m.vec_rowid
         WHERE m.generation = ?1 AND m.space = ?2 AND m.model_id = ?3
           AND m.asset_id IN ({placeholders}){live}
         GROUP BY m.asset_id"
    );
    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(args), |row| {
            Ok((row.get::<_, AssetId>(0)?, row.get::<_, i64>(1)?))
        })
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(rows.into_iter().collect())
}

fn pending_reindex_jobs(
    conn: &rusqlite::Connection,
    asset_ids: &[AssetId],
    kinds: &[&str],
) -> Result<usize, UvError> {
    if asset_ids.is_empty() || kinds.is_empty() {
        return Ok(0);
    }
    let mut total = 0_i64;
    for chunk in asset_ids.chunks(200) {
        let mut args: Vec<rusqlite::types::Value> = Vec::new();
        let kind_placeholders = kinds
            .iter()
            .map(|kind| {
                args.push(rusqlite::types::Value::Text((*kind).to_owned()));
                format!("?{}", args.len())
            })
            .collect::<Vec<_>>()
            .join(", ");
        let asset_placeholders = chunk
            .iter()
            .map(|asset_id| {
                args.push(rusqlite::types::Value::Integer(*asset_id));
                format!("?{}", args.len())
            })
            .collect::<Vec<_>>()
            .join(", ");
        let count: i64 = conn
            .query_row(
                &format!(
                    "SELECT COUNT(*) FROM jobs
                     WHERE kind IN ({kind_placeholders})
                       AND asset_id IN ({asset_placeholders})
                       AND state IN ('queued', 'running')"
                ),
                rusqlite::params_from_iter(args),
                |row| row.get(0),
            )
            .map_db()?;
        total = total.saturating_add(count);
    }
    Ok(usize::try_from(total).unwrap_or(usize::MAX))
}

fn live_vector_clause(conn: &rusqlite::Connection, alias: &str) -> Result<String, UvError> {
    if !SpaceJournalRepo::journal_schema_present(conn)? {
        return Ok(String::new());
    }
    Ok(format!(
        " AND NOT EXISTS (
            SELECT 1 FROM space_journal j
            WHERE j.operation = 'delete'
              AND j.space = {alias}.space AND j.model_id = {alias}.model_id
              AND j.asset_id = {alias}.asset_id AND j.ref_kind = {alias}.ref_kind
              AND j.ref_id IS {alias}.ref_id AND j.scene_id IS {alias}.scene_id
              AND j.frame_id IS {alias}.frame_id AND j.ts_ms IS {alias}.ts_ms
              AND j.deleted_at_ms >= {alias}.created_at
          )"
    ))
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use uv_db::{AssetRepo, open_in_memory, rusqlite::params};

    #[test]
    fn reindex_manifest_is_stable_profile_and_policy_sensitive() {
        let first = reindex_manifest(CliProfile::Full, false).unwrap();
        let again = reindex_manifest(CliProfile::Full, false).unwrap();
        assert_eq!(first, again);
        assert_ne!(first.0, reindex_manifest(CliProfile::M0, false).unwrap().0);
        assert_ne!(first.0, reindex_manifest(CliProfile::Full, true).unwrap().0);
        assert_eq!(first.0.len(), 64);
    }

    #[test]
    fn selective_job_groups_follow_media_and_profile() {
        let conn = open_in_memory().unwrap();
        seed_asset(&conn, 1, AssetKind::Photo, None);
        seed_asset(&conn, 2, AssetKind::Video, Some(true));
        seed_asset(&conn, 3, AssetKind::Audio, Some(true));
        let assets: Vec<AssetRecord> = [1, 2, 3]
            .into_iter()
            .map(|id| AssetRepo::get_by_id(&conn, id).unwrap().unwrap())
            .collect();

        let m0 = group_assets_by_job_kinds(&assets, CliProfile::M0);
        assert_eq!(
            m0.get(&vec![job_kinds::EMBED_VISUAL]).map(Vec::as_slice),
            Some(&[1][..])
        );
        assert_eq!(
            m0.get(&vec![job_kinds::EMBED_VISUAL, job_kinds::EMBED_AUDIO])
                .map(Vec::as_slice),
            Some(&[2][..])
        );
        assert_eq!(
            m0.get(&vec![job_kinds::EMBED_AUDIO]).map(Vec::as_slice),
            Some(&[3][..])
        );

        let full = group_assets_by_job_kinds(&assets, CliProfile::Full);
        assert_eq!(
            full.get(&vec![job_kinds::EMBED_VISUAL, job_kinds::EMBED_TEXT])
                .map(Vec::as_slice),
            Some(&[1][..])
        );
        assert_eq!(
            full.get(&vec![
                job_kinds::EMBED_VISUAL,
                job_kinds::EMBED_AUDIO,
                job_kinds::EMBED_TEXT,
            ])
            .map(Vec::as_slice),
            Some(&[2][..])
        );
        assert_eq!(
            full.get(&vec![job_kinds::EMBED_AUDIO, job_kinds::EMBED_TEXT])
                .map(Vec::as_slice),
            Some(&[3][..])
        );
    }

    #[test]
    fn vector_coverage_requires_each_applicable_space_and_manifest_model() {
        let conn = open_in_memory().unwrap();
        let photo = seed_asset(&conn, 1, AssetKind::Photo, None);
        let error =
            validate_vector_coverage(&conn, 1, CliProfile::M0, std::slice::from_ref(&photo))
                .unwrap_err();
        assert!(error.to_string().contains("visual"), "{error}");

        seed_vector(
            &conn,
            photo.id,
            "visual",
            model_ids::EMBED_GEMMA2_VISION.as_str(),
        );
        validate_vector_coverage(&conn, 1, CliProfile::M0, std::slice::from_ref(&photo)).unwrap();
        // Full still runs the text job, but a non-empty filename alone does not make a text
        // vector mandatory when no shared caption/OCR/transcript exists.
        validate_vector_coverage(&conn, 1, CliProfile::Full, std::slice::from_ref(&photo)).unwrap();

        let silent_video = seed_asset(&conn, 2, AssetKind::Video, Some(false));
        seed_vector(
            &conn,
            silent_video.id,
            "visual",
            model_ids::EMBED_GEMMA2_VISION.as_str(),
        );
        validate_vector_coverage(
            &conn,
            1,
            CliProfile::M0,
            std::slice::from_ref(&silent_video),
        )
        .unwrap();

        let video = seed_asset(&conn, 3, AssetKind::Video, Some(true));
        seed_vector(
            &conn,
            video.id,
            "visual",
            model_ids::EMBED_GEMMA2_VISION.as_str(),
        );
        let error =
            validate_vector_coverage(&conn, 1, CliProfile::M0, std::slice::from_ref(&video))
                .unwrap_err();
        assert!(error.to_string().contains("audio"), "{error}");
        seed_vector(
            &conn,
            video.id,
            "audio",
            model_ids::EMBED_GEMMA2_AUDIO.as_str(),
        );
        validate_vector_coverage(&conn, 1, CliProfile::M0, std::slice::from_ref(&video)).unwrap();

        let wrong_model = seed_asset(&conn, 4, AssetKind::Photo, None);
        seed_vector(&conn, wrong_model.id, "visual", "wrong.model");
        let error =
            validate_vector_coverage(&conn, 1, CliProfile::M0, std::slice::from_ref(&wrong_model))
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(model_ids::EMBED_GEMMA2_VISION.as_str()),
            "{error}"
        );
    }

    #[test]
    fn text_coverage_uses_shared_artifacts_not_filename() {
        let conn = open_in_memory().unwrap();
        let caption = seed_photo_with_visual(&conn, 1);
        seed_caption(&conn, caption.id, "Uma legenda existente");
        let error =
            validate_vector_coverage(&conn, 1, CliProfile::Full, std::slice::from_ref(&caption))
                .unwrap_err();
        assert!(error.to_string().contains("text"), "{error}");
        seed_vector(
            &conn,
            caption.id,
            "text",
            model_ids::EMBED_GEMMA2_TEXT.as_str(),
        );
        validate_vector_coverage(&conn, 1, CliProfile::Full, std::slice::from_ref(&caption))
            .unwrap();

        let ocr = seed_photo_with_visual(&conn, 2);
        seed_ocr(&conn, ocr.id, "Texto reconhecido");
        let error =
            validate_vector_coverage(&conn, 1, CliProfile::Full, std::slice::from_ref(&ocr))
                .unwrap_err();
        assert!(error.to_string().contains("text"), "{error}");
        seed_vector(&conn, ocr.id, "text", model_ids::EMBED_GEMMA2_TEXT.as_str());
        validate_vector_coverage(&conn, 1, CliProfile::Full, std::slice::from_ref(&ocr)).unwrap();

        let transcript = seed_photo_with_visual(&conn, 3);
        seed_transcript(&conn, transcript.id, "Fala transcrita");
        let error = validate_vector_coverage(
            &conn,
            1,
            CliProfile::Full,
            std::slice::from_ref(&transcript),
        )
        .unwrap_err();
        assert!(error.to_string().contains("text"), "{error}");
        seed_vector(
            &conn,
            transcript.id,
            "text",
            model_ids::EMBED_GEMMA2_TEXT.as_str(),
        );
        validate_vector_coverage(
            &conn,
            1,
            CliProfile::Full,
            std::slice::from_ref(&transcript),
        )
        .unwrap();

        let blank = seed_photo_with_visual(&conn, 4);
        seed_caption(&conn, blank.id, "   ");
        seed_ocr(&conn, blank.id, "   ");
        seed_transcript(&conn, blank.id, "   ");
        validate_vector_coverage(&conn, 1, CliProfile::Full, std::slice::from_ref(&blank)).unwrap();
    }

    #[test]
    fn progress_sink_is_disabled_for_json_output() {
        assert!(!ReindexProgressSink::new(true).enabled);
        assert!(ReindexProgressSink::new(false).enabled);
    }

    #[test]
    fn pending_job_validation_is_limited_to_selected_assets_and_kinds() {
        let conn = open_in_memory().unwrap();
        seed_asset(&conn, 1, AssetKind::Photo, None);
        seed_asset(&conn, 2, AssetKind::Photo, None);
        insert_job(&conn, 1, job_kinds::EMBED_VISUAL, "queued", 1);
        insert_job(&conn, 2, job_kinds::EMBED_AUDIO, "running", 1);
        insert_job(&conn, 3, job_kinds::THUMB, "queued", 1);
        insert_job(&conn, 4, job_kinds::EMBED_TEXT, "queued", 2);

        assert_eq!(
            pending_reindex_jobs(&conn, &[1], &IngestOrchestrator::VECTOR_JOB_KINDS).unwrap(),
            2
        );
        assert_eq!(
            pending_reindex_jobs(&conn, &[1], &[job_kinds::EMBED_VISUAL]).unwrap(),
            1
        );
        assert_eq!(
            pending_reindex_jobs(&conn, &[], &IngestOrchestrator::VECTOR_JOB_KINDS).unwrap(),
            0
        );

        conn.execute("UPDATE jobs SET state = 'done' WHERE id IN (1, 2)", [])
            .unwrap();
        assert_eq!(
            pending_reindex_jobs(&conn, &[1], &IngestOrchestrator::VECTOR_JOB_KINDS).unwrap(),
            0
        );
    }

    fn seed_asset(
        conn: &rusqlite::Connection,
        id: AssetId,
        kind: AssetKind,
        has_audio: Option<bool>,
    ) -> AssetRecord {
        conn.execute(
            "INSERT OR IGNORE INTO volumes (id, label, kind) VALUES ('root:test', 'test', 'fixed')",
            [],
        )
        .unwrap();
        let kind = format!("{kind:?}").to_ascii_lowercase();
        conn.execute(
            "INSERT INTO assets
                (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, has_audio,
                 created_at, updated_at)
             VALUES (?1, 'root:test', ?2, ?2, ?3, 1, 1, ?4, 1, 1)",
            params![id, format!("asset-{id}.jpg"), kind, has_audio],
        )
        .unwrap();
        AssetRepo::get_by_id(conn, id).unwrap().unwrap()
    }

    fn seed_photo_with_visual(conn: &rusqlite::Connection, id: AssetId) -> AssetRecord {
        let asset = seed_asset(conn, id, AssetKind::Photo, None);
        seed_vector(
            conn,
            asset.id,
            "visual",
            model_ids::EMBED_GEMMA2_VISION.as_str(),
        );
        asset
    }

    fn seed_caption(conn: &rusqlite::Connection, asset_id: AssetId, text: &str) {
        conn.execute(
            "UPDATE assets SET ai_caption = ?1 WHERE id = ?2",
            params![text, asset_id],
        )
        .unwrap();
    }

    fn seed_ocr(conn: &rusqlite::Connection, asset_id: AssetId, text: &str) {
        conn.execute(
            "INSERT INTO ocr_blocks
                (asset_id, ts_ms, x1, y1, x2, y2, text, model_id, created_at)
             VALUES (?1, 0, 0, 0, 1, 1, ?2, 'test.ocr', 1)",
            params![asset_id, text],
        )
        .unwrap();
    }

    fn seed_transcript(conn: &rusqlite::Connection, asset_id: AssetId, text: &str) {
        conn.execute(
            "INSERT INTO transcript_segments
                (asset_id, start_ms, end_ms, text, model_id, created_at)
             VALUES (?1, 0, 1000, ?2, 'test.asr', 1)",
            params![asset_id, text],
        )
        .unwrap();
    }

    fn seed_vector(conn: &rusqlite::Connection, asset_id: AssetId, space: &str, model: &str) {
        let table = match space {
            "visual" => "vec_visual",
            "audio" => "vec_audio",
            "text" => "vec_text",
            _ => panic!("unsupported test space {space}"),
        };
        conn.execute(
            &format!("INSERT INTO {table} (embedding) VALUES (?1)"),
            params![vec![0_u8; 256]],
        )
        .unwrap();
        let rowid = conn.last_insert_rowid();
        let ref_kind = if space == "audio" {
            "audio_window"
        } else if space == "text" {
            "transcript_segment"
        } else {
            "photo"
        };
        conn.execute(
            "INSERT INTO vec_map
                (space, vec_rowid, ref_kind, ref_id, asset_id, model_id, dim, created_at, generation)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 256, 1, 1)",
            params![space, rowid, ref_kind, asset_id, asset_id, model],
        )
        .unwrap();
    }

    fn insert_job(
        conn: &rusqlite::Connection,
        id: i64,
        kind: &str,
        state: &str,
        asset_id: AssetId,
    ) {
        conn.execute(
            "INSERT INTO jobs (id, kind, asset_id, state, input_key, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![id, kind, asset_id, state, format!("job-{id}"), 1_i64],
        )
        .unwrap();
    }
}
