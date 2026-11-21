//! F6.20 phase 4: inspect and export the human feedback captured in the app.
//!
//! Feedback is always human (`eval_feedback.source = 'human'`). Export merges it into a
//! non-frozen evaluation set's `labels.jsonl`; a frozen set is read-only and must be copied first.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uv_core::{AssetId, UvError};
use uv_db::{AssetDuplicateRepo, EvalFeedbackRepo};
use uv_search::normalize_ptbr;

use crate::cli::{EvalFeedbackExportArgs, EvalFeedbackStatsArgs, EvalSplit};
use crate::eval_set::{EvalLabel, EvalQuery, load_labels, load_manifest, load_queries};
use crate::fixtures::resolve_library_paths;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalFeedbackStatsOut {
    pub library_db: String,
    pub total: usize,
    pub queries: usize,
    pub assets: usize,
    pub relevant: usize,
    pub irrelevant: usize,
    pub graded: usize,
    pub with_terms: usize,
    pub with_context: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalFeedbackExportOut {
    pub set: String,
    pub labels: String,
    pub split: Option<String>,
    pub total_feedback: usize,
    pub written: usize,
    pub new: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub new_queries: usize,
    pub skipped_no_query: usize,
    pub skipped_no_media: usize,
}

fn invalid(msg: impl Into<String>) -> UvError {
    UvError::InvalidInput(msg.into())
}

fn open_library(library: &Path) -> Result<(PathBuf, uv_db::rusqlite::Connection), UvError> {
    let (db_path, _) = resolve_library_paths(library);
    if !db_path.is_file() {
        return Err(invalid(format!(
            "library.db não encontrado em {}",
            library.display()
        )));
    }
    // Migrations are idempotent; this makes stats/export work on a library created by an older
    // build without requiring the app to open it first.
    let conn = uv_db::open_rw(&db_path)?;
    Ok((db_path, conn))
}

/// Counts feedback by query, asset and verdict.
pub fn run_eval_feedback_stats(
    args: &EvalFeedbackStatsArgs,
) -> Result<EvalFeedbackStatsOut, UvError> {
    let (db_path, conn) = open_library(&args.library)?;
    let (total, queries, assets, relevant, irrelevant, graded, with_terms, with_context): (
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
    ) = conn
        .query_row(
            "SELECT
               COUNT(*),
               COUNT(DISTINCT query_norm),
               COUNT(DISTINCT asset_id),
               COALESCE(SUM(CASE WHEN verdict = 'relevant' THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN verdict = 'irrelevant' THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN verdict = 'graded' THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN terms_json IS NOT NULL AND terms_json NOT IN ('', '[]') THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN context IS NOT NULL AND context <> '' THEN 1 ELSE 0 END), 0)
             FROM eval_feedback",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                ))
            },
        )
        .map_err(|error| UvError::Database(error.to_string()))?;
    Ok(EvalFeedbackStatsOut {
        library_db: db_path.display().to_string(),
        total: usize::try_from(total).unwrap_or(usize::MAX),
        queries: usize::try_from(queries).unwrap_or(usize::MAX),
        assets: usize::try_from(assets).unwrap_or(usize::MAX),
        relevant: usize::try_from(relevant).unwrap_or(usize::MAX),
        irrelevant: usize::try_from(irrelevant).unwrap_or(usize::MAX),
        graded: usize::try_from(graded).unwrap_or(usize::MAX),
        with_terms: usize::try_from(with_terms).unwrap_or(usize::MAX),
        with_context: usize::try_from(with_context).unwrap_or(usize::MAX),
    })
}

/// Merges human feedback into a non-frozen set's `labels.jsonl`.
pub fn run_eval_feedback_export(
    args: &EvalFeedbackExportArgs,
) -> Result<EvalFeedbackExportOut, UvError> {
    let set = &args.set;
    if set.join("frozen.json").exists() {
        return Err(invalid(
            "conjunto congelado é somente leitura: copie o conjunto e exporte para a cópia",
        ));
    }
    let manifest = load_manifest(set)?;
    let mut queries = load_queries(&set.join("queries.jsonl"))?;
    if queries.is_empty() {
        return Err(invalid(
            "queries.jsonl está vazio: promova queries.draft.jsonl e revise as consultas antes do export",
        ));
    }
    let labels_path = set.join("labels.jsonl");
    let existing_labels = if labels_path.is_file() {
        load_labels(&labels_path)?
    } else {
        Vec::new()
    };

    let (_db_path, conn) = open_library(&args.library)?;
    let feedback = EvalFeedbackRepo::list_all(&conn)?;
    let canonical_map = AssetDuplicateRepo::canonical_map(&conn)?;
    let mut asset_rel: HashMap<AssetId, String> = HashMap::new();
    {
        let mut stmt = conn
            .prepare("SELECT id, rel_path FROM assets")
            .map_err(|error| UvError::Database(error.to_string()))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, AssetId>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|error| UvError::Database(error.to_string()))?;
        for row in rows {
            let (id, rel) = row.map_err(|error| UvError::Database(error.to_string()))?;
            asset_rel.insert(id, rel);
        }
    }
    let mut neutral_by_rel: HashMap<String, String> = HashMap::new();
    for entry in &manifest.entries {
        neutral_by_rel.insert(entry.rel_path.clone(), entry.neutral.clone());
    }
    let mut query_indices: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, query) in queries.iter().enumerate() {
        query_indices
            .entry(normalize_ptbr(&query.query))
            .or_default()
            .push(index);
    }

    let mut labels_by_key: HashMap<(String, String), EvalLabel> = HashMap::new();
    let mut original: HashMap<(String, String), EvalLabel> = HashMap::new();
    for label in existing_labels {
        let key = (label.query_id.clone(), label.media.clone());
        original.insert(key.clone(), label.clone());
        labels_by_key.insert(key, label);
    }

    let mut new = 0usize;
    let mut updated = 0usize;
    let mut unchanged = 0usize;
    let mut new_queries = 0usize;
    let mut skipped_no_query = 0usize;
    let mut skipped_no_media = 0usize;
    for row in &feedback {
        let selected = query_indices
            .get(&row.query_norm)
            .and_then(|indices| match args.split {
                Some(split) => indices
                    .iter()
                    .copied()
                    .find(|&index| queries[index].split == split.as_str()),
                None => indices.first().copied(),
            });
        let query_index = match selected {
            Some(index) => index,
            None if args.new_queries => {
                let id = format!("fq-{:04}", queries.len() + 1);
                let split = args.split.unwrap_or(EvalSplit::Dev).as_str().to_owned();
                queries.push(EvalQuery {
                    id,
                    query: row.query_text.clone(),
                    lang: "und".to_owned(),
                    split,
                    negative: false,
                    negative_kind: String::new(),
                    group_id: String::new(),
                });
                let index = queries.len() - 1;
                query_indices
                    .entry(row.query_norm.clone())
                    .or_default()
                    .push(index);
                new_queries += 1;
                index
            }
            None => {
                skipped_no_query += 1;
                continue;
            }
        };
        let query = &queries[query_index];
        let asset_id = canonical_map
            .get(&row.asset_id)
            .copied()
            .unwrap_or(row.asset_id);
        let Some(rel) = asset_rel.get(&asset_id) else {
            skipped_no_media += 1;
            continue;
        };
        let Some(neutral) = neutral_by_rel.get(rel) else {
            skipped_no_media += 1;
            continue;
        };
        let grade = row
            .grade
            .unwrap_or(if row.verdict == "irrelevant" { 0 } else { 1 })
            .min(3);
        let key = (query.id.clone(), neutral.clone());
        let label = EvalLabel {
            query_id: query.id.clone(),
            media: neutral.clone(),
            grade,
            source: "human".to_owned(),
            ..EvalLabel::default()
        };
        match original.get(&key) {
            None => new += 1,
            Some(previous) if previous.grade == grade && previous.source == "human" => {
                unchanged += 1;
            }
            Some(_) => updated += 1,
        }
        labels_by_key.insert(key, label);
    }

    let mut labels: Vec<EvalLabel> = labels_by_key.into_values().collect();
    labels.sort_by(|left, right| {
        left.query_id
            .cmp(&right.query_id)
            .then_with(|| left.media.cmp(&right.media))
    });
    write_jsonl_atomic(&labels_path, &labels)?;
    if new_queries > 0 {
        queries.sort_by(|left, right| left.id.cmp(&right.id));
        write_jsonl_atomic(&set.join("queries.jsonl"), &queries)?;
    }

    Ok(EvalFeedbackExportOut {
        set: set.display().to_string(),
        labels: labels_path.display().to_string(),
        split: args.split.map(|split| split.as_str().to_owned()),
        total_feedback: feedback.len(),
        written: labels.len(),
        new,
        updated,
        unchanged,
        new_queries,
        skipped_no_query,
        skipped_no_media,
    })
}

fn write_jsonl_atomic<T: Serialize>(path: &Path, items: &[T]) -> Result<(), UvError> {
    let mut text = String::new();
    for item in items {
        text.push_str(
            &serde_json::to_string(item)
                .map_err(|error| UvError::InvalidInput(error.to_string()))?,
        );
        text.push('\n');
    }
    let tmp = path.with_extension("jsonl.tmp");
    fs::write(&tmp, text)?;
    if path.exists() {
        fs::remove_file(path)?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}
