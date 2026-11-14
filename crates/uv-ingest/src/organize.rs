//! Section 5 intelligent library organization jobs:
//! - Face clustering (`cluster_faces`) over 512d ArcFace `vec_face` embeddings
//! - Exact & near-duplicate detection (`find_duplicates`) via `content_hash`, `phash`, and `vec_visual`
//! - Burst grouping and best-shot selection (`select_best_shots`)

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use uv_core::{AssetId, FaceId, PersonId, RgbaImage, UvError, cosine_similarity_f32, l2_norm_f32};
use uv_db::{AssetRepo, DbHandle, PersonFaceRepo, now_unix_ms, with_savepoint};
pub use uv_index::{
    DuplicateAssetInfo, DuplicateGroup, DuplicateMatchKind, DuplicateOptions, decode_stored_vector,
    find_duplicates,
};
use uv_media::hamming_distance;

use crate::pipeline::dynamic_to_rgba;

/// Configuration for automatic face clustering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceClusterOptions {
    /// Minimum cosine similarity in `vec_face` space to join an existing person/cluster.
    pub cosine_threshold: f32,
    /// Prefix used when auto-creating unnamed `people` rows (`"<prefix> N"`).
    pub auto_name_prefix: String,
}

impl Default for FaceClusterOptions {
    fn default() -> Self {
        Self {
            cosine_threshold: 0.60,
            auto_name_prefix: "Pessoa".to_owned(),
        }
    }
}

/// Summary of one person/cluster updated or created by [`cluster_faces`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceClusterSummary {
    pub person_id: PersonId,
    pub person_name: String,
    pub cluster_id: i64,
    pub cover_face_id: Option<FaceId>,
    pub face_ids: Vec<FaceId>,
    pub asset_ids: Vec<AssetId>,
    pub avg_confidence: f32,
}

/// Aggregate result produced by [`cluster_faces`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FaceClusterReport {
    pub faces_evaluated: usize,
    pub faces_assigned: usize,
    pub people_created: usize,
    pub clusters: Vec<FaceClusterSummary>,
}

/// Configuration for [`select_best_shots`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BestShotOptions {
    /// Maximum capture timestamp gap (ms) between consecutive burst frames.
    pub max_gap_ms: i64,
    /// Maximum perceptual-hash Hamming distance between consecutive burst frames.
    pub max_phash_distance: u32,
}

impl Default for BestShotOptions {
    fn default() -> Self {
        Self {
            max_gap_ms: 5_000,
            max_phash_distance: 20,
        }
    }
}

/// Per-asset quality breakdown inside a [`BurstGroup`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BurstCandidate {
    pub asset_id: AssetId,
    pub rel_path: String,
    pub captured_at: Option<i64>,
    pub sharpness_score: f32,
    pub resolution_score: f32,
    pub face_quality_score: f32,
    pub total_score: f32,
    pub is_best: bool,
}

/// Temporal burst sequence with recommended best shot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BurstGroup {
    pub burst_group_id: String,
    pub best_asset_id: AssetId,
    pub candidates: Vec<BurstCandidate>,
}

/// Combined Section 5 organization report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OrganizationReport {
    pub face_clusters: FaceClusterReport,
    pub duplicate_groups: Vec<DuplicateGroup>,
    pub burst_groups: Vec<BurstGroup>,
}

/// Computes `(blur_score, normalized_quality)` using 4-neighbor Laplacian variance.
pub fn compute_rgba_sharpness_and_quality(rgba: &RgbaImage) -> (f64, f64) {
    let w = rgba.width as usize;
    let h = rgba.height as usize;
    if w < 3 || h < 3 || rgba.data.len() < w * h * 4 {
        return (0.0, 0.0);
    }

    let mut luma = Vec::with_capacity(w * h);
    for px in rgba.data.as_chunks::<4>().0 {
        let y = 0.299 * f64::from(px[0]) + 0.587 * f64::from(px[1]) + 0.114 * f64::from(px[2]);
        luma.push(y);
    }

    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0_u64;
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let center = luma[row + x];
            let lap = luma[row - w + x] + luma[row + w + x] + luma[row + x - 1] + luma[row + x + 1]
                - 4.0 * center;
            sum += lap;
            sum_sq += lap * lap;
            count += 1;
        }
    }

    if count == 0 {
        return (0.0, 0.0);
    }
    let n = count as f64;
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let quality = (var / (var + 150.0)).clamp(0.0, 1.0);
    (var, quality)
}

fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm = l2_norm_f32(vec);
    if norm > 1e-8 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

struct LoadedFaceRow {
    face_id: FaceId,
    asset_id: AssetId,
    person_id: Option<PersonId>,
    quality_score: f64,
    vec: Option<Vec<f32>>,
}

struct ActiveCluster {
    cluster_id: i64,
    existing_person_id: Option<PersonId>,
    person_name: String,
    existing_cover_face_id: Option<FaceId>,
    centroid: Vec<f32>,
    count: usize,
    face_ids: Vec<(FaceId, AssetId, f32, f64)>,
}

/// Clusters detected faces by `vec_face` cosine similarity and assigns/creates `people` records.
pub fn cluster_faces(
    db: &DbHandle,
    opts: &FaceClusterOptions,
) -> Result<FaceClusterReport, UvError> {
    let (faces, people) = {
        let conn = db.read_conn()?;
        let faces = load_faces_with_vectors(&conn)?;
        let people = PersonFaceRepo::list_people(&conn)?;
        (faces, people)
    };

    let faces_evaluated = faces.len();
    if faces.is_empty() {
        return Ok(FaceClusterReport::default());
    }

    let mut next_person_num = 1_usize;
    let prefix_space = format!("{} ", opts.auto_name_prefix.trim());
    for p in &people {
        if let Some(rest) = p.name.strip_prefix(&prefix_space)
            && let Ok(n) = rest.trim().parse::<usize>()
        {
            next_person_num = next_person_num.max(n + 1);
        }
    }

    let people_by_id: HashMap<PersonId, (String, Option<FaceId>)> = people
        .into_iter()
        .map(|p| (p.id, (p.name, p.cover_face_id)))
        .collect();

    let mut clusters: Vec<ActiveCluster> = Vec::new();
    let mut person_cluster_idx: HashMap<PersonId, usize> = HashMap::new();
    let mut max_cluster_id: i64 = 0;

    // Seed clusters from faces already assigned to people.
    for f in &faces {
        if let Some(pid) = f.person_id {
            let Some(vec) = f.vec.as_ref() else {
                continue;
            };
            if let Some(&cidx) = person_cluster_idx.get(&pid) {
                let cl = &mut clusters[cidx];
                add_to_centroid(&mut cl.centroid, cl.count, vec);
                cl.count += 1;
                cl.face_ids
                    .push((f.face_id, f.asset_id, 1.0, f.quality_score));
            } else {
                max_cluster_id += 1;
                let (name, cover) = people_by_id
                    .get(&pid)
                    .cloned()
                    .unwrap_or_else(|| (format!("{prefix_space}{pid}"), None));
                let idx = clusters.len();
                clusters.push(ActiveCluster {
                    cluster_id: max_cluster_id,
                    existing_person_id: Some(pid),
                    person_name: name,
                    existing_cover_face_id: cover,
                    centroid: vec.clone(),
                    count: 1,
                    face_ids: vec![(f.face_id, f.asset_id, 1.0, f.quality_score)],
                });
                person_cluster_idx.insert(pid, idx);
            }
        }
    }

    let mut assignments: Vec<(FaceId, AssetId, usize, f32)> = Vec::new();

    // Greedily cluster unassigned faces by highest cosine similarity.
    for f in &faces {
        if f.person_id.is_some() {
            continue;
        }
        let Some(vec) = f.vec.as_ref() else {
            continue;
        };

        let mut best: Option<(usize, f32)> = None;
        for (idx, cl) in clusters.iter().enumerate() {
            if cl.centroid.len() != vec.len() {
                continue;
            }
            let sim = cosine_similarity_f32(&cl.centroid, vec)?;
            if sim >= opts.cosine_threshold && best.is_none_or(|(_, bsim)| sim > bsim) {
                best = Some((idx, sim));
            }
        }

        if let Some((idx, sim)) = best {
            let cl = &mut clusters[idx];
            add_to_centroid(&mut cl.centroid, cl.count, vec);
            cl.count += 1;
            cl.face_ids
                .push((f.face_id, f.asset_id, sim, f.quality_score));
            assignments.push((f.face_id, f.asset_id, idx, sim));
        } else {
            max_cluster_id += 1;
            let name = format!("{prefix_space}{next_person_num}");
            next_person_num += 1;
            let idx = clusters.len();
            clusters.push(ActiveCluster {
                cluster_id: max_cluster_id,
                existing_person_id: None,
                person_name: name,
                existing_cover_face_id: None,
                centroid: vec.clone(),
                count: 1,
                face_ids: vec![(f.face_id, f.asset_id, 1.0, f.quality_score)],
            });
            assignments.push((f.face_id, f.asset_id, idx, 1.0));
        }
    }

    let faces_assigned = assignments.len();
    let now_ms = now_unix_ms();
    let mut created_count = 0_usize;
    let mut resolved_ids: Vec<PersonId> = Vec::with_capacity(clusters.len());
    let mut touched_assets: HashSet<AssetId> = HashSet::new();
    for (_, aid, _, _) in &assignments {
        touched_assets.insert(*aid);
    }

    struct ClusterWritePayload {
        existing_person_id: Option<PersonId>,
        person_name: String,
        cluster_id: i64,
        cover_face_id: Option<FaceId>,
        face_ids: Vec<FaceId>,
    }

    // Persist newly created people, face cluster assignments, cover faces, and FTS refreshes.
    let cluster_payload: Vec<ClusterWritePayload> = clusters
        .iter()
        .map(|cl| {
            let best_cover = cl.existing_cover_face_id.or_else(|| {
                cl.face_ids
                    .iter()
                    .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.cmp(&a.0)))
                    .map(|(fid, _, _, _)| *fid)
            });
            let face_ids = cl.face_ids.iter().map(|(fid, _, _, _)| *fid).collect();
            ClusterWritePayload {
                existing_person_id: cl.existing_person_id,
                person_name: cl.person_name.clone(),
                cluster_id: cl.cluster_id,
                cover_face_id: best_cover,
                face_ids,
            }
        })
        .collect();

    let face_confs: HashMap<FaceId, f32> = clusters
        .iter()
        .flat_map(|cl| cl.face_ids.iter().map(|(fid, _, sim, _)| (*fid, *sim)))
        .collect();

    let touched_list: Vec<AssetId> = touched_assets.into_iter().collect();
    let (person_ids_out, people_created) = db.write_bulk(move |conn| {
        with_savepoint(conn, "cluster_faces", || {
            let mut ids = Vec::with_capacity(cluster_payload.len());
            let mut created = 0_usize;
            for entry in &cluster_payload {
                let pid = match entry.existing_person_id {
                    Some(pid) => pid,
                    None => {
                        created += 1;
                        PersonFaceRepo::create_person(conn, &entry.person_name, now_ms)?
                    }
                };
                if let Some(cfid) = entry.cover_face_id {
                    conn.execute(
                        "UPDATE people SET cover_face_id = COALESCE(cover_face_id, ?2), updated_at = ?3 WHERE id = ?1",
                        params![pid, cfid, now_ms],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                }
                for fid in &entry.face_ids {
                    let conf = face_confs.get(fid).copied().unwrap_or(1.0);
                    conn.execute(
                        "UPDATE faces SET person_id = ?2, cluster_id = ?3, cluster_conf = ?4 WHERE id = ?1",
                        params![fid, pid, entry.cluster_id, f64::from(conf)],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                }
                ids.push(pid);
            }
            for aid in &touched_list {
                AssetRepo::refresh_fts(conn, *aid)?;
            }
            Ok((ids, created))
        })
    })?;

    created_count += people_created;
    resolved_ids.extend(person_ids_out);

    let mut summaries = Vec::with_capacity(clusters.len());
    for (cl, pid) in clusters.into_iter().zip(resolved_ids) {
        let mut asset_set = HashSet::new();
        let mut fids = Vec::with_capacity(cl.face_ids.len());
        let mut conf_sum = 0.0_f32;
        let mut best_cover = cl.existing_cover_face_id;
        let mut best_q = -1.0_f64;
        for (fid, aid, sim, q) in &cl.face_ids {
            fids.push(*fid);
            asset_set.insert(*aid);
            conf_sum += *sim;
            if cl.existing_cover_face_id.is_none() && *q > best_q {
                best_q = *q;
                best_cover = Some(*fid);
            }
        }
        let mut asset_ids: Vec<AssetId> = asset_set.into_iter().collect();
        asset_ids.sort_unstable();
        let avg_confidence = if cl.face_ids.is_empty() {
            0.0
        } else {
            conf_sum / (cl.face_ids.len() as f32)
        };
        summaries.push(FaceClusterSummary {
            person_id: pid,
            person_name: cl.person_name,
            cluster_id: cl.cluster_id,
            cover_face_id: best_cover,
            face_ids: fids,
            asset_ids,
            avg_confidence,
        });
    }

    Ok(FaceClusterReport {
        faces_evaluated,
        faces_assigned,
        people_created: created_count,
        clusters: summaries,
    })
}

fn add_to_centroid(centroid: &mut [f32], current_count: usize, vec: &[f32]) {
    if centroid.len() != vec.len() || current_count == 0 {
        return;
    }
    let c = current_count as f32;
    let inv = 1.0 / (c + 1.0);
    for (dst, src) in centroid.iter_mut().zip(vec.iter()) {
        *dst = (*dst * c + *src) * inv;
    }
    l2_normalize_in_place(centroid);
}

fn load_faces_with_vectors(conn: &Connection) -> Result<Vec<LoadedFaceRow>, UvError> {
    let mut stmt = conn
        .prepare(
            "
            SELECT
              f.id,
              f.asset_id,
              f.person_id,
              COALESCE(f.quality, f.det_confidence, 0.0) AS q_score,
              vf.embedding,
              vm.dim
            FROM faces f
            LEFT JOIN vec_map vm
              ON vm.space = 'face' AND vm.ref_kind = 'face' AND vm.ref_id = f.id
            LEFT JOIN vec_face vf
              ON vf.rowid = vm.vec_rowid
            ORDER BY f.id ASC
            ",
        )
        .map_err(|e| UvError::Database(e.to_string()))?;

    let rows = stmt
        .query_map([], |r| {
            let blob: Option<Vec<u8>> = r.get(4)?;
            let dim: Option<i64> = r.get(5)?;
            let vec = match (blob, dim) {
                (Some(b), Some(d)) if d > 0 => decode_stored_vector(&b, d as usize),
                _ => None,
            };
            Ok(LoadedFaceRow {
                face_id: r.get(0)?,
                asset_id: r.get(1)?,
                person_id: r.get(2)?,
                quality_score: r.get(3)?,
                vec,
            })
        })
        .map_err(|e| UvError::Database(e.to_string()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| UvError::Database(e.to_string()))?;
    Ok(rows)
}

struct BurstAssetRow {
    asset_id: AssetId,
    rel_path: String,
    captured_at: Option<i64>,
    phash: Option<i64>,
    burst_group_id: Option<String>,
    width: i32,
    height: i32,
    face_quality: f64,
    face_blur: f64,
    thumb_rel_path: Option<String>,
}

/// Groups temporal burst sequences and selects the best shot by sharpness, resolution, and face quality.
pub fn select_best_shots(
    db: &DbHandle,
    cache_dir: Option<&Path>,
    opts: &BestShotOptions,
) -> Result<Vec<BurstGroup>, UvError> {
    let rows = {
        let conn = db.read_conn()?;
        load_burst_candidate_rows(&conn)?
    };
    if rows.len() < 2 {
        return Ok(Vec::new());
    }

    // Group existing pre-tagged burst_group_ids first, then temporal sequences.
    let mut pregrouped: HashMap<String, Vec<usize>> = HashMap::new();
    let mut temporal_indices: Vec<usize> = Vec::new();
    for (idx, row) in rows.iter().enumerate() {
        if let Some(bg) = row.burst_group_id.as_ref() {
            pregrouped.entry(bg.clone()).or_default().push(idx);
        } else if row.captured_at.is_some() {
            temporal_indices.push(idx);
        }
    }

    let mut sequences: Vec<(String, Vec<usize>)> = Vec::new();
    for (bg, indices) in pregrouped {
        if indices.len() >= 2 {
            sequences.push((bg, indices));
        }
    }

    if !temporal_indices.is_empty() {
        let mut current = vec![temporal_indices[0]];
        for &idx in &temporal_indices[1..] {
            let prev_idx = *current.last().expect("non-empty burst");
            let prev = &rows[prev_idx];
            let curr = &rows[idx];
            let dt = curr
                .captured_at
                .unwrap_or(0)
                .saturating_sub(prev.captured_at.unwrap_or(0));
            let phash_ok = match (prev.phash, curr.phash) {
                (Some(a), Some(b)) => {
                    hamming_distance(a as u64, b as u64) <= opts.max_phash_distance
                }
                _ => true,
            };
            if dt <= opts.max_gap_ms && phash_ok {
                current.push(idx);
            } else {
                if current.len() >= 2 {
                    let first = &rows[current[0]];
                    let bg_id = format!(
                        "burst_{}_{}",
                        first.captured_at.unwrap_or(0),
                        first.asset_id
                    );
                    sequences.push((bg_id, current));
                }
                current = vec![idx];
            }
        }
        if current.len() >= 2 {
            let first = &rows[current[0]];
            let bg_id = format!(
                "burst_{}_{}",
                first.captured_at.unwrap_or(0),
                first.asset_id
            );
            sequences.push((bg_id, current));
        }
    }

    let mut groups = Vec::with_capacity(sequences.len());
    let mut db_updates: Vec<(AssetId, String)> = Vec::new();

    for (bg_id, indices) in sequences {
        let max_px = indices
            .iter()
            .map(|&i| i64::from(rows[i].width.max(1)) * i64::from(rows[i].height.max(1)))
            .max()
            .unwrap_or(1)
            .max(1);
        let has_any_face = indices.iter().any(|&i| rows[i].face_quality > 0.0);

        let mut scored: Vec<(BurstCandidate, usize)> = Vec::with_capacity(indices.len());
        for &idx in &indices {
            let row = &rows[idx];
            let sharpness_raw = compute_candidate_sharpness(row, cache_dir);
            let sharpness_score = (sharpness_raw / (sharpness_raw + 150.0)).clamp(0.0, 1.0) as f32;
            let px = i64::from(row.width.max(1)) * i64::from(row.height.max(1));
            let resolution_score = ((px as f64) / (max_px as f64)).clamp(0.0, 1.0) as f32;
            let face_quality_score = row.face_quality.clamp(0.0, 1.0) as f32;

            let total_score = if has_any_face {
                0.45 * sharpness_score + 0.25 * resolution_score + 0.30 * face_quality_score
            } else {
                0.65 * sharpness_score + 0.35 * resolution_score
            };

            scored.push((
                BurstCandidate {
                    asset_id: row.asset_id,
                    rel_path: row.rel_path.clone(),
                    captured_at: row.captured_at,
                    sharpness_score,
                    resolution_score,
                    face_quality_score,
                    total_score,
                    is_best: false,
                },
                idx,
            ));
            db_updates.push((row.asset_id, bg_id.clone()));
        }

        let best_pos = scored
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.0.total_score
                    .total_cmp(&b.0.total_score)
                    .then_with(|| b.0.asset_id.cmp(&a.0.asset_id))
            })
            .map_or(0, |(pos, _)| pos);

        scored[best_pos].0.is_best = true;
        let best_asset_id = scored[best_pos].0.asset_id;
        let candidates = scored.into_iter().map(|(c, _)| c).collect();

        groups.push(BurstGroup {
            burst_group_id: bg_id,
            best_asset_id,
            candidates,
        });
    }

    if !db_updates.is_empty() {
        let now_ms = now_unix_ms();
        db.write_bulk(move |conn| {
            with_savepoint(conn, "burst_groups", || {
                for (aid, bg_id) in &db_updates {
                    conn.execute(
                        "UPDATE assets SET burst_group_id = ?2, updated_at = ?3 WHERE id = ?1",
                        params![aid, bg_id, now_ms],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                }
                Ok(())
            })
        })?;
    }

    Ok(groups)
}

fn compute_candidate_sharpness(row: &BurstAssetRow, cache_dir: Option<&Path>) -> f64 {
    if let Some(dir) = cache_dir
        && let Some(rel) = row.thumb_rel_path.as_ref()
    {
        let full = dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
        if full.exists()
            && let Ok(img) = image::open(&full)
        {
            let rgba = dynamic_to_rgba(&img);
            let (var, _) = compute_rgba_sharpness_and_quality(&rgba);
            return var;
        }
    }
    row.face_blur.max(0.0)
}

fn load_burst_candidate_rows(conn: &Connection) -> Result<Vec<BurstAssetRow>, UvError> {
    let mut stmt = conn
        .prepare(
            "
            SELECT
              a.id,
              a.rel_path,
              a.captured_at,
              a.phash,
              a.burst_group_id,
              COALESCE(a.width, 0),
              COALESCE(a.height, 0),
              COALESCE((SELECT AVG(COALESCE(f.quality, f.det_confidence, 0.0)) FROM faces f WHERE f.asset_id = a.id), 0.0),
              COALESCE((SELECT MAX(COALESCE(f.blur_score, 0.0)) FROM faces f WHERE f.asset_id = a.id), 0.0),
              (SELECT d.rel_path FROM derivatives d
                 WHERE d.asset_id = a.id AND d.kind IN ('thumb_1024', 'thumb_256')
                 ORDER BY CASE d.kind WHEN 'thumb_1024' THEN 0 ELSE 1 END LIMIT 1)
            FROM assets a
            WHERE a.kind = 'photo' AND a.status NOT IN ('missing', 'ignored')
            ORDER BY COALESCE(a.captured_at, 0) ASC, a.id ASC
            ",
        )
        .map_err(|e| UvError::Database(e.to_string()))?;

    let rows = stmt
        .query_map([], |r| {
            Ok(BurstAssetRow {
                asset_id: r.get(0)?,
                rel_path: r.get(1)?,
                captured_at: r.get(2)?,
                phash: r.get(3)?,
                burst_group_id: r.get(4)?,
                width: r.get(5)?,
                height: r.get(6)?,
                face_quality: r.get(7)?,
                face_blur: r.get(8)?,
                thumb_rel_path: r.get(9)?,
            })
        })
        .map_err(|e| UvError::Database(e.to_string()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| UvError::Database(e.to_string()))?;
    Ok(rows)
}
