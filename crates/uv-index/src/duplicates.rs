//! Exact and near-duplicate media grouping over `content_hash`, `phash`, and `vec_visual`.

use std::collections::HashMap;

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use uv_core::{AssetId, AssetKind, UvError, bytes_to_i8_vec, cosine_similarity_f32, l2_norm_f32};

use crate::f16::decode_f16_bytes;

/// Reason two or more assets were grouped into a [`DuplicateGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplicateMatchKind {
    ExactHash,
    NearPhash,
    NearVisual,
}

/// Configuration for [`find_duplicates`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateOptions {
    /// Maximum perceptual-hash Hamming distance considered near-duplicate (inclusive).
    pub phash_max_distance: u32,
    /// Minimum cosine similarity in `vec_visual` considered near-duplicate (inclusive).
    pub visual_cosine_threshold: f32,
}

impl Default for DuplicateOptions {
    fn default() -> Self {
        Self {
            phash_max_distance: 6,
            visual_cosine_threshold: 0.92,
        }
    }
}

/// Lightweight asset metadata included inside a [`DuplicateGroup`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateAssetInfo {
    pub asset_id: AssetId,
    pub rel_path: String,
    pub file_name: String,
    pub kind: AssetKind,
    pub size_bytes: i64,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub phash: Option<i64>,
    pub dominant_color: Option<String>,
    pub aspect_ratio: Option<f64>,
    pub captured_at: Option<i64>,
}

/// Group of exact or near-duplicate assets sharing content hash, pHash, or visual similarity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateGroup {
    pub group_id: String,
    pub match_kind: DuplicateMatchKind,
    pub similarity: f32,
    pub max_hamming_distance: Option<u32>,
    pub recommended_keep_id: AssetId,
    pub assets: Vec<DuplicateAssetInfo>,
}

/// Decodes a persisted embedding blob (`f32` LE, `f16` LE, or quantized `i8`) and L2-normalizes it.
pub fn decode_stored_vector(blob: &[u8], dim: usize) -> Option<Vec<f32>> {
    if dim == 0 {
        return None;
    }
    let mut vec = if blob.len() == dim * 4 {
        blob.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<f32>>()
    } else if blob.len() == dim * 2 {
        decode_f16_bytes(blob)
    } else if blob.len() == dim {
        bytes_to_i8_vec(blob)
            .into_iter()
            .map(|v| f32::from(v) / 127.0)
            .collect()
    } else {
        return None;
    };
    let norm = l2_norm_f32(&vec);
    if norm > 1e-8 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    Some(vec)
}

struct DupAssetRow {
    info: DuplicateAssetInfo,
    content_hash: Option<Vec<u8>>,
    visual_vec: Option<Vec<f32>>,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Finds exact (`content_hash`) and near (`phash` Hamming distance & `vec_visual` cosine) duplicates.
pub fn find_duplicates(
    conn: &Connection,
    opts: &DuplicateOptions,
) -> Result<Vec<DuplicateGroup>, UvError> {
    let mut rows = load_dup_asset_rows(conn)?;
    if rows.len() < 2 {
        return Ok(Vec::new());
    }

    let visual_map = load_asset_visual_vectors(conn)?;
    for row in &mut rows {
        row.visual_vec = visual_map.get(&row.info.asset_id).cloned();
    }

    let n = rows.len();
    let mut dsu = DisjointSet::new(n);
    let mut edge_meta: Vec<(usize, usize, DuplicateMatchKind, f32, Option<u32>)> = Vec::new();

    // 1. Exact content_hash grouping (O(N))
    let mut by_hash: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for (idx, row) in rows.iter().enumerate() {
        if let Some(h) = row.content_hash.as_deref()
            && !h.is_empty()
        {
            by_hash.entry(h).or_default().push(idx);
        }
    }
    for indices in by_hash.values() {
        if indices.len() >= 2 {
            let head = indices[0];
            for &other in &indices[1..] {
                dsu.union(head, other);
                edge_meta.push((head, other, DuplicateMatchKind::ExactHash, 1.0, Some(0)));
            }
        }
    }

    // 2. Pairwise near-duplicate checks (pHash Hamming & visual cosine similarity)
    for i in 0..n {
        for j in (i + 1)..n {
            if dsu.find(i) == dsu.find(j) {
                continue;
            }
            if let (Some(pa), Some(pb)) = (rows[i].info.phash, rows[j].info.phash) {
                let dist = ((pa as u64) ^ (pb as u64)).count_ones();
                if dist <= opts.phash_max_distance {
                    dsu.union(i, j);
                    let sim = 1.0 - (dist as f32) / 64.0;
                    edge_meta.push((i, j, DuplicateMatchKind::NearPhash, sim, Some(dist)));
                    continue;
                }
            }
            if let (Some(va), Some(vb)) = (rows[i].visual_vec.as_ref(), rows[j].visual_vec.as_ref())
                && va.len() == vb.len()
            {
                let sim = cosine_similarity_f32(va, vb)?;
                if sim >= opts.visual_cosine_threshold {
                    dsu.union(i, j);
                    edge_meta.push((i, j, DuplicateMatchKind::NearVisual, sim, None));
                }
            }
        }
    }

    let mut groups_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        groups_map.entry(dsu.find(i)).or_default().push(i);
    }

    let mut result = Vec::new();
    for (root_idx, mut members) in groups_map {
        if members.len() < 2 {
            continue;
        }
        members.sort_by_key(|&idx| rows[idx].info.asset_id);

        let mut best_kind = DuplicateMatchKind::NearVisual;
        let mut best_sim = 0.0_f32;
        let mut max_hamming: Option<u32> = None;

        for &(a, b, kind, sim, ham) in &edge_meta {
            if dsu.find(a) == root_idx && dsu.find(b) == root_idx {
                match (best_kind, kind) {
                    (_, DuplicateMatchKind::ExactHash) => best_kind = DuplicateMatchKind::ExactHash,
                    (DuplicateMatchKind::NearVisual, DuplicateMatchKind::NearPhash) => {
                        best_kind = DuplicateMatchKind::NearPhash;
                    }
                    _ => {}
                }
                if sim > best_sim {
                    best_sim = sim;
                }
                if let Some(d) = ham {
                    max_hamming = Some(max_hamming.map_or(d, |cur| cur.max(d)));
                }
            }
        }

        let assets: Vec<DuplicateAssetInfo> =
            members.iter().map(|&idx| rows[idx].info.clone()).collect();
        let recommended_keep_id = assets
            .iter()
            .max_by(|a, b| {
                let px_a = i64::from(a.width.unwrap_or(0)) * i64::from(a.height.unwrap_or(0));
                let px_b = i64::from(b.width.unwrap_or(0)) * i64::from(b.height.unwrap_or(0));
                px_a.cmp(&px_b)
                    .then_with(|| a.size_bytes.cmp(&b.size_bytes))
                    .then_with(|| b.asset_id.cmp(&a.asset_id))
            })
            .map_or(assets[0].asset_id, |a| a.asset_id);

        result.push(DuplicateGroup {
            group_id: format!("dup_{}", assets[0].asset_id),
            match_kind: best_kind,
            similarity: best_sim,
            max_hamming_distance: max_hamming,
            recommended_keep_id,
            assets,
        });
    }

    result.sort_by(|a, b| {
        b.similarity
            .total_cmp(&a.similarity)
            .then_with(|| b.assets.len().cmp(&a.assets.len()))
            .then_with(|| a.group_id.cmp(&b.group_id))
    });
    Ok(result)
}

fn load_dup_asset_rows(conn: &Connection) -> Result<Vec<DupAssetRow>, UvError> {
    let mut stmt = conn
        .prepare(
            "
            SELECT
              id, rel_path, file_name, kind, size_bytes, width, height,
              phash, dominant_color, aspect_ratio, captured_at, content_hash
            FROM assets
            WHERE status NOT IN ('missing', 'ignored')
            ORDER BY id ASC
            ",
        )
        .map_err(|e| UvError::Database(e.to_string()))?;

    let rows = stmt
        .query_map([], |r| {
            let kind_s: String = r.get(3)?;
            Ok(DupAssetRow {
                info: DuplicateAssetInfo {
                    asset_id: r.get(0)?,
                    rel_path: r.get(1)?,
                    file_name: r.get(2)?,
                    kind: match kind_s.as_str() {
                        "photo" => AssetKind::Photo,
                        "video" => AssetKind::Video,
                        "audio" => AssetKind::Audio,
                        _ => AssetKind::Other,
                    },
                    size_bytes: r.get(4)?,
                    width: r.get(5)?,
                    height: r.get(6)?,
                    phash: r.get(7)?,
                    dominant_color: r.get(8)?,
                    aspect_ratio: r.get(9)?,
                    captured_at: r.get(10)?,
                },
                content_hash: r.get(11)?,
                visual_vec: None,
            })
        })
        .map_err(|e| UvError::Database(e.to_string()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| UvError::Database(e.to_string()))?;
    Ok(rows)
}

fn load_asset_visual_vectors(conn: &Connection) -> Result<HashMap<AssetId, Vec<f32>>, UvError> {
    let mut out = HashMap::new();
    let generation = uv_db::IndexGenerationRepo::published_generation_if_supported(conn)?;
    let mut args: Vec<rusqlite::types::Value> = Vec::new();
    let mut sql = String::from(
        "
        SELECT
          vm.asset_id,
          COALESCE(fb.embedding_f16, vv.embedding),
          CASE WHEN fb.embedding_f16 IS NOT NULL THEN 768 ELSE vm.dim END AS eff_dim
        FROM vec_map vm
        JOIN vec_visual vv ON vv.rowid = vm.vec_rowid
        LEFT JOIN vec_full_blobs fb ON fb.space = 'visual' AND fb.vec_rowid = vm.vec_rowid
        WHERE vm.space = 'visual'
        ",
    );
    if let Some(generation) = generation {
        args.push(rusqlite::types::Value::Integer(generation));
        sql.push_str(&format!(" AND vm.generation = ?{}", args.len()));
    }
    if uv_db::SpaceJournalRepo::journal_schema_present(conn)? {
        sql.push_str(
            " AND NOT EXISTS (
                 SELECT 1 FROM space_journal j
                 WHERE j.operation = 'delete'
                   AND j.space = vm.space AND j.model_id = vm.model_id
                   AND j.asset_id = vm.asset_id AND j.ref_kind = vm.ref_kind
                   AND j.ref_id IS vm.ref_id AND j.scene_id IS vm.scene_id
                   AND j.frame_id IS vm.frame_id AND j.ts_ms IS vm.ts_ms
                   AND j.deleted_at_ms >= vm.created_at
               )",
        );
    }
    sql.push_str(" ORDER BY CASE vm.ref_kind WHEN 'photo' THEN 0 ELSE 1 END, vm.vec_rowid ASC");

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|e| UvError::Database(e.to_string()))?;

    let rows = stmt
        .query_map(rusqlite::params_from_iter(args), |r| {
            Ok((
                r.get::<_, AssetId>(0)?,
                r.get::<_, Vec<u8>>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })
        .map_err(|e| UvError::Database(e.to_string()))?;

    for row in rows {
        let (asset_id, blob, dim) = row.map_err(|e| UvError::Database(e.to_string()))?;
        if out.contains_key(&asset_id) || dim <= 0 {
            continue;
        }
        if let Some(vec) = decode_stored_vector(&blob, dim as usize) {
            out.insert(asset_id, vec);
        }
    }
    Ok(out)
}
