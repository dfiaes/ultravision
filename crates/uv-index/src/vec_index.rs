use crate::f16::{decode_f16_bytes, encode_f16_slice};
use rusqlite::{Connection, params, types::Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use uv_core::{
    AssetId, IndexStats, KnnQuery, ModelId, Neighbor, Space, UvError, VectorIndex, VectorItem,
    bytes_to_i8_vec, cosine_similarity_f32, truncate_and_l2_normalize,
};
use uv_db::{SearchRepo, SqliteResultExt, now_unix_ms, open_in_memory, open_rw};

/// Vector index backed by SQLite (`vec_*`, `vec_map`, and `vec_full_blobs`).
///
/// Enforces single-model isolation (`model_id` filter on every kNN query), `5x` (min 50)
/// over-fetching with SQL `AssetFilter` pushdown, and automatic Stage-2 Matryoshka refinement
/// using `vec_full_blobs` (`fp16[768]`) when available.
pub struct SqliteVecIndex {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteVecIndex {
    pub fn new(conn: Connection) -> Self {
        Self {
            conn: Arc::new(Mutex::new(conn)),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, UvError> {
        let conn = open_rw(path.as_ref())?;
        Ok(Self::new(conn))
    }

    pub fn in_memory() -> Result<Self, UvError> {
        let conn = open_in_memory()?;
        Ok(Self::new(conn))
    }

    /// Provides scoped access to the underlying `rusqlite::Connection` for integration with `uv-db`.
    pub fn with_conn<R>(
        &self,
        f: impl FnOnce(&Connection) -> Result<R, UvError>,
    ) -> Result<R, UvError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        f(&guard)
    }

    /// Inserts quantized/search vectors together with optional full-precision `768d` `f32` vectors
    /// (stored as `fp16` in `vec_full_blobs`) in a single atomic SQLite transaction.
    pub fn upsert_with_full_blobs(
        &self,
        items: &[(&VectorItem, Option<&[f32]>)],
    ) -> Result<Vec<i64>, UvError> {
        for (item, full_opt) in items {
            validate_vector_item(item)?;
            if let Some(full) = full_opt {
                if item.space == Space::Face {
                    return Err(UvError::InvalidInput(
                        "vec_full_blobs does not apply to Space::Face".to_owned(),
                    ));
                }
                if full.len() < item.dim {
                    return Err(UvError::InvalidInput(format!(
                        "full embedding dim {} is smaller than search dim {}",
                        full.len(),
                        item.dim
                    )));
                }
            }
        }

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        let tx = guard.transaction().map_db()?;
        let now = now_unix_ms();
        let mut rowids = Vec::with_capacity(items.len());

        for (item, full_opt) in items {
            let table = vec_table(item.space);
            let insert_vec_sql = format!("INSERT INTO {table} (embedding) VALUES (?1)");
            tx.execute(&insert_vec_sql, params![item.data]).map_db()?;
            let vec_rowid = tx.last_insert_rowid();

            tx.execute(
                "
                INSERT INTO vec_map (
                  space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms, model_id, dim, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                ",
                params![
                    item.space.as_str(),
                    vec_rowid,
                    item.ref_kind.as_str(),
                    item.ref_id,
                    item.asset,
                    item.scene,
                    item.frame,
                    item.ts_ms,
                    item.model.as_str(),
                    item.dim as i64,
                    now,
                ],
            )
            .map_db()?;

            if let Some(full_f32) = full_opt {
                let encoded = encode_f16_slice(full_f32);
                tx.execute(
                    "
                    INSERT INTO vec_full_blobs (space, vec_rowid, asset_id, model_id, embedding_f16)
                    VALUES (?1, ?2, ?3, ?4, ?5)
                    ",
                    params![
                        item.space.as_str(),
                        vec_rowid,
                        item.asset,
                        item.model.as_str(),
                        encoded,
                    ],
                )
                .map_db()?;
            }

            rowids.push(vec_rowid);
        }

        tx.commit().map_db()?;
        Ok(rowids)
    }

    /// Executes kNN search with an optional full-precision query vector (e.g. `768d` `f32`) for
    /// exact Stage-2 Matryoshka cosine re-ranking over `vec_full_blobs`.
    pub fn knn_with_full_query(
        &self,
        q: &KnnQuery<'_>,
        full_query_f32: Option<&[f32]>,
    ) -> Result<Vec<Neighbor>, UvError> {
        if q.k == 0 {
            return Ok(Vec::new());
        }
        validate_knn_query(q)?;

        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;

        let candidates = load_filtered_candidates(&guard, q)?;
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let k_fetch = q.k.saturating_mul(5).max(50);

        // Stage 1: fast vector scan in `int8[dim]` (or `f32[512]` for Face).
        let mut stage1: Vec<Neighbor> = match q.space {
            Space::Face => {
                let q_f32 = bytes_to_f32_vec(q.vector)?;
                candidates
                    .iter()
                    .filter_map(|(rowid, blob)| {
                        let cand_f32 = bytes_to_f32_vec(blob).ok()?;
                        if cand_f32.len() != q.dim {
                            return None;
                        }
                        let cos = cosine_similarity_f32(&q_f32, &cand_f32).ok()?;
                        Some(Neighbor {
                            vec_rowid: *rowid,
                            distance: (1.0 - cos).clamp(0.0, 2.0),
                        })
                    })
                    .collect()
            }
            Space::Visual | Space::Audio | Space::Text => {
                let q_i8 = bytes_to_i8_vec(q.vector);
                candidates
                    .iter()
                    .filter_map(|(rowid, blob)| {
                        if blob.len() != q.dim {
                            return None;
                        }
                        let cand_i8 = bytes_to_i8_vec(blob);
                        let cos = cosine_similarity_i8(&q_i8, &cand_i8);
                        Some(Neighbor {
                            vec_rowid: *rowid,
                            distance: (1.0 - cos).clamp(0.0, 2.0),
                        })
                    })
                    .collect()
            }
        };

        stage1.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.vec_rowid.cmp(&b.vec_rowid))
        });
        stage1.truncate(k_fetch);

        // Stage 2: automatic Matryoshka refinement via point-lookup in `vec_full_blobs` (`fp16[768]`).
        if q.space != Space::Face && !stage1.is_empty() {
            let full_blobs = load_full_blobs_for_candidates(&guard, q.space, &stage1)?;
            if !full_blobs.is_empty() {
                let query_f32_unit: Vec<f32> = match full_query_f32 {
                    Some(full_q) if !full_q.is_empty() => {
                        truncate_and_l2_normalize(full_q, full_q.len())?
                    }
                    _ => {
                        let q_i8 = bytes_to_i8_vec(q.vector);
                        let q_as_f32: Vec<f32> = q_i8.iter().map(|&v| v as f32).collect();
                        truncate_and_l2_normalize(&q_as_f32, q_as_f32.len())?
                    }
                };

                for neighbor in &mut stage1 {
                    if let Some(blob_f16) = full_blobs.get(&neighbor.vec_rowid) {
                        let cand_full = decode_f16_bytes(blob_f16);
                        let compare_dim = query_f32_unit.len().min(cand_full.len());
                        if compare_dim > 0
                            && let Ok(cand_unit) =
                                truncate_and_l2_normalize(&cand_full, compare_dim)
                            && let Ok(q_slice) =
                                truncate_and_l2_normalize(&query_f32_unit, compare_dim)
                            && let Ok(cos) = cosine_similarity_f32(&q_slice, &cand_unit)
                        {
                            neighbor.distance = (1.0 - cos).clamp(0.0, 2.0);
                        }
                    }
                }

                stage1.sort_by(|a, b| {
                    a.distance
                        .total_cmp(&b.distance)
                        .then_with(|| a.vec_rowid.cmp(&b.vec_rowid))
                });
            }
        }

        stage1.truncate(q.k);
        Ok(stage1)
    }
}

impl VectorIndex for SqliteVecIndex {
    fn upsert(&self, items: &[VectorItem]) -> Result<(), UvError> {
        let paired: Vec<(&VectorItem, Option<&[f32]>)> =
            items.iter().map(|it| (it, None)).collect();
        self.upsert_with_full_blobs(&paired)?;
        Ok(())
    }

    fn knn(&self, q: &KnnQuery<'_>) -> Result<Vec<Neighbor>, UvError> {
        self.knn_with_full_query(q, None)
    }

    fn delete_asset(&self, asset: AssetId) -> Result<(), UvError> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        let tx = guard.transaction().map_db()?;

        let mut stmt = tx
            .prepare("SELECT space, vec_rowid FROM vec_map WHERE asset_id = ?1")
            .map_db()?;
        let rows: Vec<(String, i64)> = stmt
            .query_map(params![asset], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        drop(stmt);

        for (space_s, rowid) in rows {
            let table = match space_s.as_str() {
                "visual" => "vec_visual",
                "audio" => "vec_audio",
                "text" => "vec_text",
                "face" => "vec_face",
                _ => continue,
            };
            let del_sql = format!("DELETE FROM {table} WHERE rowid = ?1");
            tx.execute(&del_sql, params![rowid]).map_db()?;
        }

        tx.execute(
            "DELETE FROM vec_full_blobs WHERE asset_id = ?1",
            params![asset],
        )
        .map_db()?;
        tx.execute("DELETE FROM vec_map WHERE asset_id = ?1", params![asset])
            .map_db()?;

        tx.commit().map_db()?;
        Ok(())
    }

    fn delete_space(&self, space: Space, model: ModelId) -> Result<(), UvError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        SearchRepo::delete_vectors_for_space(&guard, space, model.as_str())?;
        Ok(())
    }

    fn stats(&self) -> Result<IndexStats, UvError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;

        let visual_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM vec_visual", [], |r| r.get(0))
            .map_db()?;
        let audio_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM vec_audio", [], |r| r.get(0))
            .map_db()?;
        let text_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM vec_text", [], |r| r.get(0))
            .map_db()?;
        let face_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM vec_face", [], |r| r.get(0))
            .map_db()?;

        let vec_bytes: i64 = guard
            .query_row(
                "
                SELECT
                  COALESCE((SELECT SUM(LENGTH(embedding)) FROM vec_visual), 0) +
                  COALESCE((SELECT SUM(LENGTH(embedding)) FROM vec_audio), 0) +
                  COALESCE((SELECT SUM(LENGTH(embedding)) FROM vec_text), 0) +
                  COALESCE((SELECT SUM(LENGTH(embedding)) FROM vec_face), 0) +
                  COALESCE((SELECT SUM(LENGTH(embedding_f16)) FROM vec_full_blobs), 0)
                ",
                [],
                |r| r.get(0),
            )
            .map_db()?;

        Ok(IndexStats {
            visual_count: visual_count.max(0) as u64,
            audio_count: audio_count.max(0) as u64,
            text_count: text_count.max(0) as u64,
            face_count: face_count.max(0) as u64,
            total_bytes: vec_bytes.max(0) as u64,
        })
    }
}

fn vec_table(space: Space) -> &'static str {
    match space {
        Space::Visual => "vec_visual",
        Space::Audio => "vec_audio",
        Space::Text => "vec_text",
        Space::Face => "vec_face",
    }
}

fn validate_vector_item(item: &VectorItem) -> Result<(), UvError> {
    if item.dim == 0 {
        return Err(UvError::InvalidInput(
            "vector dim must be greater than zero".to_owned(),
        ));
    }
    let expected_bytes = match item.space {
        Space::Face => item.dim.checked_mul(4),
        Space::Visual | Space::Audio | Space::Text => Some(item.dim),
    }
    .ok_or_else(|| UvError::InvalidInput("vector byte length overflow".to_owned()))?;

    if item.data.len() != expected_bytes {
        return Err(UvError::InvalidInput(format!(
            "vector byte len {} does not match expected {} for {:?} dim {}",
            item.data.len(),
            expected_bytes,
            item.space,
            item.dim
        )));
    }
    Ok(())
}

fn validate_knn_query(q: &KnnQuery<'_>) -> Result<(), UvError> {
    if q.dim == 0 {
        return Err(UvError::InvalidInput(
            "knn query dim must be greater than zero".to_owned(),
        ));
    }
    let expected_bytes = match q.space {
        Space::Face => q.dim.checked_mul(4),
        Space::Visual | Space::Audio | Space::Text => Some(q.dim),
    }
    .ok_or_else(|| UvError::InvalidInput("knn query byte length overflow".to_owned()))?;

    if q.vector.len() != expected_bytes {
        return Err(UvError::InvalidInput(format!(
            "knn query vector byte len {} does not match expected {} for {:?} dim {}",
            q.vector.len(),
            expected_bytes,
            q.space,
            q.dim
        )));
    }
    Ok(())
}

fn load_filtered_candidates(
    conn: &Connection,
    q: &KnnQuery<'_>,
) -> Result<Vec<(i64, Vec<u8>)>, UvError> {
    let table = vec_table(q.space);
    let mut args: Vec<Value> = vec![
        Value::Text(q.space.as_str().to_owned()),
        Value::Text(q.model.as_str().to_owned()),
        Value::Integer(q.dim as i64),
    ];

    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.dim = ?3".to_owned(),
    ];

    let needs_asset_join = q.filter.is_some();
    if let Some(filter) = q.filter {
        uv_db::append_asset_filter_clauses(filter, &mut clauses, &mut args);
    }

    let join_assets = if needs_asset_join {
        "JOIN assets a ON a.id = m.asset_id"
    } else {
        ""
    };

    let sql = format!(
        "
        SELECT m.vec_rowid, v.embedding
        FROM vec_map m
        JOIN {table} v ON v.rowid = m.vec_rowid
        {join_assets}
        WHERE {}
        ",
        clauses.join(" AND ")
    );

    let mut stmt = conn.prepare(&sql).map_db()?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(args), |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(rows)
}

fn load_full_blobs_for_candidates(
    conn: &Connection,
    space: Space,
    candidates: &[Neighbor],
) -> Result<HashMap<i64, Vec<u8>>, UvError> {
    let mut map = HashMap::new();
    let mut stmt = conn
        .prepare("SELECT embedding_f16 FROM vec_full_blobs WHERE space = ?1 AND vec_rowid = ?2")
        .map_db()?;

    for cand in candidates {
        match stmt.query_row(params![space.as_str(), cand.vec_rowid], |r| {
            r.get::<_, Vec<u8>>(0)
        }) {
            Ok(blob) => {
                map.insert(cand.vec_rowid, blob);
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => {}
            Err(e) => return Err(uv_db::db_err(e)),
        }
    }
    Ok(map)
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>, UvError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(UvError::InvalidInput(format!(
            "f32 byte buffer length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn cosine_similarity_i8(a: &[i8], b: &[i8]) -> f32 {
    let mut dot = 0_i64;
    let mut norm_a = 0_i64;
    let mut norm_b = 0_i64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xi = i64::from(x);
        let yi = i64::from(y);
        dot += xi * yi;
        norm_a += xi * xi;
        norm_b += yi * yi;
    }
    let denom = (norm_a as f64).sqrt() * (norm_b as f64).sqrt();
    if denom <= 1e-12 {
        return 0.0;
    }
    ((dot as f64) / denom).clamp(-1.0, 1.0) as f32
}
