use crate::f16::{decode_f16_bytes, encode_f16_slice};
use crate::matrix::{
    DEFAULT_MATRIX_BUDGET_BYTES, MatrixCache, MatrixCacheStats, VectorMatrix, decode_row_into,
    scan_top_k,
};
use rusqlite::{Connection, OptionalExtension, params, types::Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use uv_core::{
    AssetId, IndexStats, KnnQuery, ModelId, Neighbor, Space, UvError, VectorIndex, VectorItem,
    bytes_to_i8_vec, cosine_similarity_f32, truncate_and_l2_normalize,
};
use uv_db::{
    IndexGenerationRepo, SearchRepo, SqliteResultExt, now_unix_ms, open_in_memory, open_rw,
};

/// Vector index backed by SQLite (`vec_*`, `vec_map`, and `vec_full_blobs`).
///
/// Enforces single-model isolation (`model_id` filter on every kNN query), `5x` (min 50)
/// over-fetching with SQL `AssetFilter` pushdown, and automatic Stage-2 Matryoshka refinement
/// using `vec_full_blobs` (`fp16[768]`) when available.
///
/// # Index generations (UV2-104)
///
/// Both the row scan and the matrix load only read rows whose `vec_map.generation` equals the
/// published generation from `index_state`. A reindex fills a separate `building` generation
/// (see [`crate::GenerationBuild`]) and the atomic publish flips the pointer; until then search
/// keeps answering from the previous generation. A missing/`NULL` pointer is an error, never a
/// silently half-indexed result. Pre-schema-9 databases have no generation column and keep the
/// legacy unfiltered path.
///
/// # Contiguous `fp16` matrices (F2.7)
///
/// Besides the row-per-`BLOB` scan, the index can materialize a whole space as a contiguous
/// `fp16` matrix ([`VectorMatrix`]). Matrices are loaded on demand by
/// [`SqliteVecIndex::load_matrix`] / [`SqliteVecIndex::knn_matrix`] and cached in a bounded
/// LRU map (`512 MiB` by default, see [`DEFAULT_MATRIX_BUDGET_BYTES`]); the budget and the
/// per-space footprint are reported by [`SqliteVecIndex::matrix_cache_stats`].
///
/// The kNN methods below automatically use a matrix **already resident** for the same space
/// and model, and silently fall back to the row scan otherwise (different model, unfiltered
/// budget miss, or an `AssetFilter`, which the matrix scan does not push down). Writes
/// (`upsert*`, `delete_asset`, `delete_space`) invalidate the affected matrices.
///
/// # Stored layouts (F2.15)
///
/// The row scan infers each `vec_<space>.embedding` dtype from its byte length (`i8`, `f16`
/// or `f32`) at the row's own `vec_map.dim` and compares every layout in `f32`, so the
/// app-written `f32[768]` rows are reachable without the matrix. A row whose length matches
/// no known layout is skipped, never reported as an error.
///
/// # Matryoshka in the fallback (F2.19)
///
/// Candidate rows are selected with `vec_map.dim >= query.dim` and truncated to the first
/// `query.dim` components before the cosine, exactly like [`crate::matrix`]'s `scan_top_k`.
/// A `256d` `i8` query (`embed_query`) therefore scores the app's `f32[768]` rows without
/// waiting for the `fp16` matrix to be resident. Rows with `dim < query.dim` are ignored.
pub struct SqliteVecIndex {
    conn: Arc<Mutex<Connection>>,
    matrices: Mutex<MatrixCache>,
    /// Published generation the resident matrices were loaded from (`None` = legacy schema).
    matrix_generation: Mutex<Option<i64>>,
}

impl SqliteVecIndex {
    pub fn new(conn: Connection) -> Self {
        Self::with_matrix_budget(conn, DEFAULT_MATRIX_BUDGET_BYTES)
    }

    /// Builds an index whose resident-matrix cache is capped at `budget_bytes`.
    pub fn with_matrix_budget(conn: Connection, budget_bytes: usize) -> Self {
        Self {
            conn: Arc::new(Mutex::new(conn)),
            matrices: Mutex::new(MatrixCache::new(budget_bytes)),
            matrix_generation: Mutex::new(None),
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

    fn matrices(&self) -> Result<std::sync::MutexGuard<'_, MatrixCache>, UvError> {
        self.matrices
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex matrix cache mutex poisoned".to_owned()))
    }

    /// Loads (or reuses) the contiguous `fp16` matrix of `space`.
    ///
    /// The matrix contains every vector of the space's **dominant** `(model_id, element_dim)`
    /// pair — the pair with the most rows in `vec_map`. Element layout per row is taken from
    /// `vec_full_blobs.embedding_f16` when available (`fp16[768]` for `visual`/`audio`/`text`)
    /// and otherwise decoded from `vec_<space>.embedding` (`f32` for `face` and imported
    /// vectors, `i8` for quantized rows, `f16` for legacy `fp16`). Rows that cannot be
    /// represented at that `dim` are counted in [`VectorMatrix::skipped_rows`] and remain
    /// reachable through the row-scan fallback.
    ///
    /// The read runs in a single read transaction on the shared connection; the connection
    /// mutex is released before the matrix is built and the cache mutex is only taken for the
    /// lookup and for the insertion, so a cold load never blocks other readers for long.
    ///
    /// A cached matrix is returned after checking the published-generation stamp (one tiny
    /// `index_state` read); the matrix itself is not reloaded while the generation is unchanged.
    /// Budget and eviction follow [`crate::matrix`] (LRU, [`DEFAULT_MATRIX_BUDGET_BYTES`] by
    /// default).
    pub fn load_matrix(&self, space: Space) -> Result<Arc<VectorMatrix>, UvError> {
        self.refresh_matrix_generation()?;
        if let Some(cached) = self.matrices()?.get(space) {
            return Ok(cached);
        }

        let matrix = Arc::new(self.load_matrix_from_db(space)?);
        self.matrices()?.insert(Arc::clone(&matrix));
        Ok(matrix)
    }

    /// Drops resident matrices when the published generation changed on another connection.
    ///
    /// A publish through this same [`SqliteVecIndex`] already clears the cache explicitly; this
    /// guard covers a second process/connection (for example a CLI reindex) so a resident matrix
    /// from the retired generation is never served after the swap. On a pre-schema-9 database the
    /// generation is `None` and nothing changes.
    fn refresh_matrix_generation(&self) -> Result<Option<i64>, UvError> {
        let current = {
            let guard = self
                .conn
                .lock()
                .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
            IndexGenerationRepo::published_generation_if_supported(&guard)?
        };
        let mut cached = self.matrix_generation.lock().map_err(|_| {
            UvError::Database("SqliteVecIndex generation mutex poisoned".to_owned())
        })?;
        if *cached != current {
            self.matrices()?.clear();
            *cached = current;
        }
        Ok(current)
    }

    /// kNN over the contiguous `fp16` matrix of `space`: cosine similarity, linear scan,
    /// top-`k` **asset ids** with their cosine score (higher is better, range `[-1, 1]`).
    ///
    /// The query is compared on `min(query.len(), matrix.dim)` components, so a `256d`
    /// Matryoshka query can be scored against a `768d` matrix. When an asset owns several
    /// rows (scenes/frames) only its best row is returned. Thresholds are not applied here;
    /// callers compare the cosine directly.
    ///
    /// This is the ANN seam: swapping `scan_top_k` for an approximate index keeps this
    /// signature, the `(asset_id, score)` result, and the matrix cache untouched.
    pub fn knn_matrix(
        &self,
        space: Space,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<(i64, f32)>, UvError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        if query.is_empty() {
            return Err(UvError::InvalidInput(
                "knn_matrix query must not be empty".to_owned(),
            ));
        }
        let matrix = self.load_matrix(space)?;
        Ok(scan_top_k(&matrix, query, k)
            .into_iter()
            .map(|(row, cos)| (matrix.asset_ids[row], cos))
            .collect())
    }

    /// Bytes currently accounted to `space` in the matrix cache (`0` when not resident).
    pub fn matrix_bytes(&self, space: Space) -> Result<usize, UvError> {
        Ok(self.matrices()?.bytes_for(space))
    }

    /// Whether `space` currently has a resident matrix.
    pub fn is_matrix_cached(&self, space: Space) -> Result<bool, UvError> {
        Ok(self.matrices()?.contains(space))
    }

    /// Returns the resident matrix without loading it (counts as a cache hit when present).
    pub fn cached_matrix(&self, space: Space) -> Result<Option<Arc<VectorMatrix>>, UvError> {
        Ok(self.matrices()?.get(space))
    }

    /// Budget, resident bytes, load/hit/eviction counters and per-space entries.
    pub fn matrix_cache_stats(&self) -> Result<MatrixCacheStats, UvError> {
        Ok(self.matrices()?.stats())
    }

    /// Changes the resident-matrix budget (bytes) and evicts immediately if it shrank.
    pub fn set_matrix_budget(&self, budget_bytes: usize) -> Result<usize, UvError> {
        let mut cache = self.matrices()?;
        let previous = cache.budget_bytes();
        cache.set_budget(budget_bytes);
        Ok(previous)
    }

    /// Drops the cached matrix of `space` (next access reloads it from SQLite).
    pub fn invalidate_matrix(&self, space: Space) -> Result<(), UvError> {
        self.matrices()?.remove(space);
        Ok(())
    }

    /// Drops every cached matrix.
    pub fn clear_matrix_cache(&self) -> Result<(), UvError> {
        self.matrices()?.clear();
        Ok(())
    }

    /// Reads the dominant `(model_id, dim)` pair of the **published** generation of `space` and
    /// materializes its rows. Building/retired generations are never read.
    fn load_matrix_from_db(&self, space: Space) -> Result<VectorMatrix, UvError> {
        let table = vec_table(space);
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        let tx = guard.unchecked_transaction().map_db()?;

        // Resolved inside the read transaction: the matrix and the generation pointer come from
        // the same snapshot, so a concurrent publish can never produce a mixed matrix.
        let generation = IndexGenerationRepo::published_generation_if_supported(&tx)?;
        let mut target_sql = String::from(
            "
            SELECT m.model_id, COALESCE(LENGTH(f.embedding_f16) / 2, m.dim) AS elem_dim
            FROM vec_map m
            LEFT JOIN vec_full_blobs f
              ON f.space = m.space AND f.vec_rowid = m.vec_rowid
            WHERE m.space = ?1
            ",
        );
        let mut target_args: Vec<Value> = vec![Value::Text(space.as_str().to_owned())];
        if let Some(generation) = generation {
            target_args.push(Value::Integer(generation));
            target_sql.push_str(&format!(" AND m.generation = ?{}", target_args.len()));
        }
        target_sql.push_str(
            " GROUP BY m.model_id, elem_dim
              ORDER BY COUNT(*) DESC, m.model_id ASC, elem_dim DESC
              LIMIT 1",
        );

        let target: Option<(String, usize)> = tx
            .query_row(&target_sql, rusqlite::params_from_iter(target_args), |r| {
                let model: String = r.get(0)?;
                let dim: i64 = r.get(1)?;
                Ok((model, usize::try_from(dim.max(0)).unwrap_or(usize::MAX)))
            })
            .optional()
            .map_db()?;

        let Some((model_id, dim)) = target else {
            return Ok(VectorMatrix::empty(space));
        };

        let rows: Vec<StoredMatrixRow> = {
            let mut sql = format!(
                "
                SELECT m.vec_rowid, m.asset_id, m.dim, v.embedding, f.embedding_f16
                FROM vec_map m
                JOIN {table} v ON v.rowid = m.vec_rowid
                LEFT JOIN vec_full_blobs f
                  ON f.space = m.space AND f.vec_rowid = m.vec_rowid
                WHERE m.space = ?1 AND m.model_id = ?2
                "
            );
            let mut args: Vec<Value> = vec![
                Value::Text(space.as_str().to_owned()),
                Value::Text(model_id.clone()),
            ];
            if let Some(generation) = generation {
                args.push(Value::Integer(generation));
                sql.push_str(&format!(" AND m.generation = ?{}", args.len()));
            }
            sql.push_str(" ORDER BY m.vec_rowid");

            let mut stmt = tx.prepare(&sql).map_db()?;
            stmt.query_map(rusqlite::params_from_iter(args), |r| {
                Ok(StoredMatrixRow {
                    vec_rowid: r.get(0)?,
                    asset_id: r.get(1)?,
                    dim: r.get(2)?,
                    embedding: r.get(3)?,
                    full_blob: r.get(4)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?
        };
        drop(tx);
        drop(guard);

        let mut data = Vec::new();
        let mut row_ids = Vec::with_capacity(rows.len());
        let mut asset_ids = Vec::with_capacity(rows.len());
        let mut skipped_rows = 0_usize;
        for row in rows {
            let declared = usize::try_from(row.dim.max(0)).unwrap_or(usize::MAX);
            let element_dim = row
                .full_blob
                .as_ref()
                .map_or(declared, |blob| blob.len() / 2);
            if element_dim != dim
                || !decode_row_into(dim, &row.embedding, row.full_blob.as_deref(), &mut data)
            {
                skipped_rows += 1;
                continue;
            }
            row_ids.push(row.vec_rowid);
            asset_ids.push(row.asset_id);
        }

        let mut matrix = VectorMatrix::new(space, dim, model_id, data, row_ids, asset_ids)?;
        matrix.skipped_rows = skipped_rows;
        Ok(matrix)
    }

    /// Resident matrix that can answer `q` exactly, if any (never loads on demand).
    ///
    /// Refreshes the published-generation stamp first, so a matrix loaded from a generation that
    /// another connection just retired is dropped instead of answering the query.
    fn matrix_for_query(&self, q: &KnnQuery<'_>) -> Option<Arc<VectorMatrix>> {
        if q.filter.is_some() || q.dim == 0 {
            return None;
        }
        // On error the SQL fallback runs and surfaces the same clear generation error.
        self.refresh_matrix_generation().ok()?;
        self.matrices()
            .ok()?
            .get_compatible(q.space, q.model.as_str(), q.dim)
    }

    /// Scores `q` against a resident matrix, mirroring the SQL path's two stages.
    fn knn_from_matrix(
        &self,
        matrix: &VectorMatrix,
        q: &KnnQuery<'_>,
        full_query_f32: Option<&[f32]>,
    ) -> Result<Vec<Neighbor>, UvError> {
        let query_f32 = decode_query_f32(q)?;

        let k_fetch = q.k.saturating_mul(5).max(50);
        let mut scored = scan_top_k(matrix, &query_f32, k_fetch);

        // Stage 2: the matrix already holds the full-precision (`fp16[768]`) vectors, so the
        // Matryoshka refinement happens in memory instead of point-looking-up `vec_full_blobs`.
        if q.space != Space::Face && matrix.dim > q.dim && !scored.is_empty() {
            let query_unit: Vec<f32> = match full_query_f32 {
                Some(full) if !full.is_empty() => truncate_and_l2_normalize(full, full.len())?,
                _ => truncate_and_l2_normalize(&query_f32, query_f32.len())?,
            };
            for (row, score) in &mut scored {
                if let Some(cos) = matrix.cosine_with(*row, &query_unit) {
                    *score = cos;
                }
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        scored.truncate(q.k);
        Ok(scored
            .into_iter()
            .map(|(row, cos)| Neighbor {
                vec_rowid: matrix.row_ids[row],
                distance: (1.0 - cos).clamp(0.0, 2.0),
            })
            .collect())
    }

    /// Inserts quantized/search vectors together with optional full-precision `768d` `f32` vectors
    /// (stored as `fp16` in `vec_full_blobs`) in a single atomic SQLite transaction.
    ///
    /// Rows are tagged with the published generation (or generation 1 on a pre-schema-9 database),
    /// so incremental ingest stays visible to search.
    pub fn upsert_with_full_blobs(
        &self,
        items: &[(&VectorItem, Option<&[f32]>)],
    ) -> Result<Vec<i64>, UvError> {
        self.upsert_in_generation(None, items)
    }

    /// Inserts vectors tagged with `generation`; `None` resolves the published generation (or
    /// generation 1 on a legacy database). Builder code passes the id of its `building` generation.
    pub(crate) fn upsert_in_generation(
        &self,
        generation: Option<i64>,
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

        let has_generations = IndexGenerationRepo::generation_schema_present(&guard)?;
        let (generation, published_write) = match (generation, has_generations) {
            (Some(_), false) => {
                return Err(UvError::Database(
                    "cannot write an index generation on a database without migration 0009"
                        .to_owned(),
                ));
            }
            (Some(generation), true) => {
                IndexGenerationRepo::ensure_building(&guard, generation)?;
                (Some(generation), false)
            }
            (None, true) => (
                Some(IndexGenerationRepo::current_write_generation(&guard)?),
                true,
            ),
            (None, false) => (None, true),
        };

        let tx = guard.transaction().map_db()?;
        let now = now_unix_ms();
        let mut rowids = Vec::with_capacity(items.len());

        for (item, full_opt) in items {
            let table = vec_table(item.space);
            let insert_vec_sql = format!("INSERT INTO {table} (embedding) VALUES (?1)");
            tx.execute(&insert_vec_sql, params![item.data]).map_db()?;
            let vec_rowid = tx.last_insert_rowid();

            if let Some(generation) = generation {
                tx.execute(
                    "
                    INSERT INTO vec_map (
                      space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms, model_id, dim, created_at, generation
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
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
                        generation,
                    ],
                )
                .map_db()?;
            } else {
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
            }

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
        drop(guard);

        // Building-generation rows are not part of any resident matrix, so only writes into the
        // published generation invalidate the cache.
        if published_write {
            for space in [Space::Visual, Space::Audio, Space::Text, Space::Face] {
                if items.iter().any(|(item, _)| item.space == space) {
                    self.invalidate_matrix(space)?;
                }
            }
        }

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

        // Fast path: a resident matrix of the same space/model answers an unfiltered query
        // without decoding a single `BLOB`. Filters stay on the SQL row scan (pushdown).
        if let Some(matrix) = self.matrix_for_query(q) {
            return self.knn_from_matrix(&matrix, q, full_query_f32);
        }

        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;

        let generation = IndexGenerationRepo::published_generation_if_supported(&guard)?;
        let candidates = load_filtered_candidates(&guard, q, generation)?;
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let k_fetch = q.k.saturating_mul(5).max(50);

        // Stage 1: cosine over `vec_<space>.embedding`, decoded by byte length (F2.15).
        //
        // The same column holds different dtypes in the wild: `i8[dim]` quantized search
        // vectors (what `embed_query` produces), legacy `f16[dim]` rows, and `f32[dim]` rows
        // written by the app (`vec_visual.embedding` is `f32[768]`). Comparing every stored
        // layout against `i8` used to drop the `f32` rows entirely, so the fallback returned
        // no candidates. Both sides are now decoded to `f32` by size.
        //
        // Rows are decoded at their **own** `vec_map.dim`, then truncated to the query's
        // `q.dim` (Matryoshka), mirroring `scan_top_k`/`VectorMatrix::cosine_with`: a `256d`
        // query scores the first `256` components of a `768d` row. Rows smaller than the
        // query were already excluded by `load_filtered_candidates`.
        let q_f32 = decode_query_f32(q)?;
        // `Some` only when the query itself is `i8[dim]`: i8-vs-i8 rows of the same dimension
        // then keep the integer dot product (mathematically identical cosine, no per-row `f32`
        // conversion).
        let q_i8 = (q.vector.len() == q.dim).then(|| bytes_to_i8_vec(q.vector));

        let mut stage1: Vec<Neighbor> = candidates
            .iter()
            .filter_map(|(rowid, row_dim, blob)| {
                if *row_dim < q.dim {
                    return None;
                }
                let cos = if *row_dim == q.dim
                    && let Some(q_i8) = &q_i8
                    && blob.len() == q.dim
                {
                    cosine_similarity_i8(q_i8, &bytes_to_i8_vec(blob))
                } else {
                    let mut cand_f32 = decode_vector_blob(blob, *row_dim)?;
                    cand_f32.truncate(q.dim);
                    cosine_similarity_f32(&q_f32, &cand_f32).ok()?
                };
                Some(Neighbor {
                    vec_rowid: *rowid,
                    distance: (1.0 - cos).clamp(0.0, 2.0),
                })
            })
            .collect();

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
                // Comparison window: the caller's full query when there is one (`768d`), else
                // the search query's own `q.dim`. The `fp16[768]` candidate is truncated to that
                // window and re-normalized — the same Matryoshka truncation `scan_top_k` does on
                // a resident matrix. With `dim == q.dim` this is the previous full-vector cosine.
                let query_dim = match full_query_f32 {
                    Some(full_q) if !full_q.is_empty() => full_q.len(),
                    _ => q.dim,
                };
                let query_f32_unit: Vec<f32> = match full_query_f32 {
                    Some(full_q) if !full_q.is_empty() => {
                        truncate_and_l2_normalize(full_q, query_dim)?
                    }
                    _ => truncate_and_l2_normalize(&q_f32, query_dim)?,
                };

                for neighbor in &mut stage1 {
                    if let Some(blob_f16) = full_blobs.get(&neighbor.vec_rowid) {
                        let cand_full = decode_f16_bytes(blob_f16);
                        let compare_dim = query_dim.min(cand_full.len());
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
        drop(guard);
        self.clear_matrix_cache()?;
        Ok(())
    }

    fn delete_space(&self, space: Space, model: ModelId) -> Result<(), UvError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        SearchRepo::delete_vectors_for_space(&guard, space, model.as_str())?;
        drop(guard);
        self.invalidate_matrix(space)?;
        Ok(())
    }

    fn stats(&self) -> Result<IndexStats, UvError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;

        let generation = IndexGenerationRepo::published_generation_if_supported(&guard)?;
        let count_space = |space: Space| -> Result<i64, UvError> {
            let table = vec_table(space);
            match generation {
                Some(generation) => guard
                    .query_row(
                        &format!(
                            "SELECT COUNT(*) FROM {table} v
                             JOIN vec_map m ON m.space = ?1 AND m.vec_rowid = v.rowid
                             WHERE m.generation = ?2"
                        ),
                        params![space.as_str(), generation],
                        |r| r.get(0),
                    )
                    .map_db(),
                None => guard
                    .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
                    .map_db(),
            }
        };

        let visual_count = count_space(Space::Visual)?;
        let audio_count = count_space(Space::Audio)?;
        let text_count = count_space(Space::Text)?;
        let face_count = count_space(Space::Face)?;

        let vec_bytes: i64 = match generation {
            Some(generation) => guard
                .query_row(
                    "
                    SELECT
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_visual v
                                JOIN vec_map m ON m.space = 'visual' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1), 0) +
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_audio v
                                JOIN vec_map m ON m.space = 'audio' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1), 0) +
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_text v
                                JOIN vec_map m ON m.space = 'text' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1), 0) +
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_face v
                                JOIN vec_map m ON m.space = 'face' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1), 0) +
                      COALESCE((SELECT SUM(LENGTH(f.embedding_f16)) FROM vec_full_blobs f
                                JOIN vec_map m ON m.space = f.space AND m.vec_rowid = f.vec_rowid
                                WHERE m.generation = ?1), 0)
                    ",
                    params![generation],
                    |r| r.get(0),
                )
                .map_db()?,
            None => guard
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
                .map_db()?,
        };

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

/// One `vec_map` row plus its raw `vec_full_blobs` payload, as read by `load_matrix_from_db`.
struct StoredMatrixRow {
    vec_rowid: i64,
    asset_id: i64,
    dim: i64,
    embedding: Vec<u8>,
    full_blob: Option<Vec<u8>>,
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

/// Decodes one stored embedding `BLOB` into `f32`, inferring the dtype from its byte length.
///
/// `vec_<space>.embedding` holds more than one layout in the wild:
///
/// - `dim` bytes: quantized `i8[dim]` (the `embed_query` search vectors);
/// - `dim * 2` bytes: little-endian `f16[dim]` (legacy rows);
/// - `dim * 4` bytes: little-endian `f32[dim]` (what the app writes, e.g. `vec_visual.embedding`
///   as `f32[768]`, and every `vec_face` row).
///
/// Returns `None` for a row whose byte length does not match any layout at `dim`: the row is
/// simply incompatible with this query and must be skipped, never treated as an error.
fn decode_vector_blob(blob: &[u8], dim: usize) -> Option<Vec<f32>> {
    if dim == 0 {
        return None;
    }
    if dim.checked_mul(4) == Some(blob.len()) {
        bytes_to_f32_vec(blob).ok()
    } else if dim.checked_mul(2) == Some(blob.len()) {
        Some(decode_f16_bytes(blob))
    } else if blob.len() == dim {
        Some(bytes_to_i8_vec(blob).into_iter().map(f32::from).collect())
    } else {
        None
    }
}

/// Decodes a kNN query payload to `f32` by byte length (see [`decode_vector_blob`]).
///
/// The logical dimension is always `q.dim`; only the storage layout varies (`i8`, `f16` or
/// `f32`). This keeps `embed_query`'s `i8` payload and the face path's `f32` payload on the
/// same comparison plane.
fn decode_query_f32(q: &KnnQuery<'_>) -> Result<Vec<f32>, UvError> {
    decode_vector_blob(q.vector, q.dim).ok_or_else(|| {
        UvError::InvalidInput(format!(
            "knn query vector byte len {} does not match an i8/f16/f32 layout for {:?} dim {}",
            q.vector.len(),
            q.space,
            q.dim
        ))
    })
}

fn validate_knn_query(q: &KnnQuery<'_>) -> Result<(), UvError> {
    if q.dim == 0 {
        return Err(UvError::InvalidInput(
            "knn query dim must be greater than zero".to_owned(),
        ));
    }
    // Accept any of the stored layouts (`i8`, `f16`, `f32`); `decode_query_f32` picks one.
    let len = q.vector.len();
    let known_layout =
        len == q.dim || q.dim.checked_mul(2) == Some(len) || q.dim.checked_mul(4) == Some(len);
    if !known_layout {
        return Err(UvError::InvalidInput(format!(
            "knn query vector byte len {} does not match an i8/f16/f32 layout for {:?} dim {}",
            len, q.space, q.dim
        )));
    }
    Ok(())
}

/// Loads the `(vec_rowid, row_dim, embedding)` candidates of `q`'s space/model that the SQL
/// fallback must score.
///
/// The dimension predicate is `m.dim >= q.dim`, not equality: Matryoshka lets a `256d` query
/// score a `768d` row on its first components, and the app writes `vec_visual.embedding` as
/// `f32[768]` while `embed_query` produces `i8[256]`. Rows smaller than the query are excluded
/// here; rows larger are truncated by the caller ([`SqliteVecIndex::knn_with_full_query`]).
fn load_filtered_candidates(
    conn: &Connection,
    q: &KnnQuery<'_>,
    generation: Option<i64>,
) -> Result<Vec<(i64, usize, Vec<u8>)>, UvError> {
    let table = vec_table(q.space);
    let mut args: Vec<Value> = vec![
        Value::Text(q.space.as_str().to_owned()),
        Value::Text(q.model.as_str().to_owned()),
        Value::Integer(q.dim as i64),
    ];

    let mut clauses = vec![
        "m.space = ?1".to_owned(),
        "m.model_id = ?2".to_owned(),
        "m.dim >= ?3".to_owned(),
    ];

    if let Some(generation) = generation {
        args.push(Value::Integer(generation));
        clauses.push(format!("m.generation = ?{}", args.len()));
    }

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
        SELECT m.vec_rowid, m.dim, v.embedding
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
            let dim: i64 = r.get(1)?;
            Ok((
                r.get(0)?,
                usize::try_from(dim.max(0)).unwrap_or(usize::MAX),
                r.get(2)?,
            ))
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
