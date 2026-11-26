use crate::ann::{AnnState, library_root_for};
use crate::f16::{decode_f16_bytes, encode_f16_slice};
use crate::matrix::{
    DEFAULT_MATRIX_BUDGET_BYTES, MatrixCache, MatrixCacheStats, VectorMatrix, decode_row_into,
    scan_top_k,
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params, types::Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use uv_core::{
    AssetId, IndexStats, KnnQuery, ModelId, Neighbor, Space, UvError, VectorIndex, VectorItem,
    bytes_to_i8_vec, cosine_similarity_f32, truncate_and_l2_normalize,
};
use uv_db::{
    IndexGenerationRepo, NewVectorEntry, ReadPool, ReadPoolConfig, SearchRepo, SpaceJournalRepo,
    SqliteResultExt, VectorTombstoneFilter, now_unix_ms, open_in_memory, open_rw,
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
/// # Intentional deletions (UV2-104 P0)
///
/// `delete_asset` and `delete_space` journal exact tombstones and remove all payload/map rows in
/// one transaction. Matrix, row-scan, stats, catalog, and duplicate reads exclude tombstoned
/// versions; generation replay preserves the source creation time and skips those versions too.
/// New writes advance `created_at` to a per-identity logical version past the latest tombstone, so
/// a delete/reinsert in one millisecond remains visible. Journal watermark changes invalidate
/// matrices held by other connections.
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
///
/// # Concurrent readers (UV2-36b)
///
/// A file-backed index also owns a small read-only [`ReadPool`] ([`ReadPoolConfig::default`]: 4
/// connections, 5 s checkout timeout). Pure reads (matrix load, kNN candidate/full-blob load) go
/// through [`SqliteVecIndex::with_read_conn`], so a search never queues behind another reader on
/// the single writer connection. Writes, generation/journal snapshots and `stats` keep using the
/// original `conn`; the matrix load still resolves rows and both invalidation stamps from one
/// SQLite read transaction, so a pooled reader cannot mix snapshots. `new`, `in_memory` and any
/// caller-owned `Connection` keep `read_pool == None` and fall back to the mutexed connection.
pub struct SqliteVecIndex {
    conn: Arc<Mutex<Connection>>,
    /// Pool of reusable read-only connections; `None` for `:memory:`/caller-owned connections,
    /// where a separate reader could not see the same database.
    read_pool: Option<Arc<ReadPool>>,
    matrices: Mutex<MatrixCache>,
    /// Published generation and journal watermark of the resident matrices (`None` = legacy/no
    /// journal entries). Both stamps are captured together so cache validation cannot mix them.
    matrix_snapshot: Mutex<MatrixSnapshot>,
    /// Opt-in ANN state: library root, publication cache and fallback counters.
    pub(crate) ann: AnnState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MatrixSnapshot {
    generation: Option<i64>,
    journal_id: Option<i64>,
}

struct MatrixLoad {
    matrix: VectorMatrix,
    snapshot: MatrixSnapshot,
}

/// Rows plus invalidation stamps read from one SQLite snapshot by [`read_matrix_rows`].
struct MatrixRows {
    snapshot: MatrixSnapshot,
    target: Option<(String, usize)>,
    rows: Vec<StoredMatrixRow>,
}

/// Reads the dominant `(model_id, dim)` pair of `space` and its rows inside a single read
/// transaction, together with the generation and journal stamps.
///
/// The transaction is never held across the decode loop: [`SqliteVecIndex::load_matrix_from_db`]
/// drops the connection as soon as this returns.
fn read_matrix_rows(conn: &Connection, space: Space) -> Result<MatrixRows, UvError> {
    let table = vec_table(space);
    let tx = conn.unchecked_transaction().map_db()?;

    // Resolve the rows and both invalidation stamps from the same SQLite snapshot. The generation
    // pointer alone is insufficient: a delete can change the journal watermark without publishing
    // a new generation.
    let snapshot = matrix_snapshot(&tx)?;
    let generation = snapshot.generation;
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
    if let Some(predicate) = tombstone_predicate(&tx, "m")? {
        target_sql.push_str(&format!(" AND {predicate}"));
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
        return Ok(MatrixRows {
            snapshot,
            target: None,
            rows: Vec::new(),
        });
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
        if let Some(predicate) = tombstone_predicate(&tx, "m")? {
            sql.push_str(&format!(" AND {predicate}"));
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

    Ok(MatrixRows {
        snapshot,
        target: Some((model_id, dim)),
        rows,
    })
}

impl SqliteVecIndex {
    pub fn new(conn: Connection) -> Self {
        Self::with_matrix_budget(conn, DEFAULT_MATRIX_BUDGET_BYTES)
    }

    /// Builds an index whose resident-matrix cache is capped at `budget_bytes`.
    pub fn with_matrix_budget(conn: Connection, budget_bytes: usize) -> Self {
        let ann = AnnState::new(library_root_for(&conn));
        Self {
            conn: Arc::new(Mutex::new(conn)),
            read_pool: None,
            matrices: Mutex::new(MatrixCache::new(budget_bytes)),
            matrix_snapshot: Mutex::new(MatrixSnapshot {
                generation: None,
                journal_id: None,
            }),
            ann,
        }
    }

    /// Opens a file-backed index together with its read-only pool ([`ReadPoolConfig::default`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, UvError> {
        Self::open_with_read_pool(path, ReadPoolConfig::default())
    }

    /// Opens a file-backed index whose read-only pool uses `pool_config`.
    ///
    /// The pool is opened after `open_rw`, so the schema exists (migrations ran) and WAL is active
    /// before the first reader connects. Use [`SqliteVecIndex::in_memory`] (or
    /// [`SqliteVecIndex::new`] on a caller-owned connection) for databases a pool cannot share.
    pub fn open_with_read_pool(
        path: impl AsRef<Path>,
        pool_config: ReadPoolConfig,
    ) -> Result<Self, UvError> {
        let path = path.as_ref();
        let conn = open_rw(path)?;
        let read_pool = Arc::new(ReadPool::open(path, pool_config)?);
        let mut index = Self::new(conn);
        index.read_pool = Some(read_pool);
        Ok(index)
    }

    pub fn in_memory() -> Result<Self, UvError> {
        let conn = open_in_memory()?;
        Ok(Self::new(conn))
    }

    /// Provides scoped access to the underlying `rusqlite::Connection` for integration with `uv-db`.
    ///
    /// This is the write/single-connection path: it serializes every caller on the index mutex.
    /// Prefer [`SqliteVecIndex::with_read_conn`] for pure reads.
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

    /// Runs a pure read on a pooled read-only connection when the index owns one.
    ///
    /// File-backed indexes ([`SqliteVecIndex::open`]) check out a connection from their
    /// [`ReadPool`], so concurrent searches do not serialize on the writer connection. Indexes built
    /// from `:memory:` or a caller-owned `Connection` have no pool and fall back to
    /// [`SqliteVecIndex::with_conn`]. Pool exhaustion is reported as `UvError::Database` after the
    /// pool's checkout timeout, never as a panic.
    pub fn with_read_conn<R>(
        &self,
        f: impl FnOnce(&Connection) -> Result<R, UvError>,
    ) -> Result<R, UvError> {
        match &self.read_pool {
            Some(pool) => pool.with_conn(f),
            None => self.with_conn(f),
        }
    }

    /// Read-only pool, when this index was opened from a database file.
    pub fn read_pool(&self) -> Option<&Arc<ReadPool>> {
        self.read_pool.as_ref()
    }

    fn matrices(&self) -> Result<std::sync::MutexGuard<'_, MatrixCache>, UvError> {
        self.matrices
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex matrix cache mutex poisoned".to_owned()))
    }

    fn matrix_snapshot_guard(&self) -> Result<std::sync::MutexGuard<'_, MatrixSnapshot>, UvError> {
        self.matrix_snapshot
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex snapshot mutex poisoned".to_owned()))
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
    /// The rows, published generation, and journal watermark are read in one SQLite snapshot.
    /// The connection mutex is released before the matrix is built. A cold load is inserted only
    /// if that snapshot still matches the cache stamp; otherwise it is retried, so a concurrent
    /// publish/delete cannot be overwritten by a late load from another connection.
    ///
    /// A cached matrix is returned after checking both stamps in one tiny read transaction; the
    /// matrix itself is not reloaded while they are unchanged. Budget and eviction follow
    /// [`crate::matrix`] (LRU, [`DEFAULT_MATRIX_BUDGET_BYTES`] by default).
    pub fn load_matrix(&self, space: Space) -> Result<Arc<VectorMatrix>, UvError> {
        // Take the cache stamp before reading SQLite so another loader cannot publish a newer
        // stamp between this validation and the cache lookup.
        let mut snapshot = self.matrix_snapshot_guard()?;
        let current = self.current_matrix_snapshot()?;
        let mut cache = self.matrices()?;
        if *snapshot != current {
            cache.clear();
            *snapshot = current;
        }
        if let Some(cached) = cache.get(space) {
            return Ok(cached);
        }
        drop(cache);
        drop(snapshot);

        let loaded = self.load_matrix_from_db(space)?;
        self.finish_matrix_load(space, loaded)
    }

    /// Inserts a decoded matrix only while its snapshot is still current. A newer resident
    /// matrix is retained; otherwise the stale load is discarded and retried.
    fn finish_matrix_load(
        &self,
        space: Space,
        mut loaded: MatrixLoad,
    ) -> Result<Arc<VectorMatrix>, UvError> {
        loop {
            let matrix = Arc::new(loaded.matrix);
            let mut snapshot = self.matrix_snapshot_guard()?;
            let current = self.current_matrix_snapshot()?;
            let mut cache = self.matrices()?;
            if *snapshot != current {
                cache.clear();
                *snapshot = current;
            }
            if loaded.snapshot == current {
                if let Some(cached) = cache.get(space) {
                    return Ok(cached);
                }
                cache.insert(Arc::clone(&matrix));
                return Ok(matrix);
            }
            if let Some(cached) = cache.get(space) {
                return Ok(cached);
            }
            drop(cache);
            drop(snapshot);
            loaded = self.load_matrix_from_db(space)?;
        }
    }

    fn current_matrix_snapshot(&self) -> Result<MatrixSnapshot, UvError> {
        self.with_read_conn(|conn| {
            let tx = conn.unchecked_transaction().map_db()?;
            let snapshot = matrix_snapshot(&tx)?;
            tx.commit().map_db()?;
            Ok(snapshot)
        })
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
    ///
    /// The SQL runs on a pooled read-only connection (UV2-36b) and is released before the decode
    /// loop. Rows and both invalidation stamps still come from one read transaction, so the
    /// snapshot/read race protection of [`SqliteVecIndex::finish_matrix_load`] is unchanged.
    fn load_matrix_from_db(&self, space: Space) -> Result<MatrixLoad, UvError> {
        let MatrixRows {
            snapshot,
            target,
            rows,
        } = self.with_read_conn(|conn| read_matrix_rows(conn, space))?;

        let Some((model_id, dim)) = target else {
            return Ok(MatrixLoad {
                matrix: VectorMatrix::empty(space),
                snapshot,
            });
        };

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
        Ok(MatrixLoad { matrix, snapshot })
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
        let mut snapshot = self.matrix_snapshot_guard().ok()?;
        let current = self.current_matrix_snapshot().ok()?;
        let mut cache = self.matrices().ok()?;
        if *snapshot != current {
            cache.clear();
            *snapshot = current;
        }
        cache.get_compatible(q.space, q.model.as_str(), q.dim)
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
        self.upsert_with_full_blobs_in_generation(None, items)
    }

    /// Inserts vectors into an explicit generation, optionally with full-precision blobs.
    ///
    /// `None` preserves [`SqliteVecIndex::upsert_with_full_blobs`]: rows go to the currently
    /// published generation (generation 1 on a legacy database). `Some(id)` requires an existing
    /// `building` generation and leaves the resident search matrices untouched.
    pub fn upsert_with_full_blobs_in_generation(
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

        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;

        // Resolve and validate the target only after acquiring SQLite's write lock. A deferred
        // transaction would allow a concurrent publish/abandon between validation and insert.
        let tx = rusqlite::Transaction::new_unchecked(&guard, TransactionBehavior::Immediate)
            .map_db()?;
        let has_generations = IndexGenerationRepo::generation_schema_present(&tx)?;
        let (generation, published_write) = match (generation, has_generations) {
            (Some(_), false) => {
                return Err(UvError::Database(
                    "cannot write an index generation on a database without migration 0009"
                        .to_owned(),
                ));
            }
            (Some(generation), true) => {
                IndexGenerationRepo::ensure_building(&tx, generation)?;
                (Some(generation), false)
            }
            (None, true) => (
                Some(IndexGenerationRepo::current_write_generation(&tx)?),
                true,
            ),
            (None, false) => (None, true),
        };

        let mut rowids = Vec::with_capacity(items.len());

        for (item, full_opt) in items {
            let dim = i32::try_from(item.dim).map_err(|_| {
                UvError::InvalidInput("vector dim exceeds the database i32 range".to_owned())
            })?;
            let entry = NewVectorEntry {
                space: item.space,
                embedding: item.data.clone(),
                ref_kind: item.ref_kind,
                ref_id: item.ref_id,
                asset_id: item.asset,
                scene_id: item.scene,
                frame_id: item.frame,
                ts_ms: item.ts_ms,
                model_id: item.model.as_str().to_owned(),
                dim,
                created_at: now_unix_ms(),
                full_blob_f16: full_opt.map(encode_f16_slice),
            };
            // The repository owns the shared monotonic-version semantics used by direct catalog
            // writes too. This immediate transaction protects its generation validation/insert.
            let vec_rowid = SearchRepo::insert_vector_in_generation(&tx, &entry, generation)?;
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

            // Keep the published ANN generation current by delta. `sync_ann_after_commit` is
            // best-effort: the SQLite commit above already succeeded, and a sync failure marks
            // the namespace untrusted so queries fall back to the exact path instead of serving
            // stale vectors.
            let mut targets: Vec<(Space, ModelId)> = Vec::new();
            for (item, _) in items {
                let target = (item.space, item.model);
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
            for (space, model) in targets {
                self.sync_ann_after_commit(space, model);
            }
        }

        Ok(rowids)
    }

    /// Generation-targeted wrapper without full-precision blobs.
    ///
    /// `None` has the same semantics as [`SqliteVecIndex::upsert`]; `Some(id)` writes only to an
    /// existing `building` generation.
    pub fn upsert_in_generation(
        &self,
        generation: Option<i64>,
        items: &[VectorItem],
    ) -> Result<(), UvError> {
        let paired: Vec<(&VectorItem, Option<&[f32]>)> =
            items.iter().map(|item| (item, None)).collect();
        self.upsert_with_full_blobs_in_generation(generation, &paired)?;
        Ok(())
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

        // Opt-in ANN first step. `None` means the published namespace could not answer
        // safely; the exact matrix/row-scan path below is unchanged and the reason is
        // recorded in `ann_query_stats`.
        if self.ann_enabled()
            && let Some(hits) = self.try_ann_knn(q, full_query_f32)?
        {
            return Ok(hits);
        }

        // Fast path: a resident matrix of the same space/model answers an unfiltered query
        // without decoding a single `BLOB`. Filters stay on the SQL row scan (pushdown).
        if let Some(matrix) = self.matrix_for_query(q) {
            return self.knn_from_matrix(&matrix, q, full_query_f32);
        }

        // Pure read path (UV2-36b): the generation, candidates and Stage-2 blobs are read from
        // pooled read-only connections, so the scoring never holds the index's writer connection.
        let candidates = self.with_read_conn(|conn| {
            let generation = IndexGenerationRepo::published_generation_if_supported(conn)?;
            load_filtered_candidates(conn, q, generation)
        })?;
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
            let full_blobs =
                self.with_read_conn(|conn| load_full_blobs_for_candidates(conn, q.space, &stage1))?;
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
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        // Capture the namespaces before their rows disappear; the ANN sync has only the
        // persisted model string to map back to a `ModelId`.
        let targets = {
            let mut stmt = guard
                .prepare("SELECT DISTINCT space, model_id FROM vec_map WHERE asset_id = ?1")
                .map_db()?;
            stmt.query_map(params![asset], |row| {
                Ok((
                    parse_space_str(&row.get::<_, String>(0)?),
                    row.get::<_, String>(1)?,
                ))
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?
        };
        let tx = rusqlite::Transaction::new_unchecked(&guard, TransactionBehavior::Immediate)
            .map_db()?;
        let filter = VectorTombstoneFilter::asset(asset);
        let deleted_at =
            vector_deletion_timestamp(&tx, "asset_id = ?1", vec![Value::Integer(asset)])?;
        SpaceJournalRepo::delete_vectors(&tx, &filter, deleted_at)?;
        tx.commit().map_db()?;
        drop(guard);
        self.clear_matrix_cache()?;
        self.sync_ann_targets_after_commit(&targets);
        Ok(())
    }

    fn delete_space(&self, space: Space, model: ModelId) -> Result<(), UvError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| UvError::Database("SqliteVecIndex mutex poisoned".to_owned()))?;
        let tx = rusqlite::Transaction::new_unchecked(&guard, TransactionBehavior::Immediate)
            .map_db()?;
        let filter = VectorTombstoneFilter::space_model(space, model.as_str());
        let deleted_at = vector_deletion_timestamp(
            &tx,
            "space = ?1 AND model_id = ?2",
            vec![
                Value::Text(space.as_str().to_owned()),
                Value::Text(model.as_str().to_owned()),
            ],
        )?;
        SpaceJournalRepo::delete_vectors(&tx, &filter, deleted_at)?;
        tx.commit().map_db()?;
        drop(guard);
        self.invalidate_matrix(space)?;
        self.sync_ann_after_commit(space, model);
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
                Some(generation) => {
                    let live = tombstone_predicate(&guard, "m")?
                        .map(|predicate| format!(" AND {predicate}"))
                        .unwrap_or_default();
                    guard
                        .query_row(
                            &format!(
                                "SELECT COUNT(*) FROM {table} v
                                 JOIN vec_map m ON m.space = ?1 AND m.vec_rowid = v.rowid
                                 WHERE m.generation = ?2{live}"
                            ),
                            params![space.as_str(), generation],
                            |r| r.get(0),
                        )
                        .map_db()
                }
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
            Some(generation) => {
                let live = tombstone_predicate(&guard, "m")?
                    .map(|predicate| format!(" AND {predicate}"))
                    .unwrap_or_default();
                guard
                    .query_row(
                        &format!(
                            "
                    SELECT
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_visual v
                                JOIN vec_map m ON m.space = 'visual' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1{live}), 0) +
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_audio v
                                JOIN vec_map m ON m.space = 'audio' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1{live}), 0) +
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_text v
                                JOIN vec_map m ON m.space = 'text' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1{live}), 0) +
                      COALESCE((SELECT SUM(LENGTH(v.embedding)) FROM vec_face v
                                JOIN vec_map m ON m.space = 'face' AND m.vec_rowid = v.rowid
                                WHERE m.generation = ?1{live}), 0) +
                      COALESCE((SELECT SUM(LENGTH(f.embedding_f16)) FROM vec_full_blobs f
                                JOIN vec_map m ON m.space = f.space AND m.vec_rowid = f.vec_rowid
                                WHERE m.generation = ?1{live}), 0)
                    "
                        ),
                        params![generation],
                        |r| r.get(0),
                    )
                    .map_db()?
            }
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

pub(crate) fn vec_table(space: Space) -> &'static str {
    match space {
        Space::Visual => "vec_visual",
        Space::Audio => "vec_audio",
        Space::Text => "vec_text",
        Space::Face => "vec_face",
    }
}

fn parse_space_str(value: &str) -> Space {
    match value {
        "audio" => Space::Audio,
        "text" => Space::Text,
        "face" => Space::Face,
        _ => Space::Visual,
    }
}

/// Reads both matrix invalidation stamps from one caller-owned SQLite snapshot.
fn matrix_snapshot(conn: &Connection) -> Result<MatrixSnapshot, UvError> {
    Ok(MatrixSnapshot {
        generation: IndexGenerationRepo::published_generation_if_supported(conn)?,
        journal_id: SpaceJournalRepo::latest_id_if_supported(conn)?,
    })
}

/// SQL predicate shared by matrix and row-scan reads. `alias` is an internal SQL table alias.
pub(crate) fn tombstone_predicate(
    conn: &Connection,
    alias: &str,
) -> Result<Option<String>, UvError> {
    if !SpaceJournalRepo::journal_schema_present(conn)? {
        return Ok(None);
    }
    Ok(Some(format!(
        "NOT EXISTS (
           SELECT 1 FROM space_journal j
           WHERE j.operation = 'delete'
             AND j.space = {alias}.space AND j.model_id = {alias}.model_id
             AND j.asset_id = {alias}.asset_id AND j.ref_kind = {alias}.ref_kind
             AND j.ref_id IS {alias}.ref_id AND j.scene_id IS {alias}.scene_id
             AND j.frame_id IS {alias}.frame_id AND j.ts_ms IS {alias}.ts_ms
             AND j.deleted_at_ms >= {alias}.created_at
         )"
    )))
}

/// One `vec_map` row plus its raw `vec_full_blobs` payload, as read by `load_matrix_from_db`.
struct StoredMatrixRow {
    vec_rowid: i64,
    asset_id: i64,
    dim: i64,
    embedding: Vec<u8>,
    full_blob: Option<Vec<u8>>,
}

/// Captures a deletion time after the write lock is held and raises it to the newest creation in
/// the deletion scope when logical versions have advanced beyond the wall clock.
fn vector_deletion_timestamp(
    conn: &Connection,
    scope: &str,
    args: Vec<Value>,
) -> Result<i64, UvError> {
    let latest_created: Option<i64> = conn
        .query_row(
            &format!("SELECT MAX(created_at) FROM vec_map WHERE {scope}"),
            rusqlite::params_from_iter(args),
            |row| row.get(0),
        )
        .map_db()?;
    let now = now_unix_ms();
    Ok(latest_created.map_or(now, |created| now.max(created)))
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
pub(crate) fn decode_query_f32(q: &KnnQuery<'_>) -> Result<Vec<f32>, UvError> {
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
    if let Some(predicate) = tombstone_predicate(conn, "m")? {
        clauses.push(predicate);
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

pub(crate) fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>, UvError> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};
    use uv_core::{RefKind, i8_slice_to_bytes, model_ids};

    struct TempDb(PathBuf);

    impl TempDb {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!("uv_matrix_race_{name}_{nanos}"));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir.join("library.db"))
        }
    }

    impl Drop for TempDb {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0.parent().unwrap());
        }
    }

    #[test]
    fn stale_matrix_load_cannot_overwrite_a_newer_journal_snapshot() {
        let tmp = TempDb::new("journal");
        let writer = SqliteVecIndex::open(&tmp.0).unwrap();
        writer
            .with_conn(|conn| {
                conn.execute(
                    "INSERT INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
                    [],
                )
                .map_db()?;
                conn.execute(
                    "INSERT INTO assets
                       (id, volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
                        created_at, updated_at)
                     VALUES (1, 'v1', 'a.jpg', 'a.jpg', 'photo', 1, 1, 'ready', 1, 1)",
                    [],
                )
                .map_db()?;
                Ok(())
            })
            .unwrap();
        writer
            .upsert(&[VectorItem {
                space: Space::Visual,
                model: model_ids::EMBED_GEMMA2_VISION,
                dim: 4,
                data: i8_slice_to_bytes(&[127, 0, 0, 0]),
                ref_kind: RefKind::Photo,
                ref_id: Some(1),
                asset: 1,
                scene: None,
                frame: None,
                ts_ms: None,
            }])
            .unwrap();

        let reader = SqliteVecIndex::new(uv_db::open_ro(&tmp.0).unwrap());
        let stale = reader.load_matrix_from_db(Space::Visual).unwrap();
        assert_eq!(stale.matrix.rows(), 1);

        // Deterministic interleaving: the decode above has snapshot A; another connection then
        // deletes and this reader caches snapshot B before snapshot A attempts insertion.
        writer.delete_asset(1).unwrap();
        let newer = reader.load_matrix(Space::Visual).unwrap();
        assert_eq!(newer.rows(), 0);
        assert_ne!(stale.snapshot, reader.current_matrix_snapshot().unwrap());

        let retained = reader.finish_matrix_load(Space::Visual, stale).unwrap();
        assert!(Arc::ptr_eq(&newer, &retained));
        assert_eq!(retained.rows(), 0);
        assert_eq!(reader.matrix_cache_stats().unwrap().loads, 1);
    }
}
