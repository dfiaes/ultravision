//! Contiguous `fp16` vector matrices, one per embedding [`Space`], loaded on demand (F2.7).
//!
//! # Why a matrix
//!
//! The row-scan path ([`crate::SqliteVecIndex::knn`]) decodes one SQLite `BLOB` per candidate
//! row and scores it in `f32`. That is fine for a few thousand vectors, but it pays a per-row
//! allocation and copy on every query. A [`VectorMatrix`] keeps the whole space as one
//! row-major `Vec<f16>`: `rows * dim` half-floats, no per-row pointer chasing, and the same
//! bytes the index already stores in `vec_full_blobs`.
//!
//! # Memory budget
//!
//! Resident matrices are capped by [`DEFAULT_MATRIX_BUDGET_BYTES`] (512 MiB) and tracked by
//! [`MatrixCache`]. Accounting is `matrix.byte_size()`:
//!
//! ```text
//! data.len() * 2                       // fp16 payload
//! + row_ids.len() * 8                  // vec_rowid per row
//! + asset_ids.len() * 8                // asset_id per row
//! + row_norms.len() * 4                // cached L2 norm per row
//! + size_of::<VectorMatrix>()          // struct + Vec headers
//! + model_id.len()                     // provenance string
//! ```
//!
//! Reference footprints for a 50k library (the F2 acceptance size):
//!
//! | space | dim | payload/row | + ids/norm | 50k rows | 200k rows (project ceiling) |
//! |---|---|---|---|---|---|
//! | visual/audio/text (`vec_full_blobs`, fp16 768d) | 768 | 1 536 B | 1 556 B | ~77 MB | ~307 MB |
//! | face (`vec_face`, f32 512d converted to fp16) | 512 | 1 024 B | 1 044 B | ~51 MB | ~205 MB |
//!
//! Visual + audio + text (3 x 78 MB with ids/norms) + face (52 MB) is ~286 MB at 50k: inside
//! the 512 MiB budget and inside the 800 MB process budget of the F2 acceptance criteria. At
//! 200k the four spaces need ~1.14 GB, so the budget evicts and only the recently used spaces
//! stay resident. Matrices that do not fit the budget at all are used for the current query
//! but never cached (they can never fit).
//!
//! # Eviction policy
//!
//! LRU (least recently used), not FIFO: every cache hit refreshes a monotonic `last_used`
//! tick, so a space that keeps serving queries is not evicted by a one-off scan of another
//! space. Eviction happens only on insert and on budget changes. The insertion itself is
//! never evicted while a smaller, staler entry could go first.
//!
//! # ANN-ready interface
//!
//! [`scan_top_k`] is a linear scan over the contiguous matrix. Replacing it with an ANN
//! structure (HNSW/IVF/PQ, F6.8) only needs to produce `(row_index, cosine)` pairs for the
//! same `VectorMatrix`: [`crate::SqliteVecIndex::knn_matrix`] and the matrix fast path of
//! `knn` keep working unchanged, and so do `row_ids`/`asset_ids` (the query result maps rows
//! back to `vec_map` metadata). The plan forbids implementing ANN before measuring brute
//! force at 50k, so this module deliberately ships the scan only.

use std::collections::HashMap;
use std::sync::Arc;

use half::f16;
use uv_core::Space;

/// Default resident-matrix budget: 512 MiB (documented in the module header).
pub const DEFAULT_MATRIX_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// A whole embedding space laid out as one contiguous row-major `fp16` matrix.
///
/// Row `i` occupies `data[i * dim..(i + 1) * dim]` and belongs to `row_ids[i]` (the
/// `vec_map.vec_rowid` key) and `asset_ids[i]`.
///
/// The matrix only ever holds the **dominant** `(model_id, element_dim)` pair of its space
/// (see [`crate::SqliteVecIndex::load_matrix`]). Vectors written under another model stay in
/// SQLite and are served by the per-row fallback, so model isolation is preserved.
#[derive(Debug)]
pub struct VectorMatrix {
    /// Embedding space this matrix belongs to.
    pub space: Space,
    /// Components per row (`0` for an empty matrix).
    pub dim: usize,
    /// Row-major `fp16` payload, `rows() * dim` elements.
    pub data: Vec<f16>,
    /// `vec_map.vec_rowid` for each row, in load order.
    pub row_ids: Vec<i64>,
    /// `vec_map.asset_id` for each row, in load order.
    pub asset_ids: Vec<i64>,
    /// Model that produced every row of this matrix.
    pub model_id: String,
    /// Precomputed L2 norm of each full row (used when the query is not truncated).
    pub row_norms: Vec<f32>,
    /// `vec_map` rows of this space that were not representable at `dim`
    /// (mixed layouts/model versions). They are visible only through the row fallback.
    pub skipped_rows: usize,
}

impl VectorMatrix {
    /// Builds a matrix, computing row norms. `data.len()` must be exactly `rows * dim`.
    pub fn new(
        space: Space,
        dim: usize,
        model_id: String,
        data: Vec<f16>,
        row_ids: Vec<i64>,
        asset_ids: Vec<i64>,
    ) -> Result<Self, uv_core::UvError> {
        let rows = row_ids.len();
        if asset_ids.len() != rows {
            return Err(uv_core::UvError::InvalidInput(format!(
                "vector matrix has {rows} row ids but {} asset ids",
                asset_ids.len()
            )));
        }
        if rows > 0 && dim == 0 {
            return Err(uv_core::UvError::InvalidInput(
                "vector matrix with rows must have dim > 0".to_owned(),
            ));
        }
        let expected = dim.checked_mul(rows).ok_or_else(|| {
            uv_core::UvError::InvalidInput("vector matrix size overflow".to_owned())
        })?;
        if data.len() != expected {
            return Err(uv_core::UvError::InvalidInput(format!(
                "vector matrix payload has {} elements, expected {expected} ({rows} rows x {dim} dims)",
                data.len()
            )));
        }

        let mut row_norms = Vec::with_capacity(rows);
        for row in 0..rows {
            row_norms.push(norm_f16(&data[row * dim..(row + 1) * dim]));
        }

        Ok(Self {
            space,
            dim,
            data,
            row_ids,
            asset_ids,
            model_id,
            row_norms,
            skipped_rows: 0,
        })
    }

    /// Builds an empty matrix (space present in `vec_map`, but no usable vector).
    pub fn empty(space: Space) -> Self {
        Self {
            space,
            dim: 0,
            data: Vec::new(),
            row_ids: Vec::new(),
            asset_ids: Vec::new(),
            model_id: String::new(),
            row_norms: Vec::new(),
            skipped_rows: 0,
        }
    }

    /// Number of rows (vectors) in the matrix.
    pub fn rows(&self) -> usize {
        self.row_ids.len()
    }

    /// Approximate heap footprint in bytes, the unit of the cache budget.
    pub fn byte_size(&self) -> usize {
        self.data.len() * std::mem::size_of::<f16>()
            + self.row_ids.len() * std::mem::size_of::<i64>()
            + self.asset_ids.len() * std::mem::size_of::<i64>()
            + self.row_norms.len() * std::mem::size_of::<f32>()
            + std::mem::size_of::<Self>()
            + self.model_id.len()
    }

    /// Row `index` as a contiguous `fp16` slice (panics when out of bounds).
    pub fn row(&self, index: usize) -> &[f16] {
        &self.data[index * self.dim..(index + 1) * self.dim]
    }

    /// Decodes row `index` into `f32` (debugging, tests, and non-hot paths).
    pub fn row_f32(&self, index: usize) -> Vec<f32> {
        self.row(index).iter().map(|v| v.to_f32()).collect()
    }

    /// Cosine similarity between row `index` and `query`, truncated to the shorter of the two.
    ///
    /// Returns `None` when either side has a (near) zero norm, so degenerate rows never
    /// outrank real hits. The cosine is computed over `min(dim, query.len())` components,
    /// which is what makes Matryoshka truncation (`256d` query against a `768d` matrix) cheap.
    pub fn cosine_with(&self, index: usize, query: &[f32]) -> Option<f32> {
        if self.dim == 0 || index >= self.rows() {
            return None;
        }
        let n = self.dim.min(query.len());
        if n == 0 {
            return None;
        }
        let slice = &self.data[index * self.dim..index * self.dim + n];
        let q = &query[..n];
        let (dot, row_norm) = if n == self.dim {
            (dot_f16(slice, q), self.row_norms[index])
        } else {
            let (dot, norm_sq) = dot_and_sq_f16(slice, q);
            (dot, norm_sq.sqrt())
        };
        cosine_ratio(dot, norm_f32(q), row_norm)
    }
}

/// Returns the top `k` rows of `matrix` by cosine similarity to `query`, best first.
///
/// Results are `(row_index, cosine)` pairs. Ties break by row index so the order is
/// deterministic, and only the best row per `asset_id` is kept (an asset can own several
/// scene/frame vectors). A `query` longer than `matrix.dim` is truncated; a shorter one is
/// compared on its first components (Matryoshka).
pub(crate) fn scan_top_k(matrix: &VectorMatrix, query: &[f32], k: usize) -> Vec<(usize, f32)> {
    if k == 0 || matrix.dim == 0 || matrix.rows() == 0 || query.is_empty() {
        return Vec::new();
    }
    let n = matrix.dim.min(query.len());
    let query: Vec<f32> = query[..n]
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let query_norm = norm_f32(&query);
    if !query_norm.is_finite() || query_norm <= 1e-12 {
        return Vec::new();
    }

    let full_rows = n == matrix.dim;
    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(matrix.rows());
    for row in 0..matrix.rows() {
        let slice = &matrix.data[row * matrix.dim..row * matrix.dim + n];
        let (dot, row_norm) = if full_rows {
            (dot_f16(slice, &query), matrix.row_norms[row])
        } else {
            let (dot, norm_sq) = dot_and_sq_f16(slice, &query);
            (dot, norm_sq.sqrt())
        };
        if let Some(cos) = cosine_ratio(dot, query_norm, row_norm) {
            scored.push((cos, row));
        }
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut seen_assets = Vec::new();
    let mut out = Vec::with_capacity(k.min(scored.len()));
    for (cos, row) in scored {
        let asset = matrix.asset_ids[row];
        if seen_assets.contains(&asset) {
            continue;
        }
        seen_assets.push(asset);
        out.push((row, cos));
        if out.len() == k {
            break;
        }
    }
    out
}

/// Decodes one `vec_map` row into `out` as `fp16`, preferring the `vec_full_blobs` payload.
///
/// Layout is inferred from the byte length, because the same column holds different dtypes
/// in the wild (`vec_face.embedding` is `f32`, legacy rows may be `i8` or `f16`):
///
/// - `full_blob` present: little-endian `fp16[dim]`;
/// - otherwise `4 * dim` bytes: little-endian `f32[dim]` (face, imported `visual_vec_f32`);
/// - otherwise `2 * dim` bytes: little-endian `fp16[dim]`;
/// - otherwise `dim` bytes: `i8[dim]` (quantized search vectors).
///
/// Returns `false` (and leaves `out` untouched) when the row does not match `dim`.
/// Non-finite values are clamped to `0.0` so a corrupted row cannot poison the matrix.
pub(crate) fn decode_row_into(
    dim: usize,
    raw: &[u8],
    full_blob: Option<&[u8]>,
    out: &mut Vec<f16>,
) -> bool {
    if dim == 0 {
        return false;
    }
    let start = out.len();

    if let Some(blob) = full_blob {
        if blob.len() != dim * 2 {
            return false;
        }
        for chunk in blob.as_chunks::<2>().0 {
            out.push(f16::from_bits(u16::from_le_bytes(*chunk)));
        }
        return true;
    }

    if raw.len() == dim * 4 {
        for chunk in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*chunk);
            out.push(f16::from_f32(if v.is_finite() { v } else { 0.0 }));
        }
        true
    } else if raw.len() == dim * 2 {
        for chunk in raw.as_chunks::<2>().0 {
            out.push(f16::from_bits(u16::from_le_bytes(*chunk)));
        }
        true
    } else if raw.len() == dim {
        for &byte in raw {
            out.push(f16::from_f32(f32::from(byte as i8)));
        }
        true
    } else {
        out.truncate(start);
        false
    }
}

/// Snapshot of the matrix cache for diagnostics and tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MatrixCacheStats {
    /// Configured budget in bytes.
    pub budget_bytes: usize,
    /// Bytes currently resident.
    pub resident_bytes: usize,
    /// Matrices built from SQLite.
    pub loads: u64,
    /// Cache hits (a load served from a resident matrix).
    pub hits: u64,
    /// Matrices evicted to stay inside the budget.
    pub evictions: u64,
    /// Matrices larger than the whole budget; they were used but not cached.
    pub oversized_loads: u64,
    /// Resident matrices, ordered by space name.
    pub entries: Vec<MatrixEntryStats>,
}

/// Per-space cache entry diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixEntryStats {
    /// `Space::as_str()` of the entry.
    pub space: &'static str,
    /// Rows in the matrix.
    pub rows: u64,
    /// Components per row.
    pub dim: u64,
    /// Accounted bytes.
    pub bytes: u64,
    /// Monotonic last-use tick (higher = more recently used).
    pub last_used: u64,
}

struct CacheEntry {
    matrix: Arc<VectorMatrix>,
    bytes: usize,
    last_used: u64,
}

/// Bounded LRU cache of resident [`VectorMatrix`]es keyed by [`Space`].
pub(crate) struct MatrixCache {
    budget_bytes: usize,
    resident_bytes: usize,
    tick: u64,
    loads: u64,
    hits: u64,
    evictions: u64,
    oversized_loads: u64,
    entries: HashMap<Space, CacheEntry>,
}

impl MatrixCache {
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            resident_bytes: 0,
            tick: 0,
            loads: 0,
            hits: 0,
            evictions: 0,
            oversized_loads: 0,
            entries: HashMap::new(),
        }
    }

    /// Returns the resident matrix and refreshes its LRU position (counts as a hit).
    pub(crate) fn get(&mut self, space: Space) -> Option<Arc<VectorMatrix>> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self.entries.get_mut(&space)?;
        entry.last_used = tick;
        self.hits += 1;
        Some(Arc::clone(&entry.matrix))
    }

    /// Returns the resident matrix only when it can answer `model_id`/`min_dim` queries.
    ///
    /// Incompatible entries are not counted as hits and do not refresh the LRU position, so a
    /// query for another model does not disturb the cache.
    pub(crate) fn get_compatible(
        &mut self,
        space: Space,
        model_id: &str,
        min_dim: usize,
    ) -> Option<Arc<VectorMatrix>> {
        let compatible = self.entries.get(&space).is_some_and(|entry| {
            entry.matrix.rows() > 0
                && entry.matrix.dim >= min_dim
                && entry.matrix.model_id == model_id
        });
        if !compatible {
            return None;
        }
        self.get(space)
    }

    /// Inserts (or replaces) a matrix, then evicts LRU entries until the budget holds.
    ///
    /// A matrix bigger than the entire budget is counted in `oversized_loads` and dropped:
    /// the caller still receives its `Arc` for the current query.
    pub(crate) fn insert(&mut self, matrix: Arc<VectorMatrix>) {
        self.loads += 1;
        let bytes = matrix.byte_size();
        if bytes > self.budget_bytes {
            self.oversized_loads += 1;
            return;
        }

        let space = matrix.space;
        if let Some(old) = self.entries.remove(&space) {
            self.resident_bytes = self.resident_bytes.saturating_sub(old.bytes);
        }
        self.tick += 1;
        self.entries.insert(
            space,
            CacheEntry {
                matrix,
                bytes,
                last_used: self.tick,
            },
        );
        self.resident_bytes += bytes;
        self.evict_to_budget(space);
    }

    /// Removes one space (used after writes) and returns whether it was resident.
    pub(crate) fn remove(&mut self, space: Space) -> bool {
        let Some(entry) = self.entries.remove(&space) else {
            return false;
        };
        self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
        true
    }

    /// Drops every resident matrix.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.resident_bytes = 0;
    }

    /// Changes the budget, evicting immediately if it shrank.
    pub(crate) fn set_budget(&mut self, budget_bytes: usize) {
        self.budget_bytes = budget_bytes;
        self.evict_until_fits(None);
    }

    pub(crate) fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub(crate) fn bytes_for(&self, space: Space) -> usize {
        self.entries.get(&space).map_or(0, |e| e.bytes)
    }

    pub(crate) fn contains(&self, space: Space) -> bool {
        self.entries.contains_key(&space)
    }

    pub(crate) fn stats(&self) -> MatrixCacheStats {
        let mut entries: Vec<MatrixEntryStats> = self
            .entries
            .values()
            .map(|entry| MatrixEntryStats {
                space: entry.matrix.space.as_str(),
                rows: entry.matrix.rows() as u64,
                dim: entry.matrix.dim as u64,
                bytes: entry.bytes as u64,
                last_used: entry.last_used,
            })
            .collect();
        entries.sort_by_key(|e| e.space);

        MatrixCacheStats {
            budget_bytes: self.budget_bytes,
            resident_bytes: self.resident_bytes,
            loads: self.loads,
            hits: self.hits,
            evictions: self.evictions,
            oversized_loads: self.oversized_loads,
            entries,
        }
    }

    fn evict_to_budget(&mut self, keep: Space) {
        self.evict_until_fits(Some(keep));
    }

    fn evict_until_fits(&mut self, keep: Option<Space>) {
        while self.resident_bytes > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(space, _)| Some(**space) != keep)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(space, _)| *space);
            let Some(victim) = victim else {
                break;
            };
            self.remove(victim);
            self.evictions += 1;
        }
    }
}

fn norm_f32(values: &[f32]) -> f32 {
    let sum_sq: f64 = values
        .iter()
        .map(|&v| {
            let v = f64::from(v);
            v * v
        })
        .sum();
    sum_sq.sqrt() as f32
}

fn norm_f16(values: &[f16]) -> f32 {
    let sum_sq: f64 = values
        .iter()
        .map(|v| {
            let v = f64::from(v.to_f32());
            v * v
        })
        .sum();
    sum_sq.sqrt() as f32
}

fn dot_f16(values: &[f16], query: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    for (value, &q) in values.iter().zip(query) {
        dot += value.to_f32() * q;
    }
    dot
}

fn dot_and_sq_f16(values: &[f16], query: &[f32]) -> (f32, f32) {
    let mut dot = 0.0_f32;
    let mut sum_sq = 0.0_f32;
    for (value, &q) in values.iter().zip(query) {
        let v = value.to_f32();
        dot += v * q;
        sum_sq += v * v;
    }
    (dot, sum_sq)
}

fn cosine_ratio(dot: f32, a_norm: f32, b_norm: f32) -> Option<f32> {
    if !a_norm.is_finite() || !b_norm.is_finite() || a_norm <= 1e-12 || b_norm <= 1e-12 {
        return None;
    }
    let cos = (f64::from(dot) / (f64::from(a_norm) * f64::from(b_norm))).clamp(-1.0, 1.0) as f32;
    cos.is_finite().then_some(cos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix_in(space: Space, rows: &[(&[f32], i64, i64)]) -> VectorMatrix {
        let dim = rows[0].0.len();
        let mut data = Vec::new();
        let mut row_ids = Vec::new();
        let mut asset_ids = Vec::new();
        for (values, row_id, asset_id) in rows {
            data.extend(values.iter().map(|&v| f16::from_f32(v)));
            row_ids.push(*row_id);
            asset_ids.push(*asset_id);
        }
        VectorMatrix::new(space, dim, "model".to_owned(), data, row_ids, asset_ids).unwrap()
    }

    fn matrix(rows: &[(&[f32], i64, i64)]) -> VectorMatrix {
        matrix_in(Space::Visual, rows)
    }

    #[test]
    fn scan_orders_by_cosine_and_breaks_ties_deterministically() {
        let m = matrix(&[
            (&[1.0, 0.0], 10, 100),
            (&[0.6, 0.8], 11, 101),
            (&[-1.0, 0.0], 12, 102),
        ]);
        let hits = scan_top_k(&m, &[1.0, 0.0], 3);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].0, 0);
        assert!((hits[0].1 - 1.0).abs() < 1e-3);
        assert_eq!(hits[1].0, 1);
        assert!((hits[1].1 - 0.6).abs() < 1e-3);
        assert_eq!(hits[2].0, 2);
        assert!((hits[2].1 + 1.0).abs() < 1e-3);
    }

    #[test]
    fn scan_truncates_matryoshka_query_and_keeps_best_row_per_asset() {
        let m = matrix(&[
            (&[1.0, 0.0, 0.0], 20, 200),
            (&[0.9, 0.9, 0.9], 21, 200),
            (&[0.0, 1.0, 0.0], 22, 201),
        ]);
        // Truncated to the first two components: row 0 = 1.0, row 1 = 0.707, row 2 = 0.0.
        let hits = scan_top_k(&m, &[1.0, 0.0], 5);
        assert_eq!(hits.len(), 2, "asset 200 must appear once");
        assert_eq!(hits[0].0, 0);
        assert_eq!(hits[1].0, 2);
    }

    #[test]
    fn scan_ignores_empty_and_zero_norm_queries() {
        let m = matrix(&[(&[1.0, 0.0], 1, 1)]);
        assert!(scan_top_k(&m, &[], 5).is_empty());
        assert!(scan_top_k(&m, &[0.0, 0.0], 5).is_empty());
        assert!(scan_top_k(&m, &[1.0, 0.0], 0).is_empty());
        assert!(scan_top_k(&VectorMatrix::empty(Space::Visual), &[1.0], 5).is_empty());
    }

    #[test]
    fn decode_detects_f16_blob_f32_f16_and_i8_layouts() {
        let mut out = Vec::new();
        assert!(decode_row_into(2, &[], Some(&[0, 0, 0, 60]), &mut out));
        assert_eq!(out.len(), 2);
        assert!((out[1].to_f32() - 1.0).abs() < 1e-3);

        out.clear();
        let mut f32_raw = Vec::new();
        f32_raw.extend_from_slice(&0.5_f32.to_le_bytes());
        f32_raw.extend_from_slice(&(-0.5_f32).to_le_bytes());
        assert!(decode_row_into(2, &f32_raw, None, &mut out));
        assert!((out[0].to_f32() - 0.5).abs() < 1e-3);

        out.clear();
        assert!(decode_row_into(2, &[0, 0, 0, 60], None, &mut out));
        assert_slice_close(&out, &[0.0, 1.0]);

        out.clear();
        assert!(decode_row_into(2, &[127_u8, 0x80], None, &mut out));
        assert_slice_close(&out, &[127.0, -128.0]);

        out.clear();
        assert!(!decode_row_into(2, &[1, 2, 3], None, &mut out));
        assert!(out.is_empty(), "failed decode must not append bytes");
        assert!(!decode_row_into(0, &[], None, &mut out));
    }

    #[test]
    fn cache_evicts_lru_and_never_keeps_oversized_matrices() {
        let a = Arc::new(matrix_in(Space::Visual, &[(&[1.0, 0.0], 1, 1)]));
        let b = Arc::new(matrix_in(Space::Audio, &[(&[0.0, 1.0], 2, 2)]));
        let text = Arc::new(matrix_in(Space::Text, &[(&[0.0, 1.0], 3, 3)]));
        let bytes = a.byte_size();
        assert_eq!(b.byte_size(), bytes);
        assert_eq!(text.byte_size(), bytes);

        // Exactly two matrices fit, so the third insert must evict one.
        let mut cache = MatrixCache::new(2 * bytes);
        cache.insert(Arc::clone(&a));
        cache.insert(Arc::clone(&b));
        assert_eq!(cache.stats().entries.len(), 2);

        // Touching `visual` makes `audio` the least recently used entry.
        assert!(cache.get(Space::Visual).is_some());
        cache.insert(Arc::clone(&text));

        let stats = cache.stats();
        assert_eq!(stats.loads, 3);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.resident_bytes, 2 * bytes);
        assert!(cache.contains(Space::Visual));
        assert!(cache.contains(Space::Text));
        assert!(!cache.contains(Space::Audio), "LRU victim must be audio");

        // Shrinking the budget evicts down to a single entry.
        cache.set_budget(bytes);
        let stats = cache.stats();
        assert_eq!(stats.resident_bytes, bytes);
        assert_eq!(stats.evictions, 2);

        // A matrix larger than the whole budget is returned but never cached.
        let mut tiny = MatrixCache::new(1);
        tiny.insert(Arc::clone(&a));
        assert_eq!(tiny.stats().oversized_loads, 1);
        assert!(!tiny.contains(Space::Visual));
        assert_eq!(tiny.stats().resident_bytes, 0);
    }

    #[test]
    fn cache_counts_hits_and_removes_spaces() {
        let m = Arc::new(matrix(&[(&[1.0, 0.0], 1, 1)]));
        let mut cache = MatrixCache::new(DEFAULT_MATRIX_BUDGET_BYTES);
        cache.insert(m);
        assert!(cache.get(Space::Visual).is_some());
        assert!(cache.get(Space::Visual).is_some());
        let stats = cache.stats();
        assert_eq!(stats.loads, 1);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.entries.len(), 1);
        assert_eq!(stats.entries[0].space, "visual");
        assert_eq!(cache.bytes_for(Space::Visual), stats.resident_bytes);

        assert!(cache.remove(Space::Visual));
        assert_eq!(cache.stats().resident_bytes, 0);
        assert!(!cache.remove(Space::Visual));
    }

    fn assert_slice_close(actual: &[f16], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a.to_f32() - e).abs() < 1e-3,
                "expected {expected:?}, got {:?}",
                actual.iter().map(|v| v.to_f32()).collect::<Vec<_>>()
            );
        }
    }
}
