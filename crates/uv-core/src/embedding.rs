use crate::error::UvError;
use crate::ids::ModelId;
use serde::{Deserialize, Serialize};

/// Canonical full dimensionality of EmbeddingGemma 2 embeddings.
pub const EMBEDDING_FULL_DIM: usize = 768;

/// Canonical Matryoshka truncated search dimensionality for `sqlite-vec`.
pub const EMBEDDING_SEARCH_DIM: usize = 256;

/// Vector index namespace separating incompatible embedding spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Space {
    Visual,
    Audio,
    Text,
    Face,
}

impl Space {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Visual => "visual",
            Self::Audio => "audio",
            Self::Text => "text",
            Self::Face => "face",
        }
    }
}

/// Element representation stored inside an `Embedding` byte buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    I8,
    F32,
    F16,
}

impl DType {
    pub const fn byte_size(&self) -> usize {
        match self {
            Self::I8 => 1,
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::F16 => "fp16",
            Self::F32 => "fp32",
        }
    }
}

/// Dense vector payload bound to a specific vector space and model version.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Embedding {
    pub space: Space,
    pub model: ModelId,
    pub dim: usize,
    pub dtype: DType,
    /// Row-major raw payload (`dim * dtype.byte_size()` bytes).
    pub data: Vec<u8>,
}

impl Embedding {
    /// Creates an `I8` quantized embedding from signed `i8` components.
    pub fn from_i8(space: Space, model: ModelId, values: &[i8]) -> Self {
        Self {
            space,
            model,
            dim: values.len(),
            dtype: DType::I8,
            data: i8_slice_to_bytes(values),
        }
    }

    /// Creates an `F32` embedding in little-endian byte order.
    pub fn from_f32(space: Space, model: ModelId, values: &[f32]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 4);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            space,
            model,
            dim: values.len(),
            dtype: DType::F32,
            data,
        }
    }

    /// Returns `true` when `data.len()` matches `dim * dtype.byte_size()`.
    pub fn has_valid_byte_len(&self) -> bool {
        self.dim
            .checked_mul(self.dtype.byte_size())
            .is_some_and(|expected| self.data.len() == expected)
    }

    /// Decodes an `I8` embedding payload into `Vec<i8>`.
    pub fn to_i8_vec(&self) -> Result<Vec<i8>, UvError> {
        if self.dtype != DType::I8 {
            return Err(UvError::InvalidInput(format!(
                "expected dtype int8, got {}",
                self.dtype.as_str()
            )));
        }
        if !self.has_valid_byte_len() {
            return Err(UvError::InvalidInput(format!(
                "invalid int8 embedding byte len: {} for dim {}",
                self.data.len(),
                self.dim
            )));
        }
        Ok(bytes_to_i8_vec(&self.data))
    }

    /// Decodes an `F32` embedding payload (little-endian) into `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, UvError> {
        if self.dtype != DType::F32 {
            return Err(UvError::InvalidInput(format!(
                "expected dtype fp32, got {}",
                self.dtype.as_str()
            )));
        }
        if !self.has_valid_byte_len() {
            return Err(UvError::InvalidInput(format!(
                "invalid fp32 embedding byte len: {} for dim {}",
                self.data.len(),
                self.dim
            )));
        }
        let mut out = Vec::with_capacity(self.dim);
        for &chunk in self.data.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }
}

/// Converts `&[i8]` to raw `Vec<u8>` preserving two's complement bit patterns.
pub fn i8_slice_to_bytes(values: &[i8]) -> Vec<u8> {
    values.iter().map(|&v| v as u8).collect()
}

/// Converts raw `&[u8]` back to `Vec<i8>` preserving two's complement bit patterns.
pub fn bytes_to_i8_vec(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

/// Computes the Euclidean (L2) norm of an `f32` slice using `f64` accumulation.
pub fn l2_norm_f32(v: &[f32]) -> f32 {
    let sum_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    sum_sq.sqrt() as f32
}

/// Computes the cosine similarity between two equal-length `f32` vectors.
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> Result<f32, UvError> {
    if a.len() != b.len() {
        return Err(UvError::InvalidInput(format!(
            "vector length mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    if a.is_empty() {
        return Err(UvError::InvalidInput(
            "cannot compute cosine similarity of empty vectors".to_owned(),
        ));
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(UvError::InvalidInput(
                "non-finite element in cosine similarity".to_owned(),
            ));
        }
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 {
        return Ok(0.0);
    }
    Ok((dot / denom).clamp(-1.0, 1.0) as f32)
}

/// Truncates a Matryoshka embedding to `target_dim` and re-normalizes it to unit L2 norm.
///
/// Matryoshka representations truncated from 768d -> 256d lose unit norm (`||v||_2 != 1`).
/// Re-normalizing before quantization or cosine comparison preserves retrieval recall.
pub fn truncate_and_l2_normalize(
    embedding: &[f32],
    target_dim: usize,
) -> Result<Vec<f32>, UvError> {
    if target_dim == 0 {
        return Err(UvError::InvalidInput(
            "target_dim must be greater than zero".to_owned(),
        ));
    }
    let slice = embedding.get(..target_dim).ok_or_else(|| {
        UvError::InvalidInput(format!(
            "embedding length {} is smaller than target_dim {}",
            embedding.len(),
            target_dim
        ))
    })?;

    let mut sum_sq = 0.0_f64;
    for &x in slice {
        if !x.is_finite() {
            return Err(UvError::InvalidInput(
                "embedding contains non-finite values".to_owned(),
            ));
        }
        let xf = x as f64;
        sum_sq += xf * xf;
    }

    let norm = sum_sq.sqrt();
    if norm <= 1e-12 {
        return Err(UvError::InvalidInput(
            "cannot L2-normalize a zero-norm truncated embedding".to_owned(),
        ));
    }

    let inv_norm = 1.0 / norm;
    Ok(slice
        .iter()
        .map(|&x| ((x as f64) * inv_norm) as f32)
        .collect())
}

/// Fallible Matryoshka truncation (e.g. 768d -> 256d), unit L2 re-normalization, and
/// symmetric scalar `i8` quantization in `[-127, 127]`.
///
/// Returns `(quantized_i8, scale)` where `dequantized[i] ≈ quantized_i8[i] as f32 * scale`.
pub fn try_truncate_l2_normalize_and_quantize_i8(
    embedding: &[f32],
    target_dim: usize,
) -> Result<(Vec<i8>, f32), UvError> {
    let unit = truncate_and_l2_normalize(embedding, target_dim)?;
    let max_abs = unit.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
    let scale = if max_abs > 0.0 {
        max_abs / 127.0
    } else {
        1.0 / 127.0
    };
    let quantized = unit
        .iter()
        .map(|&x| (x / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    Ok((quantized, scale))
}

/// Pure Matryoshka pipeline: slices `f32_768[..target_dim]`, applies unit L2
/// re-normalization, and performs symmetric scalar quantization into `i8` (`[-127, 127]`).
///
/// Returns `(quantized_i8, scale)`. If `target_dim == 0`, `f32_768.len() < target_dim`,
/// or the truncated slice has zero/non-finite norm, returns a zeroed vector with `scale = 0.0`
/// without panicking.
pub fn truncate_l2_normalize_and_quantize_i8(f32_768: &[f32], target_dim: usize) -> (Vec<i8>, f32) {
    match try_truncate_l2_normalize_and_quantize_i8(f32_768, target_dim) {
        Ok(res) => res,
        Err(_) => {
            if f32_768.len() >= target_dim {
                (vec![0_i8; target_dim], 0.0)
            } else {
                (Vec::new(), 0.0)
            }
        }
    }
}

/// Reconstructs an approximate `f32` vector from symmetric `i8` quantized components and `scale`.
pub fn dequantize_i8(quantized: &[i8], scale: f32) -> Vec<f32> {
    quantized.iter().map(|&q| (q as f32) * scale).collect()
}
