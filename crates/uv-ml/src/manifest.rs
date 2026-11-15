use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uv_core::{ModelId, ModelRole, UvError, model_ids};

/// Expected schema version for `models/manifest.json`.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Dtype assumed for baseline files when the manifest entry omits `dtype`.
pub const DEFAULT_BASELINE_DTYPE: &str = "fp32";

/// Errors raised while parsing, validating, or verifying `models/manifest.json`.
#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("failed to parse manifest JSON: {0}")]
    Parse(#[from] serde_json::Error),

    #[error("unsupported manifest schema version {0}; expected {MANIFEST_SCHEMA_VERSION}")]
    UnsupportedSchema(u32),

    #[error("manifest contains no model entries")]
    EmptyManifest,

    #[error("duplicate model id in manifest: {0}")]
    DuplicateModelId(String),

    #[error("model '{0}' has no declared files")]
    EmptyFiles(String),

    #[error("model '{model_id}' declares an invalid or duplicate variant dtype '{dtype}'")]
    InvalidVariant { model_id: String, dtype: String },

    #[error("model '{model_id}' has invalid dimensions: dim={dim}, search_dim={search_dim}")]
    InvalidDimensions {
        model_id: String,
        dim: usize,
        search_dim: usize,
    },

    #[error("model '{model_id}' references unsafe relative path '{path}'")]
    UnsafePath { model_id: String, path: String },

    #[error("model '{0}' not found in manifest")]
    ModelNotFound(String),

    #[error("model '{model_id}' file '{path}' has unpinned checksum ('{sha256}')")]
    UnpinnedChecksum {
        model_id: String,
        path: String,
        sha256: String,
    },

    #[error("missing model file for '{model_id}': {}", path.display())]
    MissingFile { model_id: String, path: PathBuf },

    #[error("size mismatch for '{model_id}' ({path}): expected {expected} bytes, got {actual}")]
    SizeMismatch {
        model_id: String,
        path: String,
        expected: u64,
        actual: u64,
    },

    #[error(
        "{algorithm} checksum mismatch for '{model_id}' ({path}): expected {expected}, got {actual}"
    )]
    ChecksumMismatch {
        model_id: String,
        path: String,
        algorithm: &'static str,
        expected: String,
        actual: String,
    },

    #[error("I/O error while reading manifest or model weights: {0}")]
    Io(#[from] std::io::Error),
}

impl ManifestError {
    /// Returns `true` when an existing file on disk failed checksum or byte-size verification.
    pub fn is_integrity_failure(&self) -> bool {
        matches!(
            self,
            Self::ChecksumMismatch { .. } | Self::SizeMismatch { .. } | Self::UnsafePath { .. }
        )
    }

    /// Converts this manifest error into a `uv_core::UvError`.
    pub fn into_uv_error(self, model: Option<ModelId>) -> UvError {
        match &self {
            Self::MissingFile { .. } | Self::UnpinnedChecksum { .. } | Self::ModelNotFound(_) => {
                if let Some(id) = model {
                    UvError::ModelUnavailable(id)
                } else {
                    UvError::Inference(self.to_string())
                }
            }
            Self::ChecksumMismatch { .. } | Self::SizeMismatch { .. } => {
                UvError::Inference(format!("model integrity check failed: {self}"))
            }
            Self::Io(err) => UvError::Inference(format!("model manifest I/O error: {err}")),
            _ => UvError::InvalidInput(self.to_string()),
        }
    }
}

impl From<ManifestError> for UvError {
    fn from(value: ManifestError) -> Self {
        value.into_uv_error(None)
    }
}

/// Top-level `models/manifest.json` structure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema: u32,
    pub models: Vec<ManifestModel>,
}

/// Single model entry declared in `models/manifest.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManifestModel {
    pub id: String,
    pub role: String,
    pub name: String,
    pub version: String,
    /// Checkpoint family shared by the baseline files and their variants (e.g. `siglip2-base-224`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    pub license: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefixes: Option<TextPrefixes>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<VisionInputSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub languages: Option<Vec<String>>,
    /// Baseline (offline fallback) files, normally the `int8`/`fp32` weights.
    pub files: Vec<ManifestFile>,
    /// Optional alternative weight files (e.g. `fp16`) used when the provider supports them
    /// and the files are installed. Selection never downloads anything on its own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<ModelVariant>,
    /// Optional zero-shot score calibration for this checkpoint family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<ModelCalibration>,
}

/// Alternative weight files for a single dtype variant of a manifest model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelVariant {
    /// Variant token (`fp16`, `int8`, ...); compared case-insensitively during selection.
    pub dtype: String,
    /// Files that replace the baseline files when this variant is selected.
    pub files: Vec<ManifestFile>,
}

/// SigLIP zero-shot calibration block (`score = sigmoid(logit_scale * cosine + logit_bias)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelCalibration {
    /// Calibration revision embedded in the provenance `model_id` (e.g. `1.1`).
    pub version: String,
    /// Learned temperature (`logit_scale`).
    pub logit_scale: f32,
    /// Learned bias (`logit_bias`).
    pub logit_bias: f32,
    /// Minimum calibrated score accepted as a tag.
    pub threshold: f32,
}

impl Default for ModelCalibration {
    fn default() -> Self {
        Self {
            version: crate::siglip::SIGLIP2_CALIBRATION_VERSION.to_owned(),
            logit_scale: crate::siglip::DEFAULT_LOGIT_SCALE,
            logit_bias: crate::siglip::DEFAULT_LOGIT_BIAS,
            threshold: crate::siglip::DEFAULT_TAG_SCORE_THRESHOLD,
        }
    }
}

/// Mandatory prompt prefixes for EmbeddingGemma 2 text tower.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextPrefixes {
    pub query: String,
    pub document: String,
}

/// Vision preprocessing specification in the manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionInputSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u32>,
}

/// Individual weight/tokenizer file entry under a `ManifestModel`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blake3: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// Computed size and cryptographic hashes for a file on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileDigests {
    pub bytes: u64,
    pub sha256: String,
    pub blake3: String,
}

/// Verified on-disk file belonging to a manifest model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedFile {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
    pub blake3: String,
}

/// Manifest entry whose files on disk passed strict size and SHA-256 (and optional BLAKE3) checks.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedModel {
    pub entry: ManifestModel,
    pub files: Vec<VerifiedFile>,
    /// Dtype of the files that were actually selected (`fp16`, `int8`, `fp32`, ...).
    pub dtype: String,
}

impl VerifiedModel {
    /// Returns the verified file whose relative path ends with `suffix` (e.g. `.onnx` or `tokenizer.json`).
    pub fn file_ending_with(&self, suffix: &str) -> Option<&VerifiedFile> {
        self.files.iter().find(|f| f.rel_path.ends_with(suffix))
    }

    /// Returns the first `.onnx` file in this verified model.
    pub fn primary_onnx(&self) -> Option<&VerifiedFile> {
        self.file_ending_with(".onnx")
    }
}

impl ModelManifest {
    /// Parses and validates a `ModelManifest` from a JSON string.
    pub fn parse_str(json: &str) -> Result<Self, ManifestError> {
        let manifest: Self = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Reads, parses, and validates a `ModelManifest` from disk.
    pub fn load(path: &Path) -> Result<Self, ManifestError> {
        let raw = fs::read_to_string(path)?;
        Self::parse_str(&raw)
    }

    /// Validates structural invariants of the manifest without touching model weight files.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema != MANIFEST_SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedSchema(self.schema));
        }
        if self.models.is_empty() {
            return Err(ManifestError::EmptyManifest);
        }

        let mut seen_ids = HashSet::with_capacity(self.models.len());
        for model in &self.models {
            if !seen_ids.insert(model.id.as_str()) {
                return Err(ManifestError::DuplicateModelId(model.id.clone()));
            }
            if model.files.is_empty() {
                return Err(ManifestError::EmptyFiles(model.id.clone()));
            }
            if let (Some(dim), Some(search_dim)) = (model.dim, model.search_dim)
                && (search_dim == 0 || search_dim > dim)
            {
                return Err(ManifestError::InvalidDimensions {
                    model_id: model.id.clone(),
                    dim,
                    search_dim,
                });
            }
            for file in &model.files {
                validate_relative_path(&model.id, &file.path)?;
            }
            let mut seen_dtypes = HashSet::with_capacity(model.variants.len());
            for variant in &model.variants {
                if variant.dtype.trim().is_empty() || !seen_dtypes.insert(variant.dtype.as_str()) {
                    return Err(ManifestError::InvalidVariant {
                        model_id: model.id.clone(),
                        dtype: variant.dtype.clone(),
                    });
                }
                if variant.files.is_empty() {
                    return Err(ManifestError::EmptyFiles(model.id.clone()));
                }
                for file in &variant.files {
                    validate_relative_path(&model.id, &file.path)?;
                }
            }
        }

        Ok(())
    }

    /// Looks up a model entry by its immutable identifier.
    pub fn find(&self, model_id: &str) -> Option<&ManifestModel> {
        self.models.iter().find(|m| m.id == model_id)
    }

    /// Looks up the default manifest model(s) associated with a `uv_core::ModelRole`.
    pub fn find_by_role(&self, role: ModelRole) -> Vec<&ManifestModel> {
        let target_ids = model_ids_for_role(role);
        self.models
            .iter()
            .filter(|m| target_ids.iter().any(|id| id.as_str() == m.id))
            .collect()
    }

    /// Strictly verifies all baseline files for `model_id` inside `models_dir`.
    ///
    /// Refuses to succeed if any checksum is unpinned (`"TODO"` or invalid hex), any file is
    /// missing, any byte count mismatches, or any SHA-256 (or optional BLAKE3) digest mismatches.
    pub fn verify_model(
        &self,
        model_id: &str,
        models_dir: &Path,
    ) -> Result<VerifiedModel, ManifestError> {
        let entry = self
            .find(model_id)
            .ok_or_else(|| ManifestError::ModelNotFound(model_id.to_owned()))?
            .clone();
        let dtype = entry
            .dtype
            .clone()
            .unwrap_or_else(|| DEFAULT_BASELINE_DTYPE.to_owned());
        self.verify_files(&entry, &entry.files, &dtype, models_dir)
    }

    /// Strictly verifies `model_id` preferring the first installed dtype variant.
    ///
    /// `preferred_dtypes` is ordered (e.g. `["fp16"]` on GPU-capable providers). A variant is
    /// only considered when every declared file is already present on disk; nothing is
    /// downloaded here. When no preferred variant is installed, the baseline files are verified
    /// as the offline fallback. Integrity failures (size/SHA-256 mismatch) are never downgraded
    /// to a fallback: a corrupted fp16 file is reported instead of silently using int8.
    pub fn verify_model_preferring(
        &self,
        model_id: &str,
        models_dir: &Path,
        preferred_dtypes: &[&str],
    ) -> Result<VerifiedModel, ManifestError> {
        let entry = self
            .find(model_id)
            .ok_or_else(|| ManifestError::ModelNotFound(model_id.to_owned()))?
            .clone();
        let baseline_dtype = entry
            .dtype
            .clone()
            .unwrap_or_else(|| DEFAULT_BASELINE_DTYPE.to_owned());

        let mut variant_error = None;
        for dtype in preferred_dtypes {
            let Some(variant) = entry
                .variants
                .iter()
                .find(|v| v.dtype.eq_ignore_ascii_case(dtype))
            else {
                continue;
            };
            if !files_present(&variant.files, models_dir) {
                continue;
            }
            match self.verify_files(&entry, &variant.files, &variant.dtype, models_dir) {
                Ok(verified) => return Ok(verified),
                Err(err) if err.is_integrity_failure() => return Err(err),
                Err(err) => variant_error = Some(err),
            }
        }

        match self.verify_files(&entry, &entry.files, &baseline_dtype, models_dir) {
            Ok(verified) => Ok(verified),
            Err(err) => Err(variant_error.unwrap_or(err)),
        }
    }

    fn verify_files(
        &self,
        entry: &ManifestModel,
        files: &[ManifestFile],
        dtype: &str,
        models_dir: &Path,
    ) -> Result<VerifiedModel, ManifestError> {
        let mut verified_files = Vec::with_capacity(files.len());
        for file in files {
            let rel_path = validate_relative_path(&entry.id, &file.path)?;
            if !is_valid_digest_hex(&file.sha256) {
                return Err(ManifestError::UnpinnedChecksum {
                    model_id: entry.id.clone(),
                    path: file.path.clone(),
                    sha256: file.sha256.clone(),
                });
            }

            let abs_path = models_dir.join(&rel_path);
            if !abs_path.is_file() {
                return Err(ManifestError::MissingFile {
                    model_id: entry.id.clone(),
                    path: abs_path,
                });
            }

            let digests = compute_file_digests(&abs_path)?;
            if digests.bytes != file.bytes {
                return Err(ManifestError::SizeMismatch {
                    model_id: entry.id.clone(),
                    path: file.path.clone(),
                    expected: file.bytes,
                    actual: digests.bytes,
                });
            }

            if !digests.sha256.eq_ignore_ascii_case(&file.sha256) {
                return Err(ManifestError::ChecksumMismatch {
                    model_id: entry.id.clone(),
                    path: file.path.clone(),
                    algorithm: "SHA-256",
                    expected: file.sha256.to_ascii_lowercase(),
                    actual: digests.sha256,
                });
            }

            if let Some(expected_b3) = &file.blake3 {
                if !is_valid_digest_hex(expected_b3) {
                    return Err(ManifestError::UnpinnedChecksum {
                        model_id: entry.id.clone(),
                        path: file.path.clone(),
                        sha256: expected_b3.clone(),
                    });
                }
                if !digests.blake3.eq_ignore_ascii_case(expected_b3) {
                    return Err(ManifestError::ChecksumMismatch {
                        model_id: entry.id.clone(),
                        path: file.path.clone(),
                        algorithm: "BLAKE3",
                        expected: expected_b3.to_ascii_lowercase(),
                        actual: digests.blake3,
                    });
                }
            }

            verified_files.push(VerifiedFile {
                rel_path: file.path.clone(),
                abs_path,
                bytes: digests.bytes,
                sha256: digests.sha256,
                blake3: digests.blake3,
            });
        }

        Ok(VerifiedModel {
            entry: entry.clone(),
            files: verified_files,
            dtype: dtype.to_owned(),
        })
    }

    /// Verifies every model declared in the manifest against `models_dir`.
    pub fn verify_all(&self, models_dir: &Path) -> Vec<Result<VerifiedModel, ManifestError>> {
        self.models
            .iter()
            .map(|m| self.verify_model(&m.id, models_dir))
            .collect()
    }
}

/// Computes byte length, lowercase hex SHA-256, and lowercase hex BLAKE3 for `path`.
pub fn compute_file_digests(path: &Path) -> Result<FileDigests, ManifestError> {
    let mut file = File::open(path)?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut bytes = 0u64;

    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        sha.update(chunk);
        b3.update(chunk);
        bytes += n as u64;
    }

    Ok(FileDigests {
        bytes,
        sha256: hex::encode(sha.finalize()),
        blake3: b3.finalize().to_hex().to_string(),
    })
}

/// Returns `true` when `digest` is a 64-character hexadecimal SHA-256 or BLAKE3 string.
pub fn is_valid_digest_hex(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Returns `true` when every file of `files` exists inside `models_dir` and has a safe path.
fn files_present(files: &[ManifestFile], models_dir: &Path) -> bool {
    !files.is_empty()
        && files.iter().all(|file| {
            validate_relative_path("variant", &file.path)
                .map(|rel| models_dir.join(rel).is_file())
                .unwrap_or(false)
        })
}

/// Maps a `ModelRole` to its canonical `ModelId`s in `models/manifest.json`.
pub fn model_ids_for_role(role: ModelRole) -> &'static [ModelId] {
    match role {
        ModelRole::EmbedText => &[crate::siglip::model_ids::SIGLIP2_BASE_TEXT],
        ModelRole::EmbedVision => &[crate::siglip::model_ids::SIGLIP2_BASE_VISION],
        ModelRole::EmbedAudio => &[model_ids::EMBED_GEMMA2_AUDIO],
        ModelRole::Vad => &[model_ids::VAD_SILERO_V5],
        ModelRole::Asr => &[model_ids::ASR_PARAKEET_V3],
        ModelRole::Ocr => &[model_ids::OCR_PPOCRV6_SMALL],
        ModelRole::Face => &[model_ids::FACE_SCRFD_2_5G, model_ids::FACE_ARCFACE_R100],
        ModelRole::Rerank => &[model_ids::RERANK_BGE_V2_M3],
        ModelRole::Vlm => &[model_ids::VLM_FLORENCE2_BASE],
        ModelRole::Llm => &[],
    }
}

/// Returns the primary `ModelId` for a role when one is defined in M0.
pub fn primary_model_id_for_role(role: ModelRole) -> Option<ModelId> {
    model_ids_for_role(role).first().copied()
}

fn validate_relative_path(model_id: &str, raw_path: &str) -> Result<PathBuf, ManifestError> {
    if raw_path.is_empty() || raw_path.contains('\0') || raw_path.contains('\\') {
        return Err(ManifestError::UnsafePath {
            model_id: model_id.to_owned(),
            path: raw_path.to_owned(),
        });
    }

    let mut clean = PathBuf::new();
    for component in Path::new(raw_path).components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ManifestError::UnsafePath {
                    model_id: model_id.to_owned(),
                    path: raw_path.to_owned(),
                });
            }
        }
    }

    if clean.as_os_str().is_empty() {
        return Err(ManifestError::UnsafePath {
            model_id: model_id.to_owned(),
            path: raw_path.to_owned(),
        });
    }

    Ok(clean)
}
