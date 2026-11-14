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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema: u32,
    pub models: Vec<ManifestModel>,
}

/// Single model entry declared in `models/manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestModel {
    pub id: String,
    pub role: String,
    pub name: String,
    pub version: String,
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
    pub files: Vec<ManifestFile>,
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedModel {
    pub entry: ManifestModel,
    pub files: Vec<VerifiedFile>,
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

    /// Strictly verifies all files for `model_id` inside `models_dir`.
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

        let mut verified_files = Vec::with_capacity(entry.files.len());
        for file in &entry.files {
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
            entry,
            files: verified_files,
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

/// Maps a `ModelRole` to its canonical `ModelId`s in `models/manifest.json`.
pub fn model_ids_for_role(role: ModelRole) -> &'static [ModelId] {
    match role {
        ModelRole::EmbedText => &[model_ids::EMBED_GEMMA2_TEXT],
        ModelRole::EmbedVision => &[model_ids::EMBED_GEMMA2_VISION],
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
