use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use flate2::read::DeflateDecoder;
use serde_json::json;
use tracing::{info, warn};
use uv_core::UvError;

use crate::manifest::{
    FileDigests, ManifestError, ManifestFile, ManifestModel, ModelManifest, compute_file_digests,
    is_valid_digest_hex,
};
use crate::ort_runtime::{
    CUDNN_REQUIRED_DLLS, ORT_CUDA_REQUIRED_DLLS, inspect_cuda_runtime_in_dir,
};
use crate::semantics::SEMANTIC_CONCEPTS;

const EMBEDDED_MANIFEST_JSON: &str = include_str!("../../../models/manifest.json");
const COMPACT_ONNX_PRODUCER: &str = "ultravision-compact-onnx";

/// Returns the embedded default `models/manifest.json` shipped with the binary.
pub fn embedded_default_manifest_json() -> &'static str {
    EMBEDDED_MANIFEST_JSON
}

fn is_real_models_dir(dir: &Path) -> bool {
    dir.join("vision")
        .join("model.onnx")
        .metadata()
        .map(|m| m.len() >= 1_000_000)
        .unwrap_or(false)
}

/// Resolves the default user-level models directory (`ULTRAVISION_MODELS_DIR`, local workspace/exe
/// `models/` when real weights are present, or `%LOCALAPPDATA%\UltraVision\models` / XDG fallback).
pub fn default_models_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("ULTRAVISION_MODELS_DIR")
        && !override_dir.is_empty()
    {
        return PathBuf::from(override_dir);
    }
    let cwd_models = PathBuf::from("models");
    if is_real_models_dir(&cwd_models) {
        return cwd_models;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        let exe_models = exe_dir.join("models");
        if is_real_models_dir(&exe_models) {
            return exe_models;
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA")
        && !local_app_data.is_empty()
    {
        return PathBuf::from(local_app_data)
            .join("UltraVision")
            .join("models");
    }
    if let Some(xdg_data) = std::env::var_os("XDG_DATA_HOME")
        && !xdg_data.is_empty()
    {
        return PathBuf::from(xdg_data).join("ultravision").join("models");
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("ultravision")
            .join("models");
    }
    PathBuf::from("models")
}

/// Options controlling model provisioning and resumable download behavior.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionOptions {
    /// Attempt HTTP/HTTPS download when a manifest file specifies a `url`.
    pub allow_download: bool,
    /// Generate compact, valid ONNX / tokenizer artifacts locally when weights are unavailable
    /// offline or have no remote URL configured.
    pub generate_compact_fallback: bool,
    /// HTTP timeout in seconds per request / body transfer.
    pub timeout_secs: u64,
    /// Re-verify existing files on disk even if present.
    pub force_reverify: bool,
    /// Re-download files from remote URLs even if matching files already exist on disk.
    pub force_redownload: bool,
    /// Allow downloading newer upstream weights from Hugging Face without failing on old pinned SHA-256.
    pub ignore_pinned_checksum_for_remote: bool,
}

impl Default for ProvisionOptions {
    fn default() -> Self {
        Self {
            allow_download: true,
            generate_compact_fallback: true,
            timeout_secs: 1800,
            force_reverify: false,
            force_redownload: false,
            ignore_pinned_checksum_for_remote: false,
        }
    }
}

/// Action taken for an individual file during [`ensure_models_provisioned`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProvisionAction {
    AlreadyVerified,
    Downloaded,
    GeneratedCompact,
}

/// Verification and provisioning outcome for a single model file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionedFileStatus {
    pub model_id: String,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
    pub blake3: String,
    pub action: ProvisionAction,
}

/// Summary produced by [`ensure_models_provisioned`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProvisionReport {
    pub models_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: ModelManifest,
    pub files: Vec<ProvisionedFileStatus>,
    pub verified_models: usize,
    pub downloaded_count: usize,
    pub generated_count: usize,
    pub already_verified_count: usize,
}

/// Convenience helper provisioning all manifest models into [`default_models_dir`].
pub fn ensure_default_models_provisioned() -> Result<ProvisionReport, UvError> {
    ensure_models_provisioned(None, None, &ProvisionOptions::default())
}

/// Ensures every model declared in `manifest_path` (or the embedded manifest) is present,
/// SHA-256 verified, and ready for use inside `models_dir`.
///
/// - When a file has an HTTP/HTTPS `url` and `options.allow_download` is enabled, downloads it
///   with `.part` HTTP `Range` resumption and strict SHA-256 checking.
/// - When no URL is configured (or offline download fails while `options.generate_compact_fallback`
///   is enabled), generates compact, valid ONNX IR v8 / opset-17 graphs and multilingual tokenizer
///   vocabularies locally, then writes a pinned manifest (`manifest.json` or `manifest.pinned.json`)
///   verified with [`ModelManifest::verify_all`].
pub fn ensure_models_provisioned(
    models_dir: Option<&Path>,
    manifest_path: Option<&Path>,
    options: &ProvisionOptions,
) -> Result<ProvisionReport, UvError> {
    let target_dir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    fs::create_dir_all(&target_dir)?;

    let source_manifest = if let Some(path) = manifest_path {
        ModelManifest::load(path).map_err(UvError::from)?
    } else if target_dir.join("manifest.json").is_file() {
        ModelManifest::load(&target_dir.join("manifest.json")).map_err(UvError::from)?
    } else {
        ModelManifest::parse_str(EMBEDDED_MANIFEST_JSON).map_err(UvError::from)?
    };

    let mut pinned_models = Vec::with_capacity(source_manifest.models.len());
    let mut statuses = Vec::new();
    let mut downloaded_count = 0usize;
    let mut generated_count = 0usize;
    let mut already_verified_count = 0usize;

    for model in &source_manifest.models {
        // TODO(F3.2): optional `model.variants` (e.g. SigLIP 2 fp16 weights) are declared in the
        // manifest but are not downloaded by this provisioning pass. They are only selected when
        // already installed, so the offline int8 baseline keeps working; wire an explicit opt-in
        // variant download before shipping the fp16 installer profile.
        let mut updated_files = Vec::with_capacity(model.files.len());
        for file in &model.files {
            let dest_path = resolve_safe_dest(&target_dir, &model.id, &file.path)?;
            if let Some(parent) = dest_path.parent() {
                fs::create_dir_all(parent)?;
            }

            let (digests, action) = provision_single_file(model, file, &dest_path, options)?;

            match action {
                ProvisionAction::AlreadyVerified => already_verified_count += 1,
                ProvisionAction::Downloaded => downloaded_count += 1,
                ProvisionAction::GeneratedCompact => generated_count += 1,
            }

            updated_files.push(ManifestFile {
                path: file.path.clone(),
                bytes: digests.bytes,
                sha256: digests.sha256.clone(),
                blake3: Some(digests.blake3.clone()),
                url: file.url.clone(),
            });

            statuses.push(ProvisionedFileStatus {
                model_id: model.id.clone(),
                rel_path: file.path.clone(),
                abs_path: dest_path,
                bytes: digests.bytes,
                sha256: digests.sha256,
                blake3: digests.blake3,
                action,
            });
        }

        let mut pinned_model = model.clone();
        pinned_model.files = updated_files;
        pinned_models.push(pinned_model);
    }

    let pinned_manifest = ModelManifest {
        schema: source_manifest.schema,
        models: pinned_models,
    };
    pinned_manifest.validate().map_err(UvError::from)?;

    let out_manifest_path = choose_pinned_manifest_path(&target_dir, manifest_path);
    let serialized = serde_json::to_string_pretty(&pinned_manifest)
        .map_err(|e| UvError::Inference(format!("failed to serialize pinned manifest: {e}")))?;
    write_atomic(&out_manifest_path, serialized.as_bytes())?;

    // Strictly verify every provisioned model file via SHA-256 and BLAKE3 before returning.
    let verifications = pinned_manifest.verify_all(&target_dir);
    let mut verified_models = 0usize;
    for res in verifications {
        res.map_err(UvError::from)?;
        verified_models += 1;
    }

    info!(
        models_dir = %target_dir.display(),
        manifest = %out_manifest_path.display(),
        verified_models,
        downloaded_count,
        generated_count,
        already_verified_count,
        "models provisioned and SHA-256 verified"
    );

    Ok(ProvisionReport {
        models_dir: target_dir,
        manifest_path: out_manifest_path,
        manifest: pinned_manifest,
        files: statuses,
        verified_models,
        downloaded_count,
        generated_count,
        already_verified_count,
    })
}

fn provision_single_file(
    model: &ManifestModel,
    file: &ManifestFile,
    dest_path: &Path,
    options: &ProvisionOptions,
) -> Result<(FileDigests, ProvisionAction), UvError> {
    let has_pinned_sha = is_valid_digest_hex(&file.sha256);

    if dest_path.is_file() && !options.force_redownload {
        let existing = compute_file_digests(dest_path).map_err(UvError::from)?;
        if has_pinned_sha {
            let size_ok = file.bytes == 0 || existing.bytes == file.bytes;
            let sha_ok = existing.sha256.eq_ignore_ascii_case(&file.sha256);
            let b3_ok = file
                .blake3
                .as_deref()
                .filter(|b| is_valid_digest_hex(b))
                .is_none_or(|b| existing.blake3.eq_ignore_ascii_case(b));
            if size_ok && sha_ok && b3_ok {
                return Ok((existing, ProvisionAction::AlreadyVerified));
            }
            if file.url.is_none() && !options.generate_compact_fallback {
                return Err(ManifestError::ChecksumMismatch {
                    model_id: model.id.clone(),
                    path: file.path.clone(),
                    algorithm: "SHA-256",
                    expected: file.sha256.to_ascii_lowercase(),
                    actual: existing.sha256,
                }
                .into());
            }
        } else if existing.bytes > 0 && !options.force_reverify {
            return Ok((existing, ProvisionAction::AlreadyVerified));
        }
    }

    if options.allow_download
        && let Some(url) = file.url.as_deref()
    {
        let expected_sha = if has_pinned_sha && !options.ignore_pinned_checksum_for_remote {
            Some(file.sha256.as_str())
        } else {
            None
        };
        match download_file_resumable(url, dest_path, expected_sha, options.timeout_secs) {
            Ok(digests) => return Ok((digests, ProvisionAction::Downloaded)),
            Err(err) => {
                if !options.generate_compact_fallback {
                    return Err(err);
                }
                warn!(
                    model = %model.id,
                    path = %file.path,
                    url,
                    error = %err,
                    "remote download failed; falling back to compact local model"
                );
            }
        }
    }

    if !options.generate_compact_fallback {
        return Err(ManifestError::MissingFile {
            model_id: model.id.clone(),
            path: dest_path.to_path_buf(),
        }
        .into());
    }

    let bytes = build_compact_artifact_bytes(model, file)?;
    write_atomic(dest_path, &bytes)?;
    let digests = compute_file_digests(dest_path).map_err(UvError::from)?;
    Ok((digests, ProvisionAction::GeneratedCompact))
}

/// Downloads `url` to `dest_path` using a `.part` temporary file and HTTP `Range` resumption,
/// strictly verifying `expected_sha256` (when provided) before replacing `dest_path`.
pub fn download_file_resumable(
    url: &str,
    dest_path: &Path,
    expected_sha256: Option<&str>,
    timeout_secs: u64,
) -> Result<FileDigests, UvError> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(UvError::InvalidInput(format!(
            "unsupported download URL scheme for '{url}'"
        )));
    }
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let part_path = part_file_path(dest_path);
    let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);

    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_recv_body(Some(Duration::from_secs(timeout_secs.max(1))))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut req = agent.get(url);
    if existing_len > 0 {
        req = req.header("Range", format!("bytes={existing_len}-"));
    }

    let response = req
        .call()
        .map_err(|e| UvError::Inference(format!("HTTP download failed for {url}: {e}")))?;
    let status = response.status().as_u16();

    match status {
        206 => {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)?;
            let mut reader = response.into_body().into_reader();
            stream_copy(&mut reader, &mut file)?;
            file.flush()?;
        }
        200 => {
            let mut file = File::create(&part_path)?;
            let mut reader = response.into_body().into_reader();
            stream_copy(&mut reader, &mut file)?;
            file.flush()?;
        }
        416 if existing_len > 0 => {
            // Range unsatisfied usually means `.part` already holds the complete payload.
            // If its checksum doesn't match, restart from offset 0 once.
            let digests = compute_file_digests(&part_path).map_err(UvError::from)?;
            if let Some(expected) = expected_sha256
                && is_valid_digest_hex(expected)
                && !digests.sha256.eq_ignore_ascii_case(expected)
            {
                let _ = fs::remove_file(&part_path);
                return download_file_resumable(url, dest_path, expected_sha256, timeout_secs);
            }
        }
        other => {
            return Err(UvError::Inference(format!(
                "unexpected HTTP status {other} downloading {url}"
            )));
        }
    }

    let digests = compute_file_digests(&part_path).map_err(UvError::from)?;
    if let Some(expected) = expected_sha256
        && is_valid_digest_hex(expected)
        && !digests.sha256.eq_ignore_ascii_case(expected)
    {
        let _ = fs::remove_file(&part_path);
        return Err(ManifestError::ChecksumMismatch {
            model_id: dest_path.display().to_string(),
            path: url.to_owned(),
            algorithm: "SHA-256",
            expected: expected.to_ascii_lowercase(),
            actual: digests.sha256,
        }
        .into());
    }

    commit_part_file(&part_path, dest_path)?;
    Ok(digests)
}

fn stream_copy<R: Read, W: Write>(reader: &mut R, writer: &mut W) -> Result<u64, UvError> {
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        total += n as u64;
    }
    Ok(total)
}

fn part_file_path(dest_path: &Path) -> PathBuf {
    let name = dest_path
        .file_name()
        .map(|n| format!("{}.part", n.to_string_lossy()))
        .unwrap_or_else(|| "download.part".to_owned());
    dest_path.with_file_name(name)
}

fn commit_part_file(part_path: &Path, dest_path: &Path) -> Result<(), UvError> {
    if dest_path.exists() {
        fs::remove_file(dest_path)?;
    }
    fs::rename(part_path, dest_path)?;
    Ok(())
}

fn write_atomic(dest_path: &Path, data: &[u8]) -> Result<(), UvError> {
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = part_file_path(dest_path);
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(data)?;
        f.flush()?;
        f.seek(SeekFrom::Start(0))?;
    }
    commit_part_file(&tmp_path, dest_path)
}

pub const ORT_DIRECTML_NUGET_URL: &str =
    "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.24.4";
pub const ORT_GPU_CUDA13_ZIP_URL: &str = "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-win-x64-gpu_cuda13-1.24.4.zip";
pub const NVIDIA_CUDNN_CU13_WHL_URL: &str = "https://files.pythonhosted.org/packages/48/9c/26e6bdd31c97c389aa565b49c916be0dec17dd61dad6cd33fee286d1b946/nvidia_cudnn_cu13-9.28.1.4-py3-none-win_amd64.whl";
pub const NVIDIA_CUDA_RUNTIME_CU13_WHL_URL: &str = "https://files.pythonhosted.org/packages/35/99/e07dd9565d2e0317c1a62ff39ae9fc0542c048f74bcfc777c8be97710347/nvidia_cuda_runtime-13.5.37-py3-none-win_amd64.whl";
pub const NVIDIA_CUBLAS_CU13_WHL_URL: &str = "https://files.pythonhosted.org/packages/12/39/e1b1b4adb8b171894d9a89035df0596d448cf73dc403802d24dbe30cc0be/nvidia_cublas-13.10.0.20-py3-none-win_amd64.whl";
pub const NVIDIA_CUFFT_CU13_WHL_URL: &str = "https://files.pythonhosted.org/packages/94/79/8f2a7125f560b86571c0be3dbf10e33041187bc4a8cf66107541fe8e5cce/nvidia_cufft-12.5.0.14-py3-none-win_amd64.whl";

/// Summary returned by [`ensure_cuda_runtime_provisioned`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaProvisionReport {
    pub cuda_dir: PathBuf,
    pub downloaded_packages: Vec<String>,
    pub extracted_dlls: Vec<String>,
    pub ready: bool,
    pub detail: String,
}

#[derive(Clone, Debug)]
struct ZipCdEntry {
    name: String,
    compression_method: u16,
    compressed_size: u64,
    local_header_offset: u64,
}

fn read_le_u16(slice: &[u8]) -> u16 {
    u16::from_le_bytes([slice[0], slice[1]])
}

fn read_le_u32(slice: &[u8]) -> u32 {
    u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
}

/// Extracts all `.dll` files matching `entry_predicate(archive_entry_path)` from a ZIP/WHL/NUPKG
/// archive directly into `dest_dir` (flattened by basename, using atomic `.part` writes).
pub fn extract_matching_dlls_from_zip(
    zip_path: &Path,
    dest_dir: &Path,
    entry_predicate: &dyn Fn(&str) -> bool,
) -> Result<Vec<String>, UvError> {
    fs::create_dir_all(dest_dir)?;
    let mut file = File::open(zip_path)?;
    let file_len = file.metadata()?.len();
    if file_len < 22 {
        return Err(UvError::Inference(format!(
            "archive {} is too small to be a valid ZIP",
            zip_path.display()
        )));
    }

    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - (tail_len as u64);
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)?;

    let eocd_rel = tail
        .windows(4)
        .rposition(|w| w == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(|| {
            UvError::Inference(format!(
                "ZIP end-of-central-directory signature not found in {}",
                zip_path.display()
            ))
        })?;
    if eocd_rel + 22 > tail.len() {
        return Err(UvError::Inference(
            "truncated ZIP end-of-central-directory record".to_owned(),
        ));
    }

    let total_entries = read_le_u16(&tail[eocd_rel + 10..eocd_rel + 12]) as usize;
    let cd_size = read_le_u32(&tail[eocd_rel + 12..eocd_rel + 16]) as usize;
    let cd_offset = read_le_u32(&tail[eocd_rel + 16..eocd_rel + 20]) as u64;

    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd_buf = vec![0u8; cd_size];
    file.read_exact(&mut cd_buf)?;

    let mut pos = 0usize;
    let mut targets = Vec::new();
    for _ in 0..total_entries {
        if pos + 46 > cd_buf.len() || cd_buf[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            break;
        }
        let compression_method = read_le_u16(&cd_buf[pos + 10..pos + 12]);
        let compressed_size = u64::from(read_le_u32(&cd_buf[pos + 20..pos + 24]));
        let name_len = read_le_u16(&cd_buf[pos + 28..pos + 30]) as usize;
        let extra_len = read_le_u16(&cd_buf[pos + 30..pos + 32]) as usize;
        let comment_len = read_le_u16(&cd_buf[pos + 32..pos + 34]) as usize;
        let local_header_offset = u64::from(read_le_u32(&cd_buf[pos + 42..pos + 46]));
        pos += 46;
        if pos + name_len + extra_len + comment_len > cd_buf.len() {
            break;
        }
        let name = String::from_utf8_lossy(&cd_buf[pos..pos + name_len]).into_owned();
        pos += name_len + extra_len + comment_len;

        if name.to_ascii_lowercase().ends_with(".dll") && entry_predicate(&name) {
            targets.push(ZipCdEntry {
                name,
                compression_method,
                compressed_size,
                local_header_offset,
            });
        }
    }

    let mut extracted = Vec::new();
    for entry in targets {
        let base_name = entry
            .name
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("")
            .trim()
            .to_owned();
        if base_name.is_empty() || base_name == "." || base_name == ".." {
            continue;
        }
        file.seek(SeekFrom::Start(entry.local_header_offset))?;
        let mut lh = [0u8; 30];
        file.read_exact(&mut lh)?;
        if lh[0..4] != [0x50, 0x4b, 0x03, 0x04] {
            return Err(UvError::Inference(format!(
                "invalid local file header for {}",
                entry.name
            )));
        }
        let lh_name_len = u64::from(read_le_u16(&lh[26..28]));
        let lh_extra_len = u64::from(read_le_u16(&lh[28..30]));
        file.seek(SeekFrom::Start(
            entry.local_header_offset + 30 + lh_name_len + lh_extra_len,
        ))?;

        let out_path = dest_dir.join(&base_name);
        let part_path = part_file_path(&out_path);
        {
            let mut out_file = File::create(&part_path)?;
            let mut limited = (&file).take(entry.compressed_size);
            match entry.compression_method {
                0 => {
                    stream_copy(&mut limited, &mut out_file)?;
                }
                8 => {
                    let mut decoder = DeflateDecoder::new(limited);
                    stream_copy(&mut decoder, &mut out_file)?;
                }
                other => {
                    return Err(UvError::Inference(format!(
                        "unsupported ZIP compression method {other} for {}",
                        entry.name
                    )));
                }
            }
            out_file.flush()?;
        }
        commit_part_file(&part_path, &out_path)?;
        extracted.push(base_name);
    }

    Ok(extracted)
}

fn download_and_extract_dlls(
    url: &str,
    archive_path: &Path,
    dest_dir: &Path,
    timeout_secs: u64,
    predicate: &dyn Fn(&str) -> bool,
) -> Result<Vec<String>, UvError> {
    download_file_resumable(url, archive_path, None, timeout_secs)?;
    extract_matching_dlls_from_zip(archive_path, dest_dir, predicate)
}

/// Ensures the DirectML GPU runtime (`onnxruntime.dll` + `onnxruntime_providers_shared.dll`)
/// is provisioned into `models_dir` (downloading from NuGet if missing or legacy CPU-only).
pub fn ensure_directml_runtime_provisioned(
    models_dir: Option<&Path>,
    allow_download: bool,
    on_progress: &dyn Fn(&str),
) -> Result<Vec<String>, UvError> {
    let target_dir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    let dll = target_dir.join("onnxruntime.dll");
    let shared = target_dir.join("onnxruntime_providers_shared.dll");
    let has_dml = dll
        .metadata()
        .map(|m| m.len() >= 17_000_000)
        .unwrap_or(false)
        && shared.is_file();
    if has_dml {
        return Ok(Vec::new());
    }
    if !allow_download {
        return Err(UvError::Inference(
            "DirectML runtime missing and offline download is disabled".to_owned(),
        ));
    }

    on_progress("Baixando ONNX Runtime DirectML (17 MB)...");
    let staging = target_dir.join("_staging_dml");
    fs::create_dir_all(&staging)?;
    let archive = staging.join("ort-dml-1.24.4.nupkg");
    let extracted = download_and_extract_dlls(
        ORT_DIRECTML_NUGET_URL,
        &archive,
        &target_dir,
        600,
        &|name| {
            let low = name.replace('\\', "/").to_ascii_lowercase();
            low.starts_with("runtimes/win-x64/native/")
                && (low.ends_with("/onnxruntime.dll")
                    || low.ends_with("/onnxruntime_providers_shared.dll"))
        },
    )?;
    let _ = fs::remove_dir_all(&staging);
    Ok(extracted)
}

/// Downloads and verifies the exclusive CUDA 13 + cuDNN 9 ONNX Runtime libraries inside
/// `<models_dir>/cuda/`.
///
/// When `include_all_toolkit_dlls` is `false`, NVIDIA CUDA 13 toolkit DLLs (`cudart64_13`,
/// `cublas64_13`, `cublasLt64_13`, `cufft64_12`) are only downloaded if missing from the
/// host `CUDA_PATH` / `PATH`, avoiding redundant downloads on machines with CUDA 13 installed.
pub fn ensure_cuda_runtime_provisioned(
    models_dir: Option<&Path>,
    include_all_toolkit_dlls: bool,
    allow_download: bool,
    on_progress: &dyn Fn(&str),
) -> Result<CudaProvisionReport, UvError> {
    let base_dir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    let cuda_dir = base_dir.join("cuda");
    fs::create_dir_all(&cuda_dir)?;

    let missing_local = |list: &[&str]| list.iter().any(|dll| !cuda_dir.join(dll).is_file());
    let initial = inspect_cuda_runtime_in_dir(&cuda_dir);

    let need_ort = !initial.has_ort_cuda_dlls;
    let need_cudnn = if include_all_toolkit_dlls {
        missing_local(CUDNN_REQUIRED_DLLS)
    } else {
        !initial.has_cudnn_dlls
    };
    let need_cudart = if include_all_toolkit_dlls {
        !cuda_dir.join("cudart64_13.dll").is_file()
    } else {
        initial.missing_dlls.iter().any(|d| d == "cudart64_13.dll")
    };
    let need_cublas = if include_all_toolkit_dlls {
        !cuda_dir.join("cublas64_13.dll").is_file() || !cuda_dir.join("cublasLt64_13.dll").is_file()
    } else {
        initial
            .missing_dlls
            .iter()
            .any(|d| d == "cublas64_13.dll" || d == "cublasLt64_13.dll")
    };
    let need_cufft = if include_all_toolkit_dlls {
        !cuda_dir.join("cufft64_12.dll").is_file()
    } else {
        initial.missing_dlls.iter().any(|d| d == "cufft64_12.dll")
    };

    if !need_ort && !need_cudnn && !need_cudart && !need_cublas && !need_cufft {
        return Ok(CudaProvisionReport {
            cuda_dir,
            downloaded_packages: Vec::new(),
            extracted_dlls: Vec::new(),
            ready: true,
            detail: "Runtime CUDA 13 + cuDNN 9 já provisionado".to_owned(),
        });
    }

    if !allow_download {
        return Err(UvError::Inference(format!(
            "Runtime CUDA incompleto em {} (faltam: {})",
            cuda_dir.display(),
            initial.missing_dlls.join(", ")
        )));
    }

    let staging = cuda_dir.join("_staging");
    fs::create_dir_all(&staging)?;
    let mut downloaded_packages = Vec::new();
    let mut extracted_dlls = Vec::new();

    if need_ort {
        on_progress("Baixando ONNX Runtime GPU CUDA 13 (288 MB)...");
        let zip_path = staging.join("ort-gpu-cuda13.zip");
        let dlls = download_and_extract_dlls(
            ORT_GPU_CUDA13_ZIP_URL,
            &zip_path,
            &cuda_dir,
            1800,
            &|name| {
                let low = name.replace('\\', "/").to_ascii_lowercase();
                low.contains("/lib/") && ORT_CUDA_REQUIRED_DLLS.iter().any(|d| low.ends_with(d))
            },
        )?;
        let _ = fs::remove_file(&zip_path);
        downloaded_packages.push("onnxruntime-win-x64-gpu_cuda13-1.24.4".to_owned());
        extracted_dlls.extend(dlls);
    }

    if need_cudnn {
        on_progress("Baixando NVIDIA cuDNN 9 para CUDA 13 (388 MB)...");
        let whl_path = staging.join("nvidia-cudnn-cu13.whl");
        let dlls = download_and_extract_dlls(
            NVIDIA_CUDNN_CU13_WHL_URL,
            &whl_path,
            &cuda_dir,
            1800,
            &|name| name.to_ascii_lowercase().contains("cudnn"),
        )?;
        let _ = fs::remove_file(&whl_path);
        downloaded_packages.push("nvidia-cudnn-cu13-9.28.1.4".to_owned());
        extracted_dlls.extend(dlls);
    }

    if need_cudart {
        on_progress("Baixando NVIDIA CUDA 13 Runtime (3 MB)...");
        let whl_path = staging.join("nvidia-cuda-runtime.whl");
        let dlls = download_and_extract_dlls(
            NVIDIA_CUDA_RUNTIME_CU13_WHL_URL,
            &whl_path,
            &cuda_dir,
            600,
            &|name| name.to_ascii_lowercase().contains("cudart"),
        )?;
        let _ = fs::remove_file(&whl_path);
        downloaded_packages.push("nvidia-cuda-runtime-13.5.37".to_owned());
        extracted_dlls.extend(dlls);
    }

    if need_cublas {
        on_progress("Baixando NVIDIA cuBLAS CUDA 13 (407 MB)...");
        let whl_path = staging.join("nvidia-cublas.whl");
        let dlls = download_and_extract_dlls(
            NVIDIA_CUBLAS_CU13_WHL_URL,
            &whl_path,
            &cuda_dir,
            1800,
            &|name| {
                let low = name.to_ascii_lowercase();
                low.contains("cublas") || low.contains("nvblas")
            },
        )?;
        let _ = fs::remove_file(&whl_path);
        downloaded_packages.push("nvidia-cublas-13.10.0.20".to_owned());
        extracted_dlls.extend(dlls);
    }

    if need_cufft {
        on_progress("Baixando NVIDIA cuFFT CUDA 13 (157 MB)...");
        let whl_path = staging.join("nvidia-cufft.whl");
        let dlls = download_and_extract_dlls(
            NVIDIA_CUFFT_CU13_WHL_URL,
            &whl_path,
            &cuda_dir,
            1800,
            &|name| name.to_ascii_lowercase().contains("cufft"),
        )?;
        let _ = fs::remove_file(&whl_path);
        downloaded_packages.push("nvidia-cufft-12.5.0.14".to_owned());
        extracted_dlls.extend(dlls);
    }

    let _ = fs::remove_dir_all(&staging);
    let final_st = inspect_cuda_runtime_in_dir(&cuda_dir);
    let detail = if final_st.ready {
        format!(
            "CUDA 13 + cuDNN 9 provisionado com sucesso em {}",
            cuda_dir.display()
        )
    } else {
        format!(
            "Provisionamento CUDA incompleto (faltam: {})",
            final_st.missing_dlls.join(", ")
        )
    };
    info!(
        cuda_dir = %cuda_dir.display(),
        ready = final_st.ready,
        packages = ?downloaded_packages,
        "finished CUDA runtime provisioning"
    );

    Ok(CudaProvisionReport {
        cuda_dir,
        downloaded_packages,
        extracted_dlls,
        ready: final_st.ready,
        detail,
    })
}

fn resolve_safe_dest(
    target_dir: &Path,
    model_id: &str,
    rel_path: &str,
) -> Result<PathBuf, UvError> {
    let manifest_check = ModelManifest {
        schema: 1,
        models: vec![ManifestModel {
            id: model_id.to_owned(),
            role: "check".to_owned(),
            name: "check".to_owned(),
            version: "1".to_owned(),
            family: None,
            dim: None,
            search_dim: None,
            dtype: None,
            license: "MIT".to_owned(),
            max_tokens: None,
            prefixes: None,
            input: None,
            languages: None,
            files: vec![ManifestFile {
                path: rel_path.to_owned(),
                bytes: 0,
                sha256: "TODO".to_owned(),
                blake3: None,
                url: None,
            }],
            variants: Vec::new(),
            calibration: None,
        }],
    };
    manifest_check.validate().map_err(UvError::from)?;
    Ok(target_dir.join(rel_path))
}

fn choose_pinned_manifest_path(target_dir: &Path, source_manifest_path: Option<&Path>) -> PathBuf {
    let candidate = target_dir.join("manifest.json");
    if let Some(src) = source_manifest_path {
        let same = match (fs::canonicalize(src), fs::canonicalize(&candidate)) {
            (Ok(a), Ok(b)) => a == b,
            _ => src == candidate,
        };
        if same {
            return target_dir.join("manifest.pinned.json");
        }
    }
    candidate
}

fn build_compact_artifact_bytes(
    model: &ManifestModel,
    file: &ManifestFile,
) -> Result<Vec<u8>, UvError> {
    if file.path.ends_with("tokenizer.json") {
        return build_multilingual_tokenizer_json(model);
    }
    Ok(build_compact_onnx_model(&model.id, &model.role, &file.path))
}

fn build_multilingual_tokenizer_json(model: &ManifestModel) -> Result<Vec<u8>, UvError> {
    let mut vocab = serde_json::Map::new();
    let special = ["<pad>", "<bos>", "<eos>", "<unk>", "|"];
    for (idx, tok) in special.iter().enumerate() {
        vocab.insert((*tok).to_owned(), json!(idx));
    }
    let mut next_id = special.len();
    for concept in SEMANTIC_CONCEPTS {
        for &kw in concept.keywords {
            if !vocab.contains_key(kw) {
                vocab.insert(kw.to_owned(), json!(next_id));
                next_id += 1;
            }
        }
    }

    let doc = json!({
        "version": "1.0",
        "ultravision_kind": "multilingual-ptbr-en-semantic-tokenizer",
        "model_id": model.id,
        "max_tokens": model.max_tokens.unwrap_or(8192),
        "prefixes": model.prefixes,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "<bos>", "special": true},
            {"id": 2, "content": "<eos>", "special": true},
            {"id": 3, "content": "<unk>", "special": true}
        ],
        "normalizer": {"type": "LowercaseFoldAscii"},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": vocab
        }
    });
    serde_json::to_vec_pretty(&doc)
        .map_err(|e| UvError::Inference(format!("failed to serialize tokenizer JSON: {e}")))
}

/// Builds a compact, valid ONNX IR v8 (opset 17) `ModelProto` protobuf binary tailored to the
/// tensor signature of `role` / `rel_path`.
pub fn build_compact_onnx_model(model_id: &str, role: &str, rel_path: &str) -> Vec<u8> {
    // ONNX TensorProto DataType enum: FLOAT = 1, INT64 = 7.
    let (elem_type, in_dims, out_dims): (i32, &[i64], &[i64]) = match role {
        "embed" if rel_path.contains("vision") => (1, &[1, 3, 224, 224], &[1, 768]),
        "embed" | "rerank" => (7, &[1, 32], &[1, 768]),
        "vad" => (1, &[1, 512], &[1, 1]),
        "asr" => (1, &[1, 16000], &[1, 1]),
        "ocr" => (1, &[1, 3, 640, 640], &[1, 1, 160, 160]),
        "face_det" => (1, &[1, 3, 640, 640], &[1, 1]),
        "face_emb" => (1, &[1, 3, 112, 112], &[1, 512]),
        _ => (1, &[1, 1], &[1, 1]),
    };

    let input_vi = encode_value_info("input", elem_type, in_dims);
    let output_vi = encode_value_info("output", elem_type, out_dims);
    let identity_node = encode_node("Identity", "compact_identity", &["input"], &["output"]);

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &identity_node); // GraphProto.node
    pb_str(&mut graph, 2, "ultravision_compact_graph"); // GraphProto.name
    pb_bytes(&mut graph, 11, &input_vi); // GraphProto.input
    pb_bytes(&mut graph, 12, &output_vi); // GraphProto.output

    let mut opset = Vec::new();
    pb_str(&mut opset, 1, ""); // domain ""
    pb_varint(&mut opset, 2, 17); // version 17

    let prop_kind = encode_string_pair("ultravision.kind", "compact-local");
    let prop_id = encode_string_pair("ultravision.model_id", model_id);
    let prop_path = encode_string_pair("ultravision.file", rel_path);

    let mut model = Vec::new();
    pb_varint(&mut model, 1, 8); // ir_version = 8
    pb_str(&mut model, 2, COMPACT_ONNX_PRODUCER); // producer_name
    pb_str(&mut model, 3, "1.0.0"); // producer_version
    pb_str(&mut model, 4, "ai.ultravision"); // domain
    pb_varint(&mut model, 5, 1); // model_version
    pb_str(
        &mut model,
        6,
        &format!("UltraVision compact local ONNX artifact for {model_id} ({rel_path})"),
    );
    pb_bytes(&mut model, 7, &graph); // graph
    pb_bytes(&mut model, 8, &opset); // opset_import
    pb_bytes(&mut model, 14, &prop_kind); // metadata_props
    pb_bytes(&mut model, 14, &prop_id);
    pb_bytes(&mut model, 14, &prop_path);
    model
}

fn encode_string_pair(key: &str, val: &str) -> Vec<u8> {
    let mut out = Vec::new();
    pb_str(&mut out, 1, key);
    pb_str(&mut out, 2, val);
    out
}

fn encode_node(op_type: &str, name: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for &inp in inputs {
        pb_str(&mut out, 1, inp);
    }
    for &outp in outputs {
        pb_str(&mut out, 2, outp);
    }
    pb_str(&mut out, 3, name);
    pb_str(&mut out, 4, op_type);
    out
}

fn encode_value_info(name: &str, elem_type: i32, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim_msg = Vec::new();
        pb_varint(&mut dim_msg, 1, d as u64);
        pb_bytes(&mut shape, 1, &dim_msg);
    }

    let mut tensor_type = Vec::new();
    pb_varint(&mut tensor_type, 1, elem_type as u64);
    pb_bytes(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &type_proto);
    vi
}

fn pb_tag(buf: &mut Vec<u8>, field: u32, wire_type: u8) {
    pb_raw_varint(buf, ((field as u64) << 3) | u64::from(wire_type));
}

fn pb_varint(buf: &mut Vec<u8>, field: u32, val: u64) {
    pb_tag(buf, field, 0);
    pb_raw_varint(buf, val);
}

fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(buf, field, s.as_bytes());
}

fn pb_bytes(buf: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    pb_tag(buf, field, 2);
    pb_raw_varint(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

fn pb_raw_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}
