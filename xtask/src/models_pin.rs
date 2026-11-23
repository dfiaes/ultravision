//! Lossless pinning of `models/manifest.json`.
//!
//! The manifest carries provenance that xtask does not model (`variants`,
//! `calibration`, `blake3`, `url`, ...). `models pin` must only refresh the
//! computed `bytes`, `sha256` and (when already present) `blake3` fields, so
//! this module round-trips the document through an order-preserving JSON tree
//! instead of a narrow shadow struct.

use std::fmt;
use std::fs;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

/// JSON value that keeps object keys in document order.
///
/// `serde_json::Value` stores objects in a `BTreeMap` (alphabetical order), which
/// would rewrite the whole manifest even when nothing but a hash changed. This
/// tree preserves key order and unknown fields verbatim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LosslessJson {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<LosslessJson>),
    Object(Vec<(String, LosslessJson)>),
}

impl LosslessJson {
    #[cfg(test)]
    fn as_array(&self) -> Option<&[LosslessJson]> {
        match self {
            LosslessJson::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_array_mut(&mut self) -> Option<&mut Vec<LosslessJson>> {
        match self {
            LosslessJson::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            LosslessJson::String(text) => Some(text),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&[(String, LosslessJson)]> {
        match self {
            LosslessJson::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn as_object_mut(&mut self) -> Option<&mut Vec<(String, LosslessJson)>> {
        match self {
            LosslessJson::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&LosslessJson> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, value)| value)
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut LosslessJson> {
        self.as_object_mut()?
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, value)| value)
    }

    fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Replace an existing key in place, or append a new one at the end.
    ///
    /// Never reorders existing keys, so unchanged entries keep their layout.
    fn set(&mut self, key: &str, value: LosslessJson) {
        let Some(entries) = self.as_object_mut() else {
            return;
        };
        if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| k == key) {
            *slot = value;
        } else {
            entries.push((key.to_string(), value));
        }
    }
}

impl Serialize for LosslessJson {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            LosslessJson::Null => serializer.serialize_unit(),
            LosslessJson::Bool(value) => serializer.serialize_bool(*value),
            LosslessJson::Number(value) => value.serialize(serializer),
            LosslessJson::String(value) => serializer.serialize_str(value),
            LosslessJson::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            LosslessJson::Object(entries) => {
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in entries {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for LosslessJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonVisitor;

        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = LosslessJson;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
                Ok(LosslessJson::Bool(value))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(LosslessJson::Number(value.into()))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(LosslessJson::Number(value.into()))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
                serde_json::Number::from_f64(value)
                    .map(LosslessJson::Number)
                    .ok_or_else(|| E::custom("JSON number is not finite"))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(LosslessJson::String(value.to_string()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(LosslessJson::String(value))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(LosslessJson::Null)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(LosslessJson::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(LosslessJson::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((key, value)) = map.next_entry::<String, LosslessJson>()? {
                    entries.push((key, value));
                }
                Ok(LosslessJson::Object(entries))
            }
        }

        deserializer.deserialize_any(JsonVisitor)
    }
}

/// Result of pinning a manifest, used for user-facing logging.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct PinReport {
    /// `(relative path, bytes)` for every file entry that was hashed.
    pub(crate) updated: Vec<(String, u64)>,
    /// `"<model id> (<relative path>)"` for every file that is not on disk.
    pub(crate) missing: Vec<String>,
}

/// Recompute `bytes`, `sha256` and (when present) `blake3` for every file under
/// `models_dir`, leaving every other field untouched.
///
/// Missing files are recorded in [`PinReport::missing`]; when `allow_missing` is
/// false the first such file makes the whole call fail before anything is written.
pub(crate) fn pin_manifest_value(
    manifest: &mut LosslessJson,
    models_dir: &Path,
    allow_missing: bool,
) -> Result<PinReport> {
    let mut report = PinReport::default();

    let models = manifest
        .get_mut("models")
        .and_then(LosslessJson::as_array_mut)
        .context("models/manifest.json must contain a `models` array")?;

    for model in models.iter_mut() {
        let model_id = model
            .get("id")
            .and_then(LosslessJson::as_str)
            .unwrap_or("<unknown>")
            .to_string();

        pin_files_in(model, models_dir, &model_id, &mut report)?;

        if let Some(variants) = model
            .get_mut("variants")
            .and_then(LosslessJson::as_array_mut)
        {
            for variant in variants.iter_mut() {
                pin_files_in(variant, models_dir, &model_id, &mut report)?;
            }
        }
    }

    if !report.missing.is_empty() && !allow_missing {
        bail!(
            "{} model file(s) missing; re-run with --allow-missing or place weights under models/:\n  - {}",
            report.missing.len(),
            report.missing.join("\n  - ")
        );
    }

    Ok(report)
}

fn pin_files_in(
    container: &mut LosslessJson,
    models_dir: &Path,
    model_id: &str,
    report: &mut PinReport,
) -> Result<()> {
    let files = container
        .get_mut("files")
        .and_then(LosslessJson::as_array_mut)
        .with_context(|| format!("model `{model_id}` is missing a `files` array"))?;

    for file in files.iter_mut() {
        pin_file_entry(file, models_dir, model_id, report)?;
    }

    Ok(())
}

fn pin_file_entry(
    file: &mut LosslessJson,
    models_dir: &Path,
    model_id: &str,
    report: &mut PinReport,
) -> Result<()> {
    let rel_path = file
        .get("path")
        .and_then(LosslessJson::as_str)
        .with_context(|| format!("model `{model_id}` has a file entry without a string `path`"))?
        .to_string();

    let full_path = models_dir.join(&rel_path);
    if !full_path.is_file() {
        report.missing.push(format!("{model_id} ({rel_path})"));
        return Ok(());
    }

    let keep_blake3 = file.contains_key("blake3");
    let hashes = hash_file(&full_path, keep_blake3)
        .with_context(|| format!("failed to hash {}", full_path.display()))?;

    file.set("bytes", LosslessJson::Number(hashes.bytes.into()));
    file.set("sha256", LosslessJson::String(hashes.sha256));
    if keep_blake3 && let Some(blake3) = hashes.blake3 {
        file.set("blake3", LosslessJson::String(blake3));
    }

    report.updated.push((rel_path, hashes.bytes));
    Ok(())
}

struct FileHashes {
    bytes: u64,
    sha256: String,
    blake3: Option<String>,
}

fn hash_file(path: &Path, with_blake3: bool) -> Result<FileHashes> {
    let mut file = fs::File::open(path)?;
    let mut sha = Sha256::new();
    let mut blake3 = with_blake3.then(blake3::Hasher::new);
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;

    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        sha.update(&buf[..read]);
        if let Some(hasher) = blake3.as_mut() {
            hasher.update(&buf[..read]);
        }
        total += read as u64;
    }

    Ok(FileHashes {
        bytes: total,
        sha256: hex::encode(sha.finalize()),
        blake3: blake3.map(|hasher| hasher.finalize().to_hex().to_string()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Minimal temp directory: `tempfile` is not a dependency of xtask.
    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "uv-xtask-models-pin-{}-{unique}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write(&self, rel: &str, contents: &[u8]) {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).expect("create fixture parent");
            }
            fs::write(full, contents).expect("write fixture file");
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn parse(text: &str) -> LosslessJson {
        serde_json::from_str(text).expect("parse fixture manifest")
    }

    fn serialize(value: &LosslessJson) -> String {
        serde_json::to_string_pretty(value).expect("serialize fixture manifest")
    }

    fn sha256_hex(contents: &[u8]) -> String {
        hex::encode(Sha256::digest(contents))
    }

    fn blake3_hex(contents: &[u8]) -> String {
        blake3::hash(contents).to_hex().to_string()
    }

    fn index_of(text: &str, needle: &str) -> usize {
        text.find(needle)
            .unwrap_or_else(|| panic!("`{needle}` not found in manifest:\n{text}"))
    }

    const FIXTURE: &str = r#"{
  "schema": 1,
  "models": [
    {
      "id": "fixture.embed@1.0@int8",
      "role": "embed",
      "name": "Fixture",
      "version": "1.0.0",
      "license": "Apache-2.0",
      "files": [
        {
          "path": "text/model.bin",
          "bytes": 1,
          "sha256": "stale",
          "blake3": "stale",
          "url": "https://example.invalid/model.bin",
          "origin": "fixture"
        }
      ],
      "variants": [
        {
          "dtype": "fp16",
          "files": [
            {
              "path": "text/model_fp16.bin",
              "bytes": 1,
              "sha256": "stale",
              "url": "https://example.invalid/model_fp16.bin"
            }
          ]
        }
      ],
      "calibration": {
        "version": "1.0",
        "logit_scale": 100.0,
        "logit_bias": -10.0,
        "threshold": 0.5
      }
    }
  ]
}
"#;

    #[test]
    fn pin_preserves_unknown_fields_and_key_order() {
        let dir = TestDir::new();
        let main_bytes = b"ultavision-pin-main\n";
        let variant_bytes = b"ultavision-pin-fp16\n";
        dir.write("text/model.bin", main_bytes);
        dir.write("text/model_fp16.bin", variant_bytes);

        let mut manifest = parse(FIXTURE);
        let report = pin_manifest_value(&mut manifest, dir.path(), false).expect("pin fixture");

        assert_eq!(
            report.updated,
            vec![
                ("text/model.bin".to_string(), main_bytes.len() as u64),
                (
                    "text/model_fp16.bin".to_string(),
                    variant_bytes.len() as u64
                ),
            ]
        );
        assert!(report.missing.is_empty());

        let file = manifest
            .get_mut("models")
            .and_then(LosslessJson::as_array_mut)
            .map(|models| &mut models[0])
            .expect("models[0]");
        let main_file = &file.get("files").and_then(LosslessJson::as_array).unwrap()[0];
        assert_eq!(
            main_file.get("bytes"),
            Some(&LosslessJson::Number((main_bytes.len() as u64).into()))
        );
        assert_eq!(
            main_file.get("sha256").and_then(LosslessJson::as_str),
            Some(sha256_hex(main_bytes).as_str())
        );
        assert_eq!(
            main_file.get("blake3").and_then(LosslessJson::as_str),
            Some(blake3_hex(main_bytes).as_str())
        );
        assert_eq!(
            main_file.get("url").and_then(LosslessJson::as_str),
            Some("https://example.invalid/model.bin")
        );
        assert_eq!(
            main_file.get("origin").and_then(LosslessJson::as_str),
            Some("fixture")
        );

        let variant = &file
            .get("variants")
            .and_then(LosslessJson::as_array)
            .unwrap()[0];
        let variant_file = &variant
            .get("files")
            .and_then(LosslessJson::as_array)
            .unwrap()[0];
        assert_eq!(
            variant_file.get("sha256").and_then(LosslessJson::as_str),
            Some(sha256_hex(variant_bytes).as_str())
        );
        // `blake3` was absent and must stay absent.
        assert!(variant_file.get("blake3").is_none());
        assert!(variant_file.get("url").is_some());

        let calibration = file.get("calibration").expect("calibration kept");
        assert_eq!(
            calibration.get("logit_scale"),
            Some(&LosslessJson::Number(
                serde_json::Number::from_f64(100.0).unwrap()
            ))
        );

        // Key order is preserved (no alphabetical reordering) and no key is dropped.
        let rendered = serialize(&manifest);
        assert!(index_of(&rendered, "\"schema\"") < index_of(&rendered, "\"models\""));
        assert!(index_of(&rendered, "\"id\"") < index_of(&rendered, "\"role\""));
        assert!(index_of(&rendered, "\"role\"") < index_of(&rendered, "\"license\""));
        assert!(index_of(&rendered, "\"path\"") < index_of(&rendered, "\"bytes\""));
        assert!(index_of(&rendered, "\"bytes\"") < index_of(&rendered, "\"sha256\""));
        assert!(index_of(&rendered, "\"sha256\"") < index_of(&rendered, "\"blake3\""));
        assert!(index_of(&rendered, "\"blake3\"") < index_of(&rendered, "\"url\""));
        assert!(index_of(&rendered, "\"variants\"") < index_of(&rendered, "\"calibration\""));
        assert!(rendered.contains("https://example.invalid/model_fp16.bin"));
        assert!(rendered.contains("\"origin\": \"fixture\""));
    }

    #[test]
    fn missing_file_skips_with_allow_missing_and_fails_without_it() {
        let dir = TestDir::new();
        let present = b"present\n";
        dir.write("text/model.bin", present);

        let mut strict = parse(FIXTURE);
        let error = pin_manifest_value(&mut strict, dir.path(), false)
            .expect_err("strict pin must fail on missing files");
        let message = error.to_string();
        assert!(message.contains("1 model file(s) missing"), "{message}");
        assert!(message.contains("text/model_fp16.bin"), "{message}");

        let mut lenient = parse(FIXTURE);
        let report =
            pin_manifest_value(&mut lenient, dir.path(), true).expect("lenient pin succeeds");
        assert_eq!(report.updated.len(), 1);
        assert_eq!(
            report.missing,
            vec!["fixture.embed@1.0@int8 (text/model_fp16.bin)".to_string()]
        );

        // The present file was refreshed, the absent one kept its old values.
        let models = lenient
            .get_mut("models")
            .and_then(LosslessJson::as_array_mut)
            .expect("models");
        let main_file = &models[0]
            .get("files")
            .and_then(LosslessJson::as_array)
            .unwrap()[0];
        assert_eq!(
            main_file.get("sha256").and_then(LosslessJson::as_str),
            Some(sha256_hex(present).as_str())
        );
        let variant_file = &models[0]
            .get("variants")
            .and_then(LosslessJson::as_array)
            .unwrap()[0]
            .get("files")
            .and_then(LosslessJson::as_array)
            .unwrap()[0];
        assert_eq!(
            variant_file.get("sha256").and_then(LosslessJson::as_str),
            Some("stale")
        );
        assert_eq!(
            variant_file.get("bytes"),
            Some(&LosslessJson::Number(1u64.into()))
        );
    }

    #[test]
    fn duplicate_paths_are_updated_consistently() {
        let dir = TestDir::new();
        let contents = b"shared weights\n";
        dir.write("shared/weights.onnx", contents);

        let mut manifest = parse(
            r#"{
  "schema": 1,
  "models": [
    {
      "id": "dup.a",
      "license": "MIT",
      "files": [
        { "path": "shared/weights.onnx", "bytes": 0, "sha256": "stale-a" }
      ]
    },
    {
      "id": "dup.b",
      "license": "MIT",
      "files": [
        { "path": "shared/weights.onnx", "bytes": 0, "sha256": "stale-b" }
      ]
    }
  ]
}
"#,
        );

        let report = pin_manifest_value(&mut manifest, dir.path(), false).expect("pin duplicates");
        assert_eq!(report.updated.len(), 2);
        assert!(report.missing.is_empty());

        let models = manifest
            .get_mut("models")
            .and_then(LosslessJson::as_array_mut)
            .expect("models");
        for model in models {
            let file = &model.get("files").and_then(LosslessJson::as_array).unwrap()[0];
            assert_eq!(
                file.get("sha256").and_then(LosslessJson::as_str),
                Some(sha256_hex(contents).as_str())
            );
            assert_eq!(
                file.get("bytes"),
                Some(&LosslessJson::Number((contents.len() as u64).into()))
            );
        }
    }

    #[test]
    fn manifest_without_models_array_is_rejected() {
        let dir = TestDir::new();
        let mut manifest = parse(r#"{ "schema": 1 }"#);
        let error = pin_manifest_value(&mut manifest, dir.path(), true)
            .expect_err("manifest without models must fail");
        assert!(error.to_string().contains("`models` array"), "{error}");
    }

    #[test]
    fn real_manifest_keeps_models_and_every_entry_has_a_license() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .join("models")
            .join("manifest.json");
        let raw = fs::read_to_string(&manifest_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", manifest_path.display()));
        let manifest = parse(&raw);

        let models = manifest
            .get("models")
            .unwrap_or_else(|| panic!("{} has no `models`", manifest_path.display()));
        let LosslessJson::Array(models) = models else {
            panic!("`models` must be an array");
        };
        assert!(!models.is_empty(), "`models` must not be empty");
        for model in models {
            let id = model
                .get("id")
                .and_then(LosslessJson::as_str)
                .unwrap_or("?");
            assert!(
                model
                    .get("license")
                    .and_then(LosslessJson::as_str)
                    .is_some_and(|license| !license.is_empty()),
                "model `{id}` must keep its license"
            );
        }
    }

    #[test]
    fn real_manifest_round_trips_byte_for_byte() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .join("models")
            .join("manifest.json");
        let raw = fs::read_to_string(&manifest_path).expect("read models/manifest.json");
        let mut rendered = serialize(&parse(&raw));
        if raw.ends_with('\n') {
            rendered.push('\n');
        }
        assert_eq!(rendered, raw, "pin must not reformat models/manifest.json");
    }
}
