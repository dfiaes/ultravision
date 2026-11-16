//! Evaluation review queue (F3.12): fast human review of the frozen set built by
//! `uv-cli eval build` (F3.1).
//!
//! The queue is file based and deliberately dependency-light: it reads `manifest.json`,
//! `queries.jsonl` (falling back to `queries.draft.jsonl` while the queries were not promoted
//! yet), `labels.jsonl`, `labels.draft.jsonl` and detects `frozen.json` with `std::fs` only.
//! No SQL, no models, no network. Grades are graded relevance `0..=3`; `save_labels()` writes
//! `labels.jsonl` through a `tmp` + rename swap and refuses to write into a frozen set.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use uv_core::UvError;

/// Highest graded relevance accepted by the review queue.
pub const MAX_GRADE: u8 = 3;

/// `manifest.json` as read by the review queue; provenance fields are ignored.
#[derive(Debug, Deserialize)]
struct ReviewManifest {
    #[serde(default)]
    entries: Vec<ReviewManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ReviewManifestEntry {
    neutral: String,
    #[serde(default)]
    kind: String,
}

/// One line of `queries.jsonl` / `queries.draft.jsonl` (draft-only fields are ignored).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct ReviewQuery {
    pub id: String,
    pub query: String,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub split: String,
    #[serde(default)]
    pub negative: bool,
}

/// One line of `labels.jsonl` / `labels.draft.jsonl`: graded relevance of a media for a query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewLabel {
    pub query_id: String,
    pub media: String,
    pub grade: u8,
    #[serde(default)]
    pub source: String,
}

/// One `(query, media)` pair in review order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReviewItem {
    pub query_id: String,
    pub media: String,
}

/// Human-readable label for a graded relevance value (0..=3).
#[must_use]
pub fn grade_label(grade: u8) -> &'static str {
    match grade {
        0 => "irrelevante",
        1 => "pouco relevante",
        2 => "relevante",
        _ => "muito relevante",
    }
}

fn invalid(message: impl Into<String>) -> UvError {
    UvError::InvalidInput(message.into())
}

fn key_of(query_id: &str, media: &str) -> (String, String) {
    (query_id.to_owned(), media.to_owned())
}

/// Rejects anything that is not a single plain file name inside `media/`.
fn validate_media_name(name: &str) -> Result<String, UvError> {
    let trimmed = name.trim();
    let mut components = Path::new(trimmed).components();
    let single_normal =
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || !single_normal
    {
        return Err(invalid(format!(
            "mídia fora do conjunto (path traversal): {name:?}"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Open evaluation set ready for human review.
#[derive(Debug)]
pub struct EvalReviewSet {
    dir: PathBuf,
    is_frozen: bool,
    queries: Vec<ReviewQuery>,
    query_by_id: BTreeMap<String, usize>,
    media_kind: BTreeMap<String, String>,
    items: Vec<ReviewItem>,
    /// Human-reviewed grades (also seeded from an existing `labels.jsonl`).
    grades: BTreeMap<(String, String), u8>,
    /// Original source of every seeded label, preserved when the item was not touched here.
    sources: BTreeMap<(String, String), String>,
    /// AI prelabels read from `labels.draft.jsonl` (`source == "ai_prelabel"`).
    prelabels: BTreeMap<(String, String), u8>,
    /// Items whose grade was set or accepted during this session.
    touched: BTreeSet<(String, String)>,
    cursor: usize,
}

impl EvalReviewSet {
    /// Opens a set directory, validating the manifest, queries and labels.
    ///
    /// `queries.jsonl` is preferred; while the reviewed list does not exist yet the queue reads
    /// `queries.draft.jsonl` (same line format), so the review can start right after `eval build`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, UvError> {
        let dir = dir.as_ref().to_path_buf();
        if !dir.is_dir() {
            return Err(invalid(format!(
                "conjunto não encontrado: {}",
                dir.display()
            )));
        }

        let manifest: ReviewManifest = read_json(&dir.join("manifest.json"), "manifest.json")?;
        if manifest.entries.is_empty() {
            return Err(invalid(format!(
                "manifest.json sem mídia em {}: rode uv-cli eval build",
                dir.display()
            )));
        }
        let mut media_kind: BTreeMap<String, String> = BTreeMap::new();
        for entry in &manifest.entries {
            let neutral = validate_media_name(&entry.neutral)?;
            if media_kind
                .insert(neutral.clone(), entry.kind.clone())
                .is_some()
            {
                return Err(invalid(format!("manifest.json repete a mídia {neutral}")));
            }
        }

        let queries = load_queries(&dir)?;
        let mut query_by_id = BTreeMap::new();
        for (index, query) in queries.iter().enumerate() {
            if query.id.trim().is_empty() {
                return Err(invalid("queries.jsonl tem consulta sem id"));
            }
            if query_by_id.insert(query.id.clone(), index).is_some() {
                return Err(invalid(format!(
                    "queries.jsonl tem ids duplicados: {}",
                    query.id
                )));
            }
        }

        let mut grades = BTreeMap::new();
        let mut sources = BTreeMap::new();
        for label in load_labels(&dir.join("labels.jsonl"))? {
            let key = validate_label(&label, &query_by_id, &media_kind)?;
            if grades.insert(key.clone(), label.grade).is_some() {
                return Err(invalid(format!(
                    "labels.jsonl repete {} para a consulta {}",
                    key.1, key.0
                )));
            }
            let source = if label.source.trim().is_empty() {
                "human".to_owned()
            } else {
                label.source
            };
            sources.insert(key, source);
        }

        let mut prelabels = BTreeMap::new();
        for label in load_labels(&dir.join("labels.draft.jsonl"))? {
            if label.source != "ai_prelabel" {
                continue;
            }
            let key = validate_label(&label, &query_by_id, &media_kind)?;
            if prelabels.insert(key.clone(), label.grade).is_some() {
                return Err(invalid(format!(
                    "labels.draft.jsonl repete {} para a consulta {}",
                    key.1, key.0
                )));
            }
        }

        let mut media_by_query: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (query_id, media) in prelabels.keys().chain(grades.keys()) {
            media_by_query
                .entry(query_id.as_str())
                .or_default()
                .insert(media.as_str());
        }
        let mut items = Vec::new();
        for query in &queries {
            if let Some(media) = media_by_query.get(query.id.as_str()) {
                for neutral in media {
                    items.push(ReviewItem {
                        query_id: query.id.clone(),
                        media: (*neutral).to_owned(),
                    });
                }
            }
        }

        // Start on the first item that still has no human grade; fall back to the first one.
        let cursor = items
            .iter()
            .position(|item| !grades.contains_key(&key_of(&item.query_id, &item.media)))
            .unwrap_or(0);

        Ok(Self {
            is_frozen: dir.join("frozen.json").is_file(),
            dir,
            queries,
            query_by_id,
            media_kind,
            items,
            grades,
            sources,
            prelabels,
            touched: BTreeSet::new(),
            cursor,
        })
    }

    /// Directory of the opened set.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// `true` when `frozen.json` exists: the set is read-only for the review queue.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.is_frozen
    }

    /// Number of `(query, media)` pairs in the queue.
    #[must_use]
    pub fn total(&self) -> usize {
        self.items.len()
    }

    /// Number of items with a human grade (seeded from `labels.jsonl` or set here).
    #[must_use]
    pub fn reviewed(&self) -> usize {
        self.grades.len()
    }

    /// Queries in set order (used by the query selector).
    #[must_use]
    pub fn queries(&self) -> &[ReviewQuery] {
        &self.queries
    }

    /// Current position in the queue.
    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Current `(query, media)` pair, if the queue is not empty.
    #[must_use]
    pub fn current(&self) -> Option<&ReviewItem> {
        self.items.get(self.cursor)
    }

    /// Current query metadata.
    #[must_use]
    pub fn current_query(&self) -> Option<&ReviewQuery> {
        let item = self.current()?;
        let index = *self.query_by_id.get(&item.query_id)?;
        self.queries.get(index)
    }

    /// Current media neutral file name.
    #[must_use]
    pub fn current_media(&self) -> Option<&str> {
        self.current().map(|item| item.media.as_str())
    }

    /// Current human grade, if the item was already reviewed.
    #[must_use]
    pub fn current_grade(&self) -> Option<u8> {
        let item = self.current()?;
        self.grade(&item.query_id, &item.media)
    }

    /// AI prelabel for the current item, if the draft carries one.
    #[must_use]
    pub fn current_prelabel(&self) -> Option<u8> {
        let item = self.current()?;
        self.prelabel(&item.query_id, &item.media)
    }

    /// Media kind (`photo`, `video`, ...) from the manifest.
    #[must_use]
    pub fn media_kind(&self, media: &str) -> Option<&str> {
        self.media_kind.get(media).map(String::as_str)
    }

    /// AI prelabel for any `(query, media)` pair; never invented when absent.
    #[must_use]
    pub fn prelabel(&self, query_id: &str, media: &str) -> Option<u8> {
        self.prelabels.get(&key_of(query_id, media)).copied()
    }

    /// Human grade for any `(query, media)` pair.
    #[must_use]
    pub fn grade(&self, query_id: &str, media: &str) -> Option<u8> {
        self.grades.get(&key_of(query_id, media)).copied()
    }

    /// Absolute path of a media file, refusing anything outside `media/` of this set.
    pub fn media_path(&self, media: &str) -> Result<PathBuf, UvError> {
        let neutral = validate_media_name(media)?;
        if !self.media_kind.contains_key(&neutral) {
            return Err(invalid(format!("mídia fora do conjunto: {media}")));
        }
        Ok(self.dir.join("media").join(neutral))
    }

    /// Grades the current item with `grade` (`0..=3`).
    pub fn set_grade(&mut self, grade: u8) -> Result<(), UvError> {
        if grade > MAX_GRADE {
            return Err(invalid(format!(
                "relevância inválida ({grade}) para {}: use 0..={MAX_GRADE}",
                self.current_media().unwrap_or("item atual")
            )));
        }
        let key = self.current_key()?;
        self.ensure_writable()?;
        self.grades.insert(key.clone(), grade);
        self.touched.insert(key);
        Ok(())
    }

    /// Accepts the AI prelabel of the current item; fails when the draft has none.
    pub fn accept_prelabel(&mut self) -> Result<u8, UvError> {
        let key = self.current_key()?;
        self.ensure_writable()?;
        let Some(grade) = self.prelabels.get(&key).copied() else {
            return Err(invalid(format!(
                "sem pré-rótulo de IA para {} na consulta {}: escolha uma nota 0..={MAX_GRADE}",
                key.1, key.0
            )));
        };
        self.grades.insert(key.clone(), grade);
        self.touched.insert(key);
        Ok(grade)
    }

    /// Moves to the next item; returns `false` at the end of the queue.
    ///
    /// Named `next` to match the queue vocabulary (F3.12); the queue is not an `Iterator`.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> bool {
        if self.cursor + 1 < self.items.len() {
            self.cursor += 1;
            true
        } else {
            false
        }
    }

    /// Moves to the previous item; returns `false` at the start of the queue.
    pub fn prev(&mut self) -> bool {
        if self.cursor > 0 {
            self.cursor -= 1;
            true
        } else {
            false
        }
    }

    /// Jumps to a specific `(query, media)` pair.
    pub fn jump_to(&mut self, query_id: &str, media: &str) -> Result<(), UvError> {
        let media = validate_media_name(media)?;
        let index = self
            .items
            .iter()
            .position(|item| item.query_id == query_id && item.media == media)
            .ok_or_else(|| {
                invalid(format!(
                    "item ({query_id}, {media}) não está na fila de revisão"
                ))
            })?;
        self.cursor = index;
        Ok(())
    }

    /// Jumps to the first item of a query (used by the query selector).
    pub fn jump_to_query(&mut self, query_id: &str) -> Result<(), UvError> {
        let index = self
            .items
            .iter()
            .position(|item| item.query_id == query_id)
            .ok_or_else(|| {
                invalid(format!(
                    "consulta {query_id} não tem mídia na fila de revisão"
                ))
            })?;
        self.cursor = index;
        Ok(())
    }

    /// Writes `labels.jsonl` atomically (`labels.jsonl.tmp` + rename) and returns the line count.
    ///
    /// Items touched in this session are written with `source: "human"`; labels loaded from an
    /// existing file keep their original source unless they were edited here.
    pub fn save_labels(&self) -> Result<usize, UvError> {
        self.ensure_writable()?;
        let path = self.dir.join("labels.jsonl");
        let tmp = self.dir.join("labels.jsonl.tmp");
        let labels: Vec<ReviewLabel> = self
            .grades
            .iter()
            .map(|(key, grade)| {
                let source = if self.touched.contains(key) {
                    "human"
                } else {
                    self.sources.get(key).map(String::as_str).unwrap_or("human")
                };
                ReviewLabel {
                    query_id: key.0.clone(),
                    media: key.1.clone(),
                    grade: *grade,
                    source: source.to_owned(),
                }
            })
            .collect();

        {
            let file = File::create(&tmp)?;
            let mut writer = BufWriter::new(file);
            for label in &labels {
                serde_json::to_writer(&mut writer, label).map_err(|error| {
                    invalid(format!("erro ao serializar labels.jsonl: {error}"))
                })?;
                writer.write_all(b"\n")?;
            }
            writer.flush()?;
            writer.get_ref().sync_all()?;
        }
        fs::rename(&tmp, &path).map_err(|error| {
            invalid(format!(
                "falha ao substituir {} (temporário mantido em {}): {error}",
                path.display(),
                tmp.display()
            ))
        })?;
        Ok(labels.len())
    }

    fn current_key(&self) -> Result<(String, String), UvError> {
        let item = self
            .current()
            .ok_or_else(|| invalid("fila de revisão vazia: nenhum item para revisar"))?;
        Ok(key_of(&item.query_id, &item.media))
    }

    fn ensure_writable(&self) -> Result<(), UvError> {
        if self.is_frozen {
            return Err(invalid(format!(
                "conjunto congelado ({}): somente leitura; edite uma cópia do conjunto para revisar",
                self.dir.join("frozen.json").display()
            )));
        }
        Ok(())
    }
}

fn validate_label(
    label: &ReviewLabel,
    query_by_id: &BTreeMap<String, usize>,
    media_kind: &BTreeMap<String, String>,
) -> Result<(String, String), UvError> {
    if !query_by_id.contains_key(&label.query_id) {
        return Err(invalid(format!(
            "rótulo referencia consulta desconhecida: {}",
            label.query_id
        )));
    }
    let neutral = validate_media_name(&label.media)?;
    if !media_kind.contains_key(&neutral) {
        return Err(invalid(format!(
            "rótulo referencia mídia fora do conjunto: {}",
            label.media
        )));
    }
    if label.grade > MAX_GRADE {
        return Err(invalid(format!(
            "relevância inválida ({}) para {neutral} em {}: use 0..={MAX_GRADE}",
            label.grade, label.query_id
        )));
    }
    Ok(key_of(&label.query_id, &neutral))
}

fn load_queries(dir: &Path) -> Result<Vec<ReviewQuery>, UvError> {
    let reviewed = dir.join("queries.jsonl");
    let draft = dir.join("queries.draft.jsonl");
    let path = if reviewed.is_file() && fs::metadata(&reviewed)?.len() > 0 {
        reviewed
    } else {
        draft
    };
    if !path.is_file() {
        return Err(invalid(format!(
            "queries.jsonl/queries.draft.jsonl ausente em {}: rode uv-cli eval build",
            dir.display()
        )));
    }
    let queries: Vec<ReviewQuery> = read_jsonl(&path)?;
    if queries.is_empty() {
        return Err(invalid(format!(
            "{} está vazio: nenhuma consulta para revisar",
            path.display()
        )));
    }
    Ok(queries)
}

fn load_labels(path: &Path) -> Result<Vec<ReviewLabel>, UvError> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    read_jsonl(path)
}

fn read_json<T: DeserializeOwned>(path: &Path, label: &str) -> Result<T, UvError> {
    if !path.is_file() {
        return Err(invalid(format!(
            "{label} ausente em {}: rode uv-cli eval build",
            path.parent().unwrap_or_else(|| Path::new(".")).display()
        )));
    }
    let raw = fs::read_to_string(path)?;
    serde_json::from_str(&raw).map_err(|error| invalid(format!("{label} inválido: {error}")))
}

fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>, UvError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed).map_err(|error| {
            invalid(format!(
                "JSONL inválido na linha {} de {}: {error}",
                index + 1,
                path.display()
            ))
        })?;
        out.push(item);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempSet {
        path: PathBuf,
    }

    impl TempSet {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock")
                .as_nanos();
            let path = std::env::temp_dir().join(format!("uv_review_{name}_{nanos}"));
            fs::create_dir_all(path.join("media")).expect("create temp set");
            Self { path }
        }

        fn write(&self, file: &str, content: &str) {
            fs::write(self.path.join(file), content).expect("write set file");
        }

        fn dir(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempSet {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn manifest_json(entries: &[(&str, &str)]) -> String {
        serde_json::json!({
            "version": 1,
            "seed": 42,
            "count": entries.len(),
            "entries": entries
                .iter()
                .map(|(neutral, kind)| serde_json::json!({
                    "neutral": neutral,
                    "kind": kind,
                    "rel_path": format!("photos/{neutral}"),
                    "sha256": "0",
                }))
                .collect::<Vec<_>>(),
        })
        .to_string()
    }

    fn queries_jsonl(queries: &[(&str, &str)]) -> String {
        queries
            .iter()
            .map(|(id, text)| {
                serde_json::json!({
                    "id": id,
                    "query": text,
                    "lang": "pt-BR",
                    "split": "dev",
                    "negative": false,
                })
                .to_string()
                    + "\n"
            })
            .collect()
    }

    fn labels_jsonl(labels: &[(&str, &str, u8, &str)]) -> String {
        labels
            .iter()
            .map(|(query_id, media, grade, source)| {
                serde_json::json!({
                    "query_id": query_id,
                    "media": media,
                    "grade": grade,
                    "source": source,
                })
                .to_string()
                    + "\n"
            })
            .collect()
    }

    /// Two media, one query, two AI prelabels and an empty `labels.jsonl`.
    fn sample_set(name: &str) -> TempSet {
        let set = TempSet::new(name);
        set.write(
            "manifest.json",
            &manifest_json(&[("m0001.jpg", "photo"), ("m0002.jpg", "photo")]),
        );
        set.write(
            "queries.jsonl",
            &queries_jsonl(&[("q001", "pôr do sol na praia")]),
        );
        set.write(
            "labels.draft.jsonl",
            &labels_jsonl(&[
                ("q001", "m0001.jpg", 3, "ai_prelabel"),
                ("q001", "m0002.jpg", 1, "ai_prelabel"),
            ]),
        );
        set.write("labels.jsonl", "");
        set
    }

    #[test]
    fn open_reads_manifest_queries_and_prelabels() {
        let set = sample_set("open");
        let review = EvalReviewSet::open(set.dir()).expect("open set");

        assert!(!review.is_frozen());
        assert_eq!(review.total(), 2);
        assert_eq!(review.reviewed(), 0);
        assert_eq!(review.queries().len(), 1);
        assert_eq!(review.current_media(), Some("m0001.jpg"));
        assert_eq!(review.current_prelabel(), Some(3));
        assert_eq!(review.current_grade(), None);
        assert_eq!(review.media_kind("m0001.jpg"), Some("photo"));
        assert_eq!(review.prelabel("q001", "m0002.jpg"), Some(1));
        assert_eq!(review.prelabel("q999", "m0001.jpg"), None);
        assert_eq!(
            review.media_path("m0001.jpg").expect("media path"),
            set.dir().join("media").join("m0001.jpg")
        );
        assert!(review.media_path("../evil.jpg").is_err());
    }

    #[test]
    fn draft_queries_are_used_before_the_reviewed_list_exists() {
        let set = TempSet::new("draft");
        set.write(
            "manifest.json",
            &manifest_json(&[("m0001.jpg", "photo"), ("m0002.jpg", "photo")]),
        );
        set.write(
            "queries.draft.jsonl",
            &queries_jsonl(&[("q001", "dog on the beach")]),
        );
        set.write(
            "labels.draft.jsonl",
            &labels_jsonl(&[("q001", "m0001.jpg", 2, "ai_prelabel")]),
        );
        set.write("labels.jsonl", "");

        let review = EvalReviewSet::open(set.dir()).expect("open draft set");
        assert_eq!(review.total(), 1);
        assert_eq!(review.current_prelabel(), Some(2));
    }

    #[test]
    fn accept_prelabel_edit_save_and_reload() {
        let set = sample_set("roundtrip");
        let mut review = EvalReviewSet::open(set.dir()).expect("open set");

        assert_eq!(review.accept_prelabel().expect("accept prelabel"), 3);
        assert_eq!(review.current_grade(), Some(3));
        assert_eq!(review.reviewed(), 1);

        assert!(review.next());
        review.set_grade(1).expect("edit grade");
        assert_eq!(review.current_grade(), Some(1));
        assert_eq!(review.reviewed(), 2);

        assert_eq!(review.save_labels().expect("save labels"), 2);
        assert!(!set.dir().join("labels.jsonl.tmp").exists());

        let raw = fs::read_to_string(set.dir().join("labels.jsonl")).expect("read labels");
        let lines: Vec<&str> = raw.lines().filter(|line| !line.trim().is_empty()).collect();
        assert_eq!(lines.len(), 2);
        for line in &lines {
            let label: ReviewLabel = serde_json::from_str(line).expect("parse label");
            assert_eq!(label.source, "human");
        }

        let reloaded = EvalReviewSet::open(set.dir()).expect("reopen set");
        assert_eq!(reloaded.reviewed(), 2);
        assert_eq!(reloaded.grade("q001", "m0001.jpg"), Some(3));
        assert_eq!(reloaded.grade("q001", "m0002.jpg"), Some(1));
    }

    #[test]
    fn frozen_set_refuses_edits_and_save() {
        let set = sample_set("frozen");
        set.write("frozen.json", r#"{"version":1,"set_sha256":"deadbeef"}"#);
        let mut review = EvalReviewSet::open(set.dir()).expect("open frozen set");

        assert!(review.is_frozen());
        assert!(review.accept_prelabel().is_err());
        assert!(review.set_grade(2).is_err());
        let error = review.save_labels().expect_err("frozen must refuse save");
        assert!(error.to_string().contains("congelado"));

        let raw = fs::read_to_string(set.dir().join("labels.jsonl")).expect("read labels");
        assert!(raw.trim().is_empty());
    }

    #[test]
    fn invalid_grade_is_rejected() {
        let set = sample_set("invalid_grade");
        let mut review = EvalReviewSet::open(set.dir()).expect("open set");

        let error = review.set_grade(4).expect_err("grade 4 must be rejected");
        assert!(error.to_string().contains("0..=3"));
        assert_eq!(review.current_grade(), None);
        assert_eq!(review.reviewed(), 0);

        review.set_grade(0).expect("grade 0 is valid");
        assert_eq!(review.current_grade(), Some(0));
    }

    #[test]
    fn path_traversal_is_rejected() {
        let manifest_set = TempSet::new("traversal_manifest");
        manifest_set.write("manifest.json", &manifest_json(&[("../evil.jpg", "photo")]));
        manifest_set.write("queries.jsonl", &queries_jsonl(&[("q001", "praia")]));
        let error = EvalReviewSet::open(manifest_set.dir()).expect_err("manifest traversal");
        assert!(error.to_string().contains("traversal"));

        let label_set = sample_set("traversal_label");
        label_set.write(
            "labels.jsonl",
            &labels_jsonl(&[("q001", "../evil.jpg", 2, "human")]),
        );
        let error = EvalReviewSet::open(label_set.dir()).expect_err("label traversal");
        assert!(error.to_string().contains("traversal"));

        let set = sample_set("traversal_jump");
        let mut review = EvalReviewSet::open(set.dir()).expect("open set");
        assert!(review.jump_to("q001", "../m0002.jpg").is_err());
        assert!(review.jump_to("q001", "m9999.jpg").is_err());
        assert_eq!(review.current_media(), Some("m0001.jpg"));
    }

    #[test]
    fn progress_navigation_and_jump_are_consistent() {
        let set = sample_set("progress");
        set.write(
            "labels.jsonl",
            &labels_jsonl(&[("q001", "m0002.jpg", 2, "human")]),
        );
        let mut review = EvalReviewSet::open(set.dir()).expect("open set");

        assert_eq!(review.total(), 2);
        assert_eq!(review.reviewed(), 1);
        assert_eq!(review.cursor(), 0);
        assert_eq!(review.current_media(), Some("m0001.jpg"));

        assert!(!review.prev());
        assert!(review.next());
        assert_eq!(review.current_media(), Some("m0002.jpg"));
        assert_eq!(review.current_grade(), Some(2));
        assert!(!review.next());

        assert!(review.prev());
        review.jump_to("q001", "m0002.jpg").expect("jump to item");
        assert_eq!(review.cursor(), 1);
        review.jump_to_query("q001").expect("jump to query");
        assert_eq!(review.cursor(), 0);
        assert!(review.jump_to_query("q999").is_err());
    }
}
