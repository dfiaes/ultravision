//! F3.12 integration: review the evaluation set from the app layer and persist `labels.jsonl`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use uv_app::review::{EvalReviewSet, ReviewLabel};

struct TempSet {
    path: PathBuf,
}

impl TempSet {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("uv_review_it_{name}_{nanos}"));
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

/// Builds a minimal set shaped like `uv-cli eval build`: two media, one query, two prelabels.
fn sample_set(name: &str) -> TempSet {
    let set = TempSet::new(name);
    set.write(
        "manifest.json",
        &serde_json::json!({
            "version": 1,
            "seed": 42,
            "source_library": "library",
            "count": 2,
            "entries": [
                {
                    "neutral": "m0001.jpg",
                    "rel_path": "photos/sunset.jpg",
                    "kind": "photo",
                    "sha256": "aa",
                },
                {
                    "neutral": "m0002.jpg",
                    "rel_path": "photos/beach.jpg",
                    "kind": "photo",
                    "sha256": "bb",
                },
            ],
        })
        .to_string(),
    );
    set.write(
        "queries.jsonl",
        &(serde_json::json!({
            "id": "q001",
            "query": "pôr do sol na praia",
            "lang": "pt-BR",
            "split": "dev",
            "negative": false,
        })
        .to_string()
            + "\n"),
    );
    set.write(
        "labels.draft.jsonl",
        &([
            serde_json::json!({
                "query_id": "q001",
                "media": "m0001.jpg",
                "grade": 3,
                "source": "ai_prelabel",
            })
            .to_string(),
            serde_json::json!({
                "query_id": "q001",
                "media": "m0002.jpg",
                "grade": 1,
                "source": "ai_prelabel",
            })
            .to_string(),
        ]
        .join("\n")
            + "\n"),
    );
    set.write("labels.jsonl", "");
    set
}

fn read_labels(dir: &Path) -> Vec<ReviewLabel> {
    let raw = fs::read_to_string(dir.join("labels.jsonl")).expect("read labels.jsonl");
    raw.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("parse label"))
        .collect()
}

#[test]
fn review_two_items_save_and_reload() {
    let set = sample_set("flow");
    let mut review = EvalReviewSet::open(set.dir()).expect("open set");
    assert!(!review.is_frozen());
    assert_eq!(review.total(), 2);
    assert_eq!(review.reviewed(), 0);

    // Item 1: accept the AI prelabel (Enter in the app).
    assert_eq!(review.accept_prelabel().expect("accept prelabel"), 3);
    assert_eq!(review.current_grade(), Some(3));
    assert!(review.next());

    // Item 2: adjust the relevance manually.
    review.set_grade(2).expect("set grade");
    assert_eq!(review.current_grade(), Some(2));
    assert_eq!(review.reviewed(), 2);

    assert_eq!(review.save_labels().expect("save labels"), 2);
    assert!(!set.dir().join("labels.jsonl.tmp").exists());

    let labels = read_labels(set.dir());
    assert_eq!(labels.len(), 2);
    assert!(labels.iter().all(|label| label.source == "human"));
    assert!(
        labels
            .iter()
            .any(|label| label.media == "m0001.jpg" && label.grade == 3)
    );
    assert!(
        labels
            .iter()
            .any(|label| label.media == "m0002.jpg" && label.grade == 2)
    );

    // Reopen: the queue starts fully reviewed and keeps the saved grades.
    let reloaded = EvalReviewSet::open(set.dir()).expect("reopen set");
    assert_eq!(reloaded.reviewed(), 2);
    assert_eq!(reloaded.grade("q001", "m0001.jpg"), Some(3));
    assert_eq!(reloaded.grade("q001", "m0002.jpg"), Some(2));
    assert_eq!(reloaded.current_prelabel(), Some(3));
}

#[test]
fn frozen_set_refuses_to_save() {
    let set = sample_set("frozen");
    set.write(
        "frozen.json",
        &serde_json::json!({
            "version": 1,
            "frozen_at_ms": 0,
            "set_sha256": "deadbeef",
            "manifest_sha256": "deadbeef",
            "media_count": 2,
            "query_count": 1,
            "label_count": 0,
            "files": [],
        })
        .to_string(),
    );

    let mut review = EvalReviewSet::open(set.dir()).expect("open frozen set");
    assert!(review.is_frozen());
    assert!(review.accept_prelabel().is_err());
    assert!(review.set_grade(1).is_err());
    let error = review.save_labels().expect_err("frozen must refuse save");
    assert!(error.to_string().contains("congelado"));
    assert!(read_labels(set.dir()).is_empty());
}
