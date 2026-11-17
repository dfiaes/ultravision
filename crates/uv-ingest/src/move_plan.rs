//! Pure move-planning for the physical reorganization feature (F6.13 phase A).
//!
//! The planner never touches the filesystem: it turns asset metadata into a deterministic list of
//! source/target relative paths, applying the user's template, sanitization, collision policy and
//! path-length budget. The executor (phase B) is responsible for `rename`/copy+verify and for the
//! DB location update.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uv_core::AssetId;

/// One folder level in the destination template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoveCriterion {
    Person,
    PersonGroup,
    Query,
    Similar,
    YearMonth,
    Camera,
    Place,
    Kind,
}

/// What to do when the destination already exists (or two assets map to the same target).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CollisionPolicy {
    /// Append ` (2)`, ` (3)`, ... before the extension.
    Suffix,
    /// Skip the item and report a warning.
    Abort,
}

/// Whether the executor should move or copy the source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoveMode {
    Move,
    Copy,
}

/// Planner configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovePlanOptions {
    /// Registered root where the new tree lives.
    pub destination_root: PathBuf,
    /// Folder order; each criterion that has a value becomes one level.
    pub template: Vec<MoveCriterion>,
    pub collision_policy: CollisionPolicy,
    pub mode: MoveMode,
    /// Maximum characters in one path component (default 80).
    pub max_component_len: usize,
    /// Maximum characters in the relative target path (default 240, below MAX_PATH).
    pub max_path_len: usize,
    /// Targets that already exist in the destination tree (relative to `destination_root`).
    pub existing_paths: HashSet<PathBuf>,
}

impl Default for MovePlanOptions {
    fn default() -> Self {
        Self {
            destination_root: PathBuf::new(),
            template: vec![
                MoveCriterion::Person,
                MoveCriterion::YearMonth,
                MoveCriterion::Kind,
            ],
            collision_policy: CollisionPolicy::Suffix,
            mode: MoveMode::Move,
            max_component_len: 80,
            max_path_len: 240,
            existing_paths: HashSet::new(),
        }
    }
}

/// Metadata the planner needs for one asset. The app fills the optional fields; empty values are
/// skipped (a template level only exists when there is real evidence for it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveGrouping {
    pub asset: AssetId,
    /// Current path relative to the source root.
    pub rel_path: PathBuf,
    pub file_name: String,
    /// `photo`, `video`, `audio` or `other`.
    pub kind: String,
    pub person: Option<String>,
    pub person_group: Option<String>,
    pub query: Option<String>,
    pub similar_group: Option<String>,
    /// `YYYY/MM` (the app computes it from `captured_at`).
    pub year_month: Option<String>,
    pub camera: Option<String>,
    pub place: Option<String>,
}

/// One accepted move in the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedMove {
    pub asset: AssetId,
    pub from: PathBuf,
    /// Target relative to [`MovePlanOptions::destination_root`].
    pub to: PathBuf,
    pub mode: MoveMode,
    /// Human-readable list of the criteria that produced the path.
    pub reason: String,
    /// True when a collision suffix was added.
    pub collision: bool,
}

/// One asset that could not be planned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedMove {
    pub asset: AssetId,
    pub reason: String,
}

/// Result of a dry-run planning pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MovePlan {
    pub destination_root: PathBuf,
    pub moves: Vec<PlannedMove>,
    pub skipped: Vec<SkippedMove>,
    pub warnings: Vec<String>,
}

impl MovePlan {
    /// Absolute destination of one planned move.
    #[must_use]
    pub fn absolute_to(&self, planned: &PlannedMove) -> PathBuf {
        self.destination_root.join(&planned.to)
    }
}

/// Builds a deterministic move plan. No filesystem access and no DB writes.
#[must_use]
pub fn plan_moves(items: &[MoveGrouping], options: &MovePlanOptions) -> MovePlan {
    let mut plan = MovePlan {
        destination_root: options.destination_root.clone(),
        ..MovePlan::default()
    };
    let mut taken: HashSet<PathBuf> = options.existing_paths.clone();
    let mut skipped_assets: HashSet<AssetId> = HashSet::new();

    for item in items {
        if skipped_assets.contains(&item.asset) {
            continue;
        }
        let mut components: Vec<String> = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        for criterion in &options.template {
            let values = criterion_values(item, *criterion);
            for value in values {
                if value.trim().is_empty() {
                    continue;
                }
                let sanitized = sanitize_component(&value, options.max_component_len);
                if sanitized.is_empty() {
                    continue;
                }
                components.push(sanitized);
                reasons.push(criterion.label().to_owned());
            }
        }
        if components.is_empty() {
            plan.skipped.push(SkippedMove {
                asset: item.asset,
                reason: "sem evidência para os critérios do template".to_owned(),
            });
            skipped_assets.insert(item.asset);
            continue;
        }

        let file_name = sanitize_file_name(&item.file_name, options.max_component_len);
        if file_name.is_empty() {
            plan.skipped.push(SkippedMove {
                asset: item.asset,
                reason: "nome de arquivo inválido".to_owned(),
            });
            skipped_assets.insert(item.asset);
            continue;
        }
        let mut target = PathBuf::new();
        for component in &components {
            target.push(component);
        }
        target.push(&file_name);
        if path_chars(&target) > options.max_path_len {
            plan.skipped.push(SkippedMove {
                asset: item.asset,
                reason: format!(
                    "caminho de destino excede {} caracteres",
                    options.max_path_len
                ),
            });
            skipped_assets.insert(item.asset);
            continue;
        }

        let mut collision = false;
        if taken.contains(&target) {
            match options.collision_policy {
                CollisionPolicy::Abort => {
                    plan.skipped.push(SkippedMove {
                        asset: item.asset,
                        reason: format!("destino já existe: {}", target.display()),
                    });
                    skipped_assets.insert(item.asset);
                    continue;
                }
                CollisionPolicy::Suffix => {
                    let Some(unique) = unique_target(&target, &taken, options.max_component_len)
                    else {
                        plan.skipped.push(SkippedMove {
                            asset: item.asset,
                            reason: format!("não foi possível desambiguar {}", target.display()),
                        });
                        skipped_assets.insert(item.asset);
                        continue;
                    };
                    plan.warnings.push(format!(
                        "colisão em {}; usando {}",
                        target.display(),
                        unique.display()
                    ));
                    target = unique;
                    collision = true;
                }
            }
        }
        taken.insert(target.clone());
        plan.moves.push(PlannedMove {
            asset: item.asset,
            from: item.rel_path.clone(),
            to: target,
            mode: options.mode,
            reason: reasons.join(" / "),
            collision,
        });
    }

    plan
}

fn criterion_values(item: &MoveGrouping, criterion: MoveCriterion) -> Vec<String> {
    match criterion {
        MoveCriterion::Person => item.person.iter().cloned().collect(),
        MoveCriterion::PersonGroup => item.person_group.iter().cloned().collect(),
        MoveCriterion::Query => item.query.iter().cloned().collect(),
        // Similar group names may carry one nesting level (`_Duplicatas/<grupo>`), so the same
        // slash split used by `YearMonth` keeps quarantine folders readable.
        MoveCriterion::Similar => item
            .similar_group
            .as_deref()
            .map(|value| {
                value
                    .split('/')
                    .filter(|part| !part.trim().is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
        MoveCriterion::YearMonth => item
            .year_month
            .as_deref()
            .map(|value| {
                value
                    .split(['/', '-'])
                    .filter(|part| !part.trim().is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
        MoveCriterion::Camera => item.camera.iter().cloned().collect(),
        MoveCriterion::Place => item.place.iter().cloned().collect(),
        MoveCriterion::Kind => vec![kind_folder(&item.kind).to_owned()],
    }
}

fn kind_folder(kind: &str) -> &'static str {
    match kind.to_ascii_lowercase().as_str() {
        "photo" => "Fotos",
        "video" => "Videos",
        "audio" => "Audios",
        _ => "Outros",
    }
}

impl MoveCriterion {
    fn label(self) -> &'static str {
        match self {
            MoveCriterion::Person => "pessoa",
            MoveCriterion::PersonGroup => "grupo",
            MoveCriterion::Query => "termo",
            MoveCriterion::Similar => "semelhantes",
            MoveCriterion::YearMonth => "data",
            MoveCriterion::Camera => "câmera",
            MoveCriterion::Place => "local",
            MoveCriterion::Kind => "tipo",
        }
    }
}

/// Sanitizes one folder level for Windows: invalid characters, control chars, trailing dots/spaces,
/// reserved device names and length.
#[must_use]
pub fn sanitize_component(value: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    let out = out
        .trim()
        .trim_end_matches(['.', ' '])
        .trim_start_matches(['.', ' ']);
    let mut out = truncate_chars(out, max_chars.max(1));
    if out.is_empty() {
        out.push('_');
    }
    if is_reserved_name(&out) {
        out.insert(0, '_');
    }
    out
}

/// Sanitizes a file name while preserving its extension.
#[must_use]
pub fn sanitize_file_name(value: &str, max_chars: usize) -> String {
    let clean = sanitize_component(value, max_chars.max(1));
    let path = Path::new(&clean);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let mut stem = sanitize_component(stem, max_chars.max(1));
    if stem == "_" {
        stem = "arquivo".to_owned();
    }
    if ext.is_empty() {
        stem
    } else {
        format!("{stem}.{}", sanitize_component(ext, 16))
    }
}

fn is_reserved_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    let base = upper.split('.').next().unwrap_or(&upper);
    matches!(
        base,
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_owned();
    }
    value.chars().take(max_chars).collect()
}

fn path_chars(path: &Path) -> usize {
    path.to_string_lossy().chars().count()
}

fn unique_target(
    target: &Path,
    taken: &HashSet<PathBuf>,
    max_component_len: usize,
) -> Option<PathBuf> {
    let parent = target.parent();
    let stem = target
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("arquivo");
    let ext = target.extension().and_then(|s| s.to_str());
    for n in 2..=999 {
        let suffix = format!(" ({n})");
        let base = truncate_chars(
            stem,
            max_component_len.saturating_sub(suffix.chars().count()),
        );
        let name = match ext {
            Some(ext) => format!("{base}{suffix}.{ext}"),
            None => format!("{base}{suffix}"),
        };
        let candidate = match parent {
            Some(parent) => parent.join(name),
            None => PathBuf::from(name),
        };
        if !taken.contains(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(asset: AssetId) -> MoveGrouping {
        MoveGrouping {
            asset,
            rel_path: PathBuf::from(format!("Instagram/a{asset}.jpg")),
            file_name: format!("a{asset}.jpg"),
            kind: "photo".to_owned(),
            person: Some("Pessoa 1".to_owned()),
            person_group: None,
            query: None,
            similar_group: None,
            year_month: Some("2026/03".to_owned()),
            camera: None,
            place: None,
        }
    }

    fn options(template: Vec<MoveCriterion>) -> MovePlanOptions {
        MovePlanOptions {
            destination_root: PathBuf::from("E:\\Organizado"),
            template,
            ..MovePlanOptions::default()
        }
    }

    #[test]
    fn template_order_builds_nested_folders() {
        let plan = plan_moves(
            &[item(1)],
            &options(vec![
                MoveCriterion::Person,
                MoveCriterion::YearMonth,
                MoveCriterion::Kind,
            ]),
        );
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(
            plan.moves[0].to,
            PathBuf::from("Pessoa 1")
                .join("2026/03")
                .join("Fotos")
                .join("a1.jpg")
        );
        assert_eq!(plan.moves[0].mode, MoveMode::Move);
        assert!(!plan.moves[0].collision);
    }

    #[test]
    fn missing_evidence_skips_that_level_and_keeps_the_rest() {
        let mut entry = item(2);
        entry.person = None;
        let plan = plan_moves(
            &[entry],
            &options(vec![MoveCriterion::Person, MoveCriterion::Kind]),
        );
        assert_eq!(plan.moves[0].to, PathBuf::from("Fotos").join("a2.jpg"));
    }

    #[test]
    fn no_evidence_is_skipped_instead_of_guessing() {
        let mut entry = item(3);
        entry.person = None;
        entry.year_month = None;
        let plan = plan_moves(
            &[entry],
            &options(vec![MoveCriterion::Person, MoveCriterion::YearMonth]),
        );
        assert!(plan.moves.is_empty());
        assert_eq!(plan.skipped[0].asset, 3);
    }

    #[test]
    fn collision_suffix_is_applied_and_reported() {
        let mut first = item(4);
        first.file_name = "same.jpg".to_owned();
        first.rel_path = PathBuf::from("a/same.jpg");
        let mut second = item(5);
        second.file_name = "same.jpg".to_owned();
        second.rel_path = PathBuf::from("b/same.jpg");
        let plan = plan_moves(&[first, second], &options(vec![MoveCriterion::Kind]));
        assert_eq!(plan.moves.len(), 2);
        assert_eq!(
            plan.moves[1].to,
            PathBuf::from("Fotos").join("same (2).jpg")
        );
        assert!(plan.moves[1].collision);
        assert!(plan.warnings[0].contains("same (2).jpg"));
    }

    #[test]
    fn invalid_and_reserved_names_are_sanitized() {
        assert_eq!(sanitize_component("a/b:c*?", 80), "a_b_c__");
        assert_eq!(sanitize_component("CON", 80), "_CON");
        assert_eq!(sanitize_file_name("a:b?.jpg", 80), "a_b_.jpg");
    }

    #[test]
    fn path_budget_skips_too_deep_targets() {
        let mut opts = options(vec![MoveCriterion::Person]);
        opts.max_path_len = 10;
        let plan = plan_moves(&[item(6)], &opts);
        assert!(plan.moves.is_empty());
        assert!(plan.skipped[0].reason.contains("excede"));
    }

    #[test]
    fn similar_group_splits_one_nesting_level() {
        let mut entry = item(8);
        entry.similar_group = Some("_Duplicatas/dup-exact-1".to_owned());
        let plan = plan_moves(&[entry], &options(vec![MoveCriterion::Similar]));
        assert_eq!(
            plan.moves[0].to,
            PathBuf::from("_Duplicatas")
                .join("dup-exact-1")
                .join("a8.jpg")
        );
    }

    #[test]
    fn copy_mode_is_preserved() {
        let mut opts = options(vec![MoveCriterion::Kind]);
        opts.mode = MoveMode::Copy;
        let plan = plan_moves(&[item(7)], &opts);
        assert_eq!(plan.moves[0].mode, MoveMode::Copy);
    }
}
