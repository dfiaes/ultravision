//! F6.13 phase C: build move plans from the catalog snapshot.
//!
//! The UI and the service share these pure helpers, so the dry-run preview and the executed plan
//! use exactly the same grouping rules. Nothing here touches the filesystem except the collision
//! probe of an existing destination file, and nothing writes to the database.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use uv_core::{AssetId, MovePlanSpec, PersonId, UvError};
use uv_ingest::{
    CollisionPolicy, MoveCriterion, MoveGrouping, MoveMode, MovePlan, MovePlanOptions, SkippedMove,
    plan_moves,
};
use uv_platform::normalize_local_path;

use super::CatalogAsset;

/// Criterion keys accepted by [`MovePlanSpec::template`], in the order shown by the UI.
pub const MOVE_CRITERIA: [&str; 8] = [
    "person",
    "person_group",
    "query",
    "similar",
    "year_month",
    "camera",
    "place",
    "kind",
];

/// Human label of a criterion key (PT-BR, matching the existing UI).
#[must_use]
pub fn move_criterion_label(key: &str) -> &'static str {
    match key {
        "person" => "Pessoa",
        "person_group" => "Grupo de pessoas",
        "query" => "Termo pesquisado",
        "similar" => "Semelhantes/duplicatas",
        "year_month" => "Data (ano/mês)",
        "camera" => "Câmera",
        "place" => "Local",
        "kind" => "Tipo de mídia",
        _ => "Critério desconhecido",
    }
}

/// Result of a dry-run build.
#[derive(Clone, Debug)]
pub struct BuiltMovePlan {
    pub plan: MovePlan,
    /// Assets considered after applying [`MovePlanSpec::asset_ids`].
    pub selected_assets: usize,
    /// Bytes of the assets that actually have a planned move.
    pub total_bytes: u64,
    /// Warnings produced by the builder (unknown asset ids, missing evidence, ...).
    pub warnings: Vec<String>,
}

/// Parses the template keys into planner criteria.
///
/// An empty template means the default `person/year_month/kind`. Unknown keys are an error instead
/// of being silently dropped: the UI and the service must agree on the folder order.
pub fn parse_move_template(keys: &[String]) -> Result<Vec<MoveCriterion>, UvError> {
    if keys.is_empty() {
        return Ok(vec![
            MoveCriterion::Person,
            MoveCriterion::YearMonth,
            MoveCriterion::Kind,
        ]);
    }
    let mut out = Vec::with_capacity(keys.len());
    for key in keys {
        let criterion = match key.as_str() {
            "person" => MoveCriterion::Person,
            "person_group" => MoveCriterion::PersonGroup,
            "query" => MoveCriterion::Query,
            "similar" => MoveCriterion::Similar,
            "year_month" => MoveCriterion::YearMonth,
            "camera" => MoveCriterion::Camera,
            "place" => MoveCriterion::Place,
            "kind" => MoveCriterion::Kind,
            other => {
                return Err(UvError::InvalidInput(format!(
                    "critério de organização desconhecido: {other}"
                )));
            }
        };
        if !out.contains(&criterion) {
            out.push(criterion);
        }
    }
    Ok(out)
}

/// Builds the deterministic move plan for `spec` from the current catalog projection.
///
/// Rules from the grill-me decisions:
/// - a media item without a face stays out of a plan whose template asks for `person` (it is listed
///   as "sem evidência" instead of being dumped into a fake "Sem pessoa" folder);
/// - missing evidence for the other levels is skipped, never guessed;
/// - collisions get ` (2)`, ` (3)`, ... before the extension;
/// - the destination must be a registered root; the service attaches it before executing.
pub fn build_move_plan(
    assets: &[CatalogAsset],
    people_names: &HashMap<PersonId, String>,
    spec: &MovePlanSpec,
) -> Result<BuiltMovePlan, UvError> {
    let template = parse_move_template(&spec.template)?;
    let wanted: Option<HashSet<AssetId>> = if spec.asset_ids.is_empty() {
        None
    } else {
        Some(spec.asset_ids.iter().copied().collect())
    };
    let selected: Vec<&CatalogAsset> = assets
        .iter()
        .filter(|asset| wanted.as_ref().is_none_or(|ids| ids.contains(&asset.id)))
        .collect();

    let mut warnings = Vec::new();
    if let Some(wanted) = &wanted {
        let found: HashSet<AssetId> = selected.iter().map(|asset| asset.id).collect();
        let missing = wanted.len().saturating_sub(found.len());
        if missing > 0 {
            warnings.push(format!(
                "{missing} mídia(s) selecionada(s) não estão mais no catálogo"
            ));
        }
    }

    let wants_person = template.contains(&MoveCriterion::Person);
    let wants_similar = template.contains(&MoveCriterion::Similar);
    let wants_query = template.contains(&MoveCriterion::Query);
    let wants_date = template.contains(&MoveCriterion::YearMonth);
    let wants_camera = template.contains(&MoveCriterion::Camera);

    let items: Vec<MoveGrouping> = selected
        .iter()
        .map(|asset| MoveGrouping {
            asset: asset.id,
            // The executor accepts absolute sources; the planner itself only copies this field.
            rel_path: asset.path.clone(),
            file_name: asset.file_name.clone(),
            kind: asset.kind.as_str().to_owned(),
            person: wants_person
                .then(|| dominant_person_name(asset, people_names))
                .flatten(),
            // The app has no manual person groups yet; the criterion is skipped when absent.
            person_group: None,
            query: wants_query.then(|| spec.query.clone()).flatten(),
            similar_group: if wants_similar {
                spec.similar_group
                    .clone()
                    .or_else(|| asset.duplicate_group.clone())
            } else {
                None
            },
            year_month: wants_date
                .then(|| asset.captured_at_ms.map(year_month_utc))
                .flatten(),
            camera: if wants_camera {
                asset
                    .camera_model
                    .clone()
                    .or_else(|| asset.camera_make.clone())
            } else {
                None
            },
            // Place names are not part of the catalog projection yet (only GPS coordinates).
            place: None,
        })
        .collect();

    let mut options = MovePlanOptions {
        destination_root: normalize_local_path(&spec.destination_root),
        template: template.clone(),
        collision_policy: CollisionPolicy::Suffix,
        mode: if spec.copy_instead_of_move {
            MoveMode::Copy
        } else {
            MoveMode::Move
        },
        ..MovePlanOptions::default()
    };

    let mut plan = plan_moves(&items, &options);

    // The planner only knows the paths the caller gave it. Probe the destination for targets that
    // already exist on disk (but never treat the item's own current path as a collision) and
    // re-plan with those paths reserved, so the preview and the executor agree on the suffix.
    let existing: HashSet<PathBuf> = plan
        .moves
        .iter()
        .filter_map(|planned| {
            let absolute = options.destination_root.join(&planned.to);
            let same = same_path(&absolute, &planned.from);
            (absolute.symlink_metadata().is_ok() && !same).then(|| planned.to.clone())
        })
        .collect();
    if !existing.is_empty() {
        options.existing_paths = existing;
        plan = plan_moves(&items, &options);
    }

    // Grill-me decision 10: no-face media stays out of a person plan.
    if wants_person {
        let without_person: HashSet<AssetId> = selected
            .iter()
            .filter(|asset| dominant_person_name(asset, people_names).is_none())
            .map(|asset| asset.id)
            .collect();
        if !without_person.is_empty() {
            plan.moves
                .retain(|planned| !without_person.contains(&planned.asset));
            let already_skipped: HashSet<AssetId> =
                plan.skipped.iter().map(|skipped| skipped.asset).collect();
            for asset in &without_person {
                if !already_skipped.contains(asset) {
                    plan.skipped.push(SkippedMove {
                        asset: *asset,
                        reason: "sem evidência de pessoa (sem rosto)".to_owned(),
                    });
                }
            }
            warnings.push(format!(
                "{} mídia(s) sem rosto ficaram fora do plano",
                without_person.len()
            ));
        }
    }

    let planned_ids: HashSet<AssetId> = plan.moves.iter().map(|planned| planned.asset).collect();
    let total_bytes: u64 = selected
        .iter()
        .filter(|asset| planned_ids.contains(&asset.id))
        .map(|asset| asset.file_size_bytes)
        .sum();
    warnings.extend(plan.warnings.iter().cloned());

    Ok(BuiltMovePlan {
        plan,
        selected_assets: selected.len(),
        total_bytes,
        warnings,
    })
}

/// Quarantine spec for one exact-duplicate group: keeps `keep` and moves the rest to
/// `<root>/_Duplicatas/<group>/`.
#[must_use]
pub fn quarantine_move_spec(
    destination_root: PathBuf,
    group_label: &str,
    keep: Option<AssetId>,
    asset_ids: &[AssetId],
) -> Option<MovePlanSpec> {
    let moving: Vec<AssetId> = asset_ids
        .iter()
        .copied()
        .filter(|asset| Some(*asset) != keep)
        .collect();
    if moving.is_empty() {
        return None;
    }
    Some(MovePlanSpec {
        destination_root,
        template: vec!["similar".to_owned()],
        copy_instead_of_move: false,
        asset_ids: moving,
        query: None,
        similar_group: Some(format!("_Duplicatas/{group_label}")),
    })
}

/// Dominant person of an asset: the largest, most confident assigned face; falls back to the
/// first named person in `asset.people`. Locked faces win ties, so a manual pin is respected.
#[must_use]
pub fn dominant_person_name(
    asset: &CatalogAsset,
    people_names: &HashMap<PersonId, String>,
) -> Option<String> {
    let mut best: Option<(f32, PersonId)> = None;
    for face in &asset.face_entries {
        let Some(person) = face.person_id else {
            continue;
        };
        if !people_names.contains_key(&person) {
            continue;
        }
        let area = (face.bbox[2].max(0.0) * face.bbox[3].max(0.0)).max(0.0);
        let mut score = area * face.confidence.max(0.0);
        if face.locked_person {
            score += 10.0;
        }
        if best.is_none_or(|(current, _)| score > current) {
            best = Some((score, person));
        }
    }
    if let Some((_, person)) = best {
        return people_names.get(&person).cloned();
    }
    asset
        .people
        .iter()
        .find_map(|person| people_names.get(person).cloned())
}

/// `YYYY/MM` in UTC from a Unix millisecond timestamp.
#[must_use]
pub fn year_month_utc(timestamp_ms: i64) -> String {
    let days = timestamp_ms.div_euclid(86_400_000);
    let (year, month, _day) = civil_from_days(days);
    format!("{year:04}/{month:02}")
}

/// Howard Hinnant's `civil_from_days` algorithm (proleptic Gregorian calendar, no allocation).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (year + i64::from(month <= 2), month, day)
}

fn same_path(a: &Path, b: &Path) -> bool {
    let a = normalize_local_path(a);
    let b = normalize_local_path(b);
    #[cfg(windows)]
    {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use uv_core::AssetKind;

    fn asset(id: AssetId, name: &str, person: Option<PersonId>) -> CatalogAsset {
        CatalogAsset {
            id,
            path: PathBuf::from(format!("C:/fotos/{name}")),
            rel_path: name.to_owned(),
            file_name: name.to_owned(),
            kind: AssetKind::Photo,
            file_size_bytes: 100,
            captured_at_ms: Some(1_772_150_400_000), // 2026-02-27T00:00:00Z
            people: person.into_iter().collect(),
            ..CatalogAsset::default()
        }
    }

    fn people() -> HashMap<PersonId, String> {
        HashMap::from([(1, "Ana".to_owned()), (2, "Beto".to_owned())])
    }

    fn spec(ids: Vec<AssetId>, template: &[&str]) -> MovePlanSpec {
        MovePlanSpec {
            destination_root: PathBuf::from("D:/Organizado"),
            template: template.iter().map(|key| (*key).to_owned()).collect(),
            copy_instead_of_move: false,
            asset_ids: ids,
            query: None,
            similar_group: None,
        }
    }

    #[test]
    fn template_order_and_person_folder_are_applied() {
        let built = build_move_plan(
            &[asset(1, "a.jpg", Some(1))],
            &people(),
            &spec(vec![1], &["person", "kind"]),
        )
        .expect("plan");
        assert_eq!(built.plan.moves.len(), 1);
        assert_eq!(
            built.plan.moves[0].to,
            PathBuf::from("Ana").join("Fotos").join("a.jpg")
        );
        assert_eq!(built.selected_assets, 1);
    }

    #[test]
    fn no_face_media_is_skipped_when_person_is_in_the_template() {
        let built = build_move_plan(
            &[asset(1, "sem-rosto.jpg", None)],
            &people(),
            &spec(vec![1], &["person", "kind"]),
        )
        .expect("plan");
        assert!(built.plan.moves.is_empty());
        assert_eq!(built.plan.skipped.len(), 1);
        assert!(built.plan.skipped[0].reason.contains("sem rosto"));
    }

    #[test]
    fn kind_only_plan_keeps_no_face_media() {
        let built = build_move_plan(
            &[asset(1, "sem-rosto.jpg", None)],
            &people(),
            &spec(vec![1], &["kind"]),
        )
        .expect("plan");
        assert_eq!(built.plan.moves.len(), 1);
    }

    #[test]
    fn query_and_similar_levels_use_the_spec_values() {
        let mut first = asset(1, "a.jpg", None);
        first.duplicate_group = Some("dup-exact-1".to_owned());
        let mut spec = spec(vec![1], &["query", "similar"]);
        spec.query = Some("praia".to_owned());
        let built = build_move_plan(&[first], &people(), &spec).expect("plan");
        assert_eq!(
            built.plan.moves[0].to,
            PathBuf::from("praia").join("dup-exact-1").join("a.jpg")
        );
    }

    #[test]
    fn quarantine_spec_keeps_the_best_asset() {
        let spec = quarantine_move_spec(
            PathBuf::from("D:/Fotos"),
            "dup-exact-1",
            Some(2),
            &[1, 2, 3],
        )
        .expect("spec");
        assert_eq!(spec.asset_ids, vec![1, 3]);
        assert_eq!(spec.template, vec!["similar".to_owned()]);
        assert_eq!(
            spec.similar_group.as_deref(),
            Some("_Duplicatas/dup-exact-1")
        );
        assert!(quarantine_move_spec(PathBuf::from("D:/Fotos"), "g", Some(1), &[1]).is_none());
    }

    #[test]
    fn year_month_is_utc_and_zero_padded() {
        assert_eq!(year_month_utc(0), "1970/01");
        assert_eq!(year_month_utc(1_772_150_400_000), "2026/02");
        assert_eq!(year_month_utc(1_709_251_200_000), "2024/03");
    }

    #[test]
    fn unknown_criterion_is_rejected() {
        let error = parse_move_template(&["pessoa".to_owned()]).expect_err("unknown");
        assert!(error.to_string().contains("desconhecido"));
    }

    #[test]
    fn dominant_person_prefers_locked_face() {
        let mut first = asset(1, "a.jpg", Some(1));
        first.face_entries = vec![
            super::super::FaceSnippet {
                face_id: 1,
                person_id: Some(1),
                bbox: [0.0, 0.0, 0.8, 0.8],
                confidence: 0.9,
                ..super::super::FaceSnippet::default()
            },
            super::super::FaceSnippet {
                face_id: 2,
                person_id: Some(2),
                bbox: [0.0, 0.0, 0.1, 0.1],
                confidence: 0.9,
                locked_person: true,
                ..super::super::FaceSnippet::default()
            },
        ];
        assert_eq!(
            dominant_person_name(&first, &people()).as_deref(),
            Some("Beto")
        );
    }
}
