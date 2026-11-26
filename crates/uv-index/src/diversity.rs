//! Deterministic near-duplicate suppression and MMR diversity for fused search results (F6.14).
//!
//! The pass runs after RRF fusion, when the candidate list is already ordered by relevance. It
//! never invents labels or similarity: near-duplicates are detected only from the stored 64-bit
//! `assets.phash`, and an asset without a hash is treated as "not comparable" instead of being
//! collapsed by guesswork.
//!
//! Near-duplicates are moved to the tail of the result list, not dropped: when fewer than `limit`
//! distinct results exist, the suppressed items fill the remaining slots in their original order.

#[cfg(test)]
use std::cmp::Ordering;
use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use uv_core::AssetId;

/// Default Hamming distance over `assets.phash` for search-time near-duplicate suppression.
///
/// Deliberately smaller than [`crate::DuplicateOptions`]'s cleanup threshold (`6`): a search
/// page should only collapse images that are visually the same shot, not every retouched variant.
pub const DEFAULT_SEARCH_PHASH_MAX_DISTANCE: u32 = 4;

/// Default MMR relevance weight: diversity only nudges the order; relevance still dominates.
pub const DEFAULT_SEARCH_MMR_LAMBDA: f32 = 0.9;

/// Diversity/MMR configuration applied after RRF fusion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchDiversityConfig {
    /// Master switch. When `false`, the candidate order is returned untouched.
    pub enabled: bool,
    /// Hamming distance (`0..=64`) under which two different assets are near-duplicates.
    ///
    /// Only pairs where both assets have a stored `phash` are compared.
    pub phash_max_distance: u32,
    /// MMR relevance weight in `0.0..=1.0`; `1.0` keeps pure relevance order.
    pub mmr_lambda: f32,
}

impl Default for SearchDiversityConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            phash_max_distance: DEFAULT_SEARCH_PHASH_MAX_DISTANCE,
            mmr_lambda: DEFAULT_SEARCH_MMR_LAMBDA,
        }
    }
}

/// Minimal input for [`diversity_order`]: one ranked result and its relevance score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiversityItem {
    pub asset_id: AssetId,
    pub score: f32,
}

/// Hamming distance between two 64-bit perceptual hashes.
pub fn phash_hamming_distance(left: i64, right: i64) -> u32 {
    ((left as u64) ^ (right as u64)).count_ones()
}

/// Reorders `items` (already sorted by relevance) with near-duplicate suppression and MMR.
///
/// - Two different assets with a `phash` Hamming distance `<= phash_max_distance` are
///   near-duplicates. Only the first one is selected; the others go to the tail.
/// - MMR uses the pHash similarity (`1 - distance / 64`) to penalize candidates that look like an
///   already-selected result. Assets without a hash get no similarity penalty.
/// - The output is deterministic: equal MMR scores keep the incoming order (lower index wins).
/// - `limit` caps the output. If fewer than `limit` distinct results exist, suppressed items fill
///   the tail in their original order, so the pass never removes every result.
pub fn diversity_order(
    items: &[DiversityItem],
    phashes: &HashMap<AssetId, i64>,
    config: &SearchDiversityConfig,
    limit: usize,
) -> Vec<usize> {
    let limit = limit.min(items.len());
    if limit == 0 {
        return Vec::new();
    }
    if !config.enabled || items.len() <= 1 {
        return (0..limit).collect();
    }

    let max_score = items
        .iter()
        .map(|item| item.score)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_score = items
        .iter()
        .map(|item| item.score)
        .fold(f32::INFINITY, f32::min);
    let span = max_score - min_score;
    let relevance = |index: usize| -> f32 {
        if span > 0.0 {
            ((items[index].score - min_score) / span).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };

    let threshold = config.phash_max_distance.min(64);
    let lambda = config.mmr_lambda.clamp(0.0, 1.0);

    let mut selected: Vec<usize> = Vec::with_capacity(limit);
    let mut skipped: Vec<usize> = Vec::new();
    // `best_similarity[i]` is `max_similarity(i, selected)`: `0.0` while nothing similar was
    // selected, exactly like the reference's `fold(0.0, f32::max)`.
    let mut best_similarity = vec![0.0_f32; items.len()];
    // `active[i]` mirrors the reference's `remaining`: cleared when the candidate is selected or
    // when a selected item with a different asset is a near-duplicate (`skipped`, used for the
    // tail).
    let mut active = vec![true; items.len()];
    let mut available = items.len();

    while selected.len() < limit && available > 0 {
        let mut best: Option<(usize, f32)> = None;
        for index in 0..items.len() {
            if !active[index] {
                continue;
            }
            let mmr = lambda * relevance(index) - (1.0 - lambda) * best_similarity[index];
            let replace = match best {
                None => true,
                Some((_, best_score)) => mmr.total_cmp(&best_score).is_gt(),
            };
            if replace {
                best = Some((index, mmr));
            }
        }

        let Some((index, _)) = best else {
            break;
        };
        selected.push(index);
        active[index] = false;
        available -= 1;

        let Some(hash) = phashes.get(&items[index].asset_id).copied() else {
            continue;
        };
        for candidate in 0..items.len() {
            if !active[candidate] {
                continue;
            }
            let same_asset = items[candidate].asset_id == items[index].asset_id;
            let similarity = phashes
                .get(&items[candidate].asset_id)
                .copied()
                .map(|other| {
                    let distance = ((hash as u64) ^ (other as u64)).count_ones();
                    (distance, 1.0 - distance as f32 / 64.0)
                });
            if let Some((distance, similarity)) = similarity {
                if !same_asset && distance <= threshold {
                    active[candidate] = false;
                    skipped.push(candidate);
                    available -= 1;
                } else if !same_asset && similarity > best_similarity[candidate] {
                    best_similarity[candidate] = similarity;
                }
            }
        }
    }

    // Fill the tail with suppressed near-duplicates in the original relevance order.
    skipped.sort_unstable();
    let mut order = selected;
    for index in skipped {
        if order.len() >= limit {
            break;
        }
        if !order.contains(&index) {
            order.push(index);
        }
    }
    order
}

/// Straightforward reference implementation of [`diversity_order`], kept for the parity test.
#[cfg(test)]
fn diversity_order_reference(
    items: &[DiversityItem],
    phashes: &HashMap<AssetId, i64>,
    config: &SearchDiversityConfig,
    limit: usize,
) -> Vec<usize> {
    let limit = limit.min(items.len());
    if limit == 0 {
        return Vec::new();
    }
    if !config.enabled || items.len() <= 1 {
        return (0..limit).collect();
    }

    let max_score = items
        .iter()
        .map(|item| item.score)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_score = items
        .iter()
        .map(|item| item.score)
        .fold(f32::INFINITY, f32::min);
    let span = max_score - min_score;
    let relevance = |index: usize| -> f32 {
        if span > 0.0 {
            ((items[index].score - min_score) / span).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };

    let threshold = config.phash_max_distance.min(64);
    let lambda = config.mmr_lambda.clamp(0.0, 1.0);

    let mut selected: Vec<usize> = Vec::with_capacity(limit);
    let mut skipped: Vec<usize> = Vec::new();
    let mut remaining: Vec<usize> = (0..items.len()).collect();

    while selected.len() < limit && !remaining.is_empty() {
        let mut best: Option<(usize, f32)> = None;
        let mut next_remaining = Vec::with_capacity(remaining.len());

        for &index in &remaining {
            if is_near_duplicate(items, phashes, threshold, index, &selected) {
                skipped.push(index);
                continue;
            }

            let similarity = max_similarity(items, phashes, index, &selected);
            let mmr = lambda * relevance(index) - (1.0 - lambda) * similarity;
            let replace = match best {
                None => true,
                Some((best_index, best_score)) => match mmr.total_cmp(&best_score) {
                    Ordering::Greater => true,
                    Ordering::Equal => index < best_index,
                    Ordering::Less => false,
                },
            };
            if replace {
                best = Some((index, mmr));
            }
            next_remaining.push(index);
        }

        remaining = next_remaining;
        if let Some((index, _)) = best {
            selected.push(index);
            remaining.retain(|&candidate| candidate != index);
        } else {
            break;
        }
    }

    // Fill the tail with suppressed near-duplicates in the original relevance order.
    skipped.sort_unstable();
    let mut order = selected;
    for index in skipped {
        if order.len() >= limit {
            break;
        }
        if !order.contains(&index) {
            order.push(index);
        }
    }
    order
}

#[cfg(test)]
fn is_near_duplicate(
    items: &[DiversityItem],
    phashes: &HashMap<AssetId, i64>,
    threshold: u32,
    index: usize,
    selected: &[usize],
) -> bool {
    let Some(hash) = phashes.get(&items[index].asset_id).copied() else {
        return false;
    };
    selected.iter().any(|&selected_index| {
        if items[selected_index].asset_id == items[index].asset_id {
            return false;
        }
        phashes
            .get(&items[selected_index].asset_id)
            .copied()
            .is_some_and(|other| phash_hamming_distance(hash, other) <= threshold)
    })
}

#[cfg(test)]
fn max_similarity(
    items: &[DiversityItem],
    phashes: &HashMap<AssetId, i64>,
    index: usize,
    selected: &[usize],
) -> f32 {
    let Some(hash) = phashes.get(&items[index].asset_id).copied() else {
        return 0.0;
    };
    selected
        .iter()
        .filter(|&&selected_index| items[selected_index].asset_id != items[index].asset_id)
        .filter_map(|&selected_index| {
            phashes
                .get(&items[selected_index].asset_id)
                .map(|other| 1.0 - phash_hamming_distance(hash, *other) as f32 / 64.0)
        })
        .fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(asset_id: AssetId, score: f32) -> DiversityItem {
        DiversityItem { asset_id, score }
    }

    fn config(phash_max_distance: u32, mmr_lambda: f32) -> SearchDiversityConfig {
        SearchDiversityConfig {
            enabled: true,
            phash_max_distance,
            mmr_lambda,
        }
    }

    #[test]
    fn near_duplicates_move_to_the_tail_and_distinct_results_survive() {
        let items = vec![item(1, 1.0), item(2, 0.99), item(3, 0.9), item(4, 0.8)];
        let phashes = HashMap::from([
            (1, 0_i64),
            (2, 1_i64),
            (3, 0x5555_5555_5555_5555_u64 as i64),
            (4, 0x3333_3333_3333_3333_u64 as i64),
        ]);

        let order = diversity_order(&items, &phashes, &config(4, 1.0), 10);
        assert_eq!(order, vec![0, 2, 3, 1]);
    }

    #[test]
    fn fill_from_skipped_never_drops_every_result() {
        let items = vec![item(1, 1.0), item(2, 0.9), item(3, 0.8)];
        let phashes = HashMap::from([(1, 0_i64), (2, 1_i64), (3, 2_i64)]);

        let order = diversity_order(&items, &phashes, &config(4, 1.0), 3);
        assert_eq!(order, vec![0, 1, 2]);

        let capped = diversity_order(&items, &phashes, &config(4, 1.0), 2);
        assert_eq!(capped, vec![0, 1]);
    }

    #[test]
    fn mmr_demotes_a_similar_but_distinct_candidate() {
        let items = vec![item(1, 1.0), item(2, 0.85), item(3, 0.8)];
        // 8 bits apart: not a near-duplicate at threshold 4, but visually similar.
        let phashes = HashMap::from([
            (1, 0_i64),
            (2, 0b1111_1111_i64),
            (3, 0x5555_5555_5555_5555_u64 as i64),
        ]);

        let pure = diversity_order(&items, &phashes, &config(4, 1.0), 10);
        assert_eq!(pure, vec![0, 1, 2]);

        let mmr = diversity_order(&items, &phashes, &config(4, 0.5), 10);
        assert_eq!(mmr, vec![0, 2, 1]);
    }

    #[test]
    fn missing_phashes_keep_pure_relevance_order() {
        let items = vec![item(1, 1.0), item(2, 0.9), item(3, 0.8)];
        let order = diversity_order(&items, &HashMap::new(), &config(4, 0.5), 10);
        assert_eq!(order, vec![0, 1, 2]);
    }

    #[test]
    fn disabled_config_and_equal_scores_are_deterministic() {
        let items = vec![item(3, 0.5), item(1, 0.5), item(2, 0.5)];
        let phashes = HashMap::from([(1, 0_i64), (2, 1_i64), (3, 2_i64)]);
        let disabled = SearchDiversityConfig {
            enabled: false,
            ..config(4, 0.5)
        };
        assert_eq!(
            diversity_order(&items, &phashes, &disabled, 10),
            vec![0, 1, 2]
        );
        assert_eq!(
            diversity_order(&items, &phashes, &config(4, 1.0), 10),
            vec![0, 1, 2]
        );
    }

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    #[test]
    fn optimized_order_matches_the_reference_on_random_inputs() {
        let mut state = 0x5151_2727_9393_4242_u64;
        for case in 0..2_000 {
            let len = (next_u64(&mut state) % 28) as usize;
            let asset_span = 1 + (next_u64(&mut state) % 12) as AssetId;
            let mut items = Vec::with_capacity(len);
            for index in 0..len {
                items.push(DiversityItem {
                    // Collisions create repeated assets, exactly like several windows of one video.
                    asset_id: (index as AssetId % asset_span).max(1),
                    score: ((next_u64(&mut state) % 11) as f32) / 10.0,
                });
            }
            let mut phashes = HashMap::new();
            for asset in 1..=asset_span {
                if next_u64(&mut state).is_multiple_of(4) {
                    continue; // missing pHash
                }
                phashes.insert(asset, next_u64(&mut state) as i64);
            }
            let config = SearchDiversityConfig {
                enabled: !next_u64(&mut state).is_multiple_of(5),
                phash_max_distance: (next_u64(&mut state) % 12) as u32,
                mmr_lambda: ((next_u64(&mut state) % 11) as f32) / 10.0,
            };
            let limit = (next_u64(&mut state) % (len as u64 + 3)) as usize;

            let reference = diversity_order_reference(&items, &phashes, &config, limit);
            let optimized = diversity_order(&items, &phashes, &config, limit);
            assert_eq!(
                optimized, reference,
                "case {case} diverged (len={len}, asset_span={asset_span}, limit={limit}, \
                 config={config:?}, items={items:?})"
            );
        }
    }
}
