use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub count: usize,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

impl LatencySummary {
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let sum: f64 = sorted.iter().sum();
        Self {
            count: sorted.len(),
            min_ms: sorted[0],
            p50_ms: percentile(&sorted, 0.50),
            p95_ms: percentile(&sorted, 0.95),
            p99_ms: percentile(&sorted, 0.99),
            max_ms: sorted[sorted.len() - 1],
            mean_ms: sum / (sorted.len() as f64),
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64) * p).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[clamped]
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QueryEvalResult {
    pub id: String,
    pub query: String,
    pub recall_at_10: f64,
    pub mrr: f64,
    pub ndcg_at_10: f64,
    pub took_ms: f64,
    pub returned_top10: Vec<String>,
    pub expected_count: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalSummary {
    pub queries_evaluated: usize,
    pub recall_at_10: f64,
    pub mrr: f64,
    pub ndcg_at_10: f64,
    pub pass_recall_ge_0_75: bool,
    pub pass_mrr_gt_0_65: bool,
    pub pass_ndcg_gt_0_70: bool,
    pub latency: LatencySummary,
}

/// Evaluates `ranked_rel_paths` (highest-ranked first) against `relevant` for a single query.
pub fn score_query_ranking(
    ranked_rel_paths: &[String],
    relevant: &HashSet<String>,
) -> (f64, f64, f64) {
    if relevant.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    // Deduplicate while preserving rank order (a video can emit multiple Moment windows).
    let mut deduped = Vec::new();
    let mut seen = HashSet::new();
    for path in ranked_rel_paths {
        if seen.insert(path.as_str()) {
            deduped.push(path.as_str());
        }
    }

    let mut mrr = 0.0;
    for (idx, path) in deduped.iter().enumerate() {
        if relevant.contains(*path) {
            mrr = 1.0 / ((idx + 1) as f64);
            break;
        }
    }

    let top10 = &deduped[..deduped.len().min(10)];
    let hits_at_10 = top10.iter().filter(|p| relevant.contains(**p)).count();
    let denom_recall = relevant.len().min(10) as f64;
    let recall_at_10 = (hits_at_10 as f64) / denom_recall;

    let mut dcg = 0.0;
    for (idx, path) in top10.iter().enumerate() {
        if relevant.contains(*path) {
            dcg += 1.0 / ((idx as f64) + 2.0).log2();
        }
    }
    let ideal_hits = relevant.len().min(10);
    let mut idcg = 0.0;
    for idx in 0..ideal_hits {
        idcg += 1.0 / ((idx as f64) + 2.0).log2();
    }
    let ndcg_at_10 = if idcg > 0.0 { dcg / idcg } else { 0.0 };

    (recall_at_10, mrr, ndcg_at_10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_computation_exact_and_partial() {
        let rel: HashSet<String> = ["a.jpg", "b.jpg", "c.jpg"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let ranked = vec![
            "x.jpg".to_owned(),
            "a.jpg".to_owned(),
            "b.jpg".to_owned(),
            "c.jpg".to_owned(),
        ];
        let (r10, mrr, ndcg) = score_query_ranking(&ranked, &rel);
        assert!((r10 - 1.0).abs() < 1e-6);
        assert!((mrr - 0.5).abs() < 1e-6);
        assert!(ndcg > 0.70 && ndcg < 1.0);

        let lat = LatencySummary::from_samples(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(lat.count, 5);
        assert_eq!(lat.p50_ms, 30.0);
        assert_eq!(lat.p95_ms, 50.0);
        assert_eq!(lat.max_ms, 50.0);
    }
}
