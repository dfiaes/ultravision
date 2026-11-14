use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use tokenizers::Tokenizer;
use uv_core::{ModelId, ModelManager, ModelRole, Reranker, UvError, model_ids};

use crate::manager::{ModelManagerConfig, OrtModelManager};
use crate::ort_runtime::OrtSessionHandle;
use crate::semantics::{concept_activations_from_text, fold_ptbr_ascii, tokenize_normalized};

static RERANK_TOKENIZER_CACHE: OnceLock<Option<Tokenizer>> = OnceLock::new();

fn load_rerank_tokenizer(model_path: &Path) -> Option<&'static Tokenizer> {
    RERANK_TOKENIZER_CACHE
        .get_or_init(|| {
            let candidates = [
                model_path.parent().map(|p| p.join("tokenizer.json")),
                Some(PathBuf::from("models/rerank/tokenizer.json")),
                Some(crate::default_models_dir().join("rerank/tokenizer.json")),
            ];
            for cand in candidates.into_iter().flatten() {
                if cand.is_file()
                    && let Ok(tok) = Tokenizer::from_file(&cand)
                {
                    return Some(tok);
                }
            }
            None
        })
        .as_ref()
}

/// Cross-encoder reranker adapter (`rerank.bge-reranker-v2-m3@1.0@q8`) implementing
/// [`uv_core::Reranker`].
pub struct BgeReranker {
    manager: Arc<OrtModelManager>,
}

impl std::fmt::Debug for BgeReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BgeReranker").finish_non_exhaustive()
    }
}

impl Default for BgeReranker {
    fn default() -> Self {
        Self::new(Arc::new(
            OrtModelManager::new(ModelManagerConfig::default()),
        ))
    }
}

impl BgeReranker {
    pub fn new(manager: Arc<OrtModelManager>) -> Self {
        Self { manager }
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }

    pub fn score_pair_onnx(
        &self,
        session: &OrtSessionHandle,
        query: &str,
        doc: &str,
    ) -> Result<f32, UvError> {
        let scores = self.score_batch_onnx(session, query, &[doc])?;
        scores
            .into_iter()
            .next()
            .ok_or_else(|| UvError::Inference("reranker produced empty output".to_owned()))
    }

    /// Evaluates `(query, doc)` pairs in batched CUDA inference passes of up to 32 items.
    pub fn score_batch_onnx(
        &self,
        session: &OrtSessionHandle,
        query: &str,
        docs: &[&str],
    ) -> Result<Vec<f32>, UvError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let tokenizer = load_rerank_tokenizer(session.model_path());
        const MAX_RERANK_LEN: usize = 512;
        let mut results = Vec::with_capacity(docs.len());

        for chunk in docs.chunks(32) {
            let mut batch_ids = Vec::with_capacity(chunk.len());
            let mut batch_mask = Vec::with_capacity(chunk.len());
            let mut max_len = 0usize;

            for &doc in chunk {
                let (ids, mask) = if let Some(tok) = tokenizer {
                    let enc = tok.encode((query, doc), true).map_err(|e| {
                        UvError::Inference(format!("rerank tokenizer encode failed: {e}"))
                    })?;
                    let raw_ids = enc.get_ids();
                    let raw_mask = enc.get_attention_mask();
                    let take = raw_ids.len().min(MAX_RERANK_LEN);
                    let ids: Vec<i64> = raw_ids[..take].iter().map(|&id| i64::from(id)).collect();
                    let mask: Vec<i64> = (0..take)
                        .map(|i| i64::from(raw_mask.get(i).copied().unwrap_or(1)))
                        .collect();
                    (ids, mask)
                } else {
                    let mut ids = Vec::with_capacity((query.len() + doc.len()).min(1024) + 3);
                    ids.push(0_i64); // <s>
                    for &b in query.as_bytes().iter().take(256) {
                        ids.push(i64::from(b) + 4);
                    }
                    ids.push(2_i64); // </s>
                    for &b in doc.as_bytes().iter().take(760) {
                        ids.push(i64::from(b) + 4);
                    }
                    ids.push(2_i64); // </s>
                    let mask = vec![1_i64; ids.len()];
                    (ids, mask)
                };

                max_len = max_len.max(ids.len());
                batch_ids.push(ids);
                batch_mask.push(mask);
            }

            max_len = max_len.max(1);
            let b_size = chunk.len();
            let mut flat_ids = vec![0_i64; b_size * max_len];
            let mut flat_mask = vec![0_i64; b_size * max_len];

            for (i, (ids, mask)) in batch_ids
                .into_iter()
                .zip(batch_mask.into_iter())
                .enumerate()
            {
                for (j, (&id, &m)) in ids.iter().zip(mask.iter()).enumerate() {
                    flat_ids[i * max_len + j] = id;
                    flat_mask[i * max_len + j] = m;
                }
            }

            let (_shape, out) = session.run_i64_pair(&[b_size, max_len], &flat_ids, &flat_mask)?;
            for i in 0..b_size {
                let logit = out.get(i).copied().unwrap_or(0.0);
                results.push(sigmoid(logit));
            }
        }

        Ok(results)
    }
}

impl Reranker for BgeReranker {
    fn model_id(&self) -> ModelId {
        model_ids::RERANK_BGE_V2_M3
    }

    fn rerank(
        &self,
        query: &str,
        docs: &[&str],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>, UvError> {
        if docs.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }

        let _guard = self.manager.acquire(ModelRole::Rerank)?;
        let sessions = self.manager.sessions_for(ModelRole::Rerank);

        let mut scored = Vec::with_capacity(docs.len());
        match sessions.first() {
            Some(session) if !session.is_compact_model() => {
                let scores = self.score_batch_onnx(session, query, docs)?;
                for (idx, score) in scores.into_iter().enumerate() {
                    scored.push((idx, score));
                }
            }
            _ => {
                for (idx, &doc) in docs.iter().enumerate() {
                    scored.push((idx, deterministic_cross_score(query, doc)));
                }
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k.min(scored.len()));
        Ok(scored)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn deterministic_cross_score(query: &str, doc: &str) -> f32 {
    let q_folded = fold_ptbr_ascii(query);
    let d_folded = fold_ptbr_ascii(doc);
    let q_toks = tokenize_normalized(&q_folded);
    if q_toks.is_empty() {
        return 0.0;
    }
    let d_toks = tokenize_normalized(&d_folded);
    let q_set: HashSet<&str> = q_toks.iter().map(String::as_str).collect();
    let d_set: HashSet<&str> = d_toks.iter().map(String::as_str).collect();

    let exact_hits = q_set.intersection(&d_set).count() as f32;
    let token_recall = exact_hits / (q_set.len() as f32);

    // Multilingual PT-BR / EN semantic concept overlap (handles synonyms & cross-lingual terms).
    let q_concepts = concept_activations_from_text(&q_folded);
    let d_concepts = concept_activations_from_text(&d_folded);
    let q_norm: f32 = q_concepts.iter().map(|v| v * v).sum::<f32>().sqrt();
    let d_norm: f32 = d_concepts.iter().map(|v| v * v).sum::<f32>().sqrt();
    let semantic_cos = if q_norm > 1e-5 && d_norm > 1e-5 {
        let dot: f32 = q_concepts
            .iter()
            .zip(d_concepts.iter())
            .map(|(a, b)| a * b)
            .sum();
        (dot / (q_norm * d_norm)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let phrase_bonus = if !q_folded.is_empty() && d_folded.contains(&q_folded) {
        0.75
    } else {
        0.0
    };

    let logit = -2.2 + token_recall * 4.2 + semantic_cos * 2.2 + phrase_bonus;
    sigmoid(logit)
}
