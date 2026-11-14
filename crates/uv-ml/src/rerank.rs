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

    fn score_pair_onnx(
        &self,
        session: &OrtSessionHandle,
        query: &str,
        doc: &str,
    ) -> Result<f32, UvError> {
        let (ids, mask) = if let Some(tokenizer) = load_rerank_tokenizer(session.model_path()) {
            let encoding = tokenizer
                .encode((query, doc), true)
                .map_err(|e| UvError::Inference(format!("rerank tokenizer encode failed: {e}")))?;
            const MAX_RERANK_LEN: usize = 512;
            let raw_ids = encoding.get_ids();
            let raw_mask = encoding.get_attention_mask();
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

        let (_shape, out) = session.run_i64_pair(&[1, ids.len()], &ids, &mask)?;
        let logit = out.first().copied().unwrap_or(0.0);
        Ok(sigmoid(logit))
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
                for (idx, &doc) in docs.iter().enumerate() {
                    let score = self.score_pair_onnx(session, query, doc)?;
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
