//! UV2-03 — wiring of the Deep reranker through the single [`SearchRuntime`].
//!
//! The fast path must not cross-score; deep mode must own the BGE cross-encoder
//! (`rerank.bge-reranker-v2-m3`) and, when `require_real` is set, cross-score through the real
//! ONNX session instead of the deterministic fallback.

use std::path::PathBuf;

use uv_core::{SearchMode, model_ids};
use uv_index::SqliteVecIndex;
use uv_ml::{ModelLoadPolicy, ModelManagerConfig};
use uv_search::{SearchRuntime, SearchRuntimeOptions};

fn temp_db(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "uv-search-rerank-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let db = dir.join("library.db");
    SqliteVecIndex::open(&db).expect("create library db");
    db
}

#[test]
fn deep_mode_owns_the_bge_reranker_and_fast_mode_does_not() {
    let db = temp_db("wiring");

    let fast = SearchRuntime::open(
        &db,
        SearchRuntimeOptions {
            mode: SearchMode::Fast,
            ..SearchRuntimeOptions::default()
        },
    )
    .expect("fast runtime");
    assert!(
        fast.orchestrator().reranker().is_none(),
        "fast mode must not cross-score"
    );

    let deep = SearchRuntime::open(
        &db,
        SearchRuntimeOptions {
            mode: SearchMode::Deep,
            ..SearchRuntimeOptions::default()
        },
    )
    .expect("deep runtime");
    let reranker = deep
        .orchestrator()
        .reranker()
        .expect("deep mode must register a reranker");
    assert_eq!(
        reranker.model_id(),
        model_ids::RERANK_BGE_V2_M3,
        "deep mode must use the BGE cross-encoder"
    );
    assert_eq!(deep.mode(), SearchMode::Deep);
}

/// Requires `models/` weights; `cargo xtask ci-local` skips it (`real_` prefix) and
/// `cargo xtask ci` runs it.
#[test]
fn real_deep_runtime_reranks_with_the_bge_onnx_session() {
    let db = temp_db("real-deep");
    let runtime = SearchRuntime::open(
        &db,
        SearchRuntimeOptions {
            mode: SearchMode::Deep,
            require_real: true,
            manager_config: Some(ModelManagerConfig {
                load_policy: ModelLoadPolicy::StrictManifest,
                ..ModelManagerConfig::default()
            }),
            ..SearchRuntimeOptions::default()
        },
    )
    .expect("deep runtime must verify real text/vision/rerank roles");

    let info = runtime
        .provenance_by_role()
        .remove("rerank")
        .expect("deep runtime must report the rerank role");
    assert!(!info.compact, "placeholder weights are not a real reranker");
    assert!(
        info.provider != uv_ml::ExecutionProviderKind::DeterministicOffline,
        "rerank role fell back to the deterministic backend: {info:?}"
    );

    let reranker = runtime
        .orchestrator()
        .reranker()
        .expect("deep runtime must register a reranker");
    let query = "notebook dell para trabalho e programacao";
    let docs = [
        "Notebook Dell Inspiron Intel Core i7 16GB RAM SSD para desenvolvimento",
        "Receita facil de bolo de cenoura com calda de chocolate caseiro",
    ];
    let ranked = reranker.rerank(query, &docs, 2).expect("real bge rerank");
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].0, 0, "the laptop document must win");
    // A deterministic cross-score floors at sigmoid(-2.2) ≈ 0.0998 for two unrelated texts,
    // so a lower irrelevant score proves the ONNX cross-encoder produced it.
    let irrelevant = ranked[1];
    assert_eq!(irrelevant.0, 1);
    assert!(
        irrelevant.1 < 0.09,
        "irrelevant doc scored {} (deterministic floor is 0.0998): the real BGE session did not run",
        irrelevant.1
    );
    assert!(
        ranked[0].1 > irrelevant.1 + 0.2,
        "the cross-encoder must separate relevant from irrelevant: {ranked:?}"
    );
}
