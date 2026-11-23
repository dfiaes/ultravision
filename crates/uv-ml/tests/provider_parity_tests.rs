//! G0-A: numerical parity between CPU and CUDA execution providers on real weights.
//!
//! This lives in its own test binary because the ONNX Runtime environment is process-global and its
//! dylib flavor is fixed at first use: other `ml_tests` tests can initialize it as DirectML, which
//! would make a CUDA assertion in the same process fail for reasons unrelated to parity. Requires
//! the reference GPU; `cargo xtask ci-local` skips it by the `real_` prefix.

use std::path::PathBuf;
use std::sync::Arc;

use uv_core::{ModelManager, ModelRole, Reranker, cosine_similarity_f32};
use uv_ml::{
    BgeReranker, EmbeddingGemma2Embedder, ExecutionProviderKind, ExecutionProviderPreference,
    ModelLoadPolicy, ModelManagerConfig, ModelManifest, OrtModelManager,
};

fn workspace_models_manager_with(ep: ExecutionProviderPreference) -> Arc<OrtModelManager> {
    let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate dir")
        .parent()
        .expect("workspace dir")
        .join("models");
    let manifest = ModelManifest::load(&models_dir.join("manifest.json"))
        .expect("workspace models/manifest.json should parse");
    Arc::new(OrtModelManager::new(ModelManagerConfig {
        models_dir: Some(models_dir),
        manifest: Some(manifest),
        load_policy: ModelLoadPolicy::DeterministicFallback,
        ep_preference: ep,
        ..ModelManagerConfig::default()
    }))
}

#[test]
fn real_provider_parity_cpu_vs_cuda_text_and_rerank() {
    // CUDA first: the ORT environment is process-global and its dylib flavor is fixed at first
    // use. The CPU execution provider stays available inside a CUDA-flavored environment.
    let cuda_manager = workspace_models_manager_with(ExecutionProviderPreference::Cuda);
    let cuda_embedder = EmbeddingGemma2Embedder::new(Arc::clone(&cuda_manager));

    let query = "notebook dell para trabalho e programacao de software";
    let cuda_vec = cuda_embedder
        .embed_text_768(query)
        .expect("cuda text embedding");
    let cuda_guard = cuda_manager
        .acquire(ModelRole::EmbedText)
        .expect("cuda embed_text role");
    let cuda_provider = cuda_manager
        .sessions_for(ModelRole::EmbedText)
        .first()
        .map(|session| session.provider())
        .expect("cuda embed_text session");
    assert_eq!(
        cuda_provider,
        ExecutionProviderKind::Cuda,
        "CUDA provider unavailable; G0-A parity requires the reference GPU"
    );
    drop(cuda_guard);

    let cpu_manager = workspace_models_manager_with(ExecutionProviderPreference::Cpu);
    let cpu_embedder = EmbeddingGemma2Embedder::new(Arc::clone(&cpu_manager));
    let cpu_vec = cpu_embedder
        .embed_text_768(query)
        .expect("cpu text embedding");
    assert_eq!(cpu_vec.len(), cuda_vec.len());
    let cos = cosine_similarity_f32(&cpu_vec, &cuda_vec).expect("cosine between providers");
    assert!(
        cos > 0.999,
        "text embeddings diverge between CPU and CUDA: cos={cos}"
    );
    eprintln!("[provider parity] text_768 cosine CPU×CUDA = {cos:.6}");

    let cpu_guard = cpu_manager
        .acquire(ModelRole::EmbedText)
        .expect("cpu embed_text role");
    let cpu_provider = cpu_manager
        .sessions_for(ModelRole::EmbedText)
        .first()
        .map(|session| session.provider())
        .expect("cpu embed_text session");
    assert_eq!(
        cpu_provider,
        ExecutionProviderKind::Cpu,
        "CPU manager did not commit the CPU provider"
    );
    drop(cpu_guard);

    // Cross-encoder parity: same order; int8 accumulation on different EPs is not bit-exact, so
    // the sigmoid scores are allowed to differ by up to 5 pp.
    let docs = [
        "Notebook Dell Inspiron Intel Core i7 16GB RAM SSD para desenvolvimento",
        "Receita facil de bolo de cenoura com calda de chocolate caseiro",
        "Noticias sobre lancamento de foguete espacial rumo a Marte",
    ];
    let cpu_reranker = BgeReranker::new(Arc::clone(&cpu_manager));
    let cuda_reranker = BgeReranker::new(Arc::clone(&cuda_manager));
    let cpu_scores = cpu_reranker.rerank(query, &docs, 3).expect("cpu rerank");
    let cuda_scores = cuda_reranker.rerank(query, &docs, 3).expect("cuda rerank");
    assert_eq!(cpu_scores.len(), cuda_scores.len());
    for ((cpu_idx, cpu_score), (cuda_idx, cuda_score)) in cpu_scores.iter().zip(cuda_scores.iter())
    {
        assert_eq!(
            cpu_idx, cuda_idx,
            "rerank order diverges between CPU and CUDA: cpu={cpu_scores:?} cuda={cuda_scores:?}"
        );
        assert!(
            (cpu_score - cuda_score).abs() < 5.0e-2,
            "rerank score diverges for doc {cpu_idx}: cpu={cpu_score} cuda={cuda_score}"
        );
    }
    let max_diff = cpu_scores
        .iter()
        .zip(&cuda_scores)
        .map(|((_, cpu), (_, cuda))| (cpu - cuda).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("[provider parity] rerank max |Δsigmoid| = {max_diff:.6}");
}
