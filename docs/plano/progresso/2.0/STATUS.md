# UltraVision 2.0.0 — Status de execução

> **Atualizado:** 2026-11-18
> **HEAD:** `6f0151d` + worktree (mudanças não commitadas)
> **Fonte de verdade:** [`../../PLANO-2.0.md`](../../PLANO-2.0.md)
> **Gates:** [`GATES.md`](GATES.md)

## Resumo

| Item | Status | Evidência | Observação |
|---|---|---|---|
| **G0** — Verdade | `EM ANDAMENTO` | [`evidence/G0.md`](evidence/G0.md) | Critérios técnicos OK; falta assinatura do revisor |
| UV2-00 — Runtime único | `FEITO` | [`evidence/UV2-00.md`](evidence/UV2-00.md) | Runtime + app + paridade app×eval em fixture determinística; ONNX real/Deep fica como risco residual |
| UV2-02 — Corrigir eval/calibrate | `FEITO` | [`evidence/UV2-02.md`](evidence/UV2-02.md) | Mesmo manager na ingestão e na consulta; strict por padrão |
| UV2-01 — Proveniência por papel | `FEITO` | [`evidence/UV2-01.md`](evidence/UV2-01.md) | model_id de sessão + provider/dtype/mode/compact + index.* |
| UV2-03 — Deep reranker | `PENDENTE` | — | Runtime cria BGE real em Deep; falta teste dedicado (não usar citação de UV2-02 como evidência própria) |
| UV2-04 — `eval audit` | `FEITO` | [`evidence/UV2-04.md`](evidence/UV2-04.md) | Auditoria real: 0 determinísticos/compactos; cobertura baixa vira G1 |
| UV2-05 — `eval explain` | `PENDENTE` | — | — |
| UV2-06 — Conjunto v2 | `PENDENTE` | — | 500 consultas / pooling |
| UV2-07 — Métricas v2 | `PENDENTE` | — | Recall@20, CI, por classe |
| UV2-08 — Gate dourado | `FEITO` | [`evidence/UV2-08.md`](evidence/UV2-08.md) | 100 consultas, Recall@10 0,995; roda no `cargo xtask ci` |
| UV2-09 — `xtask plan-check` | `FEITO` | [`evidence/UV2-09.md`](evidence/UV2-09.md) | Roda como passo 2/5 do `cargo xtask ci` |

## Fila de ranqueamento por evidência (WS-8, onda 2)

> Bloqueado por G1 e por UV2-22. Executar na ordem; cada linha vira um commit isolado.

| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-90 — Rerank decisivo | `PENDENTE` | — | Depende de UV2-03 + UV2-22 + G1 `PASS`; remove o bônus `score * 0.25` |
| UV2-91 — Evidência com orçamento e ordem | `PENDENTE` | — | Depende de UV2-90; `build_rerank_doc` + corte por canal |
| UV2-92 — Fronteira qualidade × throughput | `PENDENTE` | — | Depende de UV2-06 (500 consultas) + UV2-07 (`eval compare`) + UV2-91; cria `eval frontier` e aplica a §3.5 |
| UV2-93 — Representação compacta (condicional) | `PENDENTE` | — | Só entra se UV2-92 mostrar ganho; schema 9 (`rerank_text`); decisão 1 pp vs 2 pp pendente |
| UV2-94 — Batching por comprimento | `PENDENTE` | — | Depende de UV2-92 (não de UV2-93); paridade de score ε ≤ 1e-6 |

## O que foi provado nesta rodada

- `cargo fmt --all -- --check` → exit 0.
- `cargo check -p uv-search -p uv-cli -p uv-app` → exit 0.
- `cargo test -p uv-search -p uv-cli --lib --tests` → 47 testes, 0 falhas.
- `cargo test -p uv-app --lib` → 141 testes, 0 falhas.
- `cargo test -p uv-app --test db_catalog_tests app_search_runs_through_the_db_orchestrator -- --test-threads=1` → 1 teste, 0 falhas.
- `cargo clippy -p uv-search -p uv-cli -p uv-app --all-targets -- -D warnings` → exit 0.
- `cargo xtask ci` → **All checks passed** (arquitetura, plan-check, fmt, clippy workspace, testes workspace).
- `eval run --set E:\avaliacao-uv --split test --require-real` → baseline real: **Recall@10 0,0850**, MRR 0,1917, nDCG@10 0,0916; p50 80,79 ms, p95 130,32 ms.
- `eval audit --set E:\avaliacao-uv --split test --require-real --fail-on-deterministic` → **OK**, `onnx=4 deterministic=0 compact=0`; cobertura: caption 0%, tags 52%, OCR 5,5%, transcript 5,5%, faces 0%, visual 100%.
- Nenhum `EmbeddingGemma2Embedder::default()`/`BgeReranker::default()` em `crates/uv-cli/src` ou `crates/uv-search/src`.

## O que NÃO foi provado

- **Gate dourado**: 100 consultas com top-10 esperado não estão no CI (UV2-08).
- **Qualidade G1**: Recall@10 8,5% está longe de 0,55; a cobertura (caption 0%, tags 52%, OCR/ASR 5,5%, faces 0%) é o gargalo.
- **Paridade com ONNX real/CUDA e Deep**: o teste app×eval é hermético/determinístico; falta um `real_*` com injeção do manager no `AppService`.
- **`eval compare`/métricas v2**: ainda não existem (UV2-07).
- **Proveniência de sessão versus índice**: os vetores ainda usam namespace `embed.embeddinggemma2.*`; a renomeação/reindexação é UV2-13.

## Próximos passos (ordem)

1. Implementar UV2-08 (gate dourado de 100 consultas no CI) e fechar G0.
2. Iniciar G1: UV2-14/15 (caption PT-BR + cobertura ≥95% de caption/tags/OCR/ASR/faces).
3. UV2-16/17 (FTS PT-BR + query understanding) e UV2-20/21 (pesos por classe + LTR).
4. Reexecutar `eval run` e comparar com o baseline G0 de 8,5%.

## Achados da auditoria que viraram requisito

- `StrictManifest` **não** prova inferência real: artefatos compactos pinados passam na verificação e caem em determinístico via `is_compact_model`. `verify_models` já rejeita compacto; `eval audit` precisa expor o flag.
- `runtime_inventory` não distingue compacto de real; adicionar `compact` é pré-requisito de UV2-04.
- O app precisa reconstruir o runtime quando o toolbox muda; implementado nesta rodada.
- O app Deep não reranqueava no caminho DB; corrigido com `from_parts(..., Some(BgeReranker), manager)`.
- `run_search`/`run_bench_search`/`run_eval` legado usam `require_real:false` por compatibilidade hermética; a política explícita fica para UV2-01/G0.
