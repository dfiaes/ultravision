# UltraVision 2.0.0 — Status de execução

> **Atualizado:** 2026-11-29
> **Referência operacional:** `09c54ee` (métricas temporais integradas; CI-local iniciado, resultado pendente)
> **Escopo do release:** V2 Windows pessoal, sem distribuição/comercialização. G4 exige pacote instalável, hashes e smoke test, não assinatura; G5/macOS está fora de escopo. Decisão: [`ADR-006`](../../../adr/ADR-006-personal-windows-v2-scope.md).
> **Fonte de verdade:** [`../../PLANO-2.0.md`](../../PLANO-2.0.md)
> **Gates:** [`GATES.md`](GATES.md)

## Resumo

| Item | Status | Evidência | Observação |
|---|---|---|---|
| **G0** — Verdade (G0-A + G0-B) | `EM ANDAMENTO` | [`evidence/G0.md`](evidence/G0.md) | G0-A tecnicamente completo (paridade CPU×CUDA e app×eval com pesos reais); falta assinatura de revisor e ci no commit de fechamento; G0-B parcial (UV2-95/96/05 feitos; UV2-107 medido; classes de consulta e UV2-97/98/99 ainda dependem de dados humanos) |
| UV2-00 — Runtime único | `FEITO` | [`evidence/UV2-00.md`](evidence/UV2-00.md) | Runtime + app + paridade app×eval em fixture determinística; ONNX real/Deep fica como risco residual |
| UV2-02 — Corrigir eval/calibrate | `FEITO` | [`evidence/UV2-02.md`](evidence/UV2-02.md) | Mesmo manager na ingestão e na consulta; strict por padrão |
| UV2-01 — Proveniência por papel | `FEITO` | [`evidence/UV2-01.md`](evidence/UV2-01.md) | model_id de sessão + provider/dtype/mode/compact + index.* |
| UV2-03 — Deep reranker | `FEITO` | [`evidence/UV2-03.md`](evidence/UV2-03.md) | Teste dedicado + `eval run --mode deep --require-real` em Full e M0; `rerank` BGE q8 ONNX/CUDA, não compacto; audit Full `onnx=6 deterministic=0 compact=0` |
| UV2-04 — `eval audit` | `FEITO` | [`evidence/UV2-04.md`](evidence/UV2-04.md) | Auditoria real: 0 determinísticos/compactos; cobertura baixa vira G1 |
| UV2-05 — `eval explain` | `FEITO` | [`evidence/UV2-05.md`](evidence/UV2-05.md) | 20 consultas Full/Deep no dev: união 0,7688 → final 0,8670; rerank_input 0,7807; artefato JSON anexado |
| UV2-06 — Conjunto v2 | `PENDENTE` | — | 500 consultas naturais, qrels humanos, pooling e adjudicação |
| UV2-07 — Métricas v2 | `PENDENTE` | — | Depende de UV2-95/96; Recall convencional, Success, MRR@10/100 e candidate recall por estágio |
| UV2-08 — Gate dourado | `FEITO` | [`evidence/UV2-08.md`](evidence/UV2-08.md) | 100 consultas, Recall@10 0,995; teste estrutural, não qualidade semântica |
| UV2-09 — `xtask plan-check` | `FEITO` | [`evidence/UV2-09.md`](evidence/UV2-09.md) | Roda como passo 2/5 do `cargo xtask ci`; parser agora aceita IDs de 2–3 dígitos |

## Fila P0 — medição defensável e caminho exato

> Esta é a fila real de curto prazo. Nenhuma tarefa de ANN, LTR ou WS-8 começa antes dela.

| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-95 — Métricas corretas | `FEITO` | [`evidence/UV2-95.md`](evidence/UV2-95.md) | Recall@10 convencional 0,0584; normalizado 0,0793; Success@10 0,50; MRR@10/100; judged@10 0,07 |
| UV2-96 — Candidate recall por estágio | `FEITO` | [`evidence/UV2-96.md`](evidence/UV2-96.md) | `SearchTrace` + `eval explain`; dev: união 0,7688 → final 0,5052; 14/20 perdem ≥20 pp |
| UV2-97 — Qrels auditáveis | `PARCIAL` | [`evidence/UV2-97.md`](evidence/UV2-97.md) | 757 humanos, 0 IA; faltam adjudicação, guideline e amostra de dupla anotação |
| UV2-98 — Splits e lockbox | `PARCIAL` | [`evidence/UV2-98.md`](evidence/UV2-98.md) | `validation` + `group_id` + detecção de vazamento; conjunto real tem 0 validation e sem lockbox |
| UV2-99 — Negativas e abstenção | `PARCIAL` | [`evidence/UV2-99.md`](evidence/UV2-99.md) | `negative_kind`, FPR e risk–coverage; 1 negativa não classificada e sem limiar de produção |
| UV2-100 — Fast path exato | `FEITO` | [`evidence/UV2-100.md`](evidence/UV2-100.md) | Filtro vazio usa matriz; A/B 200 assets sem regressão; escala em UV2-103 |
| UV2-101 — Cap de 100k e pós-filtro | `FEITO` | [`evidence/UV2-101.md`](evidence/UV2-101.md) | Sem cap; FTS filtra antes do limite; teste de asset permitido abaixo do top-N |
| UV2-102 — Planner cache + telemetria | `FEITO` | [`evidence/UV2-102.md`](evidence/UV2-102.md) | Cache por fingerprint; impressões assíncronas; evento ainda síncrono para manter o ID |
| UV2-30 — Benchmark de escala 50k/100k/500k | `FEITO` | [`evidence/UV2-30.md`](evidence/UV2-30.md) | Sintético: warm p95 24,76/65,72/293,48 ms; concorrência expõe recarga da matriz (p95 220/378/1.796 ms); ANN necessária |
| UV2-103 — Benchmarks reais + run manifest | `PARCIAL` | [`evidence/UV2-103.md`](evidence/UV2-103.md) | 50 fotos reais 12,17–16,78 MP, 32 na ingestão concorrente, p95 warm 100,67 ms; faltam 100k/500k reais, HEIC/12–48 MP, filtros finos e Fast/Deep/perfis |
| UV2-104 — Gerações de índice e reindex | `FEITO` | [`evidence/UV2-104.md`](evidence/UV2-104.md) | Schema 10, tombstones, swap atômico/delta replay, `index reindex --vectors-only` real em 50 fotos (150 embeddings, 14 tabelas não vetoriais intactas), restore 10k; artefatos não vetoriais completos e ANN seguem como follow-ups |
| UV2-105 — Licenças e orçamento | `FEITO` | [`evidence/UV2-105.md`](evidence/UV2-105.md) | Pesos de rosto como `LicenseRef-InsightFace-NonCommercial`, teste impede regressão; full instalado medido 2.151,98 MB, meta revista para ≤ 2,2 GB (ADR-005) com 1,8 GB como comprimido; redistribuição ainda bloqueada |
| UV2-106 — Deep visual/temporal | `PENDENTE` | — | Condicional a UV2-107; não é pré-requisito de G2 |
| UV2-107 — Ablações por estágio | `PARCIAL` | [`evidence/UV2-107.md`](evidence/UV2-107.md) | `eval ablate` com oito variantes e índice congelado; 41/41 top-10 Deep idênticos ao baseline; falta classe anotada nas consultas |
| UV2-108 — `plan-check` v2 | `FEITO` | [`evidence/UV2-108.md`](evidence/UV2-108.md) | Dependências (órfã/ciclo/FEITO×pendente), commit×HEAD, dono, artefatos únicos e ADR em evidência; 21 testes, `plan-check` verde |

## Onda 2 — latência (ANN, cache, leitura)

> Implementação iniciada sem fechar G2; cada tarefa só vira `FEITO` com comando, evidência e revisão. Nenhum número abaixo substitui a medição real de 100k/500k de UV2-103.

| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-31 — `AnnIndex` trait | `FEITO` | [`evidence/UV2-31.md`](evidence/UV2-31.md) | Trait + usearch com fallback exato explícito (`mode`/`fallback_reason`); 70 testes em `uv-index` |
| UV2-32 — HNSW persistente | `FEITO` | [`evidence/UV2-32.md`](evidence/UV2-32.md) | `<library>/ann/<space>/<model>/g<generation>/`, publish atômico, reopen sem perda, M=32/efC=200/efS=64 |
| UV2-33 — Upsert/delete/tombstone | `FEITO` | [`evidence/UV2-33.md`](evidence/UV2-33.md) | 10k inserts + 10k deletes; tombstone append-only com reparo no reopen e compactação no rebuild |
| UV2-34 — Recall gate | `PARCIAL` | [`evidence/UV2-34.md`](evidence/UV2-34.md) | `ann check` real em 200 assets/357 vetores 768d: k-th-distance **1,0000** (estrito 0,546 por rajadas quase idênticas), 100 fallbacks=0; `bench --ann` p95 84,75 ms vs 90,91 exact; falta 100k/500k e fan-out de vídeo |
| UV2-35 — Cache de consulta | `FEITO` | [`evidence/UV2-35.md`](evidence/UV2-35.md) | 200 assets: off p95 84,33 ms / on p95 **1,33 ms** (1000 hits/100 misses); invalidação por catálogo/geração/journal/personalização; novo event id por hit |
| UV2-36 — Conexões de leitura | `FEITO` | [`evidence/UV2-36.md`](evidence/UV2-36.md) | `ReadPool` + adoção no `SqliteVecIndex`/orquestrador; busca concorrente a 32 fotos com p95 91,97 ms e overlap; evento síncrono + impressões em lote no worker |
| UV2-37 — Canais paralelos | `PARCIAL` | [`evidence/UV2-37.md`](evidence/UV2-37.md) | Canais em `std::thread::scope` sobre o pool, paridade 1×4 de resultado/trace/telemetria; em 200 assets ganho dentro do ruído (p95 90,91 vs 92,78 ms); falta 100k |
| UV2-38 — Streaming de resultados | `PARCIAL` | [`evidence/UV2-38.md`](evidence/UV2-38.md) | Parcial antes do rerank + head-first (10 vs 64 assets no bench concorrente); timings: embed 61,8 ms, retrieval 6,6, hydrate 0,9, aggregate 0,0; p95 85,7 ms (10) / 95,3 ms (100); < 50 ms em 100k não provado |
| UV2-39 — Hidratação em lote | `FEITO` | [`evidence/UV2-39.md`](evidence/UV2-39.md) | Contador de statements: 9 consultas para 125 assets (0,07/resultado) e 13 para 62; p95 com 100 resultados caiu a 95,3 ms após remover reagregação/diversidade O(n²) |


## Onda 3 — entrega pessoal Windows

| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-58 — CI remoto Windows | `FEITO` | [`evidence/UV2-58.md`](evidence/UV2-58.md) | `windows-ci.yml` + `windows-package.yml` (Online hospedado, Offline/CUDA self-hosted); validado com actionlint/PyYAML/AST e `verify-artifacts` real |
| Pacote Windows 2.0.0 | `PARCIAL` | [`evidence/G4.md`](evidence/G4.md) | Offline DirectML 1.519 MiB / 2,09 GiB instalado, CUDA 2.611 MiB, Online 24,22 MiB; build `2f2d034`, hashes validados, smoke Online/Offline PASS; falta upgrade real 1.0.10 e aceite do proprietário |
| Espaço (G6) | `PARCIAL` | [`evidence/G6.md`](evidence/G6.md) | CLI `space report/apply/undo`; hardlink + undo + dry-run testados; faltam quarentena, UI e relatório real de 10 GB |

## Fila de ranqueamento por evidência (WS-8, onda 2)

> Bloqueado por G1, por UV2-22 (integração funcional) e por UV2-95..99. Executar na ordem; cada linha vira um commit isolado.

| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-90 — Rerank decisivo | `PENDENTE` | — | Remove o bônus `score * 0.25`; ganho medido com IC ou decisão documentada de não adotar |
| UV2-91 — Evidência com orçamento e ordem | `PENDENTE` | — | Depende de UV2-90; `build_rerank_doc` + corte por canal |
| UV2-92 — Fronteira qualidade × throughput | `PENDENTE` | — | Depende de UV2-06 + UV2-07 + UV2-95..99 + UV2-91; cria `eval frontier` |
| UV2-93 — Representação compacta (condicional) | `PENDENTE` | — | Só entra se UV2-92 mostrar ganho; resumo 150 ou embedding única; schema 10 via UV2-104 |
| UV2-94 — Batching por comprimento | `PENDENTE` | — | Depende de UV2-92, não de UV2-93; não bloqueia G2; ε ≤ 1e-6 |

## Decisão estratégica — medir antes de ranquear (2026-11-18)

1. **A baseline precisa poder reprovar o produto.** O 8,5% foi medido com 11 consultas/M0; UV2-95 recalculou para **5,84% convencional** e UV2-96 mostrou que a perda acontece depois do retrieval. G0 só fecha com G0-A + G0-B.
2. **Métricas convencionais e qrels humanos.** `Recall@10` truncado vira recall normalizado; MRR declara o k; item não julgado é `unjudged`.
3. **Candidate recall por estágio.** Em 20 consultas de dev: união **0,7688**, fused 0,6987, final **0,5052**; 14/20 perdem ≥20 pp. O gargalo imediato é agregação/diversidade, não ANN.
4. **Caminho exato antes de ANN.** Filtro vazio, cap de 100k, pós-filtro, hidratação e telemetria são o próximo gargalo de performance.
5. **Retrieval-first, mas não retrieval-only.** A união contém 77% dos relevantes; se o resultado final retém 51%, o ranking/agregação também precisa ser corrigido.
6. **Regra tiered:** 1 pp de nDCG para 2× no default; até 2 pp para ≥8× apenas em modo throughput opt-in, com IC 95% e ADR.
7. **Trilhas separadas:** instalador, macOS e espaço não bloqueiam a busca.

## O que foi provado nesta rodada

- `cargo xtask ci` → **All checks passed** no worktree da UV2-96 (commit `23b0c63`).
- `eval run --set E:\avaliacao-uv --split test --require-real` (2026-11-18, histórico) → Recall@10 0,0850, MRR 0,1917, nDCG@10 0,0916; p50 80,79 ms, p95 130,32 ms.
- `eval audit` → **OK**, `onnx=4 deterministic=0 compact=0`; cobertura: caption 0%, tags 52%, OCR 5,5%, transcript 5,5%, faces 0%, visual 100%.
- Gate dourado de 100 consultas → **Recall@10 0,9950**, 0 regressões, ~1,4 s; teste estrutural.
- UV2-95 → baseline recalculado com métricas explícitas: **Recall@10 convencional 0,0584**, normalizado 0,0793, **Success@10 0,5000**, MRR@10 0,1950, MRR@100 0,2126, nDCG@10 0,0814, **judged@10 0,0700**, candidate recall@100 0,5049.
- UV2-96 → stage recall em 20 consultas de dev: união **0,7688**, fused 0,6987, aggregated 0,6987, final **0,5052**; 14/20 perdem ≥20 pp entre união e final. O gargalo imediato é agregação/diversidade, não ANN.
- UV2-97 → `eval audit` classifica 757 rótulos: **human=757, ai_prelabel=0, other=0, reviewed=757, adjudicated=0, guideline=0**; qrels só de IA são rejeitados com `--fail-on-ai-labels`.
- UV2-98 → `validation` reconhecido, `group_id` obrigatório na validação de grupo e vazamento de texto/grupo entre splits rejeitado; conjunto real ainda tem 0 consultas de validation.
- UV2-99 → `negative_kind`, `neg_fpr=1,0` com 1 negativa e curva risk–coverage; nenhum limiar de abstenção em produção.
- UV2-100 → filtro vazio não vai ao kNN; A/B em 200 assets: warm p50 67,03 → 68,36 ms, p95 80,51 → 81,66 ms (sem regressão; ganho de escala é UV2-103).
- UV2-101 → conjunto filtrado sem cap de 100k; FTS/caption/speech/OCR filtram antes de truncar; teste de regressão cobre asset permitido abaixo do top-N.
- UV2-102 → planner cache por fingerprint e impressões em background; evento de busca continua síncrono. Bench 200 assets sem ganho mensurável (warm p50 68,63 / p95 84,43 ms).
- UV2-103 → `bench search` com filtros e run manifest; 200 assets: warm p95 87,26 ms (`none`), 80,58 (`photo`), 105,48 (`video`), 72,57 (`favorite`). Medição real nova: 50 fotos de 12,17–16,78 MP, 100 consultas ×10 passes, Fast strict, warm p95 **100,67 ms**; 32 fotos novas durante a janela medida, overlap comprovado, 0 falhas, origem e WAL intactos e snapshot removido.
- UV2-30 → `bench scale` sintético no HEAD `0662aa4`: 50k/100k/500k, warm p95 **24,76/65,72/293,48 ms**; sob escrita concorrente, p95 do caminho sem filtro **220,35/377,90/1.796,39 ms**. O caminho exato já perde o orçamento de G2 em 100k; ANN não pode ser adiada por falsa aprovação.
- UV2-104 → reindex vetorial real em 50 fotos: geração 1→2, 150 embeddings, 0 falhas, 0 jobs pendentes, 100 vetores na geração publicada, schema 10 e verificação de 14 tabelas não vetoriais inalteradas.
- UV2-03 → teste dedicado em `uv-search`: Fast não cross-scoreia e Deep registra o BGE q8; o `real_` prova pontuação ONNX (relevante 0,4016 vs irrelevante 1,62e-5, abaixo do piso determinístico 0,0998).
- UV2-03 → `eval run --split dev --mode deep --require-real --profile full` exit 0 (41 consultas): **Recall@10 0,4143**, norm 0,5389, **Success@10 1,0**, MRR@10 0,7042, nDCG@10 0,5301, **judged@10 0,5075**, cand@100 0,8719; `rerank` = BGE q8 CUDA/fp32/onnx, não compacto; `eval audit` Full → **onnx=6 deterministic=0 compact=0**; stage recall união 0,822 → fused 0,924 → **rerank_input 0,796** → aggregated 0,942 → final 0,872.
- UV2-03 → mesmo comando em M0/Deep (artefato separado): Recall@10 0,0718, judged@10 0,11, cand@100 0,5666; `onnx=5 deterministic=0 compact=0`. A diferença Full×M0 mostra que caption/OCR/faces são o que sustenta o retrieval, não o reranker.
- UV2-03 → evidência fechada com teste dedicado, baselines Deep Full/M0 e `eval audit` sem artefatos determinísticos; `cargo xtask ci-local` → **All hermetic checks passed**.
- `cargo xtask ci` → **All checks passed** no HEAD `4d976a3` (inclui testes `real_*` de GPU, paridade CPU×CUDA, paridade app×eval real e suítes de app/CLI).
- UV2-03 → proveniência do Deep agora é tomada antes e depois do laço de consultas (`merge_provenance`), senão a evicção ociosa removia `embed_vision` de execuções longas e o audit falhava.
- Paridade com pesos reais (`bba0e65`, `9a1f1a5`): CPU×CUDA com texto cos 0,999272 e BGE na mesma ordem (Δsigmoid máx. 0,024920); app×eval no mesmo banco retorna o mesmo top-10, com `embed_text` ONNX/CUDA não compacto.
- UV2-104 → gerações de índice no schema 10 (`0009` + `0010`): registry+ponteiro, busca só na publicada, swap atômico com **delta replay**, tombstones persistentes, manifesto verificado e CLI `index generation list|publish|abandon` + `index reindex --vectors-only`. Testes cobrem build interrompido, leitores concorrentes, banco legado, restore 10k, 10k inserções/remoções e reindex vetorial.
- UV2-104 → `cargo xtask ci` verde na rodada de fechamento (delta replay + CLI): HEAD `4d976a3`.
- UV2-107 → `eval ablate` real em dev/Full: oito variantes sobre o mesmo snapshot, 880 vetores e fingerprint inalterado; `default_deep` reproduz 41/41 top-10 do baseline. Lexical Fast nDCG 0,5017 vs default Fast 0,4611; personalização off 0,1798; Deep default 0,5301; sem agregação temporal cand@100 0,9275 vs 0,8796. A tabela por classe fica bloqueada em `unclassified`.
- Nenhum `EmbeddingGemma2Embedder::default()`/`BgeReranker::default()` em `crates/uv-cli/src` ou `crates/uv-search/src`.
- UV2-31..34 → ANN HNSW persistente atrás de `AnnIndex`, com publicação por geração em `<library>/ann/` e tombstones; recall@10 **1,0000** em 10k vetores 64d clustered e mesmos `vec_rowid` do exato em 500 vetores × 2 spaces. O caminho de busca usa ANN só com `set_ann_enabled(true)`, valida geração/dimensão/corpus e cai no exato com motivo contado (`AnnQueryStats`).
- UV2-34 → `ann build`/`ann check` na biblioteca real de 200 assets (357 visuais 768d + 43 texto): build visual/text `published` (dim 768), check visual 100 consultas `served=100 fallbacks=0`, k-th-distance **1,0000** e estrito 0,546 (rajadas quase idênticas tornam o top-10 exato ambíguo); texto k=5, 20 consultas, **1,0000** estrito.
- UV2-35 → cache LRU por consulta/plano/geração/filtros: 200 assets, 100 consultas ×10, cache **off** p95 84,33 ms → **on** p95 **1,33 ms** (p50 0,74 ms), 1000 hits/100 misses e 0 evictions com capacidade 128; hits emitem novo `search_event_id` e impressões novas.
- UV2-34 → `bench search --ann` em 200 assets: p95 **84,75 ms** vs **90,91 ms** no exato, 1400/1400 consultas servidas e 0 fallbacks; `index reindex --vectors-only --ann` publica a ANN da nova geração.
- UV2-37 → canais paralelos (4) com paridade total de resultado/trace/telemetria contra 1; em 200 assets p95 90,91 vs 92,78 ms (ruído), ganho a medir em 100k.
- UV2-36 → `ReadPool` adotado por `SqliteVecIndex`/orquestrador (matriz, catálogo, canais, hidratação); 7 testes novos provam paridade e 4 leitores durante 120 inserts. Bench com 50 fotos reais e 32 fotos ingeridas na janela medida: overlap=true, warm p95 **91,97 ms** (UV2-103 antes do pool: 100,67 ms).
- UV2-38/39 → parcial emitido antes do rerank, head-first hidrata `partial_assets` 10 em média contra `total_assets` 63,9 no bench concorrente; timings por estágio em 200 assets: **embed 61,8 ms**, retrieval 6,6 ms, hydrate 0,9 ms, aggregate 0,0 (limit 10) e 68,5/8,4/1,1/0,3 ms (limit 100). Hidratação usa 9 statements para 125 assets (0,07 por resultado); primeiro parcial p95 85 ms (10) / 94 ms (100), budget de 50 ms dominado pelo embedding. A agregação de 100 resultados caiu de 156,3 para **95,3 ms** de p95 após reuso do parcial e diversidade incremental.
- `cargo xtask ci` → **All checks passed** em `8d11151`; `cargo clippy --workspace --all-targets -- -D warnings` verde em `e14af53`.
- `cargo xtask ci` → **All checks passed** em `1625957` (já com ANN delta, CI, instalador, espaço e telemetria); `ci-local` verde em `d93a6dd`.
- UV2-31/32 → ANN incremental: `sync_ann_delta` com watermark em `sync.txt`, snapshot `keys.txt`, replay idempotente, fallback exato observável; 11 testes de integração ANN.
- UV2-36c → evento de busca síncrono + impressões em lote transacional no worker; 11 testes de telemetria no `uv-db`.
- G6 → `space report/apply/undo`: hardlink de duplicatas exatas, dry-run imutável, undo com validação de hash/journal e 10 testes; E2E manual confirmou link count 2 e restauração.
- UV2-58 → workflows Windows de CI e pacote (Online hospedado; Offline/CUDA self-hosted), validados com actionlint/PyYAML/AST e `verify-artifacts` real.
- Migração → checksum de migração agora normaliza LF e aceita o checksum CRLF legado das bibliotecas 1.x; teste de regressão cobre o upgrade.
- Pacote Windows 2.0.0 → build reproduzível com manifesto/hashes; smoke Online e Offline DirectML com instalação, `db check`, reinstalação e desinstalação preservando a biblioteca. Números finais na evidência G4.
- Remoção de pasta → causa do `FOREIGN KEY constraint failed` encontrada (`asset_duplicates.canonical_id ON DELETE RESTRICT`) e corrigida em `f8e1e43`; hotfix portátil com `apply-hotfix.ps1` em `dist\UltraVision-2.0.0-hotfix-f8e1e43.zip`. Teste de regressão no `uv-db`.

## O que NÃO foi provado

- **Entrega Windows pessoal:** o pacote 2.0.0, hashes e smoke Online/Offline estão prontos; o upgrade a partir do instalador 1.0.10 real não foi executado (a biblioteca 1.0.9 existente abriu em schema 10 e o smoke reinstala por cima da mesma versão). A aceitação final do proprietário é o passo humano restante.
- **G3 throughput real:** `fixtures/photos-1k` é sintética (192×144) e `fixtures/videos-100` não existe; nenhum número de throughput com mídia real 1k/100 foi produzido.

- **Cobertura de julgamento:** `judged@10 = 0,0700` no baseline M0 antigo; no Deep/Full de UV2-03 sobe para **0,5075**, ainda abaixo do alvo de G1 (0,80). O Recall@10 convencional de 0,0584 segue como baseline M0 de 11 consultas.
- **Qrels humanos:** 757 rótulos humanos em 52 consultas, mas `adjudicated=0`, `guideline=0` e sem amostra de dupla anotação.
- **Negativas/abstenção:** 1 negativa no test e 1 no dev, ambas `unclassified`; `neg_fpr=1,0` e nenhum limiar de abstenção calibrado.
- **Splits/lockbox:** `validation` e detecção de vazamento existem, mas o conjunto real tem 0 consultas de validation e não há biblioteca lockbox.
- **Paridade ONNX×CUDA formal:** concluída em G0-A (texto cos 0,999272; BGE mesma ordem, Δsigmoid ≤ 0,024920); o aviso de preload de `cudart64_13.dll` permanece como risco residual de runtime.
- **Cobertura Full:** caption 100%, faces 69%, OCR 29,5%, transcript 5,5%, tags 52% — executa, mas não cobre todos os elegíveis (G1).
- **Rerank input:** 0,207 (M0) e 0,796 (Full) contra fused 0,924. O BGE não recupera o que o documento de rerank omite; a correção é UV2-90/91, não o modelo.
- **Qualidade do candidate recall:** no Full/Deep, união 0,822 → final 0,872; falta o conjunto v2, qrels completos e o lockbox.
- **Ablações por classe:** UV2-107 mediu as variantes, mas `queries.jsonl` não tem classe anotada; `by_class` contém somente `unclassified` e não pode decidir se visual pura/região/vídeo longo justifica UV2-106.
- **Caminho exato:** as correções de filtro/cap/pós-filtro estão provadas, mas o benchmark sintético mostrou p95 65,72 ms em 100k e 293,48 ms em 500k no caminho sem filtro; o orçamento de G2 não é cumprido sem ANN/cache e caminho filtrado melhor.
- **Gerações de índice:** o delta replay cobre escritas que chegam durante o build; tombstones e `index reindex --vectors-only` estão implementados e medidos em mídia real. Reindex de artefatos compartilhados não vetoriais, áudio (modelo ausente no pack) e swap de ANN (`ann_state`) seguem pendentes.
- **Filtro de data real:** o `bench search --filter date:YYYY..YYYY` existe e tem teste de integração, mas a biblioteca real de 200 assets tem `captured_at` nulo em 100% das linhas; nenhuma medição real de data/filtros finos foi feita.
- **ANN/LTR:** a ANN existe, está integrada (opt-in), tem `ann build`/`ann check` e mede k-th-distance 1,0000 em 200 assets reais 768d; o recall estrito é ambíguo em rajadas quase idênticas (0,546) e ainda faltam 100k/500k, filtros finos e fan-out de vídeo. LTR não foi implementado.
- **Latência de primeiro card:** o parcial chega antes do rerank, mas p95 de 90 ms com ingestão ativa (50 fotos reais, pesos reais) e 83 ms em 200 assets está acima do orçamento de 50 ms; o gargalo medido é o embedding da consulta, não a hidratação. Falta a decomposição em 100k.
- **Conexões de leitura:** o `ReadPool` está adotado na matriz, catálogo, canais e hidratação, com busca concorrente à ingestão provada; a telemetria ainda escreve pela conexão do ator (UV2-36c).
- **Hidratação:** os lotes `IN (...)` reduzem consultas por página (301 → 4 para 100 resultados, analítico), mas não há contador de statements por busca para provar o critério do plano.
- **Licença:** `buffalo_l`/ArcFace estão marcados como `LicenseRef-InsightFace-NonCommercial`; a redistribuição continua bloqueada até decisão de produto.
- **Proveniência de sessão versus índice:** os vetores ainda usam namespace `embed.embeddinggemma2.*`; rename/reindex é UV2-13.

## Próximos passos (ordem)

1. UV2-97/98/99 + classes de UV2-107 (dados): adjudicação/guideline/dupla anotação, consultas de validation/lockbox, negativas classificadas com limiar de abstenção e classe anotada por consulta. UV2-95/96 estão feitos; UV2-107 tem harness/medição prontos.
2. Fechar G0-A com revisor e `cargo xtask ci` no commit de fechamento; UV2-03/05 e as paridades CPU×CUDA/app×eval já estão feitos.
3. UV2-103 (dados): biblioteca real 100k/500k, HEIC/12–48 MP e matriz Fast/Deep/perfis. A fixture real de 60 mídias, a busca concorrente em 50 fotos e os benchmarks sintéticos 50k/100k/500k foram executados; tombstones e reindex vetorial de UV2-104 estão feitos. ANN integrada e cache medido; falta o recall real 768d e o primeiro card em 100k.
4. Fechar G0 (A+B) com evidência e revisor; **não** fechar com 11 consultas.
5. G1: cobertura Full por elegibilidade, PT-BR/FTS, query understanding e agregação.
6. Instalar o pacote `2.0.0` no Windows pessoal (Offline DirectML recomendado), validar a biblioteca existente e assinar a aceitação do proprietário; o smoke automatizado já cobre instalação/reinstalação/desinstalação.
7. Medir G3 com mídia real (1k fotos e 100 vídeos); as fixtures atuais não servem para o aceite.
8. G6 restante: quarentena/arquivo externo/lixeira, UI de vídeo duplicado e relatório real de 10 GB.
9. Só então WS-8 (90 → 91 → 92 → 93 → 94) e LTR.

## Achados da auditoria que viraram requisito

- `StrictManifest` **não** prova inferência real: artefatos compactos pinados passam na verificação e caem em determinístico via `is_compact_model`. `verify_models` já rejeita compacto; `eval audit` precisa expor o flag.
- `runtime_inventory` não distingue compacto de real; adicionar `compact` é pré-requisito de UV2-04.
- O app precisa reconstruir o runtime quando o toolbox muda; implementado nesta rodada.
- O app Deep não reranqueava no caminho DB; corrigido com `from_parts(..., Some(BgeReranker), manager)`.
- `run_search`/`run_bench_search`/`run_eval` legado usam `require_real:false` por compatibilidade hermética; a política explícita fica para UV2-01/G0.
- `plan-check` v2 (UV2-108) valida dependências, dono, commit×HEAD, artefatos e ADR; IDs de 2–3 dígitos continuam aceitos.
## Fila temporal e multimodal UV2-109–147

| Item | Status | Evidência | Observação |
|---|---|---|---|
| UV2-109 — Fila e protocolo documental | EM ANDAMENTO | — | Documentação integrada em `4ab3798` e detalhamento/guia em `0bbd307`; dependência técnica satisfeita, sem gate assinado. |
| UV2-110 — Corpus privado e guia humano | BLOQUEADO | — | Preparação e guia entregues; faltam contribuições humanas revisadas para o corpus temporal. |
| UV2-111 — Entrada de qrels temporais | EM ANDAMENTO | [`evidence/UV2-111.md`](evidence/UV2-111.md) | Código `a9769ac` e teste hermético aprovados; tecnicamente apta, G0 aberto e revisão final pendente. |
| UV2-112 — Métricas temporais | EM ANDAMENTO | [`evidence/UV2-112.md`](evidence/UV2-112.md) | Código `09c54ee` integrado e testes informados aprovados; G0 aberto e revisão final pendente. |
| UV2-113 — Baseline e proveniência | EM ANDAMENTO | — | Preparação operacional concluída: inventário e roteiro em cópia; baseline ainda não executada, G0 e revisão pendentes. |
| UV2-114 — G0 temporal coordenado | BLOQUEADO | — | Faltam labels temporais revisados, consultas de validation e revisão/assinatura de G0. |
| UV2-115 — Contrato de evidência | PENDENTE | — | depende de UV2-114; cartão de execução correspondente |
| UV2-116 — ASR atômico | PENDENTE | — | depende de UV2-115; cartão de execução correspondente |
| UV2-117 — Extração comum | PENDENTE | — | depende de UV2-115; cartão de execução correspondente |
| UV2-118 — ASR em janelas | PENDENTE | — | depende de UV2-115; cartão de execução correspondente |
| UV2-119 — Glue ASR | PENDENTE | — | depende de UV2-116 e UV2-117 e UV2-118; cartão de execução correspondente |
| UV2-120 — Isolamento de modelo ASR | PENDENTE | — | depende de UV2-119; cartão de execução correspondente |
| UV2-121 — Parakeet PT-BR | PENDENTE | — | depende de UV2-119; cartão de execução correspondente |
| UV2-122 — VAD | PENDENTE | — | depende de UV2-119; cartão de execução correspondente |
| UV2-123 — Passagens OCR/ASR | PENDENTE | — | depende de UV2-115; cartão de execução correspondente |
| UV2-124 — Embeddings texto | PENDENTE | — | depende de UV2-115 e UV2-123; cartão de execução correspondente |
| UV2-125 — Gerações índice texto | PENDENTE | — | depende de UV2-123 e UV2-124; cartão de execução correspondente |
| UV2-126 — Eventos áudio | PENDENTE | — | depende de UV2-115 e UV2-117; cartão de execução correspondente |
| UV2-127 — Keyframes/cenas | PENDENTE | — | depende de UV2-115; cartão de execução correspondente |
| UV2-128 — Parser consulta temporal | PENDENTE | — | depende de UV2-115; cartão de execução correspondente |
| UV2-129 — Fusão por momento | PENDENTE | — | depende de UV2-125 e UV2-126 e UV2-127 e UV2-128; cartão de execução correspondente |
| UV2-130 — UI evidência/seek | PENDENTE | — | depende de UV2-115 e UV2-129; cartão de execução correspondente |
| UV2-131 — G1 multimodal | PENDENTE | — | depende de UV2-121 e UV2-122 e UV2-125 e UV2-126 e UV2-127 e UV2-128 e UV2-129 e UV2-130; cartão de execução correspondente |
| UV2-132 — Rerank temporal | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-133 — Modelos multimodais | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-134 — Visão/OCR difíceis | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-135 — Captions opcionais | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-136 — Latência útil | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-137 — Harness ANN/ingest | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-138 — Perfil CUDA | PENDENTE | — | depende de UV2-136; cartão de execução correspondente |
| UV2-139 — Decode/seek Windows | PENDENTE | — | depende de UV2-136; cartão de execução correspondente |
| UV2-140 — Catálogo/operações | PENDENTE | — | depende de UV2-131; cartão de execução correspondente |
| UV2-141 — Aceite misto escala | PENDENTE | — | depende de UV2-132 e UV2-133 e UV2-134 e UV2-135 e UV2-136 e UV2-137 e UV2-138 e UV2-139 e UV2-140; cartão de execução correspondente |
| UV2-142 — Instalação/upgrade/recovery | PENDENTE | — | depende de UV2-141; cartão de execução correspondente |
| UV2-143 — Release Windows/gates | PENDENTE | — | depende de UV2-140 e UV2-141 e UV2-142; cartão de execução correspondente |
| UV2-144 — Docs texto | PENDENTE | — | depende de UV2-143; cartão de execução correspondente |
| UV2-145 — Docs layout | PENDENTE | — | depende de UV2-144; cartão de execução correspondente |
| UV2-146 — Apple Silicon Pro | PENDENTE | — | depende de UV2-143; cartão de execução correspondente |
| UV2-147 — CoreML/Metal/FluidAudio | PENDENTE | — | depende de UV2-146; cartão de execução correspondente |
