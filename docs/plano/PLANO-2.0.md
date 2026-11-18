# UltraVision 2.0.0 — Plano de atualização radical

> **Status:** plano aprovado para execução (fonte de verdade da versão 2.0.0)
> **Data:** 2026-11-18
> **Branch:** `ultravision-opencode`
> **Baseline:** v1.0.10 · schema 8 · index format 1
> **Alvo:** v2.0.0 · schema 9 · index format 2 · config 2
> **Hardware de referência:** Dell G15 (Ryzen 7 5800H, 32 GB, RTX 3060 Laptop 6 GB) e MacBook Pro M3 Max 48 GB
> **Substitui:** `docs/plano/PLANO.md` como fonte de verdade para a 2.0.0. O plano antigo permanece como registro histórico e seus itens pendentes são absorvidos na §9.

---

## 0. Resumo executivo

O UltraVision não é um produto de engenharia com busca medíocre. É um produto de engenharia **cuja busca nunca foi medida de verdade**.

O Recall@10 de 3,47% (dev) e 1,00% (test) foi produzido por um harness que indexa o conjunto com os modelos reais, mas **converte a consulta com o embedder determinístico** (`ModelManagerConfig::default()` tem `models_dir: None`). Imagens no espaço do SigLIP 2, consultas em um espaço de hash/features manuais. O número mede a distância entre dois espaços diferentes, não a qualidade da busca.

A 2.0.0 parte de quatro verdades:

1. **Medição antes de otimização.** Sem um runtime único e proveniência obrigatória, qualquer número é ficção.
2. **Cobertura antes de modelo.** Um catálogo 100% coberto por caption/tags/OCR/ASR vence um modelo 2× melhor com 40% de cobertura.
3. **Ranqueamento é produto.** RRF sozinho não é ranking; é fusão. A 2.0.0 adiciona agregação por asset, diversidade, LTR e rerank com evidência.
4. **Velocidade é arquitetura.** GPU fp16, cache de consulta, ANN e streaming — não micro-otimização de laço.

**Resultado esperado:** busca híbrida com Recall@10 ≥ 0,75 e nDCG@10 ≥ 0,65 em 500 consultas PT-BR julgadas por humano; p95 ≤ 40 ms em 100k assets na RTX 3060; ingestão completa ≥ 5 img/s (fast lane ≥ 25 img/s); instalador online assinado; macOS com paridade funcional no M3 Max; e um fluxo de "liberar espaço" com hardlink/quarentena/undo.

**Regra de ouro:** nenhuma tarefa é declarada `feito` sem comando de aceite executado, evidência versionada e gate assinado. A §11 define o mecanismo que impede a repetição do padrão antigo ("implementado de forma diferente do plano").

---

## 1. Como este plano evita o problema do plano antigo

O plano antigo tinha boas intenções e gates frouxos. Exemplos reais de deriva:

| Deriva | Evidência | Correção na 2.0.0 |
|---|---|---|
| Produção deveria usar `StrictManifest`, mas o default é `DeterministicFallback` | `manager.rs:65-69`, `112`; `PLANO.md` F0.6 | Gate G0: `--require-real` em todo caminho de eval/bench; fallback determinístico proibido fora de teste explícito |
| F6.8 dizia "ANN só depois de medir 50k"; 50k nunca foi medido e a ANN não existe | `metricas.md`; `PLANO.md` F6.8 | WS-2 começa com benchmark 50k/100k/500k e só então ANN; gate de recall ≥ 0,98 |
| F6.11 (CI remoto) é citado no status, mas não existe na tabela do plano | `IMPLEMENTATION-STATUS.md` vs `PLANO.md` | IDs únicos, tabela única e `xtask plan-check` que falha em referência órfã |
| Calibração F6.14 foi feita com o embedder determinístico | `eval_set.rs:503`, `calibrate.rs:163` | G0 refaz a linha de base com o runtime real e invalida a calibração antiga |
| F1.1 "modularizar" ficou parcial com arquivos de 561 KB e 446 KB | `wc`/`Get-ChildItem`; `IMPLEMENTATION-STATUS.md` F1 | WS-7 com ratchet de 2.000 linhas e allowlist que só diminui |
| Instaladores 1.x não assinados (D22) | `README.md`; `D22` | WS-4 exige assinatura e verificação no gate G4 |
| Contagens divergentes (F5 18/18 vs 25/25) | `IMPLEMENTATION-STATUS.md` | `xtask plan-check` valida totais e status contra a tabela |

**Mecanismos obrigatórios a partir da 2.0.0:**

1. **Fonte única de verdade:** este arquivo. Qualquer mudança de escopo, ordem ou critério entra aqui no mesmo PR da implementação.
2. **Evidência versionada:** `docs/plano/progresso/2.0/evidence/<TASK-ID>.md` com comando, saída, hardware, data, commit e hash do artefato.
3. **Gate assinado:** `docs/plano/progresso/2.0/GATES.md` com `PASS`/`FAIL`, commit, comandos e links de evidência. Sem gate `PASS`, a onda seguinte não começa.
4. **`cargo xtask plan-check`:** valida IDs, dependências, status, evidências e gates; falha se uma tarefa `feito` não tiver evidência ou se um gate `PASS` não tiver commit/comando.
5. **ADR de desvio:** qualquer implementação diferente do plano exige `docs/adr/ADR-00X-*.md` e atualização deste arquivo no mesmo PR; sem isso, a tarefa fica `bloqueado`.
6. **Duas chaves:** gate fechado por implementador + revisor, com nomes e data no `GATES.md`.
7. **Uma variável por vez:** mudança de modelo, schema, ranking e UI não compartilham o mesmo commit.
8. **Nada de "concluído" narrativo:** status sem comando e artefato é revertido para `pendente`.

---

## 2. Diagnóstico

### 2.1 O número de 3,47% não mede a busca

Cadeia de evidência:

| Etapa | Código | Efeito |
|---|---|---|
| Ingestão do conjunto | `eval_set.rs:558` → `orchestrator.rs:250` (`from_default_models`) | Imagens indexadas com **SigLIP 2 real** |
| Embedding da consulta | `eval_set.rs:503` → `EmbeddingGemma2Embedder::default()` | Consulta usa **fallback determinístico** |
| Configuração do manager | `manager.rs:112` (`models_dir: None`) | Nenhuma sessão ONNX é carregada |
| `sessions_for` | `manager.rs:581-590` | Retorna vazio → `infer_text_deterministic` (`embed_gemma2.rs:204-209`) |
| Resultado | dois espaços vetoriais incompatíveis | Recall@10 ≈ 0 por construção |

O mesmo defeito atinge:

- `calibrate.rs:163` — calibração de RRF/MMR com consulta determinística.
- `rerank.rs:46-51` — `BgeReranker::default()` sem modelos; `--mode deep` do CLI usa cross-score determinístico.
- `eval`/`calibrate` com `IngestProfile::M0Default` (`eval_set.rs:558`), que **não roda caption nem `embed_text` em fotos** (`orchestrator.rs:175-182`), enquanto rótulos vêm de tags/captions do catálogo completo.

**Conclusão:** a linha de base de 2026-11-17 é inválida para decidir qualquer coisa. A 2.0.0 começa refazendo a medição.

### 2.2 Os sete pontos levantados

| # | Ponto | Veredito | Onde entra |
|---|---|---|---|
| 1 | Recall@10 3,47%/1,00% | **Medição inválida**; não é a qualidade real. A metodologia também tem viés de cobertura de rótulos. | WS-0 e WS-1 |
| 2 | Instalador 1,5–2,6 GB, não assinado | Real. O online de 21 MB já existe, mas não é o padrão e não há assinatura. | WS-4 |
| 3 | Sem ANN; 50k não medido | Real. O scan linear é aceitável em 10k, mas não há orçamento acima disso; ANN é necessária em 100k+. | WS-2 |
| 4 | Monólitos (`ui/mod.rs` 561 KB, `service/mod.rs` 446 KB) | Real e admitido. A F1.1 ficou parcial. | WS-7 |
| 5 | Windows-only | Real. `uv-platform` só tem `#[cfg(windows)]`; não há código macOS. | WS-5 |
| 6 | Ingestão 2,03 img/s | Real. Falta fp16 no GPU, batching e política de caption. | WS-3 |
| 7 | Não resolve "liberar espaço" | Real. Catalogação in-place não é resposta para disco cheio; a reorganização é opt-in recente. | WS-6 |

### 2.3 Outros problemas encontrados

| # | Problema | Evidência | Impacto | Onde entra |
|---|---|---|---|---|
| 1 | **Canal de áudio não alinhado**: não há modelo audio-text no manifesto; `Space::Audio` recebe vetores determinísticos e a consulta vem do SigLIP | `models/manifest.json`; `orchestrator.rs:241-251`; `embed_gemma2.rs:278-314` | `audio_weight = 0.9` injeta ruído no RRF | WS-1 |
| 2 | **Fallback determinístico silencioso** em CLI/headless | `manager.rs:65-69`; `PLANO.md` F0.6 | Vetores sintéticos podem entrar em produção | WS-0 |
| 3 | **int8 no CUDA cai para CPU**; fp16 não instalado | `PLANO.md` (risco registrado); `models/` só tem int8 | Ingestão e query lentas na 3060 | WS-1/WS-3 |
| 4 | **Legendas em inglês**, consultas em PT-BR | `vlm.rs:66-72` (`caption_pt` vazio) | FTS de caption não casa com "cachorro na praia" | WS-1 |
| 5 | **FTS sem stemming PT-BR e sem pesos BM25** | `migrations/0001_init.sql:445-451`; `search.rs:455` | "correndo" não casa com "correr"; nome pesa igual a tag | WS-1 |
| 6 | **Sem agregação por asset/diversidade** | hits por keyframe; `Moment` agrupa, mas o top-10 pode ser um vídeo só | Métrica e UX piores | WS-1 |
| 7 | **Reranker só com evidência textual** | `orchestrator.rs:377-390` | Consulta puramente visual não é reranqueada | WS-1 |
| 8 | **App × eval × CLI divergem** | app monta `SearchOrchestrator` com `None` (`service/mod.rs:3744`); o rerank de `6325` é o fallback JSON, não o caminho DB — ou seja, Deep do app DB não reranqueia; eval monta outro caminho | Não existe "a busca do produto" como unidade testável; Deep do app é Fast na prática | WS-0 |
| 9 | **Sem cache de consulta** | cada tecla re-embeda | Latência desnecessária no search-as-you-type | WS-2 |
| 10 | **`SqliteVecIndex` com um único `Mutex<Connection>`** | `vec_index.rs:48-51` | Busca e ingestão competem | WS-2 |
| 11 | **Sem benchmark de 50k/100k/500k** | `metricas.md` | Não há orçamento acima de 10k | WS-2 |
| 12 | **Sem teste de regressão de ranking no CI** | só testes unitários | Regressão silenciosa | WS-0 |
| 13 | **Licenças de modelo não verificadas no instalador** | Parakeet CC-BY-4.0; Florence MIT; SigLIP Apache; BGE MIT | Risco jurídico | WS-4 |
| 14 | **Sem backup automático antes de migração** | `db backup` existe, mas não é pré-migração | Migração com falha pode custar a biblioteca | WS-4 / UV2-56 |
| 15 | **Download de modelos sem retomada/delta** | downloader grande | Instalação instável | WS-4 |
| 16 | **Nomenclatura enganosa "EmbeddingGemma 2"** | `ids.rs:93-95`; manifesto é SigLIP 2 | Dívida cognitiva e confusão de espaços | WS-1 (breaking) |

---

## 3. Metas e orçamentos

### 3.1 Qualidade (após G0)

| Métrica | Hoje (inválido) | Meta 3060 | Meta M3 Max |
|---|---:|---:|---:|
| Recall@10 (500 consultas PT-BR, julgamento humano) | 3,47% | **≥ 0,75** | ≥ 0,80 |
| nDCG@10 | 0,035 | **≥ 0,65** | ≥ 0,70 |
| MRR | 0,096 | ≥ 0,55 | ≥ 0,60 |
| Consultas de pessoa | — | ≥ 0,90 | ≥ 0,92 |
| Consultas de OCR/texto | — | ≥ 0,90 | ≥ 0,92 |
| Consultas de fala | — | ≥ 0,85 | ≥ 0,88 |
| Consultas visuais puras (sem caption/tag) | — | ≥ 0,60 | ≥ 0,68 |
| Falsos positivos em consultas negativas | — | ≤ 5% | ≤ 5% |

> Consultas abstratas ("alegria", "liberdade") não entram na meta principal. Meça por classe e reporte separadamente.

### 3.2 Latência (fast mode, warm)

| Cenário | 3060 6 GB | M3 Max 48 GB |
|---|---:|---:|
| 10k assets, p95 | ≤ 25 ms | ≤ 20 ms |
| 100k assets, p95 | **≤ 40 ms** | ≤ 30 ms |
| 500k assets, p95 | ≤ 120 ms | ≤ 80 ms |
| Deep (rerank top-50) | ≤ 250 ms | ≤ 150 ms |
| Embedding da query | ≤ 12 ms | ≤ 8 ms |
| ANN recall@10 vs exato | ≥ 0,98 | ≥ 0,98 |

### 3.3 Ingestão

| Métrica | Hoje | 3060 | M3 Max |
|---|---:|---:|---:|
| "Pronto para navegar" (probe+thumb+embed) | — | **≥ 25 img/s** | ≥ 60 img/s |
| Enriquecimento completo (caption+tags+OCR+faces+ASR) | 2,03 img/s | **≥ 5 img/s** | ≥ 15 img/s |
| Vídeo (1 passada FFmpeg, NVDEC/VideoToolbox) | ~3,9× vs seeks | manter + GPU decode | idem |
| VRAM pico | estimativa | ≤ 4,5 GB | ≤ 32 GB |

### 3.4 Instalação e plataforma

| Item | Hoje | Meta 2.0.0 |
|---|---:|---:|
| Online | 21 MB (não assinado) | 25–35 MB, **assinado** |
| Offline core (texto+visão+faces) | 1,5 GB | ≤ 700 MB |
| Offline full (com ASR, caption, rerank) | 2,6 GB | ≤ 1,8 GB |
| SmartScreen | aviso | sem aviso após reputação |
| macOS | inexistente | `.app` notarizado, paridade funcional |
| Schema | 8 | 9 (migração + backup + restore testado) |

### 3.5 Fronteira qualidade × custo do ranqueamento

Regra de decisão para qualquer mudança de representação do item, `k` de candidatos ou batching do rerank. Sem ela, "mais barato" e "melhor" viram opinião.

| Regra | Valor |
|---|---|
| Perda máxima aceitável de nDCG@10 para dobrar o throughput | **1 pp** (default) |
| Perda máxima em modo throughput opt-in (≥ 8×) | **2 pp**, com IC 95% e ADR; nunca default |
| Ganho mínimo para justificar representação/candidatos mais caros | **1 pp** de nDCG@10 com IC 95% que não cruze zero |
| Teto de tokens por item no rerank | 512 (padrão) · 150 ou embedding única se UV2-93 passar |
| Candidatos por consulta | top-100 fora do rerank · top-50 no rerank · reduzir se UV2-92 empatar |
| Retrieval recall (candidate recall@100) | ≥ 0,90 antes de culpar o ranking; medir em UV2-07/UV2-92 |

Toda comparação é **pareada** no mesmo conjunto congelado, com bootstrap; número sem IC não fecha gate e não muda default.

O ranking só reranqueia o que a recuperação trouxe. Se o `candidate recall@100` estiver baixo, o investimento é em cobertura/query/ANN, não em cross-encoder. A decisão segue a lição do LinkedIn (QCon AI 2026): a representação ideal é a **menor que ainda entrega a qualidade aceitável**, gerada offline e apenas lida no caminho online; o ranker pequeno (classe 400–600M) decide a ordem.

---

## 4. Arquitetura alvo da 2.0.0

```
uv-app
  └── service/search (novo SearchService)
        └── uv-search::SearchRuntime
              ├── DeterministicQueryPlanner (PT-BR v2)
              ├── Siglip2Embedder (text+vision, alinhados)
              ├── AnnIndex (Hnsw + Exact)
              ├── RrfFusion (por classe de consulta)
              ├── AssetAggregator (max/mean por asset, dedup)
              ├── LtrReranker (GBDT) + BgeReranker (texto)
              └── SearchCache (query/plan)
uv-index
  ├── ExactIndex (matriz f16 — atual)
  └── AnnIndex (HNSW usearch — novo)
uv-ml
  ├── Siglip2Embedder (rename de EmbeddingGemma2)
  ├── Florence2Captioner (+ caption_pt via translator)
  ├── Parakeet, OCR, ArcFace
  └── ProviderMatrix (assertiva de CUDA/DirectML/CoreML/CPU)
uv-ingest
  ├── FastLane (probe/thumb/embed)
  ├── HeavyLane (caption/tag/OCR/faces/ASR)
  └── StageMetrics
uv-platform
  └── traits: VolumeProvider, Trash, Shell, SingleInstance, Process, Paths
       ├── windows
       └── macos (novo)
uv-cli
  └── eval audit/explain/compare, ann check, space report/apply, db migrate
```

**Princípio:** app, CLI, eval e calibração usam o **mesmo** `SearchRuntime`. Não há caminho de busca paralelo.

### 4.1 Modelos e espaços

| Papel | Modelo 2.0.0 | Dtype GPU | Dtype CPU | Espaço |
|---|---|---|---|---|
| Texto | SigLIP 2 Base 224 (multilíngue) | fp16 | int8 | `text` |
| Visão | SigLIP 2 Base 224 | fp16 | int8 | `visual` |
| Áudio | **removido** até existir CLAP | — | — | `audio` (desativado) |
| Caption | Florence-2-base-ft | int8/fp16 | int8 | FTS |
| OCR | PP-OCR Latin | fp32 | fp32 | FTS |
| ASR | Parakeet TDT 0.6B v3 | int8 | int8 | FTS |
| Face | SCRFD + ArcFace | fp16 | fp16 | `face` |
| Rerank | BGE-reranker-v2-m3 | int8 | int8 | top-50 |
| VLM (opcional M3 Max) | Qwen2.5-VL-3B/7B int4 | — | — | Deep+ |

**Quality pack opcional (≥ 8 GB VRAM):** SigLIP 2 SO400M fp16 @ 384 px. Só entra se ganhar no conjunto congelado.

---

## 5. Mudanças profundas (breaking changes) e migração

A 2.0.0 é uma re-fundação, não um rewrite. O que quebra:

1. **IDs de modelo:** `embed.embeddinggemma2.*` → `siglip2-base-224.*`. Exige **reindexação completa** de vetores.
2. **Index format 2:** ANN persistida + matriz f16. Índices antigos são descartados e reconstruídos.
3. **Schema 9:** novas tabelas/colunas para `ann_state`, `caption_pt`, `search_features`, `space_journal`; FTS reconstruído com stemming.
4. **Config 2:** `search.v2`, `ann.enabled`, `ltr.enabled`, `captions.ptbr`, `space.enabled`, `provider.strict`.
5. **Canal de áudio desativado** por padrão até CLAP real.
6. **`StrictManifest` obrigatório** em produção, eval e bench; fallback determinístico só com `--allow-deterministic` explícito.
7. **`library.json` v2** (export/backup) com campo `index_format` e `model_set_hash`.

**Migração:**

```powershell
uv-cli db backup --library "$env:LOCALAPPDATA\UltraVision\libraries\default"
uv-cli db migrate --to 9 --backup --report migrate-2.0.json
uv-cli db check --library ... --integrity
uv-cli index reindex --library ... --resume --report reindex-2.0.json
```

- A migração é **one-way** com backup automático e verificação de integridade.
- `uv-cli db restore --backup <path>` é o rollback oficial.
- Reindexação é retomável e mostra progresso por estágio.
- Nenhuma migração roda sem backup bem-sucedido.

---

## 6. Workstreams e tarefas

Legenda de status: `pendente` · `em andamento` · `bloqueado` · `feito`.
Toda tarefa tem: entrega, dependências, comando de aceite e evidência.

### WS-0 — Medição confiável (G0)

**Objetivo:** um runtime, um número, prova de que não há fallback.

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-00 | `SearchRuntime` único | struct em `uv-search` usada por app, CLI, eval e calibrate | teste de paridade: app e eval retornam o mesmo top-10 em fixture | `evidence/UV2-00.md` |
| UV2-01 | Provenir modelo/provider por espaço | baseline JSON com `role/model_id` de sessão/`provider/dtype/mode/compact` | `eval audit` mostra 0 determinísticos e 0 compactos | `evidence/UV2-01.md` |
| UV2-02 | Corrigir eval/calibrate | remover `::default()` do caminho de avaliação | `eval run --require-real` passa | `evidence/UV2-02.md` |
| UV2-03 | Corrigir Deep reranker | `BgeReranker` com manager real no CLI | `eval run --mode deep --require-real` passa | `evidence/UV2-03.md` |
| UV2-04 | `eval audit` | cobertura por asset/estágio + determinísticos + compactos | comando retorna exit 0 e matriz completa | `evidence/UV2-04.md` |
| UV2-05 | `eval explain` | top-20 com contribuição por canal | inspeção de 20 consultas registrada | `evidence/UV2-05.md` |
| UV2-06 | Conjunto v2 | 500 consultas, 3–5k julgamentos, pooling, 0–3, CI | `frozen.json` com hash e `label_count` | `evidence/UV2-06.md` |
| UV2-07 | Métricas v2 | Recall@20, nDCG@10, MRR, MAP, `candidate recall@100` (retrieval), bootstrap, por classe | relatório compara com baseline e mostra CI | `evidence/UV2-07.md` |
| UV2-08 | Gate dourado no CI | 100 consultas com top-10 esperado | CI falha em regressão > 2% | `evidence/UV2-08.md` |
| UV2-09 | `xtask plan-check` | valida IDs/status/evidências/gates | `cargo xtask plan-check` verde | `evidence/UV2-09.md` |

**Gate G0 — Verdade**

```powershell
cargo xtask ci
uv-cli eval audit --set E:\avaliacao-uv --require-real --fail-on-deterministic
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --require-real
uv-cli eval run --set E:\avaliacao-uv --split test --mode deep --require-real
cargo xtask plan-check
```

`PASS` somente se: 0 artefatos determinísticos; baseline com provider real; `frozen.json` válido; 100 consultas no CI; `plan-check` verde.

### WS-1 — Qualidade de recuperação (G1/G2)

**Objetivo:** cobertura, PT-BR, fusão, agregação e ranqueamento aprendido.

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-10 | Matriz de providers | fp16 GPU / int8 CPU; assertiva por papel | `eval audit` mostra CUDA/DirectML/CoreML onde esperado | `evidence/UV2-10.md` |
| UV2-11 | Instalar fp16 texto+visão | downloads/manifest atualizados | ingest 1k sem cair para CPU; provider registrado | `evidence/UV2-11.md` |
| UV2-12 | Desativar canal de áudio | flag `search.audio=false`; peso 0 | ablation: sem regressão e com ganho no ruído | `evidence/UV2-12.md` |
| UV2-13 | Renomear modelo para SigLIP 2 | IDs, docs e migração | `rg EmbeddingGemma2` = 0 em código/docs de produto | `evidence/UV2-13.md` |
| UV2-14 | Caption PT-BR | tradutor pequeno ou captioner multilíngue; `caption_pt` indexado | 95% das fotos com caption PT ou EN+PT | `evidence/UV2-14.md` |
| UV2-15 | Cobertura 100% | caption/tag em fotos; 1 caption/vídeo; OCR em keyframes; ASR com VAD | `eval audit` ≥ 95% por estágio; 0 `legacy_unverified` no ranking | `evidence/UV2-15.md` |
| UV2-16 | FTS PT-BR v2 | stemming Snowball em coluna `stem`; pesos BM25; sinônimos | queries de teste ("correndo", "pôr do sol") acertam | `evidence/UV2-16.md` |
| UV2-17 | Query understanding | sinônimos, plural, acento, typo, compostos, datas, negação | suíte de 200 consultas PT-BR com taxa de parse ≥ 95% | `evidence/UV2-17.md` |
| UV2-18 | Agregação por asset | max/mean por asset + penalidade de frames | top-10 tem ≤ 2 itens do mesmo vídeo | `evidence/UV2-18.md` |
| UV2-19 | Diversidade | MMR no top-k | nDCG não cai e duplicatas caem ≥ 50% | `evidence/UV2-19.md` |
| UV2-20 | Pesos por classe | RRF por pessoa/objeto/cena/texto/data | ganho em dev, confirmação em test | `evidence/UV2-20.md` |
| UV2-21 | LTR | GBDT/LambdaMART com ~30 features | ganho ≥ 5% nDCG@10 sobre RRF | `evidence/UV2-21.md` |
| UV2-22 | BGE rerank | top-50 com evidência textual | Deep ≥ 3% nDCG sobre Fast | `evidence/UV2-22.md` |
| UV2-23 | Feedback/active learning | labels de uso, negativos difíceis, retreino | ciclo mensal com relatório de ganho | `evidence/UV2-23.md` |
| UV2-24 | Adapter PT-BR (opcional) | projeção treinada em (imagem, caption) | ganho medido; rollback trivial | `evidence/UV2-24.md` |
| UV2-25 | Quality pack SO400M (opcional) | modelo + gate | ganho ≥ 5% nDCG para entrar | `evidence/UV2-25.md` |
| UV2-26 | Busca por região (F6.18) | recorte → embedding → kNN | consulta de região com IoU de resultado reportada | `evidence/UV2-26.md` |
| UV2-27 | Refino adulto (F6.19) | score local opt-in, sem censura | avaliação humana antes de default | `evidence/UV2-27.md` |
| UV2-28 | Privacidade do feedback (F6.20) | doc + export/delete | `docs/privacidade-feedback.md` publicado | `evidence/UV2-28.md` |

**Gate G1 — Fundação de qualidade**

```powershell
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --gate recall_at_10=0.55,ndcg_at_10=0.45
uv-cli eval compare --baseline baseline-g0.json --candidate baseline-g1.json
```

`PASS` se: metas G1 atingidas; cobertura ≥ 95%; 0 determinísticos; nenhuma classe piora > 2%; consultas negativas ≤ 8%.

**Gate G2 — Qualidade alvo**

```powershell
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --gate recall_at_10=0.75,ndcg_at_10=0.65
uv-cli eval run --set E:\avaliacao-uv --split test --mode deep --gate ndcg_at_10=0.68
uv-cli ann check --space visual --recall 0.98
```

`PASS` se: metas da §3.1; ANN recall ≥ 0,98; p95 da §3.2; sem regressão nas classes.

### WS-2 — ANN, cache e latência (G2)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-30 | Benchmark 50k/100k/500k | suite sintética + JSON | p50/p95/p99, RAM, VRAM registrados | `evidence/UV2-30.md` |
| UV2-31 | `AnnIndex` trait | exact + HNSW (usearch) | mesma API, fallback exato | `evidence/UV2-31.md` |
| UV2-32 | HNSW persistente | `<library>/ann/`, M=32, efC=200, efS=64 | rebuild e reopen sem perda | `evidence/UV2-32.md` |
| UV2-33 | Upsert/delete/tombstone | ingestão incremental | 10k inserts/deletes sem corromper | `evidence/UV2-33.md` |
| UV2-34 | Recall gate | ANN vs exato | ≥ 0,98 no top-10 | `evidence/UV2-34.md` |
| UV2-35 | Cache de consulta | LRU 10k (query + plano) | hit rate ≥ 40% em sessão real; p95 cai | `evidence/UV2-35.md` |
| UV2-36 | Conexões de leitura | pool/read-only + writer actor | busca não bloqueia ingestão | `evidence/UV2-36.md` |
| UV2-37 | Canais paralelos | visual/texto/FTS/OCR/fala/face | p95 dentro do orçamento | `evidence/UV2-37.md` |
| UV2-38 | Streaming de resultados | parciais antes do rerank | primeiro card < 50 ms em 100k | `evidence/UV2-38.md` |
| UV2-39 | Hidratação em lote | um `IN (...)` | sem N+1; p95 estável | `evidence/UV2-39.md` |

**Gate G2 (continuação) — Latência**

```powershell
uv-cli bench search --library <100k> --queries docs/eval/queries-2.0.jsonl --p95-ms 40
uv-cli bench search --library <500k> --queries docs/eval/queries-2.0.jsonl --p95-ms 120
uv-cli bench search --library <100k> --mode deep --p95-ms 250
```

`PASS` se: os três comandos passam; ANN recall ≥ 0,98; RAM ≤ 1,5 GB em 100k; sem clone de vetor no render.

### WS-3 — Throughput de ingestão (G3)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-40 | fp16 + CUDA/DirectML | provider real por modelo | 1k fotos sem CPU para visão/texto | `evidence/UV2-40.md` |
| UV2-41 | Batching SigLIP/Florence | 16–32 imagens; 4–8 captions | throughput ≥ 25 img/s fast | `evidence/UV2-41.md` |
| UV2-42 | Fast lane | probe/thumb/embed primeiro | `AssetReady` cedo; grid usável | `evidence/UV2-42.md` |
| UV2-43 | Heavy lane | caption/tag/OCR/faces/ASR | full ≥ 5 img/s; sem OOM | `evidence/UV2-43.md` |
| UV2-44 | Vídeo 1 passada + NVDEC | decode GPU | keyframes 4s em 1 passada | `evidence/UV2-44.md` |
| UV2-45 | Política de caption | 1/foto, 1/vídeo, OCR em keyframes | cobertura ≥ 95%, custo controlado | `evidence/UV2-45.md` |
| UV2-46 | ASR com VAD | só fala | custo de ASR cai ≥ 50% em vídeos sem fala | `evidence/UV2-46.md` |
| UV2-47 | Sessões residentes | texto + rerank | primeira query < 300 ms após idle | `evidence/UV2-47.md` |
| UV2-48 | Métricas por estágio | `bench ingest --json` | taxa/ETA por estágio | `evidence/UV2-48.md` |
| UV2-49 | Retomada/crash | lease + idempotência | interromper e retomar sem duplicar | `evidence/UV2-49.md` |

**Gate G3 — Throughput**

```powershell
uv-cli bench ingest --root fixtures/photos-1k --min-fast 25 --min-full 5 --max-vram-gb 4.5
uv-cli bench ingest --root fixtures/videos-100 --min-fast 10 --min-full 2
```

`PASS` se: metas da §3.3; sem OOM; retomada ok; provider real registrado.

### WS-4 — Instalação, assinatura e distribuição (G4)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-50 | Online default | instalador leve + packs | online ≤ 35 MB | `evidence/UV2-50.md` |
| UV2-51 | Packs de modelo | core/enrich/rerank/GPU | core ≤ 700 MB; full ≤ 1,8 GB | `evidence/UV2-51.md` |
| UV2-52 | Assinatura | Azure Trusted Signing/EV | `Get-AuthenticodeSignature` = Valid | `evidence/UV2-52.md` |
| UV2-53 | Auto-update | delta + rollback | update 1.0.10 → 2.0.0 e volta | `evidence/UV2-53.md` |
| UV2-54 | Download resiliente | retomada + checksum | interromper e retomar | `evidence/UV2-54.md` |
| UV2-55 | Licenças | notices no instalador | arquivo de licenças presente | `evidence/UV2-55.md` |
| UV2-56 | Backup pré-migração | automático | migração falha → backup intacto | `evidence/UV2-56.md` |
| UV2-57 | `db check`/restore | comando + teste | restore de 10k íntegro | `evidence/UV2-57.md` |
| UV2-58 | CI remoto (F6.11) | GitHub Actions | build/test Windows + macOS | `evidence/UV2-58.md` |
| UV2-59 | Segurança/privacidade | `SECURITY.md`, `PRIVACY.md` | docs publicados | `evidence/UV2-59.md` |

**Gate G4 — Distribuição**

```powershell
powershell -File installer/verify-signature.ps1 -Path dist\UltraVision-Setup.exe
uv-cli db migrate --to 9 --backup --fixture fixtures/db-10k
uv-cli db restore --backup <auto> && uv-cli db check --integrity
```

`PASS` se: assinatura válida; tamanhos da §3.4; migração/restore ok; online default; licenças presentes.

### WS-5 — macOS e Apple Silicon (G5)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-60 | Traits de plataforma | `uv-platform` sem `cfg` fora dele | `rg '#\[cfg\(' crates/uv-app crates/uv-ingest` = 0 | `evidence/UV2-60.md` |
| UV2-61 | Implementação macOS | volumes, trash, shell, flock, paths | testes de plataforma verdes | `evidence/UV2-61.md` |
| UV2-62 | CoreML EP | ORT CoreML + fp16 | provider `CoreML` no audit | `evidence/UV2-62.md` |
| UV2-63 | Mídia macOS | FFmpeg arm64 + VideoToolbox + cpal | vídeo/áudio reproduzem | `evidence/UV2-63.md` |
| UV2-64 | Empacotamento | `.app` + DMG | `codesign --verify` + `spctl` ok | `evidence/UV2-64.md` |
| UV2-65 | Notarização | staple | `stapler validate` ok | `evidence/UV2-65.md` |
| UV2-66 | CI macOS | runner arm64 | `cargo xtask ci-local` verde | `evidence/UV2-66.md` |
| UV2-67 | Benchmark M3 Max | 100k + ingest | p95 ≤ 30 ms; full ≥ 15 img/s | `evidence/UV2-67.md` |
| UV2-68 | Paridade | matriz de features | 100% dos fluxos 2.0 | `evidence/UV2-68.md` |
| UV2-69 | Beta | assinado + notarizado | instalação limpa em M3 Max | `evidence/UV2-69.md` |

**Gate G5 — macOS**

```bash
codesign --verify --deep --strict UltraVision.app
spctl -a -vv UltraVision.app
xcrun stapler validate UltraVision.dmg
cargo xtask ci-local
uv-cli bench search --library <100k> --p95-ms 30
uv-cli bench ingest --root fixtures/photos-1k --min-fast 60 --min-full 15
```

`PASS` se: paridade; notarização; metas do M3 Max; nenhum `cfg` de plataforma fora de `uv-platform`.

### WS-6 — "Liberar espaço" (G6)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-70 | Dashboard de espaço | total, pastas, duplicatas, vídeos | relatório com economia potencial | `evidence/UV2-70.md` |
| UV2-71 | Política de retenção | N cópias por tipo/volume | nunca remove última cópia | `evidence/UV2-71.md` |
| UV2-72 | Hardlink | duplicata exata no mesmo volume | espaço liberado; todos os paths válidos | `evidence/UV2-72.md` |
| UV2-73 | Quarentena | move + journal | undo restaura 100% | `evidence/UV2-73.md` |
| UV2-74 | Arquivo externo | move + stub | restore do stub | `evidence/UV2-74.md` |
| UV2-75 | Lixeira | confirmação explícita | undo via lixeira do SO | `evidence/UV2-75.md` |
| UV2-76 | Dry-run | relatório por grupo | nenhum arquivo tocado | `evidence/UV2-76.md` |
| UV2-77 | Vídeo duplicado (F6.22) | canônica + cópias | busca/UI resolvem grupo | `evidence/UV2-77.md` |
| UV2-78 | Volume UUID/rede (F6.13 D) | identidade de volume | OneDrive/rede não confundem | `evidence/UV2-78.md` |
| UV2-79 | Relatório final | economia + riscos | 10 GB liberados em fixture | `evidence/UV2-79.md` |

**Gate G6 — Produto**

```powershell
uv-cli space report --library <fixture> --json
uv-cli space apply --dry-run --report space-dry.json
uv-cli space apply --hardlink --journal space-journal.jsonl
uv-cli space undo --journal space-journal.jsonl
```

`PASS` se: dry-run não toca arquivos; hardlink libera espaço; undo restaura; nenhuma última cópia removida; journal íntegro.

### WS-7 — Refatoração e dívida (contínuo)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-80 | Ratchet de tamanho | limite 2.000 linhas/arquivo | `xtask arch-check` falha em novo excesso | `evidence/UV2-80.md` |
| UV2-81 | Split da UI | módulos por feature | `ui/mod.rs` < 2.000 linhas | `evidence/UV2-81.md` |
| UV2-82 | Split do service | módulos por feature | `service/mod.rs` < 2.000 linhas | `evidence/UV2-82.md` |
| UV2-83 | AssetSummary (F1.2) | payload leve | UI não recebe vetor/OCR inteiro | `evidence/UV2-83.md` |
| UV2-84 | Snapshot Arc (F1.3) | clone de ponteiro | sem clone de vetor no render | `evidence/UV2-84.md` |
| UV2-85 | Cache de IDs (F1.4) | filtro/ordenação | rebuild só quando muda | `evidence/UV2-85.md` |
| UV2-86 | Filtros unificados (F1.7) | um predicado | UI e serviço não divergem | `evidence/UV2-86.md` |
| UV2-87 | Viewer/player (F1.10/F1.11) | thumb primeiro; textura reutilizada | sem preview sintético | `evidence/UV2-87.md` |
| UV2-88 | Testes de UI | `egui_kittest` | snapshots de busca/inspetor | `evidence/UV2-88.md` |
| UV2-89 | Documentação viva | PLANO/STATUS/metricas | `plan-check` verde | `evidence/UV2-89.md` |

**Gate G7 — Anti-drift**

```powershell
cargo xtask ci
cargo xtask arch-check
cargo xtask plan-check
```

`PASS` se: nenhum arquivo novo > 2.000 linhas; todos os `feito` com evidência; gates G0–G6 com commit; nenhum P0 aberto.

### WS-8 — Ranqueamento por evidência: fronteira qualidade × custo (G2)

> **Onda:** 2, em série **depois de UV2-22** e antes de fechar G2. A posição no documento é no fim só para preservar a numeração; a fila é a da tabela.
> **Origem:** benchmark público de ranking do LinkedIn apresentado na QCon AI (InfoQ, 2026-11-17; resumo iMasters). Insights adotados: o score do ranker deve decidir a ordem (não a fusão); a representação do item e o `k` de candidatos são parâmetros medidos, não defaults; tudo que é caro roda offline.
> **Regra:** executar na ordem da tabela, um commit por tarefa. Nenhuma tarefa muda modelo e ranking no mesmo commit.

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-90 | Rerank decisivo | o score do cross-encoder passa a **ordenar** os candidatos reranqueados; o bônus aditivo `score * 0.25` sai do caminho | `eval compare` deep × fast: nDCG@10 ≥ +3 pp e nenhuma classe piora > 1 pp; teste prova que o score BGE define a ordem; p95 Deep ≤ 250 ms | `evidence/UV2-90.md` |
| UV2-91 | Evidência com orçamento e ordem por relevância | `build_rerank_doc` ordena trechos por sobreposição com a consulta e trunca **por canal** dentro de 512 tokens, em vez de cortar o fim do documento | fixture de vídeo com 32 keyframes: o trecho que casa com a consulta entra no orçamento; nDCG não cai; relatório de tokens por canal anexado | `evidence/UV2-91.md` |
| UV2-92 | Fronteira qualidade × throughput | subcomando `eval frontier` + `docs/benchmarks/rerank-frontier.md`: {top-20, 50, 100} × {texto completo, resumo 150 tokens, embedding única} × itens/s | tabela com nDCG@10 e IC 95% pareado por configuração; regras da §3.5 aplicadas; comando reproduzível | `evidence/UV2-92.md` |
| UV2-93 | Representação compacta do item (condicional a UV2-92) | resumo de 150 tokens **ou** embedding única por asset, escolhido em UV2-92, gerado na ingestão, com hash de proveniência e coluna no schema 9 | ≥ 8× itens/s em modo throughput opt-in com perda dentro da §3.5 (1 pp/2× default; até 2 pp/8× com IC e ADR); reindexação idempotente; descarte com evidência/ADR | `evidence/UV2-93.md` |
| UV2-94 | Batching por comprimento | `score_batch_onnx` ordena por tokens antes do batch e restaura a ordem de saída | scores idênticos (ε ≤ 1e-6) ao batch atual; ≥ 1,5× itens/s; p95 do Deep não piora | `evidence/UV2-94.md` |

**Gate G2 (continuação) — Ranqueamento por evidência**

```powershell
uv-cli eval compare --baseline baseline-g2-fast.json --candidate baseline-g2-deep.json
uv-cli eval frontier --set E:\avaliacao-uv --k 20,50,100 --report docs/benchmarks/rerank-frontier.md
uv-cli bench search --library <100k> --mode deep --p95-ms 250
```

`PASS` se: UV2-90 e UV2-91 `feito`; UV2-92 com relatório anexado e default escolhido dentro da §3.5; UV2-93 `feito` ou descartada por medição; nenhuma configuração default custa > 1 pp de nDCG@10 por < 2× de throughput.

---

## 7. Cronograma em ondas

| Onda | Semanas | Entregas | Gate |
|---|---:|---|---|
| **0 — Verdade** | 1–2 | WS-0 | G0 |
| **1 — Fundação** | 2–6 | WS-1 (cobertura/PT-BR/FTS), WS-3 (fp16/fast lane), WS-2 (bench + protótipo ANN) | G1 |
| **2 — Ranking e velocidade** | 6–10 | LTR, rerank (WS-8: decisivo → evidência → fronteira → bucketing), agregação/diversidade, ANN produção, cache, WS-4 | G2 + G4 |
| **3 — Plataforma e produto** | 10–18 | WS-5 (macOS), WS-6 (espaço), WS-7 contínuo | G5 + G6 |
| **4 — Polimento** | 18–24 | 500k, feedback contínuo, quality pack SO400M, VLM no M3 Max | G2/G5 finais + G7 |

**Regra:** nenhuma onda começa sem o gate da anterior `PASS` e assinado. A onda 3 pode iniciar a abstração de plataforma em paralelo a partir da semana 8, mas o porte completo só depois de G2.

---

## 8. Definition of Done (universal)

Uma tarefa só é `feito` quando **todos** os itens abaixo forem verdadeiros:

1. Código + testes unitários/integração.
2. Comando de aceite da tarefa executado e registrado.
3. Evidência em `docs/plano/progresso/2.0/evidence/<ID>.md` com: commit, hardware, data, comando, saída, hash do artefato.
4. `PLANO-2.0.md` e `IMPLEMENTATION-STATUS.md` atualizados.
5. Nenhuma regressão no gate dourado (qualidade) e no bench (latência/throughput).
6. Proveniência registrada quando envolve modelo/IA.
7. Migração/rollback documentados quando envolve schema/config/índice.
8. ADR de desvio, se a implementação não seguiu o plano.
9. Revisor assinou no `GATES.md` quando a tarefa fecha um gate.

**Proibido:** marcar `feito` com "funciona na minha máquina", print sem comando, número sem hardware/data, ou "ficou melhor" sem `eval compare`.

---

## 9. Merge do plano antigo

### 9.1 Itens pendentes absorvidos

| Item antigo | Status antigo | Destino 2.0.0 | Ação |
|---|---|---|---|
| F1.1 modularização | parcial | WS-7 / UV2-81/82 | absorvido com ratchet |
| F1.2 AssetSummary | pendente | WS-7 / UV2-83 | absorvido |
| F1.3 Snapshot Arc | pendente | WS-7 / UV2-84 | absorvido |
| F1.4 cache de IDs | pendente | WS-7 / UV2-85 | absorvido |
| F1.7 filtros unificados | parcial | WS-7 / UV2-86 | absorvido |
| F1.10 viewer thumb primeiro | pendente | WS-7 / UV2-87 | absorvido |
| F1.11 player textura | pendente | WS-7 / UV2-87 | absorvido |
| F2.11 modo sombra | cancelado (D23) | — | mantido cancelado |
| F4.9 throughput | aberto | WS-3 / UV2-40..49 | absorvido com meta 5/25 img/s |
| F6.1 testes ML noturnos | pendente | WS-0 / CI | absorvido |
| F6.2 assinatura/auto-update | pendente | WS-4 / UV2-52/53 | absorvido |
| F6.8 ANN | pendente | WS-2 / UV2-31..34 | absorvido com gate de recall |
| F6.9 licenças/segurança | pendente | WS-4 / UV2-55/59 | absorvido |
| F6.11 CI remoto | citado, fora da tabela | WS-4 / UV2-58 | absorvido e corrigido |
| F6.13 fase D (UUID/rede) | pendente | WS-6 / UV2-78 | absorvido |
| F6.14 calibração | feito, mas inválido | WS-0/WS-1 | **refeito** com runtime real |
| F6.15–F6.17 UX | feitos | — | mantidos |
| F6.18 busca por região | pesquisado | WS-1 / UV2-26 | absorvido como opcional pós-G2 |
| F6.19 adulto | pesquisado | WS-1 / UV2-27 | absorvido como opt-in |
| F6.20 fases 5–6 | pendente | WS-1 / UV2-23/28 | absorvido |
| F6.21 fine-tuning | planejado | WS-1 / UV2-24 | absorvido como opcional |
| F6.22 fases 3–4 | pendente | WS-6 / UV2-77 | absorvido |
| F6.3–F6.7, F6.10 | pendente | 2.1 | adiado conscientemente |
| D22 instaladores não assinados | decisão antiga | WS-4 | **revogado** |
| D6 Windows-only | premissa antiga | WS-5 | **revogado** |
| D11 escopo F6 | backlog | §10 | substituído |

### 9.2 Itens do plano antigo que permanecem válidos

- D1: 50k como meta de aceite, 200k como teto (a 2.0.0 adiciona 500k como stress).
- D2: IA legada como `legacy_unverified`, fora do ranking.
- D3: modelos dentro de 6 GB (a 2.0.0 adiciona o perfil 48 GB).
- D4: `cfg` de plataforma só em `uv-platform`.
- D5: HEIC/AVIF via FFmpeg, sem loop de reindexação.
- D8: download sob demanda com checksum.
- D10: conteúdo adulto local, opt-in, sem censura.
- D12: rotulagem com revisão humana.
- D23: modo sombra cancelado.
- D28: higiene de `target/` (60 GB, sem perfis mortos).

---

## 10. Decisões e riscos

### 10.1 Decisões da 2.0.0

| ID | Decisão | Justificativa |
|---|---|---|
| D29 | Runtime de busca único para app/CLI/eval | elimina a divergência que invalidou a medição |
| D30 | `StrictManifest` obrigatório | impede vetor sintético em produção |
| D31 | Canal de áudio desativado até CLAP | hoje é ruído não alinhado |
| D32 | ANN só após 50k medido | evita otimização prematura |
| D33 | SigLIP 2 como família oficial; rename | corrige nomenclatura e IDs |
| D34 | LTR antes de fine-tune neural | maior ROI por custo |
| D35 | macOS via traits, sem `cfg` fora de `uv-platform` | portabilidade real |
| D36 | 2.0.0 exige reindexação | modelo/índice/FTS mudam |
| D37 | Instalador online default + packs | tamanho e licenças |
| D38 | Hardlink antes de deletar | libera espaço sem perder paths |
| D39 | Gates com duas chaves e evidência | impede fechamento narrativo |
| D40 | O score do cross-encoder define a ordem entre candidatos reranqueados | pagar inferência de rerank para um bônus aditivo é custo sem retorno |
| D41 | Representação do item e `k` de candidatos são parâmetros de fronteira (§3.5), não defaults | medir custo × qualidade antes de fixar qualquer valor |
| D42 | Retrieval-first: `candidate recall@100` ≥ 0,90 antes de investir em rerank; ranker padrão na classe 400–600M; compressão offline (resumo/embedding) antes de capacity planning; sem ranker 7B default | lição LinkedIn/QCon AI 2026: a menor representação que preserva a qualidade e um ranker destilado vencem o modelo gigante; o gargalo atual do UV é cobertura/query, não o tamanho do ranker |

### 10.2 Riscos e mitigação

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| Eval continuar medindo errado | média | alto | G0 + `--require-real` + audit |
| Cobertura de caption não chegar a 95% | média | alto | meta por estágio + fast lane + relatório |
| ANN degradar recall | média | alto | gate 0,98 + fallback exato |
| Migração corromper biblioteca | baixa | crítico | backup + integrity + restore testado |
| macOS atrasar | alta | médio | traits cedo + CI arm64 + beta |
| Instalador assinado demorar | média | médio | Azure Trusted Signing desde a onda 2 |
| VRAM estourar na 3060 | média | alto | orçamento 4,5 GB + um pesado por vez |
| Regressão silenciosa de ranking | alta | alto | gate dourado + `eval compare` |
| Fronteira de custo medida com ranking errado (bônus aditivo ainda no lugar) | média | médio | UV2-90 fecha antes de UV2-92; nenhum default muda sem `eval compare` |
| Refatoração virar reescrita | média | alto | ratchet + timebox + um slice por PR |

---

## 11. Anti-drift: como garantir que o plano será seguido

### 11.1 `cargo xtask plan-check`

Valida:

- IDs únicos e dependências existentes.
- Status `feito` com evidência existente e não vazia.
- Gate `PASS` com commit, comando e data.
- Nenhuma referência a tarefa inexistente.
- Nenhum item do plano antigo sem destino na §9.
- Nenhuma tarefa `em andamento` sem dono.
- Nenhuma mudança de meta sem ADR.

Falha o CI se qualquer item acima não fechar.

### 11.2 Evidence ledger

Cada tarefa tem um arquivo:

```markdown
# UV2-XX — <título>

- Commit:
- Data:
- Hardware:
- Comando:
- Saída (resumo):
- Artefato:
- Hash:
- Revisor:
```

Sem esse arquivo, a tarefa não passa de `em andamento`.

### 11.3 Gate review

`docs/plano/progresso/2.0/GATES.md`:

| Gate | Data | Commit | Implementador | Revisor | Comando | Resultado | Evidência |
|---|---|---|---|---|---|---|---|
| G0 | | | | | | | |

Regras:

- `PASS` exige todos os campos.
- `FAIL` bloqueia a onda seguinte.
- Um gate só pode ser reaberto com ADR e novo commit.
- O release 2.0.0 exige G0–G7 `PASS`.

### 11.4 Regra de desvio

Se a implementação precisar ser diferente do plano:

1. Abrir `docs/adr/ADR-00X-*.md` com contexto, decisão, alternativas e impacto.
2. Atualizar a tarefa neste arquivo (escopo, aceite, dependências).
3. Registrar no `GATES.md`.
4. Só então implementar.

Sem isso, o PR é rejeitado no review — mesmo que o código esteja bom.

### 11.5 Auditoria trimestral

A cada 3 meses:

- Revisar gates e evidências.
- Rodar `eval compare` contra a baseline congelada.
- Revisar tamanho dos arquivos (ratchet).
- Revisar licenças e modelos.
- Atualizar `metricas.md` com hardware/data/comando.

---

## 12. Primeiros 10 dias

1. Criar `SearchRuntime` e usá-lo em `eval_set.rs` e `calibrate.rs`; remover `::default()` do caminho de avaliação.
2. Forçar `StrictManifest` e falhar se `provider == CPU` para visão/texto em máquina com GPU.
3. Rodar `eval audit` no conjunto atual: caption, tag, OCR, ASR, face, vetor, determinísticos.
4. Instalar fp16 de texto e visão; reindexar 200 mídias; confirmar `provider=CUDA`, `dtype=fp16`.
5. Desativar `Space::Audio` atrás de flag e medir o delta.
6. Implementar `eval explain` e inspecionar 20 consultas.
7. Re-rodar o baseline e registrar o número novo. **Não ajustar peso antes disso.**
8. Montar o conjunto v2 (100–200 consultas) com pooling e julgamento humano; congelar.
9. Adicionar o gate de 100 consultas no CI.
10. Registrar G0 no `GATES.md` e só então iniciar a onda 1.

---

## 13. O que não fazer

- Não ajustar RRF/MMR antes do G0.
- Não trocar modelo antes da cobertura.
- Não confiar em ANN sem recall vs exato.
- Não portar para macOS antes dos traits de plataforma.
- Não refatorar a UI antes da busca.
- Não assinar com certificado self-signed.
- Não usar VLM de 7B na 3060 de 6 GB.
- Não misturar modelo, schema e ranking no mesmo commit.
- Não fechar gate sem evidência e revisor.
- Não aceitar "ficou melhor" sem `eval compare`.

---

## 14. Resultado esperado

| Prazo | Estado |
|---|---|
| 2 semanas | Número de qualidade confiável; você sabe se a busca é 3% ou 40% |
| 6 semanas | Cobertura quase total, PT-BR lexical, áudio removido, fast lane rápido; Recall@10 provavelmente acima de 0,55 |
| 10 semanas | LTR + rerank + ANN + cache; Recall@10 ≥ 0,75 e p95 ≤ 40 ms em 100k |
| 16 semanas | macOS beta no M3 Max, espaço com hardlink/quarentena, instalador assinado |
| 24 semanas | Busca híbrida madura, 500k, feedback contínuo, "SOTA possível" para o hardware |

**Frase de controle:** o UltraVision não precisa de um modelo maior; precisa primeiro medir a busca certa, depois cobrir o catálogo com texto e só então ranquear melhor. ANN e GPU fp16 resolvem a velocidade; cobertura e LTR resolvem a qualidade.

---

## Apêndice A — Comandos de gate (resumo)

```powershell
cargo xtask ci
cargo xtask ci-local
cargo xtask arch-check
cargo xtask plan-check

uv-cli eval audit --set E:\avaliacao-uv --require-real --fail-on-deterministic
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --require-real
uv-cli eval run --set E:\avaliacao-uv --split test --mode deep --require-real
uv-cli eval compare --baseline baseline-g0.json --candidate baseline-g2.json
uv-cli eval frontier --set E:\avaliacao-uv --k 20,50,100 --report docs/benchmarks/rerank-frontier.md

uv-cli ann check --space visual --recall 0.98
uv-cli bench search --library <100k> --p95-ms 40
uv-cli bench search --library <500k> --p95-ms 120
uv-cli bench ingest --root fixtures/photos-1k --min-fast 25 --min-full 5

uv-cli db backup --library <lib>
uv-cli db migrate --to 9 --backup --report migrate-2.0.json
uv-cli db check --integrity
uv-cli db restore --backup <auto>

uv-cli space report --library <lib> --json
uv-cli space apply --dry-run --report space-dry.json
uv-cli space undo --journal space-journal.jsonl

powershell -File installer/verify-signature.ps1 -Path dist\UltraVision-Setup.exe
codesign --verify --deep --strict UltraVision.app
spctl -a -vv UltraVision.app
xcrun stapler validate UltraVision.dmg
```

## Apêndice B — Matriz de hardware

| Perfil | GPU | VRAM | Modelos residentes | Qualidade | Ingestão alvo |
|---|---|---:|---|---|---|
| Dell G15 | RTX 3060 Laptop | 6 GB | SigLIP2-base fp16 + BGE int8 | base | 5 img/s full · 25 fast |
| Desktop 12 GB | RTX 4070/3060 12 GB | 12 GB | SigLIP2-base fp16 + Florence + BGE | base+ | 8 img/s full |
| M3 Max | GPU integrada | 48 GB | SigLIP2-base/SO400M + Florence + BGE + VLM 3B | alta | 15 img/s full · 60 fast |
| M3 Max (Deep+) | GPU integrada | 48 GB | + VLM 7B int4 | máxima | sob demanda |

## Apêndice C — Glossário

- **ANN:** busca aproximada de vizinhos mais próximos (HNSW).
- **LTR:** learning to rank; reranker aprendido sobre features.
- **RRF:** reciprocal rank fusion; fusão de canais por posição.
- **nDCG@10:** qualidade da ordem dos 10 primeiros.
- **Recall@10:** fração dos itens relevantes conhecidos que aparecem no top-10.
- **Pooling:** julgar o top-k de vários sistemas para reduzir viés de rótulos.
- **Proveniência:** modelo/provider/dtype/modo/data por artefato.
- **Fast lane:** probe/thumb/embed que entrega o card cedo.
- **Heavy lane:** caption/tags/OCR/faces/ASR.
- **Quality pack:** modelo opcional maior, habilitado por ganho medido.
- **Gate:** critério objetivo, com comando e evidência, que bloqueia a próxima onda.
