# UltraVision 2.0.0 — Plano de atualização radical

> **Status:** plano aprovado para execução (fonte de verdade da versão 2.0.0)
> **Data:** 2026-11-18
> **Branch:** `ultravision-opencode`
> **Baseline:** v1.0.10 · schema 8 · index format 1
> **Alvo:** v2.0.0 · schema 10 · index format 2 · config 2
> **Hardware de referência:** Dell G15 (Ryzen 7 5800H, 32 GB, RTX 3060 Laptop 6 GB) e MacBook Pro M3 Max 48 GB
> **Substitui:** `docs/plano/PLANO.md` como fonte de verdade para a 2.0.0. O plano antigo permanece como registro histórico e seus itens pendentes são absorvidos na §9.

---

## 0. Resumo executivo

O UltraVision não é um produto de engenharia com busca medíocre. É um produto **cuja busca ainda não foi medida de forma capaz de reprová-la**.

O plano original corrigiu uma medição quebrada: o número de 3,47%/1,00% comparava imagens no espaço do SigLIP 2 com consultas no embedder determinístico. A medição seguinte, com runtime real, chegou a **Recall@10 0,0850** (0,0584 na definição convencional após UV2-95) — mas com apenas **11 consultas de teste** (10 positivas, 1 negativa) e perfil **M0**. Esse número é um *smoke test* de execução real: não representa o produto completo, não sustenta intervalo de confiança e não é comparável à meta de 0,75. O gate dourado de 99,5% é sintético e protege o pipeline contra regressões; também não mede qualidade semântica.

A 2.0.0 revisada parte de cinco verdades:

1. **Medição antes de otimização — e a medição precisa poder dizer "não".** Runtime único, proveniência e métricas com definição correta são pré-requisito de qualquer gate.
2. **Qrels humanos e splits lacrados antes de comparar modelos.** Rótulo de IA é auxiliar; julgamento não visto é `unjudged`, não zero.
3. **Cobertura antes de modelo, mas cobertura por elegibilidade e qualidade.** Uma linha no banco não é evidência de caption/OCR/ASR útil.
4. **Retrieval antes de ranking.** O cross-encoder não recupera o que o retrieval deixou de fora. Candidate recall é medido por estágio, antes de fusão, rerank e MMR.
5. **Velocidade é arquitetura, mas o primeiro gargalo pode ser o caminho exato.** O fast path matricial, os filtros e a hidratação precisam ser corrigidos e medidos antes de comprar ANN.

**Resultado esperado (revisado):** uma baseline defensável com métricas convencionais, qrels humanos, candidate recall por estágio e índice congelado; caminho exato corrigido e medido com mídia real; cobertura Full por elegibilidade; e só então metas de Recall@10/nDCG@10, ANN e ranking aprendido. As metas da §3.1 continuam sendo alvo, não promessa: serão reavaliadas depois de G0-B e G1.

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

### 2.1.1 O número de 8,5% também não é a qualidade do produto

Depois da unificação do runtime, a medição real de 2026-11-18 encontrou `Recall@10 = 0,0850`, `nDCG@10 = 0,0916` e `MRR = 0,1917`. A leitura correta:

| Evidência | Leitura honesta |
|---|---|
| 11 consultas (10 positivas, 1 negativa) | amostra insuficiente para IC 95%; não representa a distribuição de consultas |
| Perfil `M0Default` | caption 0%, OCR 5,5%, ASR 5,5%, faces 0%; não é o perfil de produção |
| `Recall@10 = hits@10 / min(relevantes, 10)` | definição truncada; não é o Recall@10 convencional |
| MRR percorre até 100 resultados | na prática é MRR@100, não MRR@10 |
| itens não julgados contam como grau 0 | sem `judged@k`, o número pune o sistema por rótulos ausentes |
| 100 consultas sintéticas com 99,5% | gate de regressão do pipeline; não é qualidade semântica |

**Conclusão:** 8,5% é um *smoke test* de que o caminho real executa. A prioridade número um não é melhorar o ranking, é construir uma avaliação capaz de dizer se 8,5%, 35% ou 60% é o número verdadeiro — e por quê.

Depois de UV2-95 (2026-11-21), o mesmo conjunto e perfil M0 passou a reportar **Recall@10 convencional 0,0584**, normalizado 0,0793, **Success@10 0,5000**, MRR@10 0,1950, MRR@100 0,2126, nDCG@10 0,0814, **judged@10 0,0700** e candidate recall@100 0,5049. O número caiu porque o denominador correto inclui todos os relevantes julgados; a cobertura de julgamento de 7% mostra que o conjunto ainda não sustenta uma conclusão de qualidade.

Depois de UV2-96, o trace por estágio mostrou que a união dos canais contém **0,7688** dos relevantes em 20 consultas de dev, mas o resultado final retém **0,5052**; 14 das 20 consultas perdem ≥ 20 pp entre a união e o final. O gargalo imediato está em fusão/agregação/diversidade, não apenas no retrieval.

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

### 3.1 Qualidade (após G0-B)

| Métrica | Hoje (11 consultas, M0) | Meta G1 | Meta G2 | Observação |
|---|---:|---:|---:|---|
| Recall@10 convencional | 0,0584 | ≥ 0,55 | **≥ 0,75** | denominador = todos os relevantes julgados; UV2-95 feito |
| Recall normalizado pelo ideal@10 | 0,0793 | reportar | reportar | métrica antiga; nunca comparar com a meta de 0,75 |
| nDCG@10 | 0,0814 | ≥ 0,45 | **≥ 0,65** | relevância 0–3 |
| MRR@10 | 0,1950 | ≥ 0,40 | ≥ 0,55 | declarar o k no nome |
| MRR@100 | 0,2126 | reportar | reportar | MRR@100 explícito |
| Success@10 | 0,5000 | ≥ 0,75 | ≥ 0,90 | pelo menos um relevante no top-10 |
| candidate recall@100 | 0,5049 | ≥ 0,80 | ≥ 0,90 | final 0,5049; união 0,7688 em dev (UV2-96) |
| judged@10 | 0,0700 | ≥ 0,80 | ≥ 0,85 | cobertura de julgamento é o gargalo atual |
| Consultas de pessoa | — | ≥ 0,80 | ≥ 0,90 | identidade + cena |
| Consultas de OCR/texto | — | ≥ 0,80 | ≥ 0,90 | incluindo texto pequeno/rotacionado |
| Consultas de fala | — | ≥ 0,75 | ≥ 0,85 | com timestamp |
| Consultas visuais puras (sem caption/tag) | — | ≥ 0,50 | ≥ 0,60 | classe que justifica Deep visual |
| Falsos positivos em consultas negativas | — | reportar | ≤ 5% | só válido com abstenção calibrada (UV2-99) |

> Metas provisórias: serão reavaliadas depois de G0-B, quando a baseline tiver qrels humanos e denominadores corretos. Consultas abstratas ("alegria", "liberdade") não entram na meta principal; medir por classe e reportar separadamente.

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
| Offline full (com ASR, caption, rerank) | 2,6 GB | ≤ 2,2 GB instalado / ≤ 1,8 GB comprimido (ADR-005) |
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
| Retrieval recall (candidate recall@100) | ≥ 0,90 antes de culpar o ranking; medir em UV2-96/UV2-07/UV2-92 |

Toda comparação é **pareada** no mesmo conjunto congelado, com bootstrap; número sem IC não fecha gate e não muda default.

O ranking só reranqueia o que a recuperação trouxe. Se o `candidate recall@100` estiver baixo, o investimento é em cobertura/query/ANN, não em cross-encoder. A decisão segue a lição do LinkedIn (QCon AI 2026): a representação ideal é a **menor que ainda entrega a qualidade aceitável**, gerada offline e apenas lida no caminho online; o ranker pequeno (classe 400–600M) decide a ordem.

### 3.6 Protocolo de medição (obrigatório a partir de G0-B)

Nenhum número entra em gate sem cumprir esta seção. O objetivo é que a avaliação consiga **reprovar** o produto, não apenas produzir números plausíveis.

#### 3.6.1 Definições de métricas

| Métrica | Definição | Uso |
|---|---|---|
| **Recall@k** | relevantes julgados no top-k / total de relevantes julgados | métrica principal; denominador **não** truncado |
| **Recall normalizado pelo ideal@k** | hits@k / `min(total_relevant, k)` | nome antigo "Recall@10"; reportar separado, nunca comparar com 0,75 |
| **Success@k / Hit@k** | 1 se ao menos um relevante aparece no top-k | experiência do usuário; reportar por classe |
| **MRR@k** | recíproco do rank do primeiro relevante, limitado a k | sempre declarar o k (10 e 100 são métricas diferentes) |
| **nDCG@10** | ganho descontado com relevância 0–3 | qualidade da ordem |
| **candidate recall@k** | relevantes no pool de candidatos / relevantes julgados | medir por estágio do pipeline |
| **judged@k** | fração dos itens do top-k que possui julgamento | cobertura de qrels; `unjudged` é explícito |
| **FPR negativo** | consultas negativas com resultado aceito como positivo | só faz sentido com abstenção calibrada |

#### 3.6.2 Qrels e julgamento

- **G1/G2 exigem julgamento humano.** Pré-rótulo de IA é auxiliar, marcado como tal e nunca suficiente para fechar gate.
- Cada rótulo registra: origem, anotador, diretriz, revisão humana e adjudicação.
- Item não julgado é `unjudged`; não vira grau 0 por conveniência. Relatórios incluem `judged@10` e cobertura do pool.
- Pooling com sistemas estruturalmente diferentes (lexical, visual, híbrido exato, Deep). O top-k de sistemas novos é julgado cego.
- Uma amostra passa por dupla anotação e adjudicação; divergências ficam registradas.
- O JSON congelado guarda hash, `label_count`, distribuição de notas e cobertura de julgamento.

#### 3.6.3 Splits e lockbox

- **dev** para iteração, **validation** para seleção de configuração, **test lacrado** aberto somente em gate, **lockbox** em biblioteca não vista para generalização.
- Split por intenção/tema e por grupos de quase duplicatas; paráfrases e duplicatas não podem atravessar splits.
- Consultas naturais, escritas independentemente das captions/tags usadas pelo sistema. Consulta derivada do texto indexado mede circularidade lexical, não inteligência.
- O test não é reutilizado para calibrar pesos; cada abertura gasta uma "vida" e exige registro no run manifest.

#### 3.6.4 Candidate recall por estágio

Medir e registrar, no mínimo:

1. união dos candidatos por canal;
2. pós-fusão;
3. entrada do reranker;
4. pós-rerank;
5. pós-agregação/diversidade;
6. resultado final.

Experimentos de **ranking** reutilizam o **mesmo índice congelado**. Reingerir o conjunto a cada candidato contamina a comparação com mudanças de caption/OCR/enriquecimento. Experimentos de **modelo/ingestão** criam uma geração de índice explícita (UV2-104). O `eval ablate` (UV2-107) materializa um snapshot SQLite consistente, executa todas as variantes sobre o mesmo arquivo e exige fingerprint do conteúdo vetorial publicado idêntico antes/depois.

#### 3.6.5 Negativas e abstenção

- Classificar negativas em ausência, negação e *hard negative*.
- Calibrar confiança por classe de consulta e definir a regra de "nenhum resultado suficientemente bom".
- Reportar precisão entre respostas apresentadas e cobertura (risk–coverage), não apenas FPR.
- A meta de ≤ 5% de falsos positivos só vale depois que a abstenção existir; antes disso, ela é inexequível por construção.

#### 3.6.6 IC e regra de não inferioridade

- Comparação pareada no mesmo conjunto congelado, com bootstrap e IC 95%.
- A regra da §3.5 é aplicada ao **limite superior da perda**, não à média: uma perda média de 0,8 pp com IC até 4 pp não comprova perda máxima de 1 pp.
- Default: 1 pp por 2× de throughput. Modo opt-in: até 2 pp por ≥ 8×, com IC 95% e ADR.
- Nenhum default muda sem `eval compare` e sem o IC não cruzar a margem.

#### 3.6.7 Run manifest

Cada execução gera um identificador único com:

- hash do conjunto, split, perfil e modo;
- commit e estado *dirty* do binário;
- hashes de modelo, pré-processamento e tokenizer;
- configuração de RRF/MMR/LTR/rerank e número de candidatos;
- origem dos qrels e cobertura de julgamento;
- geração do índice utilizada.

Artefatos de Fast, Deep e perfis diferentes **não compartilham nome**. Um resultado sem run manifest é tratado como não reproduzível. O `eval ablate` inclui commit/dirty, hashes reais de modelo/tokenizer, configuração de canais/personalização/agregação, geração publicada e fingerprint do índice; classes ausentes são reportadas como `unclassified`, nunca inferidas.

---

## 4. Arquitetura alvo da 2.0.0

```
uv-app
  └── service/search (novo SearchService)
        └── uv-search::SearchRuntime
              ├── QueryPlanner (PT-BR v2, cache por geração)
              ├── SearchTrace (união → fusão → rerank → agregação → final)
              ├── Siglip2Embedder (text+vision, alinhados)
              ├── ExactIndex (matriz f16; fast path para filtro vazio)
              ├── AnnIndex (Hnsw + Exact, somente após bench exato)
              ├── RrfFusion (por classe de consulta)
              ├── AssetAggregator (max/mean por asset, dedup, momentos)
              ├── LtrReranker (GBDT) + BgeReranker (texto)
              └── SearchCache (query/plan, invalidação por geração)
uv-index
  ├── ExactIndex (matriz f16 — atual, com fast path corrigido)
  ├── IndexGeneration (base imutável + delta, publicação atômica)
  └── AnnIndex (HNSW usearch — novo, pós-bench)
uv-ml
  ├── Siglip2Embedder (rename de EmbeddingGemma2)
  ├── Florence2Captioner (+ caption_pt via translator)
  ├── Parakeet, OCR, ArcFace
  └── ProviderMatrix (assertiva de CUDA/DirectML/CoreML/CPU)
uv-ingest
  ├── FastLane (probe/thumb/embed)
  ├── HeavyLane (caption/tag/OCR/faces/ASR)
  └── StageMetrics (elegibilidade, falha, qualidade)
uv-platform
  └── traits: VolumeProvider, Trash, Shell, SingleInstance, Process, Paths
       ├── windows
       └── macos (novo)
uv-cli
  └── eval metrics/audit/explain/compare/frontier, ann check, space report/apply, db migrate
```

**Princípio:** app, CLI, eval e calibração usam o **mesmo** `SearchRuntime`. Não há caminho de busca paralelo. O runtime expõe `SearchTrace` para que candidate recall e ablações sejam medidos **antes** de fusão, rerank e MMR, sem reconstruir a busca por fora.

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
3. **Schema 10:** gerações de índice (`0009`) e journal append-only de tombstones (`0010`); `ann_state`, `caption_pt` e `search_features` continuam sob o mesmo owner. FTS é reconstruído com stemming quando essa mudança entrar.
4. **Config 2:** `search.v2`, `ann.enabled`, `ltr.enabled`, `captions.ptbr`, `space.enabled`, `provider.strict`.
5. **Canal de áudio desativado** por padrão até CLAP real.
6. **`StrictManifest` obrigatório** em produção, eval e bench; fallback determinístico só com `--allow-deterministic` explícito.
7. **`library.json` v2** (export/backup) com campo `index_format` e `model_set_hash`.

**Migração:**

```powershell
uv-cli db backup --library "$env:LOCALAPPDATA\UltraVision\libraries\default"
uv-cli db migrate --to 10 --backup --report migrate-2.0.json
uv-cli db check --library ... --integrity
uv-cli index reindex --library ... --root <MÍDIA> --vectors-only --resume --out reindex-2.0.json
```

- A migração é **one-way** com backup automático e verificação de integridade.
- `uv-cli db restore --backup <path>` é o rollback oficial.
- Reindexação é retomável e mostra progresso por estágio.
- Nenhuma migração roda sem backup bem-sucedido.
- **Dono único do schema 10:** as migrações `0009` (gerações) e `0010` (tombstones) são propriedade de UV2-104. UV2-13, UV2-93, ANN e FTS não criam migrações paralelas; adicionam colunas/tabelas via o mesmo owner para evitar conflito. `0009` é checksum-locked e nunca deve ser editada.
- **Gerações de índice:** a busca lê uma geração publicada (base imutável + delta). Durante ingestão/reindexação, a geração anterior continua ativa; o swap DB + ANN é atômico e só ocorre com integridade verificada. Se o swap não for possível, a busca é bloqueada explicitamente — nunca meio-indexada.
- **Backup antes da primeira migração real:** `db backup`, `db check --integrity` e restore de 10k são pré-requisito de G0/G4, não trabalho de WS-4 no fim.
- **ANN no backup:** a ANN é reconstruível; o backup guarda DB + config + manifesto e marca a ANN como derivada. O restore valida a geração e reconstrói se necessário.

---

## 6. Workstreams e tarefas

Legenda de status: `pendente` · `em andamento` · `bloqueado` · `feito`.
Toda tarefa tem: entrega, dependências, comando de aceite e evidência.

### 6.0 Ordem de execução (revisada)

| Etapa | Foco | Tarefas | Gate |
|---|---|---|---|
| **A — Baseline defensável** | runtime real + métricas + qrels + splits | UV2-00..09, 95..99, 107, 108 | G0 (G0-A + G0-B) |
| **B — Caminho exato** | fast path, filtros, hidratação, telemetria, bench real, gerações | UV2-100..104 | pré-G1 |
| **C — Cobertura e recuperação** | Full por elegibilidade, PT-BR, FTS, query, agregação, diversidade | UV2-10..20 | G1 |
| **D — Ranking e escala** | ANN, cache, LTR, rerank, fronteira | UV2-21..39, 90..94 | G2 |
| **E — Plataforma e distribuição** | instalador, licenças, macOS, espaço (não bloqueia A–D) | UV2-50..79, 105 | G4/G5/G6 |
| **F — Deep visual/temporal** | regiões, keyframes, cenas, quality pack | UV2-106, 24..26 | pós-G2 |

**Regra de precedência:** nenhuma etapa começa antes do gate anterior. A etapa E roda em trilha paralela e não bloqueia a busca. A etapa F só entra se uma classe de erro identificada (visual pura, região, vídeo longo) justificar o custo.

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
| UV2-06 | Conjunto v2 com qrels humanos | 500 consultas naturais PT-BR, 3–5k julgamentos, pooling de sistemas diferentes, 0–3, dupla anotação e adjudicação | `frozen.json` com hash, `label_count`, distribuição de notas e `judged@10` | `evidence/UV2-06.md` |
| UV2-07 | Métricas v2 corrigidas | Recall@k convencional, Success@10, MRR@10/100, nDCG@10, MAP, `candidate recall@100` por estágio, bootstrap e por classe | relatório compara com baseline, mostra IC e `judged@k`; depende de UV2-95/96 | `evidence/UV2-07.md` |
| UV2-08 | Gate dourado no CI | 100 consultas com top-10 esperado | CI falha em regressão > 2% | `evidence/UV2-08.md` |
| UV2-09 | `xtask plan-check` | valida IDs/status/evidências/gates | `cargo xtask plan-check` verde | `evidence/UV2-09.md` |
| UV2-95 | Definições de métricas | renomear `Recall@10` truncado para recall normalizado; separar Success@10, MRR@10 e MRR@100; recalcular baseline | relatório mostra as métricas separadas; nenhum gate usa nome ambíguo | `evidence/UV2-95.md` |
| UV2-96 | Candidate recall por estágio | `SearchTrace` com união dos canais, pré-fusão, entrada do reranker, pós-rerank, pós-MMR e final; índice congelado | `eval explain` mostra os seis estágios para 20 consultas | `evidence/UV2-96.md` |
| UV2-97 | Qrels auditáveis | origem, anotador, diretriz, revisão e adjudicação por rótulo; `ai_prelabel` marcado como auxiliar; `unjudged` explícito | `eval audit` rejeita gate com rótulo só de IA; amostra dupla anotada | `evidence/UV2-97.md` |
| UV2-98 | Splits e lockbox | dev/validation/test lacrado + lockbox em biblioteca não vista; grupos de paráfrases/duplicatas; consultas naturais | nenhum vazamento entre splits; hash e data de abertura do test registrados | `evidence/UV2-98.md` |
| UV2-99 | Negativas e abstenção | classes ausência/negação/hard negative; limiar de confiança; regra "nenhum resultado" | relatório risk–coverage; FPR só reportado com abstenção | `evidence/UV2-99.md` |
| UV2-107 | Ablações por estágio | lexical, visual, híbrido exato, sem personalização, agregação temporal, Fast e Deep; mesmo índice congelado via `eval ablate` | tabela por classe mostra onde está o ganho real; classe deve ser anotada explicitamente em `queries.jsonl` | `evidence/UV2-107.md` |
| UV2-108 | `plan-check` v2 | validar dependências, dono, ADR, HEAD × evidência e artefatos únicos | teste falha em dependência órfã e evidência de commit antigo | `evidence/UV2-108.md` |

> **Estado UV2-107 (2026-11-25):** `PARCIAL`. O comando `eval ablate` e as oito variantes estão implementados e medidos em `dev`; o conjunto real não declara `class` nas consultas, então a tabela por classe contém apenas `unclassified`. Não inferir classes a partir do texto. Anotar, refreezear e repetir antes de fechar a tarefa ou decidir UV2-106.

**Gate G0 — Verdade (G0-A + G0-B)**

> G0 não fecha com o baseline de 8,5%. Ele tem duas metades: integridade do runtime (G0-A) e metodologia/baseline (G0-B). Ambas precisam de `PASS`; uma assinatura de revisor não substitui a outra.

**G0-A — Integridade do runtime**

```powershell
cargo xtask ci
uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-deterministic --fail-on-ai-labels
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --require-real
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode deep --require-real
uv-cli eval explain --set E:\avaliacao-uv --split validation --limit 20
```

`PASS` se: 0 artefatos determinísticos/compactos; Fast e Deep usam o mesmo `SearchRuntime` do app; Deep usa BGE real; perfil Full registra provider/dtype/mode por espaço; paridade app×eval com ONNX real/CUDA (não só fixture determinística); `eval explain` anexado.

**G0-B — Metodologia e baseline**

```powershell
uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-ai-labels
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --require-real
uv-cli eval compare --baseline baseline-g0a.json --candidate baseline-g0b.json --paired --bootstrap 10000
```

`PASS` se: métricas com nomes e denominadores corretos (UV2-95); candidate recall medido por estágio (UV2-96); qrels humanos com adjudicação e `judged@10` (UV2-97); splits dev/validation/test/lockbox sem vazamento (UV2-98); baseline registra perfil, commit, hashes e geração do índice; gate dourado de 100 consultas continua verde como teste estrutural. O test lacrado **não** é aberto neste gate.

`PASS` global de G0 somente com G0-A e G0-B verdes. O número de 8,5% permanece como smoke test e não é usado para aprovar nem reprovar qualidade.

### WS-1 — Qualidade de recuperação (G1/G2)

**Objetivo:** cobertura, PT-BR, fusão, agregação e ranqueamento aprendido.

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-10 | Matriz de providers | fp16 GPU / int8 CPU; assertiva por papel | `eval audit` mostra CUDA/DirectML/CoreML onde esperado | `evidence/UV2-10.md` |
| UV2-11 | Instalar fp16 texto+visão | downloads/manifest atualizados | ingest 1k sem cair para CPU; provider registrado | `evidence/UV2-11.md` |
| UV2-12 | Desativar canal de áudio | flag `search.audio=false`; peso 0 | ablation: sem regressão e com ganho no ruído | `evidence/UV2-12.md` |
| UV2-13 | Renomear modelo para SigLIP 2 | IDs, docs e migração | `rg EmbeddingGemma2` = 0 em código/docs de produto | `evidence/UV2-13.md` |
| UV2-14 | Caption PT-BR | tradutor pequeno ou captioner multilíngue; `caption_pt` indexado | 95% das fotos com caption PT ou EN+PT | `evidence/UV2-14.md` |
| UV2-15 | Cobertura por elegibilidade e qualidade | caption/tag em fotos; descrição global + cenas em vídeos; OCR em keyframes com timestamp; ASR com VAD; motivos de `skipped` | `eval audit` ≥ 95% dos **elegíveis** por estágio; relatório separa não executado/falha/sem conteúdo/sucesso; 0 `legacy_unverified` no ranking | `evidence/UV2-15.md` |
| UV2-16 | FTS PT-BR v2 | stemming Snowball em coluna `stem`; pesos BM25; sinônimos | queries de teste ("correndo", "pôr do sol") acertam | `evidence/UV2-16.md` |
| UV2-17 | Query understanding | sinônimos, plural, acento, typo, compostos, datas, negação | suíte de 200 consultas PT-BR com taxa de parse ≥ 95% | `evidence/UV2-17.md` |
| UV2-18 | Agregação por asset e momentos | max/mean por asset com normalização de duração + momentos com timestamp; dedup de keyframes | top-10 não dominado por um vídeo; momentos relevantes preservados e navegáveis | `evidence/UV2-18.md` |
| UV2-19 | Diversidade | MMR no top-k com intenção explícita | nDCG não cai; duplicatas caem ≥ 50%; múltiplos momentos do mesmo vídeo continuam acessíveis | `evidence/UV2-19.md` |
| UV2-20 | Pesos por classe | RRF por pessoa/objeto/cena/texto/data | ganho em validation, confirmação em test lacrado | `evidence/UV2-20.md` |
| UV2-21 | LTR | baseline linear antes de GBDT/LambdaMART; ~30 features; dataset suficiente e sem vazamento | ganho ≥ 5% nDCG@10 sobre RRF **com IC 95%**; sem ganho = descarte documentado | `evidence/UV2-21.md` |
| UV2-22 | BGE rerank (integração) | top-50 com evidência textual e BGE real no runtime | Deep executa fim a fim com BGE real e baseline registrado; ganho é medido em UV2-90/92, não pré-requisito de integração | `evidence/UV2-22.md` |
| UV2-23 | Feedback/active learning | labels de uso, negativos difíceis, retreino | ciclo mensal com relatório de ganho | `evidence/UV2-23.md` |
| UV2-24 | Adapter PT-BR (opcional) | projeção treinada em (imagem, caption) | ganho medido; rollback trivial | `evidence/UV2-24.md` |
| UV2-25 | Quality pack SO400M (opcional) | modelo + gate | ganho ≥ 5% nDCG para entrar | `evidence/UV2-25.md` |
| UV2-26 | Busca por região (F6.18) | recorte → embedding → kNN | consulta de região com IoU de resultado reportada | `evidence/UV2-26.md` |
| UV2-27 | Refino adulto (F6.19) | score local opt-in, sem censura | avaliação humana antes de default | `evidence/UV2-27.md` |
| UV2-28 | Privacidade do feedback (F6.20) | doc + export/delete | `docs/privacidade-feedback.md` publicado | `evidence/UV2-28.md` |

**Gate G1 — Fundação de qualidade**

```powershell
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --gate recall_at_10=0.55,ndcg_at_10=0.45
uv-cli eval compare --baseline baseline-g0b.json --candidate baseline-g1.json --paired --bootstrap 10000
uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-ai-labels
```

`PASS` se: metas G1 da §3.1; cobertura ≥ 95% dos elegíveis por estágio; `judged@10` ≥ 0,80; `candidate recall@100` ≥ 0,80; 0 determinísticos; nenhuma classe piora > 2 pp com IC; consultas negativas reportadas com abstenção (UV2-99); `eval explain` de 10 consultas anexado. O test lacrado não é usado para calibrar.

**Gate G2 — Qualidade alvo**

```powershell
uv-cli eval run --set E:\avaliacao-uv --split test --profile full --mode fast --gate recall_at_10=0.75,ndcg_at_10=0.65
uv-cli eval run --set E:\avaliacao-uv --split test --profile full --mode deep --gate ndcg_at_10=0.68
uv-cli ann check --space visual --recall 0.98
uv-cli eval compare --baseline baseline-g1.json --candidate baseline-g2.json --paired --bootstrap 10000
```

`PASS` se: metas da §3.1 no test lacrado (aberto uma vez); `candidate recall@100` ≥ 0,90; ANN recall ≥ 0,98 **depois** de UV2-100..104; p95 da §3.2 com filtros e ingestão concorrente; nenhuma classe piora > 1 pp; `judged@10` ≥ 0,85; abstenção calibrada; run manifest único por execução.

### WS-2 — Caminho exato, ANN, cache e latência (G2)

#### WS-2A — Corrigir o caminho exato (pré-ANN)

> Ordem obrigatória: UV2-100 → UV2-101 → UV2-102 → UV2-103 → UV2-104. ANN só entra depois que o caminho exato estiver correto e medido.

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-100 | Fast path para filtro vazio | orquestrador não envia `Some(filter)` quando o filtro é vazio; matriz residente volta ao caminho normal | teste prova que busca sem filtro usa `matrix_for_query`; p95 exato medido antes/depois | `evidence/UV2-100.md` |
| UV2-101 | Remover teto de 100k e perda de pós-filtro | conjunto filtrado sem cap silencioso; FTS/estruturado não aplica filtro depois de `order/limit` | fixtures com >100k e filtros de 0,1%/1%/10% não perdem resultado | `evidence/UV2-101.md` |
| UV2-102 | Planner cache + telemetria assíncrona | mapas de pessoas/locais/tags carregados uma vez por geração; telemetria fora do caminho crítico | sem leitura de todos os mapas por consulta; p95 sem escrita síncrona | `evidence/UV2-102.md` |
| UV2-103 | Benchmarks reais + run manifest | mídia real (12–48 MP, HEIC, vídeos), filtros 0,1/1/10%, cold/warm, ingestão concorrente, p50/p95/p99, RAM/VRAM por vetor | relatório com run manifest; Fast/Deep/perfis em arquivos distintos | `evidence/UV2-103.md` |
| UV2-104 | Gerações de índice e reindex atômico | base imutável + delta; publicação por geração; schemas 9/10 sob um único owner; tombstones; reindex vetorial retomável; backup/restore antes da migração | reindex interrompido não corrompe; busca lê geração anterior até swap; restore de 10k íntegro | `evidence/UV2-104.md` |

> **Limite de medição:** `bench scale` é um harness sintético controlado para orçamento de engenharia e complementa UV2-103; não substitui mídia real, HEIC, qualidade semântica nem o orçamento de G2. UV2-103 só fecha com a matriz real Fast/Deep/perfis e biblioteca real na escala declarada.

#### WS-2B — ANN, cache e latência

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-30 | Benchmark de escala 50k/100k/500k | suíte sintética controlada + JSON; complementa a mídia real de UV2-103 | p50/p95/p99, RAM, VRAM e número de **vetores** por espaço | `evidence/UV2-30.md` |
| UV2-31 | `AnnIndex` trait | exact + HNSW (usearch) | mesma API, fallback exato | `evidence/UV2-31.md` |
| UV2-32 | HNSW persistente | `<library>/ann/`, M=32, efC=200, efS=64 | rebuild e reopen sem perda | `evidence/UV2-32.md` |
| UV2-33 | Upsert/delete/tombstone | ingestão incremental | 10k inserts/deletes sem corromper | `evidence/UV2-33.md` |
| UV2-34 | Recall gate | ANN vs exato | ≥ 0,98 no top-10 | `evidence/UV2-34.md` |
| UV2-35 | Cache de consulta | LRU por consulta + plano, chaveada por geração do índice e filtros; invalidação explícita | relatório separa hits/misses; nenhum resultado velho após reindex; p95 medido com cache off/on | `evidence/UV2-35.md` |
| UV2-36 | Conexões de leitura | pool/read-only + writer actor | busca não bloqueia ingestão | `evidence/UV2-36.md` |
| UV2-37 | Canais paralelos | visual/texto/FTS/OCR/fala/face | p95 dentro do orçamento | `evidence/UV2-37.md` |
| UV2-38 | Streaming de resultados | parciais antes do rerank | primeiro card < 50 ms em 100k | `evidence/UV2-38.md` |
| UV2-39 | Hidratação em lote | um `IN (...)` por página, sem N+1; enriquecimento de contexto por asset em lote | benchmark prova queda de consultas por resultado; p95 estável com 100 resultados | `evidence/UV2-39.md` |

**Gate G2 (continuação) — Latência**

```powershell
uv-cli bench search --library <100k> --queries docs/eval/queries-2.0.jsonl --p95-ms 40
uv-cli bench search --library <100k> --filter date:2020..2025 --p95-ms 60
uv-cli bench search --library <500k> --queries docs/eval/queries-2.0.jsonl --p95-ms 120
uv-cli bench search --library <100k> --mode deep --p95-ms 250
uv-cli bench search --library <100k> --queries docs/eval/queries-2.0.jsonl --during-ingest --p95-ms 80
```

`PASS` se: os comandos passam; UV2-100/101/102/103/104 `feito`; ANN recall ≥ 0,98; cache medido separadamente (hits/misses); RAM ≤ 1,5 GB em 100k; sem clone de vetor no render; p95 não depende de cache warm.

### WS-3 — Throughput de ingestão (G3)

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-40 | fp16 + CUDA/DirectML | provider real por modelo | 1k fotos sem CPU para visão/texto | `evidence/UV2-40.md` |
| UV2-41 | Batching SigLIP/Florence | 16–32 imagens; 4–8 captions | throughput ≥ 25 img/s fast | `evidence/UV2-41.md` |
| UV2-42 | Fast lane | probe/thumb/embed primeiro | `AssetReady` cedo; grid usável | `evidence/UV2-42.md` |
| UV2-43 | Heavy lane | caption/tag/OCR/faces/ASR | full ≥ 5 img/s; sem OOM | `evidence/UV2-43.md` |
| UV2-44 | Vídeo 1 passada + NVDEC | decode GPU | keyframes 4s em 1 passada | `evidence/UV2-44.md` |
| UV2-45 | Política de caption | 1/foto; descrição global + cenas em vídeo; OCR em keyframes; timestamps preservados | cobertura ≥ 95% dos elegíveis; custo controlado; momentos navegáveis | `evidence/UV2-45.md` |
| UV2-46 | ASR com VAD | só fala | custo de ASR cai ≥ 50% em vídeos sem fala | `evidence/UV2-46.md` |
| UV2-47 | Sessões residentes | texto + rerank | primeira query < 300 ms após idle | `evidence/UV2-47.md` |
| UV2-48 | Métricas por estágio | `bench ingest --json` | taxa/ETA por estágio | `evidence/UV2-48.md` |
| UV2-49 | Retomada/crash | lease + idempotência | interromper e retomar sem duplicar | `evidence/UV2-49.md` |

**Gate G3 — Throughput**

```powershell
uv-cli bench ingest --root fixtures/photos-1k --min-fast 25 --min-full 5 --max-vram-gb 4.5
uv-cli bench ingest --root fixtures/videos-100 --min-fast 10 --min-full 2
```

`PASS` se: metas da §3.3 com **mídia real** (não só sintética 192×144); Fast e Full medidos separadamente; p95 até `AssetReady`; sem OOM; retomada ok; provider real registrado; `skipped` explicado por elegibilidade/falha.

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
| UV2-105 | Licenças e orçamento de modelos | reconciliar `buffalo_l`/ArcFace (pesos de pesquisa não comercial), nome/hash/origem, tamanho instalado vs comprimido, packs sem duplicar CPU/GPU | manifesto sem licença incorreta; `full ≤ 1,8 GB` demonstrado ou meta revista com ADR; bloqueia distribuição | `evidence/UV2-105.md` |

> **Escopo ADR-006:** para a V2 Windows pessoal, `UV2-52` (assinatura), `UV2-53` (auto-update público) e a parte de redistribuição de `UV2-55` ficam fora do escopo. O manifesto mantém a licença honesta dos pesos; não há distribuição. `UV2-54` (checksum/retomada) continua útil para o pacote online pessoal.

**Gate G4 — Distribuição**

```powershell
powershell -File installer/build-installer.ps1 -Version 2.0.0 -Variant All
powershell -File installer/verify-artifacts.ps1 -DistDir dist
uv-cli db migrate --to 10 --backup --fixture fixtures/db-10k
uv-cli db restore --backup <auto> && uv-cli db check --integrity
```

`PASS` se: artefatos têm hash e tamanhos declarados; instalação limpa, upgrade 1.0.10 → 2.0.0 e rollback passam; migração/restore ok; online default medido; licenças locais corretas no manifesto. Assinatura Authenticode não é exigida para uso pessoal.

### WS-5 — macOS e Apple Silicon (G5)

> **Fora de escopo da V2 Windows pessoal (ADR-006).** CoreML, notarização, Apple Developer ID e M3 Max não bloqueiam a entrega; ficam como trabalho futuro para uma versão pública/multi-plataforma.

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
| UV2-80 | Ratchet de tamanho | limite 2.000 linhas/arquivo | `cargo xtask ci-local` falha em novo excesso | `evidence/UV2-80.md` |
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
cargo xtask ci-local
cargo xtask plan-check
```

`PASS` se: nenhum arquivo novo > 2.000 linhas; todos os `feito` com evidência; gates G0–G4 e G6 com commit/comando/revisor (G5 fora de escopo pelo ADR-006); nenhum P0 aberto.

### WS-8 — Ranqueamento por evidência: fronteira qualidade × custo (G2)

> **Onda:** 2, em série **depois de UV2-22 e de G1** e antes de fechar G2. A posição no documento é no fim só para preservar a numeração; a fila é a da tabela.
> **Origem:** benchmark público de ranking do LinkedIn apresentado na QCon AI (InfoQ, 2026-11-17; resumo iMasters). Insights adotados: o score do ranker deve decidir a ordem (não a fusão); a representação do item e o `k` de candidatos são parâmetros medidos, não defaults; tudo que é caro roda offline.
> **Regra:** executar na ordem da tabela, um commit por tarefa. Nenhuma tarefa muda modelo e ranking no mesmo commit. UV2-92/93 só começam depois de UV2-95..99 (métricas, qrels, splits e abstenção).

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-90 | Rerank decisivo | o score do cross-encoder passa a **ordenar** os candidatos reranqueados; o bônus aditivo `score * 0.25` sai do caminho | `eval compare` deep × fast no validation: nDCG@10 ≥ +3 pp **ou** decisão documentada de não adotar; nenhuma classe piora > 1 pp; teste prova que o score BGE define a ordem; p95 Deep ≤ 250 ms | `evidence/UV2-90.md` |
| UV2-91 | Evidência com orçamento e ordem por relevância | `build_rerank_doc` ordena trechos por sobreposição com a consulta e trunca **por canal** dentro de 512 tokens, em vez de cortar o fim do documento | fixture de vídeo com 32 keyframes: o trecho que casa com a consulta entra no orçamento; nDCG não cai; relatório de tokens por canal anexado | `evidence/UV2-91.md` |
| UV2-92 | Fronteira qualidade × throughput | subcomando `eval frontier` + `docs/benchmarks/rerank-frontier.md`: {top-20, 50, 100} × {texto completo, resumo 150 tokens, embedding única como scorer separado} × itens/s | tabela com nDCG@10 e IC 95% pareado por configuração; regras da §3.5 aplicadas; índice congelado; comando reproduzível | `evidence/UV2-92.md` |
| UV2-93 | Representação compacta do item (condicional a UV2-92) | resumo de 150 tokens **ou** embedding única por asset, escolhido em UV2-92, gerado na ingestão, com hash de proveniência; coluna no schema 10 via owner UV2-104 | ≥ 8× itens/s em modo throughput opt-in com perda dentro da §3.5 (1 pp/2× default; até 2 pp/8× com IC e ADR); reindexação idempotente; descarte com evidência/ADR | `evidence/UV2-93.md` |
| UV2-94 | Batching por comprimento | `score_batch_onnx` ordena por tokens antes do batch e restaura a ordem de saída | scores idênticos (ε ≤ 1e-6) ao batch atual; ≥ 1,5× itens/s; p95 do Deep não piora | `evidence/UV2-94.md` |

> **Embedding única não é drop-in do BGE.** Ela entra como um scorer/modelo diferente, com treino/avaliação próprios; o BGE continua sendo o reranker textual padrão até a fronteira provar o contrário.

**Gate G2 (continuação) — Ranqueamento por evidência**

```powershell
uv-cli eval compare --baseline baseline-g2-fast.json --candidate baseline-g2-deep.json --paired --bootstrap 10000
uv-cli eval frontier --set E:\avaliacao-uv --split validation --k 20,50,100 --report docs/benchmarks/rerank-frontier.md
uv-cli bench search --library <100k> --mode deep --p95-ms 250
```

`PASS` se: UV2-90 e UV2-91 `feito`; UV2-92 com relatório anexado e default escolhido dentro da §3.5; UV2-93 `feito` ou descartada com medição/ADR; `candidate recall@100` ≥ 0,90; nenhuma configuração default custa > 1 pp de nDCG@10 por < 2× de throughput; modo opt-in ≥ 8× só com 2 pp, IC 95% e ADR.

### WS-9 — Deep visual/temporal (pós-G2, condicional)

> **Onda:** 3, somente se as ablações (UV2-107), com classes de consulta anotadas, mostrarem que visual pura, região ou vídeo longo é o gargalo. Não é pré-requisito de G2.

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-106 | Deep visual/temporal | embeddings locais por região/keyframe, agregação por cena e rerank visual apenas nas consultas em que agrega | ganho ≥ 1 pp na classe visual pura com IC 95% e custo dentro da §3.5; fallback para Fast | `evidence/UV2-106.md` |

---

## 7. Cronograma em ondas

| Onda | Semanas | Entregas | Gate |
|---|---:|---|---|
| **0 — Baseline defensável** | 1–4 | WS-0 (G0-A runtime + G0-B métricas/qrels/splits), UV2-95..99/107/108 | G0 |
| **0.5 — Caminho exato** | 3–5 | UV2-100..104: fast path, filtros, hidratação, telemetria, bench real e gerações de índice | pré-G1 |
| **1 — Fundação de qualidade** | 5–9 | WS-1 (cobertura Full por elegibilidade, PT-BR/FTS, query, agregação), WS-3 (fp16/fast lane), ablations com índice congelado | G1 |
| **2 — Ranking e velocidade** | 9–15 | WS-8 (90→91→92→93→94), ANN produção após UV2-100..104, cache e bench 100k/500k | G2 |
| **3 — Plataforma e distribuição** | 8–20 (trilha paralela) | WS-4 (instalador, licenças, backup), WS-5 (macOS), WS-6 (espaço), WS-7 contínuo | G4/G5/G6 |
| **4 — Deep e polimento** | 15–24 | UV2-106 (visual/temporal condicional), quality pack SO400M, feedback contínuo, 500k, VLM só no M3 Max | G2/G5 finais + G7 |

**Regra:** nenhuma onda começa sem o gate anterior `PASS` e assinado. A onda 3 roda em trilha paralela e **não bloqueia** a busca; instalador/macOS/espaço não podem atrasar G0–G2. A onda 4 é condicional a uma classe de erro identificada — não é corrida por modelo maior.

> **Prazo:** 24 semanas é ambicioso para uma equipe pequena e otimista para uma pessoa acumulando busca, ingestão, migração, macOS e distribuição. O cronograma é condicional à disponibilidade de rotulagem humana e revisor; o plano não promete 24 semanas se G0-B ou a cobertura atrasarem.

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
| D43 | G0 dividido em **G0-A (integridade do runtime)** e **G0-B (metodologia e baseline)** | o runtime real já executa, mas 11 consultas/M0 não sustentam qualidade; uma assinatura não pode fechar as duas coisas |
| D44 | Métricas convencionais e qrels humanos obrigatórios em G1/G2; `ai_prelabel` é auxiliar | `Recall@10` truncado, MRR@100 disfarçado de MRR e rótulo de IA não são evidência de qualidade |
| D45 | Candidate recall medido por estágio (união, pré-fusão, rerank, pós-MMR, final) | medir em `out.moments` confunde ranking com retrieval e esconde o gargalo real |
| D46 | Corrigir o caminho exato antes de ANN | filtro vazio desviava da matriz residente; cap de 100k e pós-filtro perdiam resultados |
| D47 | Gerações de índice + backup/restore antes da migração de gerações/tombstones | reindexação e ANN não podem deixar a biblioteca meio-indexada nem impedir rollback |
| D48 | Licença de pesos InsightFace não é MIT; reconciliar antes de distribuir | `buffalo_l` é pesquisa não comercial e o nome `ArcFace R100` não bate com o pacote oficial |
| D49 | Deep visual/temporal é condicional e separado do BGE textual | consulta puramente visual não é resolvida por cross-encoder de texto; só entra com classe de erro medida |
| D50 | Negativas exigem abstenção calibrada | top-k que sempre retorna resultado torna a meta de ≤5% de FPR inexequível |
| D51 | Regra de não inferioridade no limite superior do IC | média de perda de 0,8 pp com IC até 4 pp não prova perda máxima de 1 pp |
| D52 | Busca e distribuição em trilhas separadas | instalador/macOS/espaço não podem bloquear a evolução da qualidade e performance |
| D53 | V2 final é Windows pessoal, sem distribuição: G4 sem assinatura/licenças de redistribuição e G5 macOS fora de escopo (ADR-006) | o proprietário usa o sistema localmente; certificados, notarização e permissão comercial não são pré-requisitos dessa entrega |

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
| Teste reutilizado virar treino (overfit de gate) | alta | alto | dev/validation/test/lockbox; test aberto uma vez (UV2-98) |
| Métrica com nome errado contaminar decisão | alta | alto | UV2-95 separa Recall convencional, normalizado, Success e MRR@10/100 |
| Qrels de IA passarem como humanos | média | alto | UV2-97 marca origem e rejeita gate só com pré-rótulo |
| Caminho exato lento ser confundido com necessidade de ANN | alta | médio | UV2-100..103 medem antes/depois; ANN só após o bench corrigido |
| Reindexação/ANN deixar biblioteca inconsistente | média | crítico | UV2-104 com gerações, backup, integrity e restore |
| Licença de pesos bloquear distribuição | média | alto | UV2-105 antes de G4; decisão explícita ou substituição do modelo |
| Escopo de plataforma atrasar a busca | alta | médio | trilha paralela não bloqueante (D52) |

---

## 11. Anti-drift: como garantir que o plano será seguido

### 11.1 `cargo xtask plan-check`

Valida hoje:

- IDs únicos e referências a tarefas existentes no plano.
- Status `feito` com evidência existente e não vazia.
- Gate `PASS` com commit, comando, data e evidência.
- Nenhum item do plano antigo sem destino na §9.

**Limitação conhecida:** o `plan-check` atual valida estrutura documental, não dependências, dono, ADR, coerência HEAD × evidência nem artefatos únicos. UV2-108 fecha essa lacuna; até lá, a revisão humana é obrigatória para esses pontos.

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
- O release **pessoal Windows 2.0.0** exige G0–G4 e G6–G7 `PASS`; G5 (macOS) está fora de escopo pelo ADR-006.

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

1. Corrigir as definições de métricas e recalcular o baseline (UV2-95); não comparar 8,5% com 0,75.
2. Instrumentar candidate recall por estágio no `SearchRuntime` (UV2-96) e usar índice congelado.
3. Definir qrels humanos, adjudicação, `unjudged` e splits dev/validation/test/lockbox (UV2-97/98).
4. Adicionar negativas com abstenção e risk–coverage (UV2-99).
5. Rodar Full/Deep reais com `--require-real`, provider e perfil registrados; anexar `eval explain` (G0-A).
6. Corrigir o fast path do filtro vazio, o cap de 100k e o pós-filtro (UV2-100/101).
7. Colocar planner cache e telemetria fora do caminho crítico (UV2-102).
8. Medir o caminho exato com mídia real, filtros, cold/warm e ingestão concorrente (UV2-103).
9. Implementar gerações de índice + backup/restore antes da migração de gerações/tombstones (UV2-104).
10. Só então fechar G0 (A+B) e iniciar cobertura/G1. **Não iniciar ANN nem WS-8 neste ciclo.**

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
- Não fechar G0 com 11 consultas, perfil M0 ou rótulo de IA.
- Não comparar 8,5% com a meta de 0,75 enquanto as definições não forem unificadas.
- Não medir candidate recall em `out.moments`; medir por estágio, antes de fusão/rerank/MMR.
- Não iniciar ANN antes de corrigir o fast path exato, o cap de 100k e o pós-filtro.
- Não usar pré-rótulo de IA como qrels de gate.
- Não tratar embedding única como substituto drop-in do BGE.
- Não distribuir `buffalo_l` sem resolver a licença dos pesos.
- Não editar `0009` nem criar migração paralela fora do owner UV2-104; `0010` é a evolução checksum-locked do mesmo schema.
- Não fechar gate sem evidência, revisor e run manifest.
- Não aceitar "ficou melhor" sem `eval compare` com IC.

---

## 14. Resultado esperado

| Prazo | Estado |
|---|---|
| 2–4 semanas | Métricas corretas, qrels humanos, splits e candidate recall por estágio; G0-A/G0-B fechados; 8,5% tratado como smoke |
| 4–6 semanas | Caminho exato corrigido e medido com mídia real; ANN ainda não é default |
| 6–10 semanas | Cobertura Full por elegibilidade, PT-BR/FTS e query understanding; G1 |
| 10–16 semanas | ANN após bench exato, rerank decisivo, fronteira de representação e cache; G2 |
| 16–24 semanas | macOS/distribuição em trilha paralela; Deep visual/temporal e quality pack só se a classe de erro justificar |

**Frase de controle:** o UltraVision não precisa de um modelo maior; precisa primeiro de uma avaliação que consiga reprová-lo, depois de um caminho exato correto e de cobertura real. ANN, LTR e modelos maiores vêm na sequência — se os dados mostrarem necessidade.

---

## Apêndice A — Comandos de gate (resumo)

```powershell
cargo xtask ci
cargo xtask ci-local
cargo xtask ci-local
cargo xtask plan-check

uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-deterministic --fail-on-ai-labels
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --require-real
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode deep --require-real
uv-cli eval ablate --set E:\avaliacao-uv --library E:\avaliacao-uv\.eval\dev --split dev --profile full --require-real --out docs/plano/progresso/2.0/artifacts/UV2-107-ablation-dev-full.json
uv-cli eval metrics --set E:\avaliacao-uv --split validation --recall-at 10,100 --mrr-at 10,100
uv-cli eval compare --baseline baseline-g0b.json --candidate baseline-g1.json --paired --bootstrap 10000
uv-cli eval frontier --set E:\avaliacao-uv --split validation --k 20,50,100 --report docs/benchmarks/rerank-frontier.md

uv-cli ann check --space visual --recall 0.98
uv-cli bench search --library <100k> --p95-ms 40
uv-cli bench search --library <500k> --p95-ms 120
uv-cli bench ingest --root fixtures/photos-1k --min-fast 25 --min-full 5

uv-cli db backup --library <lib>
uv-cli db migrate --to 10 --backup --report migrate-2.0.json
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
- **Recall@10:** fração dos itens relevantes **julgados** que aparecem no top-10 (denominador não truncado).
- **Recall normalizado pelo ideal@k:** hits@k / `min(relevantes, k)`; era o antigo "Recall@10" e não é comparável à meta de 0,75.
- **Success@10:** pelo menos um relevante no top-10.
- **MRR@k:** recíproco do rank do primeiro relevante, limitado a k; declarar sempre 10 ou 100.
- **candidate recall@k:** relevantes presentes no pool de candidatos, medido por estágio antes de fusão/rerank/MMR.
- **judged@k:** fração do top-k com julgamento; itens sem julgamento são `unjudged`, não zero.
- **Lockbox:** biblioteca/consulta não vista, aberta uma vez por release para medir generalização.
- **Run manifest:** identidade reproduzível de uma execução (set, split, perfil, modo, commit, modelos, config, geração de índice).
- **Pooling:** julgar o top-k de vários sistemas para reduzir viés de rótulos.
- **Proveniência:** modelo/provider/dtype/modo/data por artefato.
- **Fast lane:** probe/thumb/embed que entrega o card cedo.
- **Heavy lane:** caption/tags/OCR/faces/ASR.
- **Quality pack:** modelo opcional maior, habilitado por ganho medido.
- **Gate:** critério objetivo, com comando e evidência, que bloqueia a próxima onda.
## 15. Fila de execução UV2-109–147

> Adendo à fonte de verdade; não reabre gates/histórico. UV2-104 mantém migrations 0009/0010.

**Decisão do proprietário (ADR-007):** o padrão pretendido de ASR da V2 pessoal Windows é Parakeet PT-BR INT8, preservando os pesos anteriores para rollback. A implementação pode anteceder o fechamento comparativo formal; paridade, qualidade e verificação dos pacotes seguem pendentes, assim como todos os critérios e dependências dos gates existentes. Ver [ADR-007](../adr/ADR-007-parakeet-ptbr-int8-windows.md).

| ID | Tarefa | Entrega | Aceite | Evidência |
|---|---|---|---|---|
| UV2-109 | Fila e protocolo documental (sem dependência anterior) | Documentação completa da fila, templates, registro e protocolos | Cartões por ID e dependências, sem evidência/gate fictício | evidence/UV2-109.md |
| UV2-110 | Corpus privado e guia humano (depende de UV2-109) | Guia PT-BR, piloto 30–50 clipes, alvo 500 consultas naturais | Cobrir fotos, ações, OCR, fala, sons, simultaneidade e hard negatives; humano julga | evidence/UV2-110.md |
| UV2-111 | Entrada de qrels temporais (depende de UV2-109) | Validação retrocompatível e fixtures temporais | moments.jsonl opcional isolado; preservar labels.jsonl legado | evidence/UV2-111.md |
| UV2-112 | Métricas temporais (depende de UV2-111) | Success@5 IoU≥0,5, erro do anchor e negativo de minuto | Casos de intervalo correto, fronteira IoU e minuto errado | evidence/UV2-112.md |
| UV2-113 | Baseline e proveniência (depende de UV2-109) | Runs isolados, inventário, run manifest; preservar JSONL | Identificar set/split/perfil/modo/commit/modelos/config/geração | evidence/UV2-113.md |
| UV2-114 | G0 temporal coordenado (depende de UV2-110 e UV2-111 e UV2-112 e UV2-113) | Coordenador/revisor fecham baseline e gate G0 | Sem dados humanos suficientes, permanece bloqueado | evidence/UV2-114.md |
| UV2-115 | Contrato de evidência (depende de UV2-114) | Modalidade/origem/localização/proveniência e relógio áudio-vídeo | Foto por região, documento futuro por página/trecho; schema UV2-104 | evidence/UV2-115.md |
| UV2-116 | ASR atômico (depende de UV2-115) | Linhas/palavras ASR e FTS com rollback | Falha/interrupção preserva estado anterior | evidence/UV2-116.md |
| UV2-117 | Extração comum (depende de UV2-115) | Extração áudio comum, faixa/intervalo e erros reais | Testar faixa ausente, intervalo curto e falha de decoder | evidence/UV2-117.md |
| UV2-118 | ASR em janelas (depende de UV2-115) | Janelas 20s, overlap 1s, merge temporal | Deduplicar borda sem perder repetições reais nem timestamps | evidence/UV2-118.md |
| UV2-119 | Glue ASR (depende de UV2-116 e UV2-117 e UV2-118) | Unir ambos caminhos, preservar antigo em erro/cancelamento/parcial | Injetar falha/cancelamento/saída parcial | evidence/UV2-119.md |
| UV2-120 | Isolamento de modelo ASR (depende de UV2-119) | Vocabulário/auxiliares e paridade onnx-asr | Sem vazamento entre sessões; saída alinhada | evidence/UV2-120.md |
| UV2-121 | Parakeet PT-BR (depende de UV2-119) | Base/TAGARELA, cortes 30s e experimento 20s separado | WER/deleções/verbatim/timestamps/custo; fonte alefiury/parakeet-tdt-v3-ptBR-30s-onnx | evidence/UV2-121.md |
| UV2-122 | VAD (depende de UV2-119) | Silero 5 vs 6.3 vs sem hard cut; FireRedVAD opcional | Medir perda em fala contínua e cortes | evidence/UV2-122.md |
| UV2-123 | Passagens OCR/ASR (depende de UV2-115) | Passagens indexáveis com tempos | Literal/paráfrase perto do fim encontra trecho correto | evidence/UV2-123.md |
| UV2-124 | Embeddings texto (depende de UV2-115 e UV2-123) | Jina Text Nano vs EmbeddingGemma 300M, espaço isolado | Comparação pareada e pooled; fonte jinaai | evidence/UV2-124.md |
| UV2-125 | Gerações índice texto (depende de UV2-123 e UV2-124) | Gerações/seletividade/rollback com UV2-104 | Falha conserva geração anterior; sem migration paralela | evidence/UV2-125.md |
| UV2-126 | Eventos áudio (depende de UV2-115 e UV2-117) | CED Tiny/Small, labels PT e timing, separado de fala | Som sem fala recuperado; sem duplicar ASR; mispeech/ced-small | evidence/UV2-126.md |
| UV2-127 | Keyframes/cenas (depende de UV2-115) | Amostragem adaptativa, eventos curtos, sem cap 32 | Cobertura/custo sem limite silencioso | evidence/UV2-127.md |
| UV2-128 | Parser consulta temporal (depende de UV2-115) | Filtros explícitos e simultaneidade | Enquanto exige sobreposição; pista única fica parcial | evidence/UV2-128.md |
| UV2-129 | Fusão por momento (depende de UV2-125 e UV2-126 e UV2-127 e UV2-128) | Fusion temporal | Sobrepostos juntam; lado único parcial; momentos distintos não juntam | evidence/UV2-129.md |
| UV2-130 | UI evidência/seek (depende de UV2-115 e UV2-129) | Evidência e navegação temporal áudio/vídeo | Seek certo, cancelamento e originais indisponíveis | evidence/UV2-130.md |
| UV2-131 | G1 multimodal (depende de UV2-121 e UV2-122 e UV2-125 e UV2-126 e UV2-127 e UV2-128 e UV2-129 e UV2-130) | Integração/cobertura/aceite coordenados | Evidência e revisão; um workload RTX | evidence/UV2-131.md |
| UV2-132 | Rerank temporal (depende de UV2-131) | BGE por momento, Jina Reranker v3.5 só mesmos candidatos | Conjunto congelado e custo/ganho | evidence/UV2-132.md |
| UV2-133 | Modelos multimodais (depende de UV2-131) | Jina Omni Q5_K_M / Meta PE-AV Small / CLAP | Só janelas candidatas; ganho/VRAM; facebook/pe-av-small-16-frame | evidence/UV2-133.md |
| UV2-134 | Visão/OCR difíceis (depende de UV2-131) | SigLIP2 vs NaFlex; PP-OCRv6 Small vs Medium | Views pequenos/rotacionados; qualidade/custo | evidence/UV2-134.md |
| UV2-135 | Captions opcionais (depende de UV2-131) | Florence2 vs Gemma4 E2B | Somente fatos evidenciados; medir erro factual | evidence/UV2-135.md |
| UV2-136 | Latência útil (depende de UV2-131) | Primeiro card/final/seek; warm/cold/miss p50/p95/p99 | Separar fases e estados cache | evidence/UV2-136.md |
| UV2-137 | Harness ANN/ingest (depende de UV2-131) | Overlap real, filtros, gerações, rollback | Recall vs exato e recuperação de publicação | evidence/UV2-137.md |
| UV2-138 | Perfil CUDA (depende de UV2-136) | VRAM, cópia CPU, filas, FP16/INT8, I/O Binding/TensorRT condicional | RTX 3060, GPU exclusiva; TensorRT só com benefício medido | evidence/UV2-138.md |
| UV2-139 | Decode/seek Windows (depende de UV2-136) | D3D11VA/NVDEC/software, libmpv, 4K seek/legendas | egui/wgpu só se gargalo medido | evidence/UV2-139.md |
| UV2-140 | Catálogo/operações (depende de UV2-131) | Pessoas/similares/duplicatas/tags/favoritos/XMP/pastas/removível/undo/originais | Preservar originais; AdaFace se justificado | evidence/UV2-140.md |
| UV2-141 | Aceite misto escala (depende de UV2-132 e UV2-133 e UV2-134 e UV2-135 e UV2-136 e UV2-137 e UV2-138 e UV2-139 e UV2-140) | Windows 50k misto, 100k escala, 500k stress | Clipes curtos, 10–60m, >1h; p95 primeiro útil 100ms, Fast final 150ms, Deep texto 250ms, AV separado | evidence/UV2-141.md |
| UV2-142 | Instalação/upgrade/recovery (depende de UV2-141) | CUDA clean, upgrade 1.0.10, rollback, cópia recuperada | Biblioteca original intacta | evidence/UV2-142.md |
| UV2-143 | Release Windows/gates (depende de UV2-140 e UV2-141 e UV2-142) | Release pessoal Windows e gates/CI/revisores | Sem assinatura/distribuição pública; ADR-006 | evidence/UV2-143.md |
| UV2-144 | Docs texto (depende de UV2-143) | TXT/MD/PDF textual por passagem/deeplink, metadados genéricos | Âncora abre fonte; arbitrário começa por metadata | evidence/UV2-144.md |
| UV2-145 | Docs layout (depende de UV2-144) | Docling.rs vs PaddleOCR-VL; Tantivy condicional | Scan/tabela localizada; só se FTS falhar demonstrado | evidence/UV2-145.md |
| UV2-146 | Apple Silicon Pro (depende de UV2-143) | arm64 volume/watcher/shell/vídeo VideoToolbox | Futuro, sem bloquear Windows; preservar ADR-006 | evidence/UV2-146.md |
| UV2-147 | CoreML/Metal/FluidAudio (depende de UV2-146) | Paridade, unified memory, capability/modelo | Medir qualidade/custo por provider | evidence/UV2-147.md |

Veja docs/plano/progresso/2.0/execucao/README.md e cartões. Release inicial Windows x64/CUDA/RTX 3060 6 GiB; corpus/pesos privados; sem distribuição/assinatura pública; macOS/documentos avançados futuros conforme ADR-006.
