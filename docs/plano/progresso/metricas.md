# Métricas

> Registrar hardware, data, comando e resultado. Sem hardware, o número não vale.

## Hardware de referência (medido)

| Item | Valor |
|---|---|
| OS | Windows 11 Pro |
| CPU | AMD Ryzen 7 5800H (8C/16T, 3,2 GHz) |
| RAM | 31,4 GB |
| GPU | NVIDIA RTX 3060 Laptop 6 GB (driver 617.42) + AMD Radeon iGPU |
| Disco | NVMe WD Blue SN550 1 TB + NVMe ADATA 512 GB |
| Rust | 1.100.0 (x86_64-pc-windows-msvc) |

## Linha de base — F0.18 (2026-11-14)

| Métrica | Alvo | Medido | Contexto | Observação |
|---|---:|---:|---|---|
| Abertura real | — | 392,9 ms | 56 assets | Cópia pausada, headless |
| Abertura 10k | — | 1.812,4 ms | 10k sintéticos | Headless |
| Busca p50 / p95 / p99 (real) | — | 0,9 / 1,2 / 1,3 ms | 56 assets | 30 consultas |
| Busca p50 / p95 / p99 (10k) | p95 ≤ 150 ms | 52,8 / 65,8 / 69,3 ms | 10k sintéticos | 20 consultas |
| Quadro p50 / p99 (spike 50k) | ≤ 33 / ≤ 50 ms | 0,67 / 1,29 ms | 50k | Proxy, não GUI real |
| RAM 10k | ≤ 500 MB | 169,3 MB | 10k sintéticos | RSS do processo headless |
| Scan (CLI) | — | 14,15 img/s | 1.000 fotos | Pipeline SQLite, release |
| Cobertura de tags | — | 100,0% (56/56) | Catálogo real atual | 65 tags distintas |

> **Mudança de catálogo:** o diagnóstico inicial (pré-execução) tinha 675 assets, 84 com tags (12,4%) e 43 tags distintas. A medição de 2026-11-14 encontrou 56 assets. O baseline oficial é o medido; o número antigo fica apenas como histórico em `docs/plano/PLANO.md` §1.
>
> **Limites:** tempos de quadro são do spike de grade, não da GUI real (F1.15); scan é do pipeline CLI, não do app JSON (F4.1).

## Fase 1 — responsividade (release, 2026-11-15)

| Métrica | Orçamento | Medido | Data | Observação |
|---|---:|---:|---|---|
| Abertura 10k | ≤ 2.000 ms | 1.013,2 ms | 2026-11-15 | Release |
| Busca p95 10k | ≤ 150 ms | 27,5 ms | 2026-11-15 | Cache de tokens |
| Quadro p95 (spike 50k) | ≤ 33 ms | 0,48 ms | 2026-11-15 | Proxy, não GUI real |
| Quadro p99 (spike 50k) | ≤ 50 ms | 0,91 ms | 2026-11-15 | Proxy, não GUI real |
| Pior quadro | ≤ 100 ms | — | — | GUI real não medida |
| RAM 10k | ≤ 500 MB | 168,7 MB | 2026-11-15 | RSS headless |
| Clones de vetor no render | 0 | pendente | — | F1.2/F1.3 |

## Fase 2 — SQLite

| Métrica | Orçamento | Medido | Data | Observação |
|---|---:|---:|---|---|
| Abertura 50k | ≤ 2 s | — | — | Não medido (sem biblioteca de 50k nesta máquina) |
| RAM 50k | ≤ 800 MB | — | — | Não medido |
| Escrita de uma mídia | ≤ 5 ms | ~1,0 ms (1 asset) | 2026-11-15 | `save_assets`; save completo de 50 ≈ 33 ms |
| Busca p95 | ≤ 150 ms | — | — | Coberta por testes de busca; 50k não medido |
| Divergência do modo sombra | 0 | n/a | — | F2.11 cancelada por D23 |
| `integrity_check` após crash | ok | ok | 2026-11-15 | Testes de crash/corrupção/restauração |

## Fase 3 — qualidade

| Métrica | Linha de base | Meta | Medido | Data |
|---|---:|---:|---:|---|
| Recall@10 | — | acima da base | 0,0347 dev / 0,0100 test | F6.14, 2026-11-17; cobertura de rótulos ainda baixa (F6.20) |
| nDCG@10 | — | acima da base | 0,0353 dev / 0,0110 test | F6.14, 2026-11-17; idem |
| Cobertura de tags | 12,4% | ≥ 95% | — | depende da reindexação no catálogo real |
| Consultas fora do vocabulário | — | relevantes | — | tagger aberto implementado (F3.3) |
| Consultas adultas | — | relevantes | — | filtro opt-in (F3.8) |
| Legenda sintética gravada | — | 0 | 0 | Síntese removida em F3.5 |
| Legenda Florence-2 (CPU, 320×240) | — | — | ~4–5 s | 64 tokens greedy |

## Fase 4 — throughput

| Métrica | Linha de base | Meta | Medido | Data |
|---|---:|---:|---:|---|
| Mídias/s | 14,15 img/s (CLI F0) | ≥ 2× base | 2,03 img/s (1.000 fotos, 493,6 s) | 2026-11-16 | Pipeline novo inclui tag; provider default; meta não demonstrada (F4.9) |
| Pausa/retomada | — | sem refazer | ok | Testes F4.7 (lease/cancel/idempotência) |
| Arquivo novo | — | só ele | ok | Testes F4.5 (watcher por caminho) |
| Keyframes de vídeo | N seeks | 1 passada | 107 ms vs 416 ms (~3,9×) | F4.3, clipe 4 s 64×64 |
| Pico de VRAM | — | sem OOM | estimativa 5 GiB / 1,15× | F4.8; medição real do driver pendente |

## Fase 6 — avaliação e calibração (2026-11-17)

Conjunto real `E:\avaliacao-uv`: 200 mídias (157 fotos, 43 vídeos), 52 consultas (41 dev / 11 test;
50 positivas + 2 negativas), 757 rótulos humanos, `frozen.json` `1368a3f4…f875`.
Hardware: referência (Ryzen 7 5800H, RTX 3060 Laptop 6 GB, Windows 11, Rust 1.100.0).
Comando: `uv-cli eval calibrate --set E:\avaliacao-uv --split <dev|test> --out ...` (modo `fast`).

| Split | Config | Recall@10 | MRR | nDCG@10 | p50 ms | Observação |
|---|---|---:|---:|---:|---:|---|
| dev (41) | baseline | 0,0347 | 0,0957 | 0,0353 | 14,94 | top 10 dominado por vídeos |
| dev (41) | `w.visual=0.6` (melhor) | 0,0372 | 0,0990 | 0,0374 | 13,94 | candidato, não default |
| test (11) | baseline | 0,0100 | 0,0333 | 0,0110 | 17,06 | confirmação |
| test (11) | `w.visual=0.6` (melhor) | 0,0300 | 0,0583 | 0,0249 | 16,81 | confirma o mesmo candidato |

> **Limite:** os rótulos cobrem apenas os pares sugeridos pelo `eval build` (não todo o top 10), e
> mídias não rotuladas contam como irrelevantes no cálculo. Além disso, frames de vídeo dominam os
> primeiros lugares sem deduplicação por asset. Os números são uma linha de base honesta do
> conjunto atual, **não** uma justificativa para alterar `RrfConfig`/`SearchDiversityConfig`.
> Próximo passo: F6.20 (feedback de busca real) e investigação do flooding de vídeo antes de nova
> calibração; só então promover `w.visual=0.6` se o ganho se mantiver.

> **Decisão (2026-11-17):** F6.14 encerrado como medição real; defaults mantidos. F6.20/F6.22 são
> melhorias futuras e não bloqueiam o instalador. A próxima calibração usa bootstrap de IA +
> feedback em uso; não repetir a revisão manual em massa. O F6.22.1 já remove cópias exatas do
> `eval build`, então a próxima medição deve ser refeita.

## UltraVision 2.0 — ablações por estágio (2026-11-25)

Hardware: Dell G15 (Ryzen 7 5800H, 32 GB, RTX 3060 Laptop 6 GB), Windows 11, CUDA.
Conjunto: `E:\avaliacao-uv`, split `dev`, 41 consultas, perfil Full, qrels humanos.
Comando: `cargo run --release -p uv-cli -- eval ablate --set E:\avaliacao-uv --library E:\avaliacao-uv\.eval\dev --split dev --profile full --require-real --out ...`.

| Variante | Recall@10 | nDCG@10 | MRR@10 | Success@10 | judged@10 | candidate recall@100 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lexical_fast` | 0,4014 | 0,5017 | 0,6621 | 0,9750 | 0,4906 | 0,8155 | 7,91 | 18,02 |
| `visual_fast` | 0,0940 | 0,1181 | 0,2434 | 0,6750 | 0,1275 | 0,8024 | 95,37 | 116,47 |
| `hybrid_exact_fast` | 0,3649 | 0,4515 | 0,5996 | 0,9500 | 0,4375 | 0,9007 | 115,89 | 134,33 |
| `default_fast` | 0,3760 | 0,4611 | 0,5831 | 0,9750 | 0,4550 | 0,8796 | 138,95 | 165,49 |
| `default_no_personalization_fast` | 0,1530 | 0,1798 | 0,3093 | 0,8750 | 0,1950 | 0,8527 | 141,66 | 175,69 |
| `default_no_aggregation_fast` | 0,3760 | 0,4611 | 0,5831 | 0,9750 | 0,4550 | 0,9275 | 139,02 | 156,10 |
| `hybrid_exact_deep` | 0,3840 | 0,5081 | 0,7154 | 0,9750 | 0,4725 | 0,9024 | 4787,44 | 9131,94 |
| `default_deep` | 0,4143 | 0,5301 | 0,7042 | 1,0000 | 0,5075 | 0,8719 | 9170,23 | 9779,03 |

O snapshot tem geração 1, 880 vetores e fingerprint
`1c1b163abc1166281e5cfdf3896d420a553e5b56176a3f692919bf732c70e3fb`, idêntico antes/depois.
`default_deep` reproduziu 41/41 top-10 do baseline Deep. O DB de origem permaneceu em schema 8 e
com o mesmo SHA-256; somente o snapshot temporário recebeu o schema 9.

Leituras: lexical isolado supera o default Fast em 4,06 pp de nDCG; personalização off derruba
28,13 pp; Deep default ganha 6,90 pp sobre Fast; agregação temporal off preserva o top-10 e eleva
candidate recall@100 em 4,79 pp. Os tempos são sequenciais/warm, não orçamento de G2. As consultas
não têm classe anotada (`unclassified`), portanto UV2-107 segue `PARCIAL` e não decide UV2-106.

## UltraVision 2.0 — escala sintética e mídia real (2026-11-26)

Hardware: Dell G15 5515 (Ryzen 7 5800H, 32 GB, RTX 3060 Laptop 6 GB, driver 621.40), Windows 11
10.0.26300, Rust 1.100.0. Execução no HEAD `0662aa4`, árvore limpa. Números sintéticos **não** são
mídia real nem qualidade semântica.

### `bench scale` — caminho exato

Comandos:
`.\target\release\uv-cli.exe bench scale --assets <50k|100k|500k> --dim 256 --queries 20 --repeat 5 --warmup 2 --seed 42 --concurrent-assets 1000 --out ...`

| Escala | Vetores | warm p50 | warm p95 | warm p99 | cold first | 10% p95 | concorrente 100% p95 | RAM/vetor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50k | 50.000 | 22,03 ms | 24,76 ms | 26,71 ms | 162,71 ms | 33,66 ms | 220,35 ms | 508 B |
| 100k | 100.000 | 46,80 ms | 65,72 ms | 67,61 ms | 390,12 ms | 57,83 ms | 377,90 ms | 103 B |
| 500k | 500.000 | 232,73 ms | 293,48 ms | 311,18 ms | 1.755,05 ms | 269,36 ms | 1.796,39 ms | 26 B |

Leitura: o caminho exato sem filtro já excede o orçamento de G2 em 100k (65,72 > 40 ms) e em 500k
(293,48 > 120 ms). A escrita concorrente invalida/recarrega a matriz e leva o p95 sem filtro a
377,90 ms em 100k e 1.796,39 ms em 500k; os cenários filtrados usam scan SQL e não pagam a recarga.
VRAM é 0 B porque o harness não carrega modelo CUDA. Artefatos e escopo completo em
[`2.0/evidence/UV2-30.md`](2.0/evidence/UV2-30.md).

### `bench search --during-ingest` — mídia real

Fixture: 50 fotos reais de 12,17–16,78 MP; biblioteca em geração 2 após reindex vetorial Full strict
(50 vetores visuais + 50 de texto). 100 consultas, 10 passes, 2 warmups, Fast, `--require-real`.

| Métrica | Resultado |
|---|---:|
| cold first (com carga de modelos) | 2.899,69 ms |
| cold pass p50 / p95 / p99 | 64,73 / 71,80 / 80,33 ms |
| warm p50 / p95 / p99 (800 amostras) | 77,95 / 100,67 / 109,10 ms |
| ingestão concorrente | 32 fotos, 32 assets, 32 embeddings, 64 derivativos, 192 jobs, 0 falhas |
| overlap na janela warm | true (deltas de assets/vetores/derivativos/jobs) |
| origem | DB+WAL bytes/mtime/SHA-256 inalterados |
| snapshot | temporário, removido |

Isto mede 50 fotos, não 100k/500k; não há HEIC, 12–48 MP completo, Deep ou matriz por perfil.
Artefatos e critérios em [`2.0/evidence/UV2-103.md`](2.0/evidence/UV2-103.md).

### Reindex vetorial real

Cópia da fixture com 50 fotos: `index reindex --vectors-only --profile full --require-real`
publicou a geração 2 com 100 vetores (50 visuais + 50 texto), 150 embeddings computados, 0 falhas e
0 jobs pendentes em 31,1 s. A geração 1 aposentada permaneceu intacta; 14 tabelas não vetoriais
ficaram inalteradas (assets sem `updated_at`, tags, pessoas, faces, cenas, OCR/FTS, transcrição/FTS,
derivativos, duplicatas, stage status não-embedding e FTS de assets). O pack instalado não tem modelo
de embedding de áudio, então os 10 vídeos ficaram fora desse reindex. Detalhes em
[`2.0/evidence/UV2-104.md`](2.0/evidence/UV2-104.md).

### ANN — recall contra o caminho exato

| Corpus | Dimensão | Recall@10 | Config |
|---|---:|---:|---|
| 10k sintéticos clustered (128 centros + ruído 0,25) | 64 | **1,0000** | M=32, efC=200, efS=64 |
| 500 sintéticos × 2 spaces, caminho integrado | 64 | ≥ 0,98 (1,0) | mesmos `vec_rowid` do exato; filtro por `AssetKind` |
| 10k uniformemente aleatórios (adversarial) | 64 | 0,93 | efS=64 |

Mídia real 768d, filtros finos e fan-out de vídeo ainda não medidos. Evidência em
[`2.0/evidence/UV2-34.md`](2.0/evidence/UV2-34.md).

### Cache de consulta e primeiro parcial — 200 assets

Biblioteca `E:\avaliacao-uv\.eval\test`, 100 consultas × 10 passes, 3 warmups, Fast, pesos reais (CUDA).

| Configuração | warm p50 | warm p95 | warm p99 | hits | misses | evictions |
|---|---:|---:|---:|---:|---:|---:|
| cache off | 72,11 ms | 84,33 ms | 88,01 ms | 0 | 0 | 0 |
| cache on (128) | **0,75 ms** | **1,33 ms** | 11,69 ms | 1000 | 100 | 0 |

Primeiro parcial: cache off p50/p95 71,00/83,00 ms; cache on p50/p95 0,00/1,00 ms. Hidratação no
caminho sem cache: parcial 40 assets em média (máx. 40), total 62 (máx. 78). O orçamento de 50 ms em
100k não está provado; em 200 assets o embedding da consulta domina. Artefatos em
[`2.0/evidence/UV2-35.md`](2.0/evidence/UV2-35.md) e [`2.0/evidence/UV2-38.md`](2.0/evidence/UV2-38.md).

### ANN real — 200 assets, 768d

`uv-cli ann build` + `ann check` em `E:\avaliacao-uv\.eval\test` (357 vetores visuais, 43 de texto,
geração 1). Consultas = vetores reais amostrados de forma determinística.

| Espaço | Modelo | dim | k | Consultas | served/fallbacks | Estrito | k-th distance |
|---|---|---:|---:|---:|---|---:|---:|
| visual | `embed.embeddinggemma2.vision@1.0@fp16` | 768 | 10 | 100 | 100/0 | 0,5460 | **1,0000** |
| text | `embed.embeddinggemma2.text@1.0@fp16` | 768 | 5 | 20 | 20/0 | **1,0000** | **1,0000** |

O estrito visual é baixo porque a biblioteca tem rajadas de imagens quase idênticas (4–5 vetores
com o mesmo score f16); o top-10 exato escolhe um subconjunto arbitrário dos empates. A ANN não
devolve k-ésimo pior que o exato (ε=0,001) em 100% das consultas. Evidência e artefato em
[`2.0/evidence/UV2-34.md`](2.0/evidence/UV2-34.md).

### Busca durante ingestão com `ReadPool`

50 fotos reais, 100 consultas, 10 passes, 2 warmups, Fast, `--require-real`, 32 fotos ingeridas na
janela medida (mesmo harness de UV2-103).

| Métrica | Antes do pool (UV2-103) | Com pool (`3fe9b9b`) |
|---|---:|---:|
| warm p50 | 77,95 ms | 70,16 ms |
| warm p95 | 100,67 ms | **91,97 ms** |
| warm p99 | 109,10 ms | 104,04 ms |
| overlap na janela | true | true |
| hidratação parcial / total | — | 10 / 63,9 assets |
| primeiro parcial p50 / p95 | — | 69 / 90 ms |

Comparação entre rodadas, não A/B no mesmo commit; a prova determinística é o teste de busca
durante 130 inserts com `checkouts > 0`. Evidência em
[`2.0/evidence/UV2-36.md`](2.0/evidence/UV2-36.md).

### ANN no caminho de busca e canais paralelos — 200 assets

Mesma biblioteca, 100 consultas × 10, 3 warmups, Fast, pesos reais.

| Configuração | warm p50 | warm p95 | ANN |
|---|---:|---:|---|
| exato, canais paralelos (4) | 76,93 ms | 90,91 ms | — |
| `--ann` | **70,31 ms** | **84,75 ms** | 1400/1400 servidas, 0 fallbacks |
| exato, canais sequenciais (1) | 77,13 ms | 92,78 ms | — |

O paralelismo 4×1 ficou dentro do ruído (±3%) em 200 assets; o ganho real dos canais precisa de
100k. Evidências em [`2.0/evidence/UV2-34.md`](2.0/evidence/UV2-34.md) e
[`2.0/evidence/UV2-37.md`](2.0/evidence/UV2-37.md).

### Decomposição do primeiro card e statements de hidratação — 200 assets

Médias por busca, 700 amostras, Fast, pesos reais.

| Página | embed | retrieval | hydrate | aggregate | rerank | statements de hidratação | warm p50 / p95 | 1º parcial p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 61,8 ms | 6,6 ms | 0,9 ms | 0,0 ms | 0,0 ms | 13 (parcial 9) | 71,86 / 85,73 ms | 85 ms |
| 100 | 68,5 ms | 8,4 ms | 1,1 ms | 0,3 ms | 0,0 ms | 9 (parcial 9) | 82,31 / 95,28 ms | 94 ms |

O embedding da consulta domina (~80% do primeiro card). A hidratação custa 9 statements para 125
assets (0,07 por resultado) e não cresce com o número de resultados. Antes de `a0b8094`/`a4a53ff`,
a página de 100 resultados custava 122,42 / 156,31 ms por reagregação + diversidade O(n²). Evidências
em [`2.0/evidence/UV2-38.md`](2.0/evidence/UV2-38.md) e
[`2.0/evidence/UV2-39.md`](2.0/evidence/UV2-39.md).
