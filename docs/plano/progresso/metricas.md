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
