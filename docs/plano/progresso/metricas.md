# Métricas

> Registrar hardware, data, comando e resultado. Sem hardware, o número não vale.

## Hardware de referência (D9)

| Item | Valor |
|---|---|
| OS | Windows 11 |
| CPU | a definir |
| RAM | 16 GB |
| GPU | RTX 3060 6 GB ou equivalente DirectML |
| Disco | SSD NVMe |

## Linha de base — F0.18

| Métrica | Alvo | Medido | Hardware | Data | Observação |
|---|---:|---:|---|---|---|
| Abertura da biblioteca real (675) | — | — | — | — | — |
| Abertura 10k sintéticos | — | — | — | — | — |
| Quadro p50 / p95 / p99 | — | — | — | — | — |
| RAM em 10k | — | — | — | — | — |
| Busca — primeiro resultado p50 / p95 | — | — | — | — | — |
| Scan — mídias/s | — | — | — | — | — |
| Cobertura de tags | — | 12,4% (84/675) | — | 2026-11-14 | Catálogo real |
| Tags distintas | — | 43 | — | 2026-11-14 | Catálogo real |
| Vetores visuais | — | 675 (768d) | — | 2026-11-14 | Sem proveniência |
| Rostos | — | 599 (512d) | — | 2026-11-14 | — |
| OCR | — | 53 | — | 2026-11-14 | — |
| Transcrições | — | 157 | — | 2026-11-14 | — |
| Tamanho do JSON | — | 24.773.547 B | — | 2026-11-14 | ~36,7 KB/mídia |

## Fase 1 — responsividade

| Métrica | Orçamento | Medido | Data | Observação |
|---|---:|---:|---|---|
| Quadro p95 | ≤ 33 ms | — | — | 10k |
| Quadro p99 | ≤ 50 ms | — | — | 10k |
| Pior quadro | ≤ 100 ms | — | — | 10k |
| RAM 10k | ≤ 500 MB | — | — | — |
| Busca — primeiro resultado p95 | ≤ 150 ms | — | — | — |
| Clones de vetor no render | 0 | — | — | Revisão de código |

## Fase 2 — SQLite

| Métrica | Orçamento | Medido | Data | Observação |
|---|---:|---:|---|---|
| Abertura 50k | ≤ 2 s | — | — | — |
| RAM 50k | ≤ 800 MB | — | — | — |
| Escrita de uma mídia | ≤ 5 ms | — | — | — |
| Busca p95 | ≤ 150 ms | — | — | — |
| Divergência do modo sombra | 0 | — | — | — |
| `integrity_check` após crash | ok | — | — | — |

## Fase 3 — qualidade

| Métrica | Linha de base | Meta | Medido | Data |
|---|---:|---:|---:|---|
| Recall@10 | — | acima da base | — | — |
| nDCG@10 | — | acima da base | — | — |
| Cobertura de tags | 12,4% | ≥ 95% | — | — |
| Consultas fora do vocabulário | — | relevantes | — | — |
| Consultas adultas | — | relevantes | — | — |
| Legenda sintética gravada | — | 0 | — | — |

## Fase 4 — throughput

| Métrica | Linha de base | Meta | Medido | Data |
|---|---:|---:|---:|---|
| Mídias/s | — | ≥ 2× base | — | — |
| Pausa/retomada | — | sem refazer | — | — |
| Arquivo novo | — | só ele | — | — |
| Pico de VRAM | — | sem OOM | — | — |
