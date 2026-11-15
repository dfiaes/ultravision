# UltraVision — Estado da implementação

> Branch `ultravision-opencode` · atualizado em 2026-11-15
> Fonte de verdade do escopo: [`plano/PLANO.md`](plano/PLANO.md).
> Progresso operacional: [`plano/progresso/`](plano/progresso/).

## Resumo

| Fase | Estado | Tarefas feitas |
|---|---|---:|
| F0 — Integridade e gate | **concluída** | 19/19 |
| F1 — Responsividade sobre JSON | parcial | 8/15 |
| F2 — SQLite como armazenamento único | em andamento | 11/16 |
| F3 — Qualidade de busca/tags | pendente | 0/10 |
| F4 — Throughput | pendente | 0/8 |
| F5 — UX e produto | pendente | 0/14 |
| F6 — Backlog | backlog condicional (D11) | 0/11 |

O gate local `cargo xtask ci` está verde. O CI remoto foi adiado para F6.11 (sem remote/`gh`); há `cargo xtask ci-local` + hook.

## Fase 0 — concluída

| ID | Tarefa | Commit |
|---|---|---|
| F0.1 | Instância única no `main` | `4578c81` |
| F0.2 | Troca de biblioteca cancela scan e limpa UI | `3d1c1da` |
| F0.3 | `remove_root` honra `remove_assets`; ejeção com exit code | `5565ba7` |
| F0.4 | Legenda truncada por caractere | `39f73cd` |
| F0.5 | Status por etapa e `is_asset_fully_indexed` por artefato | `fe0f89b` |
| F0.6 | `StrictManifest` em produção; sem sintéticos | `968e0b1` |
| F0.7 | Persistência atômica, backups e erro visível | `8077bc8` |
| F0.8 | Log rotativo, panic hook e “Abrir logs” | `8d3fe0d` |
| F0.9 | HEIC/HEIF/AVIF via FFmpeg | `f542553` |
| F0.10 | Confirmação com escopo em ações destrutivas | `39f73cd` |
| F0.11 | `cargo fmt` no workspace | `d52cace` |
| F0.12 | Clippy `-D warnings` no workspace | `9158496` |
| F0.13 | `cfg` de plataforma confinado ao `uv-platform` | `facfe50` |
| F0.14 | Toolchain fixado em 1.100.0 | `c788fcc` |
| F0.15 | README e `gate-m0` refletem o estado real | ver commit de docs |
| F0.16 | Proveniência e quarentena do legado | `4cf57c9` |
| F0.17 | `xtask ci-local` + hook de pré-push | `825e41b` |
| F0.18 | Linha de base reproduzível | `3e6e7f5` |
| F0.19 | Testes de falha de persistência | `8077bc8` |

## Fase 1 — parcial

Feitas:

| ID | Tarefa | Commit |
|---|---|---|
| F1.5 | Debounce de 250 ms, cancelamento e cache de tokens/IDF | `41325d4` |
| F1.6 | Relevância padrão com consulta ativa | `f0d7e81` |
| F1.8 | Prefixos obrigatórios no parser | `830b362` |
| F1.9 | Pool de miniaturas por bytes/LRU/3 workers | `dd9984e` |
| F1.12 | JSON compacto e persistência a cada 30 s | `2978785` |
| F1.13 | Scan com índices de caminho/tamanho e hash sob demanda | `add5c72` |
| F1.14 | Nome de arquivo fora do blob semântico | `ef86d93` |
| F1.15 | Benchmark de regressão e `bench-check` no `ci-local` | `7e73265` |

Pendentes:

| ID | Tarefa | Observação |
|---|---|---|
| F1.1 | Modularizar `service.rs`/`ui.rs` | Em andamento: `theme`, `thumb_pool`, `stages` e `persistence` extraídos; faltam actor/scan/search e views |
| F1.2 | Separar `AssetSummary` de detalhes pesados | Depende de F1.1 |
| F1.3 | Snapshot publicado como `Arc` | Depende de F1.2 |
| F1.4 | Cache de IDs filtrados/ordenados | Depende de F1.3 |
| F1.7 | Filtros unificados (data, cor, proporção, pessoa, lugar, volume) | Parcial: parser e UI divergem; lugar/volume exigem schema |
| F1.10 | Visualizador com `thumb_1024` imediata e decode do original em worker | Pendente |
| F1.11 | Player reutiliza textura; aviso sem FFmpeg | Pendente (áudio real não existe) |


## Fases 2–5

- **F2 iniciada:** F2.1 (`ae4bd07`), F2.2 (`bc3e45d`) e F2.3 (`b3e8d80`) concluídas: migrações `0002`/`0003`, `asset_stage_status`, `asset_tags.model_id`, legenda no `asset_fts`, `StageStatusRepo`, importador `import-json`, `schema_version=3`. Restam serviço no `DbWriterActor`, grade keyset, busca pelo `SearchOrchestrator`, vetores contíguos, `IngestOrchestrator` e testes de concorrência. `F2.11` cancelada por D23.
- **F3–F5:** pendentes.
- **F3:** conjunto de avaliação com rótulos do usuário + rotulagem dinâmica por IA (D12), SigLIP 2 fp16, tagger sem vocabulário fixo e sem censura, legenda Florence-2 real, fusão RRF, vídeo/keyframes, score adulto, rostos e reindexação de qualidade.
- **F4:** pipeline por estágios com backpressure, passo rápido, um FFmpeg por vídeo, provider por modelo, watcher incremental, progresso/ETA, retomada e orçamento de VRAM.
- **F5:** tema, grade cover/hover, teclado, menu de contexto, notificações/desfazer, chips, facetas, edição de tags/XMP, similares, visualizador/player avançados, pessoas/duplicatas/pastas, cabeçalho responsivo e onboarding.

## Linha de base medida (F0.18)

Hardware: Ryzen 7 5800H, 31,4 GB, RTX 3060 Laptop 6 GB, NVMe, Windows 11 Pro.

| Métrica | Real (56 assets) | 10k sintéticos |
|---|---:|---:|
| Abertura | 392,9 ms | 1.812,4 ms |
| Busca p50/p95/p99 | 0,9 / 1,2 / 1,3 ms | 52,8 / 65,8 / 69,3 ms |
| RAM (RSS) | 14,4 MB | 169,3 MB |
| Quadro p50/p99 (spike 50k) | 0,53 / 1,10 ms | 0,67 / 1,29 ms |
| Cobertura de tags | 100% (56/56) | sintético |

Detalhes: [`benchmarks/2026-11-14-f0-baseline.md`](benchmarks/2026-11-14-f0-baseline.md).

## Artefatos de instalação (v0.2.0, 2026-11-15)

| Variante | Arquivo | Tamanho |
|---|---|---:|
| Offline DirectML + CPU | `dist/UltraVision-Setup.exe` | 1.514,77 MB |
| Offline CUDA 13 + cuDNN 9 | `dist/UltraVision-Setup-CUDA.exe` | 2.606,88 MB |
| Online | `dist/UltraVision-Setup-Online.exe` | 19,71 MB |

Os instaladores preservam `%LOCALAPPDATA%\UltraVision` e atualizam versões anteriores in-place.

## Como retomar

1. Fechar F1.1 (modularização) e F1.2–F1.4 (resumo/`Arc`/cache) antes de F2.
2. Implementar F1.7, F1.10, F1.11 e F1.15.
3. Seguir F2.1 → F2.4 → F2.10/F2.11, depois F3.1 com os rótulos do usuário.
4. Manter o gate `cargo xtask ci` verde e registrar cada tarefa em `docs/plano/progresso/`.
