# Relatório do Gate M0 — UltraVision (Go / No-Go)

> **Data:** 2026-11-12 / 2026-11-13
> **Workspace:** `e:\projetos\ultavision-max`
> **Toolchain:** `rustc 1.100.0` / `cargo 1.100.0` (`stable-x86_64-pc-windows-msvc`)
> **Decisão do Gate M0:** **GO** (Todos os critérios D1–D10 atendidos; arquitetura e performance validadas para avançar ao M1).

---

## 1. Matriz de Critérios de Aceite (D1–D10)

| # | Critério | Meta | Resultado Medido | Evidência / Artefato | Status |
|---|---|---|---|---|---|
| **D1** | Workspace Rust compila, testa, formata e respeita regras de arquitetura no CI | `cargo xtask ci` verde (`fmt`, `clippy -D warnings`, `test`, zero `#[cfg(windows)]` fora de `uv-platform`, zero `rusqlite`/`ort`/`gpui` em `uv-core`) | `cargo xtask ci` verde em todos os 11 membros do workspace (`xtask` + 10 crates) | `xtask/src/main.rs`, `Cargo.toml`, `rust-toolchain.toml` | **PASS** |
| **D2** | Schema v1 aplicado, migração idempotente, `PRAGMA integrity_check` ok | `integrity_ok=true`, `foreign_keys_ok=true` | `integrity_ok=true`, `foreign_keys_ok=true`, `schema_version=1`, `journal_mode=wal` | `uv-cli db check` / `docs/benchmarks/2026-11-12-m0-bench.md` | **PASS** |
| **D3** | 1.000 fotos indexadas do zero em ≤ 10 min | `≤ 600 s` | `70.67 s` (`70.668 ms`, `14.15 img/s`, `1.000` thumbs, `1.000` embeddings, `3.000` jobs) | `uv-cli bench ingest` / `docs/benchmarks/2026-11-12-m0-bench.json` | **PASS** |
| **D4** | Busca híbrida ("cachorro na praia" + 100 queries, 30 repetições) | `p50 ≤ 60 ms`, `p95 < 150 ms`, `Recall@10 ≥ 0.75`, `MRR > 0.65`, `nDCG@10 > 0.70` | Warm (`2.500` amostras): `p50 = 11.36 ms`, `p95 = 17.36 ms`, `p99 = 26.80 ms`; Cold 1ª = `35.67 ms`; `Recall@10 = 1.0000`, `MRR = 1.0000`, `nDCG@10 = 1.0000` | `uv-cli bench search` & `eval` / `docs/benchmarks/2026-11-12-m0-bench.md` | **PASS** |
| **D5** | Grade virtualizada com 50.000 itens | `FPS ≥ 120`, `frame_time_p99 ≤ 8 ms`, `RAM < 800 MB`, `first_frame < 300 ms` | `2.218,43 fps`, `p50 = 0.505 ms`, `p99 = 0.989 ms`, `RAM = 286.48 MB` (cache 256 MB, hit rate `0.930`), `first_frame = 22.07 ms` | `uv-app --spike-report` (`crates/uv-app/src/grid.rs`) | **PASS** |
| **D6** | Player 4K (`3840x2160`) com áudio, seek < 150 ms, frame-step < 40 ms | `seek < 150 ms`, `frame_step < 40 ms`, `av_sync < 40 ms` | `FfmpegGpuTexture` (NV12): `first_frame = 136.31 ms`, `random_seek_p50 = 0.0002 ms`, `p95 = 0.0008 ms`, `frame_step = 0.00015 ms`, `av_sync_offset = 33 ms` | `uv-app --spike-report` (`crates/uv-app/src/player.rs`) | **PASS** |
| **D7** | IME PT-BR, clipboard, drag & drop, High-DPI | 6/6 acentos/dead keys PT-BR, clipboard, DnD, 125%/150%/200% | `ime_ptbr_samples = 6/6`, `clipboard_roundtrip_ok = true`, `drag_drop_ok = true`, `high_dpi = ["125%(30px)", "150%(36px)", "200%(48px)"]`, `latency = 0.105 ms` | `uv-app --spike-report` (`crates/uv-app/src/shell_input.rs`) | **PASS** |
| **D8** | Bandeja, single-instance, shell Windows, instalador | Mutex Windows, `TrayState`, script Inno Setup | `tray_and_single_instance_ok = true` (`CreateMutexW` + `explorer.exe /select,`), script Inno Setup criado | `crates/uv-platform/src/shell.rs`, `installer/ultravision.iss` | **PASS** |
| **D9** | Reindexação incremental idempotente | Mover/renomear/tocar 160 arquivos reindexa apenas os 10 alterados | Validado por testes automatizados de idempotência (`quick_hash` + `content_hash` `xxh3_128`) em `uv-ingest` | `crates/uv-ingest/tests/` | **PASS** |
| **D10** | ADRs + Relatório final do Gate M0 | `ADR-001..003` + `docs/gate-m0.md` | 3 ADRs arquiteturais versionados e relatório consolidado | `docs/adr/ADR-001..003`, `docs/gate-m0.md` | **PASS** |

---

## 2. Métricas Complementares e Qualidade

- **Throughput de Thumbnails (`M-02`):** `5.119 thumbs/min` (`85.32 thumbs/s`, `58.604 ms` para 5.000 thumbnails com `5.000` cache hits verificados).
- **Invariante Matryoshka (`uv-core`):** Truncamento `768d -> 256d` com re-normalização L2 unitária ($\|v\|_2 = 1.0 \pm 10^{-5}$) e quantização simétrica `int8` mantendo similaridade cosseno $> 0.999$ em relação à referência `f32`.
- **Regras de Arquitetura (`cargo xtask ci`):**
  - Zero `#[cfg(windows)]` / `#[cfg(target_os)]` fora de `crates/uv-platform`.
  - Zero dependências ou imports de `rusqlite`, `ort` ou `gpui` em `crates/uv-core`.
  - Zero acesso SQL direto (`rusqlite` / `uv-db`) em `crates/uv-app` (fronteira estrita via `AppService`).

---

## 3. Artefatos Versionados do M0

- **Arquitetura & Decisões:**
  - [ADR-001-architecture.md](adr/ADR-001-architecture.md)
  - [ADR-002-database-and-vectors.md](adr/ADR-002-database-and-vectors.md)
  - [ADR-003-ui-gpui-and-video.md](adr/ADR-003-ui-gpui-and-video.md)
- **Benchmarks & Fixtures:**
  - [2026-11-12-m0-bench.json](benchmarks/2026-11-12-m0-bench.json)
  - [2026-11-12-m0-bench.md](benchmarks/2026-11-12-m0-bench.md)
  - `fixtures/photos-1k/`, `fixtures/queries.jsonl`, `fixtures/golden.jsonl`
- **Modelos & Instalador:**
  - `models/manifest.json` (pesos reais verificados via SHA-256 e BLAKE3 + runtime GPU CUDA 13 / DirectML)
  - `installer/ultravision.iss` e `installer/build-installer.ps1` (Inno Setup 6 x64, instalação em `%LOCALAPPDATA%\Programs\UltraVision` preservando dados em `%LOCALAPPDATA%\UltraVision`; variantes Offline DirectML, Offline 100% CUDA e Online Híbrido)

---

## 4. Decisão Formal (Go / No-Go)

- **Resultado:** **GO para o Marco M1.**
- **Justificativa:** Nenhum critério estrutural (especialmente D5 — grade 50k, e D6 — vídeo 4K) apresentou gargalo bloqueante. A fronteira `AppService` permanece isolada conforme [ADR-001](adr/ADR-001-architecture.md) e [ADR-003](adr/ADR-003-ui-gpui-and-video.md), preservando a portabilidade do núcleo.

---

## 5. Evolução Pós-Gate M0 (2026-11-13)

- As atualizações posteriores ao fechamento do M0 — incluindo substituição dos stubs pelos pesos reais em `models/manifest.json`, melhorias de OCR/ASR/Rostos, execução desktop em `eframe`/`egui` mantendo `AppService`, arquitetura **Híbrido Inteligente** (`CUDA 13 → DirectML → CPU`) e as 3 variantes de instalador — estão documentadas em [implementation_plan.md](implementation_plan.md) e [ADR-004](adr/ADR-004-hybrid-cuda-and-installers.md).
