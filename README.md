# UltraVision

Aplicativo desktop local-first em Rust para catalogar, organizar e buscar fotos, vídeos e áudios **in-place** — sem mover nem alterar os arquivos originais. A indexação usa IA local (embeddings visuais e de texto, legendas, OCR, rostos, detecção de fala e transcrição) sobre SQLite, com busca híbrida (semântica + textual) e interface nativa em `egui`.

**Status:** código-fonte aberto (v2.0.0, em desenvolvimento ativo). Este repositório distribui apenas código, documentação e fixtures sintéticas: **pesos de modelo, instaladores e binários compilados não são publicados aqui** (veja [Modelos de IA](#modelos-de-ia) e [Licença](#licença)).

## Destaques

- **In-place e privado:** indexa as pastas que você escolher sem mover nem modificar os arquivos; tudo roda na máquina local.
- **Busca híbrida:** fusão RRF por canal (visual, áudio, texto, FTS5 PT-BR, legenda, OCR, fala e rosto), com reranker só para candidatos com evidência textual. Operadores explícitos como `tag:`, `pessoa:`, `texto:`, `em AAAA`, `formato:` e `modo:deep`.
- **IA local via ONNX Runtime:** SigLIP 2 (embeddings), Florence-2 (legendas), PP-OCRv6 (OCR), detecção/embedding de rostos, Silero VAD e Parakeet (fala/transcrição), BGE reranker. Aceleração por CUDA, DirectML ou CPU, conforme disponibilidade.
- **Vídeo e áudio:** keyframes proporcionais à duração, dedupe por pHash, OCR/rostos nos frames mantidos e player com áudio real (`cpal`).
- **Ingestão resiliente:** fila de jobs com leases e retomada após crash, passo rápido primeiro (probe/miniatura/embedding) e watcher incremental.
- **Proveniência:** cada etapa registra modelo, provider, modo e data; artefatos sem evidência ficam marcados `LegacyUnverified` e fora do ranking.
- **Dois frontends:** app desktop (`uv-app`) e CLI headless (`uv-cli`) para setup, indexação, busca, duplicatas, pessoas, import/export e benchmarks.

## English overview

UltraVision is an open-source (MIT OR Apache-2.0), local-first desktop application written in Rust (edition 2024) for cataloging, organizing and searching photos, videos and audio **in place**. It combines SQLite (WAL + FTS5) with local ONNX models — SigLIP 2 embeddings, Florence-2 captions, OCR, face detection/embeddings, VAD/ASR and a BGE reranker — fused with Reciprocal Rank Fusion, and ships both an `egui` desktop UI and a headless CLI. This repository contains source code, documentation and synthetic fixtures only: **model weights, installers and prebuilt binaries are not distributed here**. Model files are pinned with URLs, sizes, hashes and licenses in `models/manifest.json` and provisioned locally by `uv-cli setup`. Target platform: Windows x64.

## Arquitetura

O workspace usa `edition = "2024"` e separa domínio puro, persistência, mídia, inferência ONNX, plataforma Windows e UI:

| Crate | Responsabilidade |
|---|---|
| `uv-core` | Tipos, erros, contratos `AppCommand`/`AppEvent`, traits puros. Sem `rusqlite`, `ort`, `egui` ou `cfg` de plataforma. |
| `uv-db` | SQLite WAL, `DbWriterActor`, FTS5 PT-BR e repositórios. |
| `uv-index` | Índice vetorial em BLOBs (`f16`/`i8`) com busca por varredura linear e fusão RRF. Não usa `sqlite-vec`. |
| `uv-ml` | ONNX Runtime, sonda NVIDIA, fallback CUDA → DirectML → CPU, adapters de embeddings, VAD, ASR, OCR, rostos, VLM e reranker. |
| `uv-media` | Hashes, pHash, EXIF, miniaturas WebP 256/1024, cor dominante, FFmpeg/FFprobe e detecção de cenas. |
| `uv-ingest` | Varredura e orquestração de ingestão com jobs e retomada. |
| `uv-search` | Normalizador PT-BR, parser determinístico, BM25/IDF, fusão multimodal e `Moment`/`Evidence`. |
| `uv-platform` | Único crate com `#[cfg(windows)]`: volumes, watcher, instância única, processo/DLL e integração com o shell. |
| `uv-app` | App `eframe`/`egui` + `AppService` assíncrono (`flume`), grade, inspetor, visualizador, player, pessoas, duplicatas e configurações. |
| `uv-cli` | CLI headless: `setup`, `db`, `index`, `search`, `duplicates`, `people`, `import-json`, `export-json`, `bench`, `eval`. |
| `xtask` | `ci`, `ci-local`, `plan-check`, `models pin`, `fixtures` e checagens de arquitetura. |

## Como rodar

Pré-requisitos: **Windows x64**, Rust `1.100.0` (fixado em `rust-toolchain.toml`) e `FFmpeg`/`FFprobe` no `PATH`. GPU NVIDIA (CUDA) ou DirectML são opcionais; sem GPU o app usa CPU.

```powershell
# 1. Compilar
cargo build --workspace

# 2. Provisionar biblioteca, modelos de IA, ONNX Runtime e verificar FFmpeg/OCR
cargo run -p uv-cli -- setup --library "$env:LOCALAPPDATA\UltraVision\libraries\default"

# 3. Abrir o app (ou usar a CLI)
cargo run -p uv-app --
cargo run -p uv-cli -- --help
```

O `setup` baixa os modelos definidos em [`models/manifest.json`](models/manifest.json) (com verificação de integridade) e os coloca no diretório de modelos. Guia detalhado de uso local: [`docs/USAGE-LOCAL.md`](docs/USAGE-LOCAL.md). Build de instalador (Inno Setup 6, para uso local): [`docs/RELEASE-WINDOWS-PERSONAL.md`](docs/RELEASE-WINDOWS-PERSONAL.md).

## Modelos de IA

Os pesos **não** são versionados neste repositório (veja `.gitignore`). O [`models/manifest.json`](models/manifest.json) fixa URL de origem, tamanho, SHA-256, BLAKE3 e licença de cada arquivo. Resumo das licenças declaradas no manifesto:

| Modelo | Papel | Licença |
|---|---|---|
| SigLIP 2 Base 224 (text/vision) | Embeddings visuais e de texto | Apache-2.0 |
| Silero VAD | Detecção de fala | MIT |
| Parakeet TDT 0.6B v3 / PT-BR | Transcrição (ASR) | CC-BY-4.0 |
| PP-OCRv6 small | OCR | Apache-2.0 |
| SCRFD / ArcFace R100 (`buffalo_l`) | Detecção e embedding de rostos | `LicenseRef-InsightFace-NonCommercial` |
| BGE Reranker v2 M3 | Reranking | MIT |
| Florence-2 Base | Legendas (VLM) | MIT |

> **Atenção:** as licenças dos pesos são definidas pelos projetos de origem, não por este repositório. Em especial, os modelos de rosto derivados do InsightFace `buffalo_l` têm licença **não comercial**; verifique os termos de cada modelo antes de usar, redistribuir ou empregar comercialmente.

## Desenvolvimento e verificação

```powershell
cargo xtask ci          # arquitetura + fmt + clippy + testes (gate completo)
cargo xtask ci-local    # gate hermético (sem testes real_* de GPU/pesos)
cargo test --workspace --lib --tests
git config core.hooksPath .githooks   # hook de pré-push roda ci-local
```

- CI em `.github/workflows/windows-ci.yml` (Windows x64, Rust stable).
- Benchmarks e linha de base: [`docs/benchmarks/`](docs/benchmarks/).
- Fixtures em `fixtures/photos-1k/` são imagens sintéticas (192×144) geradas para testes e benchmarks.

## Limitações conhecidas

- Escopo atual: Windows x64; macOS está fora de escopo nesta versão.
- A busca vetorial é varredura linear sobre a matriz/BLOBs; ainda não há índice ANN.
- Fases 0, 2, 3, 4 e 5 do plano 2.0 concluídas; Fase 1 parcial e Fase 6 é backlog condicional — estado detalhado em [`docs/IMPLEMENTATION-STATUS.md`](docs/IMPLEMENTATION-STATUS.md) e [`docs/plano/progresso/`](docs/plano/progresso/).
- Sem instaladores assinados, auto-update ou binários oficiais publicados neste repositório.

## Documentação

- [`docs/plano/PLANO-2.0.md`](docs/plano/PLANO-2.0.md) — plano da versão 2.0.0.
- [`docs/plano/progresso/`](docs/plano/progresso/) — status por fase, gates e evidências.
- [`docs/IMPLEMENTATION-STATUS.md`](docs/IMPLEMENTATION-STATUS.md) — estado da implementação e pendências.
- [`docs/USAGE-LOCAL.md`](docs/USAGE-LOCAL.md) — setup, indexação, busca e backup/restore.
- [`docs/adr/`](docs/adr/) — decisões arquiteturais (ADRs), incluindo a [ADR-008](docs/adr/ADR-008-open-source-code.md) (abertura do código).
- [`docs/benchmarks/`](docs/benchmarks/) — medições e linha de base.

## Contribuindo

Contribuições são bem-vindas — veja [`CONTRIBUTING.md`](CONTRIBUTING.md). Para mudanças maiores, abra uma issue antes para alinhar escopo.

## Licença

O código-fonte deste repositório é distribuído sob licença dupla **MIT OR Apache-2.0**, à sua escolha:

- [`LICENSE-MIT`](LICENSE-MIT)
- [`LICENSE-APACHE`](LICENSE-APACHE)

Salvo indicação em contrário, aplica-se o declarado no `Cargo.toml` do workspace. Os **pesos de modelo** e **instaladores/binários** não fazem parte deste repositório e não são licenciados por este projeto; veja [Modelos de IA](#modelos-de-ia). A [ADR-006](docs/adr/ADR-006-personal-windows-v2-scope.md) registra o escopo histórico do pacote pessoal Windows; a [ADR-008](docs/adr/ADR-008-open-source-code.md) registra a abertura do código.
