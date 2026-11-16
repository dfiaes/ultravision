# UltraVision

Aplicativo desktop local-first, privado e rápido em Rust para catalogar, organizar e buscar fotos, vídeos e áudios **in-place**, sem mover nem alterar os arquivos originais.

> **Branch de trabalho:** `ultravision-opencode`
> **Plano mestre:** [`docs/plano/PLANO.md`](docs/plano/PLANO.md)
> **Progresso por fase:** [`docs/plano/progresso/`](docs/plano/progresso/)
> **Estado da implementação:** [`docs/IMPLEMENTATION-STATUS.md`](docs/IMPLEMENTATION-STATUS.md)

## Estado atual (2026-11-15)

- **Fase 0 (integridade e gate): concluída** — 19/19 tarefas, `cargo xtask ci` verde.
- **Fase 1 (responsividade): parcial** — parser com prefixos, busca com debounce/cache, relevância, pool de miniaturas, persistência paliativa e scan indexado; modularização e snapshot `Arc` ainda pendentes.
- **Fases 2–5: planejadas**, ainda não implementadas. A Fase 6 é backlog condicional (D11).
- **Gate local:** `cargo xtask ci` (arquitetura + fmt + clippy + testes). O CI remoto foi adiado para F6.11 (sem remote); há `cargo xtask ci-local` + hook de pré-push.

## Arquitetura

O workspace usa `edition = "2024"` e separa domínio puro, persistência, mídia, inferência ONNX, plataforma Windows e UI:

| Crate | Responsabilidade |
|---|---|
| `uv-core` | Tipos, erros, contratos `AppCommand`/`AppEvent`, traits puros. Sem `rusqlite`, `ort`, `egui` ou `cfg` de plataforma. |
| `uv-db` | SQLite WAL, `DbWriterActor`, FTS5 PT-BR e repositórios. |
| `uv-index` | Índice vetorial em BLOBs (`f16`/`i8`) com busca por varredura linear e fusão RRF. **Não usa `sqlite-vec`.** |
| `uv-ml` | ONNX Runtime, sonda NVIDIA, fallback CUDA → DirectML → CPU, adapters de embeddings, VAD, ASR, OCR, rostos, VLM e reranker. |
| `uv-media` | Hashes, pHash, EXIF, miniaturas WebP 256/1024, cor dominante, FFmpeg/FFprobe e detecção de cenas. |
| `uv-ingest` | Varredura e orquestração de ingestão com jobs e retomada. |
| `uv-search` | Normalizador PT-BR, parser determinístico sem censura, BM25/IDF, fusão multimodal e `Moment`/`Evidence`. |
| `uv-platform` | Único crate com `#[cfg(windows)]`: volumes, watcher, instância única, processo/DLL e integração com o shell. |
| `uv-app` | App `eframe`/`egui` + `AppService` assíncrono (`flume`), grade, inspetor, visualizador, player, pessoas, duplicatas e configurações. |
| `uv-cli` | CLI headless: `setup`, `db check`, `index`, `search`, `duplicates`, `people`, `bench` e `eval`. |
| `xtask` | `ci`, `ci-local`, `models pin`, `fixtures` e checagens de arquitetura. |

## Integridade de dados e proveniência

- **Persistência atômica:** `library.json` é escrito em `.tmp`, com `sync_all`, rename e até 3 backups rotativos; recuperação automática de `.tmp`/backup; erro visível na UI via `AppEvent::Error`.
- **Status por etapa:** cada asset registra `Pending/Running/Done/Failed/Skipped/LegacyUnverified` por etapa (embedding visual, legenda, tags, OCR, rostos, fala e cenas), com `model_id`, provider, modo e data.
- **Quarentena do legado:** artefatos antigos sem proveniência são marcados `LegacyUnverified`, ficam fora do blob semântico e da busca visual e são substituídos pela reindexação.
- **Produção sem sintéticos:** produção usa `ModelLoadPolicy::StrictManifest`; modelos ausentes viram `Skipped` e não geram artefatos sintéticos. O fallback determinístico fica restrito a testes/`headless` ou à variável `ULTRAVISION_ALLOW_DETERMINISTIC_FALLBACK=1`.
- **Instância única:** o `main` adquire o mutex `Local\UltraVision-desktop`; uma segunda instância avisa e encerra.
- **Troca de biblioteca:** cancela scans e buscas, invalida eventos por geração + diretório e limpa seleção, busca, modal e texturas.
- **Logs:** arquivo diário rotativo em `%LOCALAPPDATA%\UltraVision\logs`, panic hook com backtrace e botão “Abrir Pasta de Logs”.
- **HEIC/HEIF/AVIF:** fallback via FFmpeg; se não houver decodificador, o asset é marcado “sem preview” e não entra em loop de reindexação.
- **Ações destrutivas:** reindexar, reprocessar IA, remover/ejetar pasta, purgar cache, limpar miniaturas e ejetar volume exigem confirmação modal com escopo/contagem.

## Busca

- **Sem censura:** termos adultos, gírias PT-BR e inglês permanecem na consulta livre.
- **Prefixos explícitos:** ano só com `em/de AAAA` ou `ano:AAAA`; tags só com `tag:`/`#`; modo profundo com `modo:deep`/`mode:deep`/`busca profunda`; OCR com `texto:ocr`/`ocr:sim`/`com texto`; proporção com `formato:`/`proporcao:`/`aspect:`.
- **Pessoa implícita** vira reforço de ranking e o termo permanece na busca.
- **Nome de arquivo** não faz parte do blob semântico; há apenas um bônus lexical separado e de peso baixo (`+0.4`).
- **UI:** busca com debounce de 250 ms, cancelamento, cache de tokens/IDF por revisão do catálogo e ordenação por relevância enquanto há consulta ativa.

## Ingestão

- Dois modos: `UpdateLibraryIndex` (novos/incompletos) e `ReindexLibrary` (do zero), preservando estrelas, favoritos, tags manuais e pessoas fixadas.
- Scan com índices de caminho e tamanho; hash de conteúdo só quando necessário para detectar renomeação/movimentação.
- Remoção de raiz/ejeção não destrutiva por padrão (move para `detached_assets`, preserva cache); a opção “apagar itens indexados” remove entradas e miniaturas, nunca os originais.
- Miniaturas em pool com orçamento de 256 MB, LRU, 3 workers e cache de falha.

## UI

- Grade virtualizada com zoom contínuo, modos grade/proporcional/lista, inspetor, pessoas, duplicatas e configurações.
- Visualizador/player com navegação, zoom, fullscreen (janela maximizada) e timeline de cenas. **A saída de áudio real ainda não está implementada** (há relógio A/V).

## Instaladores (Inno Setup 6)

O script [`installer/build-installer.ps1`](installer/build-installer.ps1) gera as variantes em `dist/`, preservando `%LOCALAPPDATA%\UltraVision`:

```powershell
.\installer\build-installer.ps1 -Variant All -Version 1.0.0 -SkipTests
```

| Variante | Artefato | Tamanho | Conteúdo |
|---|---|---:|---|
| Offline DirectML + CPU | `dist\UltraVision-Setup.exe` | 1.514,77 MB | Modelos + runtime DirectML/CPU |
| Offline CUDA | `dist\UltraVision-Setup-CUDA.exe` | 2.606,88 MB | Modelos + runtime CUDA 13/cuDNN 9 |
| Online | `dist\UltraVision-Setup-Online.exe` | 19,71 MB | Instalador leve; baixa modelos no setup |

Artefatos gerados em 2026-11-16 com a versão **1.0.0**.

## Desenvolvimento e verificação

```powershell
cargo xtask ci          # arquitetura + fmt + clippy + testes (gate completo)
cargo xtask ci-local    # gate hermético (sem testes real_* de GPU/pesos)
cargo test --workspace --lib --tests
cargo run -p uv-cli -- bench app --library "%LOCALAPPDATA%\UltraVision\libraries\default" --out docs/benchmarks/app.json
```

- Toolchain fixado em `1.100.0` (`rust-toolchain.toml`).
- Hook de pré-push: `git config core.hooksPath .githooks`.
- Benchmarks e linha de base: [`docs/benchmarks/`](docs/benchmarks/).

## Limitações conhecidas

- O caminho principal ainda usa `library.json`; `uv-db`/`uv-index` são usados pelo CLI e por um caminho dormente, não pelo app (Fase 2).
- A busca vetorial é varredura linear sobre BLOBs; não há ANN (F6.8).
- Artefatos de IA legados estão em quarentena e exigem reindexação para voltar à busca.
- Player sem saída de áudio; fullscreen é janela maximizada.
- `service.rs`/`ui.rs` estão em processo de modularização: `theme`, `thumb_pool`, `stages` e `persistence` já foram extraídos; actor/scan/search e views ainda estão nos monólitos (F1.1 em andamento).
- Fases 2–5 não implementadas nesta execução; o plano e o progresso registram o que falta.

## Documentação

- [`docs/plano/PLANO.md`](docs/plano/PLANO.md) — plano mestre.
- [`docs/plano/progresso/README.md`](docs/plano/progresso/README.md) — status por fase.
- [`docs/plano/progresso/metricas.md`](docs/plano/progresso/metricas.md) — medições.
- [`docs/IMPLEMENTATION-STATUS.md`](docs/IMPLEMENTATION-STATUS.md) — tarefas feitas/pendentes e commits.
- [`docs/adr/`](docs/adr/) — decisões arquiteturais.
