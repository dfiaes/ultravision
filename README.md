# UltraVision

Aplicativo desktop local-first, privado e rápido em Rust para catalogar, organizar e buscar fotos, vídeos e áudios **in-place**, sem mover nem alterar os arquivos originais.

> **Branch de trabalho:** `ultravision-opencode`
> **Plano mestre:** [`docs/plano/PLANO-2.0.md`](docs/plano/PLANO-2.0.md) · [PLANO 1.x (histórico)](docs/plano/PLANO.md)
> **Progresso por fase:** [`docs/plano/progresso/`](docs/plano/progresso/)
> **Estado da implementação:** [`docs/IMPLEMENTATION-STATUS.md`](docs/IMPLEMENTATION-STATUS.md)

## UltraVision 2.0 — Windows pessoal

A versão **2.0.0** é um pacote **pessoal, local e sem distribuição** para Windows x64, conforme o [ADR-006](docs/adr/ADR-006-personal-windows-v2-scope.md). Uso restrito à máquina do proprietário; **não redistribua** o instalador nem os pesos de modelo.

- **Instalação:** `dist\UltraVision-Setup.exe` (Inno Setup 6), com binários em `%LOCALAPPDATA%\Programs\UltraVision` e dados em `%LOCALAPPDATA%\UltraVision`.
- **Build local:** `.\installer\build-installer.ps1 -Version 2.0.0 -Variant All`.
- **Sem assinatura:** o instalador não tem Authenticode (D22/ADR-006); o SmartScreen pode avisar. Não há auto-update público nem suporte a macOS nesta entrega.
- **Release e verificação:** [`docs/RELEASE-WINDOWS-PERSONAL.md`](docs/RELEASE-WINDOWS-PERSONAL.md).
- **Uso no dia a dia:** [`docs/USAGE-LOCAL.md`](docs/USAGE-LOCAL.md).

## Estado atual (2026-11-17)

- **Fase 0 (integridade e gate): concluída** — 19/19, `cargo xtask ci` verde.
- **Fase 1 (responsividade): parcial** — parser, debounce/cache, pool de miniaturas, scan indexado e benchmark; modularização e snapshot `Arc` pendentes.
- **Fase 2 (SQLite como fonte de verdade): concluída** — 19/20 (F2.11 cancelada por D23), migrações até v8, grade keyset, busca pelo orquestrador, matriz f16, ingestão com jobs/leases, writer incremental e backup/restore.
- **Fase 3 (qualidade de busca/tags): concluída** — 13/13, SigLIP calibrado, tagger aberto sem censura, legenda Florence-2 real, RRF por canal, vídeo/keyframes, score adulto, rostos e reindexação. Conjunto real de avaliação construído, revisado e congelado em 2026-11-17 (200 mídias, 52 consultas, 757 rótulos humanos).
- **Fase 4 (throughput): concluída** — 11/12 (F4.9 aberta para recuperar a taxa de ingestão), pipeline por estágios com backpressure, passo rápido, um FFmpeg por vídeo, provider real por modelo, watcher incremental, progresso/ETA, retomada e orçamento de VRAM.
- **Fase 5 (UX): concluída** — 25/25, tema, grade cover, teclado, menus/lote, notificações/desfazer, evidências, facetas, XMP, similares, visualizador, áudio real, pessoas/duplicatas/pastas, cabeçalho e onboarding.
- **Fase 6:** backlog condicional (D11). F6.12–F6.17 implementados; F6.14 medido com defaults mantidos; F6.18/F6.19 pesquisados; F6.20 fases 1-4 e F6.22 fases 1-2 implementadas e F6.21 planejado. Gate local `cargo xtask ci`; CI remoto adiado para F6.11.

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
| `uv-cli` | CLI headless: `setup`, `db check/backup/restore`, `index`, `search`, `duplicates`, `people`, `import-json`, `export-json`, `bench` e `eval build/freeze/run/calibrate/feedback`. |
| `xtask` | `ci`, `ci-local`, `models pin`, `fixtures` e checagens de arquitetura. |

## Integridade de dados e proveniência

- **Persistência atômica:** no modo DB, `library.db` (SQLite WAL) é a fonte de verdade e `library.json` é export/backup escrito em `.tmp` + rename; no modo JSON puro, até 3 backups rotativos com recuperação de `.tmp`/backup. Erros aparecem na UI via `AppEvent::Error`.
- **Status por etapa:** cada asset registra `Pending/Running/Done/Failed/Skipped/LegacyUnverified` por etapa (embedding visual, legenda, tags, OCR, rostos, fala e cenas), com `model_id`, provider, modo e data.
- **Quarentena do legado:** artefatos antigos sem proveniência são marcados `LegacyUnverified`, ficam fora do blob semântico e da busca visual e são substituídos pela reindexação.
- **Produção sem sintéticos:** produção usa `ModelLoadPolicy::StrictManifest`; modelos ausentes viram `Skipped` e não geram artefatos sintéticos. O fallback determinístico fica restrito a testes/`headless` ou à variável `ULTRAVISION_ALLOW_DETERMINISTIC_FALLBACK=1`.
- **Instância única:** o `main` adquire o mutex `Local\UltraVision-desktop`; uma segunda instância avisa e encerra.
- **Troca de biblioteca:** cancela scans e buscas, invalida eventos por geração + diretório e limpa seleção, busca, modal e texturas.
- **Logs:** arquivo diário rotativo em `%LOCALAPPDATA%\UltraVision\logs`, panic hook com backtrace e botão “Abrir Pasta de Logs”.
- **HEIC/HEIF/AVIF:** fallback via FFmpeg; se não houver decodificador, o asset é marcado “sem preview” e não entra em loop de reindexação.
- **Ações destrutivas:** reindexar, reprocessar IA, remover/ejetar pasta, purgar cache, limpar miniaturas e ejetar volume exigem confirmação modal com escopo/contagem.

## Busca

- **Sem censura:** termos adultos, gírias PT-BR e inglês permanecem na consulta livre; o filtro adulto é opcional e desligado por padrão (`adulto:sim/não`).
- **Prefixos explícitos:** ano só com `em/de AAAA` ou `ano:AAAA`; tags só com `tag:`/`#`; pessoa com `pessoa:`/`@`; OCR com `texto:ocr`/`ocr:sim`; proporção com `formato:`/`proporcao:`; modo profundo com `modo:deep`.
- **Fusão RRF por canal:** visual, áudio, texto, FTS, legenda, OCR, fala e rosto; o reranker BGE só recebe candidatos com evidência textual.
- **Similares:** kNN visual real (matriz f16 ou fallback SQL), excluindo a própria mídia.
- **UI:** busca com debounce, cancelamento, facetas com contagem, autocomplete de `tag:`/`pessoa:` e chips de evidência com salto ao momento.

## Ingestão

- **`IngestOrchestrator` com fila `jobs`:** leases, retomada após crash, prioridades por classe (rápido → pesado → manutenção), janela limitada com backpressure e exclusão por asset.
- **Passo rápido primeiro:** probe/miniatura/embedding entregam o card à grade antes de legenda, tags, OCR, rostos e fala.
- **Vídeo:** keyframes proporcionais à duração (5 s, piso 4, teto 32), dedupe por pHash e OCR/rostos em todos os frames mantidos; uma passada de FFmpeg por vídeo.
- **Watcher incremental:** debounce de 500 ms por caminho; criar/modificar processa só o arquivo, renomear mantém o id e apagar não reindexa a biblioteca.
- **Proveniência por etapa:** status/modelo/provider/dtype/modo por etapa; legado sem evidência fica `legacy_unverified` fora do FTS/ranking.
- Remoção de raiz/ejeção não destrutiva por padrão (move para `detached_assets`); “apagar itens indexados” nunca remove os originais.

## UI

- Grade virtualizada com zoom contínuo, recorte cover, modos grade/proporcional/lista, agrupamento por data com cabeçalho sticky e cabeçalho responsivo.
- Teclado completo (setas/Shift/Ctrl, Enter/Espaço, F, 0–5, Ctrl+A, Home/End, PageUp/PageDown, type-ahead), menu de contexto e barra de ações em lote.
- Inspetor com edição de tags de IA (remover/corrigir/promover), XMP, pessoas, duplicatas lado a lado e pastas inteligentes.
- Visualizador com pan, zoom no cursor, fullscreen nativo e pré-carga dos vizinhos; player com **áudio real** (`cpal`), PTS/drift < 20 ms, volume/mudo e transcrição sincronizada.
- Notificações com severidade, histórico e desfazer para nota, favorito, tags e fusão.

## Instaladores (Inno Setup 6)

> Os números abaixo são históricos da linha 1.x. Para o pacote **2.0.0**, use [`docs/RELEASE-WINDOWS-PERSONAL.md`](docs/RELEASE-WINDOWS-PERSONAL.md).

O script [`installer/build-installer.ps1`](installer/build-installer.ps1) gera as variantes em `dist/`, preservando `%LOCALAPPDATA%\UltraVision`:

```powershell
.\installer\build-installer.ps1 -Variant All -Version 1.0.10 -SkipTests
```

| Variante | Artefato | Tamanho | Conteúdo |
|---|---|---:|---|
| Offline DirectML + CPU | `dist\UltraVision-Setup.exe` | 1.516,20 MB | Modelos + runtime DirectML/CPU |
| Offline CUDA | `dist\UltraVision-Setup-CUDA.exe` | 2.609,12 MB | Modelos + runtime CUDA 13/cuDNN 9 (1.0.10) |
| Online | `dist\UltraVision-Setup-Online.exe` | 21,14 MB | Instalador leve; baixa modelos no setup |

Artefatos gerados em 2026-11-17. Nesta sessão somente o **CUDA 1.0.10** foi reconstruído; DirectML/Online permanecem 1.0.8 (não assinados, D22):

| Arquivo | SHA-256 |
|---|---|
| `UltraVision-Setup.exe` | `76CF16D59C792F8DFD81D7EAF87F350ACF7FF22E55307C6EE1CFED900752C1F7` |
| `UltraVision-Setup-CUDA.exe` | `29AC7C9498121BE0C215F87A1DF6824C5D820D8A93DB52EC34CE0FAD63324439` |
| `UltraVision-Setup-Online.exe` | `72331324A6BD82709B0B3A43D0466E687C2644F79B6283278374E60E84918E67` |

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

- F1.1/F1.2/F1.3/F1.4/F1.7/F1.10/F1.11 seguem parciais/pendentes (modularização, páginas sem vetores no inspetor, filtros de data/cor/proporção no cliente).
- A busca vetorial é varredura linear sobre a matriz/BLOBs; não há ANN (F6.8).
- `library.json` é backup/export: restore exige schema igual ao da build.
- Reexecução de `faces` pode duplicar detecções (pins preservados); reindexação normaliza.
- fp16 do SigLIP não foi executado localmente (seleção/manifesto testados); `vram_bytes` é estimativa.
- Player: velocidade ≠ 1.0 reproduz sem áudio; fullscreen não é testável headless.
- Duplicata de vídeo: a cópia reaproveita artefatos, mas a busca **vetorial** continua devolvendo a canônica; só o FTS/caption/tags podem devolver a cópia. Promoção automática quando a canônica desaparece e resolução de grupo na UI estão em F6.22.
- A primeira calibração F6.14 (Recall@10 3,47% dev / 1,00% test) ainda é limitada pela cobertura de rótulos e pela dominância de frames de vídeo; não use esses números para mudar defaults antes de F6.20/F6.22.
- Instaladores v1.x são **não assinados** (D22): o SmartScreen pode avisar.

## Documentação

- [`docs/plano/PLANO.md`](docs/plano/PLANO.md) — plano mestre.
- [`docs/plano/progresso/README.md`](docs/plano/progresso/README.md) — status por fase.
- [`docs/plano/progresso/metricas.md`](docs/plano/progresso/metricas.md) — medições.
- [`docs/IMPLEMENTATION-STATUS.md`](docs/IMPLEMENTATION-STATUS.md) — tarefas feitas/pendentes e commits.
- [`docs/RELEASE-WINDOWS-PERSONAL.md`](docs/RELEASE-WINDOWS-PERSONAL.md) — build, verificação, instalação, upgrade e rollback do pacote 2.0.0.
- [`docs/USAGE-LOCAL.md`](docs/USAGE-LOCAL.md) — setup, indexação, busca, ANN, backup/restore e diagnóstico no uso local.
- [`docs/avaliacao-proativa-e-feedback.md`](docs/avaliacao-proativa-e-feedback.md) — F6.20 (feedback no inspetor).
- [`docs/duplicatas-video-finetuning-adulto.md`](docs/duplicatas-video-finetuning-adulto.md) — duplicata de vídeo, fine-tuning e NudeNet (F6.19/F6.21/F6.22).
- [`docs/adr/`](docs/adr/) — decisões arquiteturais.
