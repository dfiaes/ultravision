# UltraVision Max

Aplicativo desktop local-first e privado em Rust para catalogação, organização e busca multimodal *in-place* em fotos, vídeos e áudios (sem mover nem alterar os arquivos originais do usuário).

---

## Visão Geral da Arquitetura

O workspace utiliza `resolver = "3"` (`edition = "2024"`) e separa estritamente domínio puro, persistência, mídia, inferência ONNX, plataforma Windows e interface desktop:

| Crate / Módulo | Responsabilidade |
|---|---|
| `crates/uv-core` | Tipos base (`AssetId`, `SceneId`, `PersonId`, `TsMs`, `ModelId`), erros, truncamento Matryoshka (`768d → 256d` + renormalização L2 + `int8`), `AppCommand`/`AppEvent` e traits de domínio (sem `rusqlite`, `ort`, `egui` ou `#[cfg(windows)]`). |
| `crates/uv-db` | SQLite WAL + `DbWriterActor` com fila dupla (`Interactive` vs `Bulk`), FTS5 PT-BR (`unicode61 remove_diacritics 2`) e tabelas de vetores/coerência temporal (`scene_id`). |
| `crates/uv-index` | Índice vetorial (`sqlite-vec int8[256]` + `vec_full_blobs fp16[768]` para Stage-2) e fusão RRF ($k = 60$). |
| `crates/uv-ml` | Gerenciador ONNX Runtime (`ort`), sonda NVIDIA/CUDA, fallback `CUDA 13 → DirectML → CPU`, extrator ZIP/WHL nativo (`flate2`) e adapters de Embeddings, VAD, ASR, OCR, Faces e Reranker. |
| `crates/uv-media` | Hash rápido/conteúdo (`xxh3_128`), `phash` 64-bit, EXIF (`kamadak-exif`), thumbnails `.webp` (`256px`/`1024px`) com cor dominante e sidecar FFmpeg/FFprobe. |
| `crates/uv-ingest` | Pipeline idempotente de varredura e jobs com leases recuperáveis. |
| `crates/uv-search` | Normalizador PT-BR, parser determinístico de filtros, execução multimodal e agrupamento em `Moment` + `Evidence`. |
| `crates/uv-platform` | Único crate com `#[cfg(windows)]`: volumes, file watcher (`notify`), mutex de instância única (`Local\UltraVision-app`), bandeja e `explorer.exe /select,`. |
| `crates/uv-app` | Motor desktop (`eframe 0.31` / `egui 0.31`) + `AppService` assíncrono (`flume`), player de vídeo, inspetor, pessoas, duplicatas e painel *Configurações & Modelos*. |
| `crates/uv-cli` | CLI headless para `setup`, `db check`, `index`, `search`, `duplicates`, `people`, `bench` e `eval`. |
| `xtask` | Automação de workspace (`cargo xtask ci`, `models pin`, `fixtures fetch`, `fixture-check`). |

---

## Modelos de IA (`models/manifest.json`)

Todos os arquivos são verificados por `bytes`, `sha256` e `blake3`:

| Papel | Modelo Registrado | Observações |
|---|---|---|
| Texto & Visão | **SigLIP 2 Base 224** (`onnx-community/siglip2-base-patch16-224-ONNX`, INT8) | Alinhamento cruzado texto ↔ imagem PT-BR/EN (`768d`, truncado via Matryoshka para `256d` + renormalização L2), mantendo os prefixos e interface do adaptador `EmbeddingGemma2Embedder`. |
| VAD | **Silero VAD v5** (`fp32`) | Segmentação de fala antes do ASR. |
| ASR (Fala) | **Parakeet TDT 0.6B v3** (`int8`) | `nemo128.onnx`, `encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx` e `vocab.txt` (inclui `pt`, `en`, `es`, etc.). |
| OCR | **PP-OCRv3/Latin small** (`det.onnx`, `rec.onnx`, `dict.txt`) | Complementado por decodificador nativo `5x7` em Rust e engine do SO (`Windows.Media.Ocr` / `tesseract`), cobrindo fotos e keyframes de vídeo. |
| Rostos | **SCRFD 10G** + **ArcFace R100** (`buffalo_l`) | Alinhamento facial `112x112`, embeddings `512d`, agrupamento de pessoas e miniaturas de rosto. |
| Rerank | **bge-reranker-v2-m3** (`model_int8.onnx`, `tokenizer.json`) | Reclassificação *Deep (Rerank)* de alta precisão. |

---

## Aceleração GPU Híbrida (`CUDA 13 → DirectML → CPU`)

O UltraVision adota a estratégia **Híbrido Inteligente**:

1. **Prioridade automática:** nos modos `Auto` e `Cuda`, caso `detect_nvidia_cuda_hardware()` identifique GPU/driver NVIDIA e `inspect_cuda_runtime()` confirme as DLLs em `models/cuda/` (ORT CUDA 13 + cuDNN 9 + `cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`, `cufft64_12.dll`), o carregamento prioriza **CUDA GPU** com `SetDllDirectoryW` e `preload_dylibs()`.
2. **Fallback seguro:** na ausência de GPU NVIDIA compatível ou de runtime CUDA completo, o sistema utiliza automaticamente **DirectML GPU** e, em último caso, **CPU**.
3. **Troca pós-instalação dentro do app:** em *Configurações & Modelos*, ao mudar de DirectML para **CUDA**:
   - Em hardware **com GPU NVIDIA**, o app baixa e extrai automaticamente em segundo plano o runtime CUDA 13 + cuDNN 9 para `models/cuda/`. Como o ONNX Runtime vincula apenas uma `onnxruntime.dll` por processo (`OnceLock`), se o DirectML já tiver sido carregado na sessão atual, a UI exibe o botão **`🔄 Reiniciar UltraVision em CUDA agora`**.
   - Em hardware **sem suporte CUDA**, nenhum download CUDA é disparado; a UI mostra aviso explícito e mantém fallback automático **DirectML → CPU**.

---

## Instaladores Windows (Inno Setup 6)

O script [installer/build-installer.ps1](file:///e:/projetos/ultavision-max/installer/build-installer.ps1) gera 3 variantes em `dist/`, preservando dados do usuário em `%LOCALAPPDATA%\UltraVision` e atualizando versões anteriores *in-place* (mesmo `AppId`, fechamento automático de instâncias anteriores e limpeza de `{app}\models`):

| Variante | Comando | Saída | Perfil |
|---|---|---|---|
| **Offline DirectML + CPU** | `.\installer\build-installer.ps1 -Variant DirectML` | `dist\UltraVision-Setup.exe` | Compatível com qualquer GPU Windows/CPU sem empacotar `models/cuda/`. |
| **Offline 100% CUDA** | `.\installer\build-installer.ps1 -Variant Cuda` | `dist\UltraVision-Setup-CUDA.exe` | Empacota `models/` + `models/cuda/` completo (CUDA 13 + cuDNN 9) e mantém fallback DirectML/CPU. |
| **Online Híbrido** | `.\installer\build-installer.ps1 -Variant Online` | `dist\UltraVision-Setup-Online.exe` | Instalador enxuto (~19 MB); no setup roda `uv-cli setup --auto-cuda` para detectar GPU NVIDIA e baixar CUDA apenas quando suportado. Use `-LatestHfWeights` para forçar atualização `--latest` do Hugging Face. |
| **Todas as variantes** | `.\installer\build-installer.ps1 -Variant All` | Todas as 3 acima | Compila binários `release` uma vez e empacota as 3 versões. |

*(Adicione `-SkipTests` ou `-SkipBuild` ao iterar apenas no empacotamento.)*

---

## Desenvolvimento, CLI e Testes

### Executar UI em debug
```powershell
$env:RUST_LOG="info,uv_app=debug,uv_search=debug,uv_ingest=debug,uv_ml=debug"
cargo run --profile dev-fast -p uv-app
```

### Comandos úteis da CLI (`uv-cli`)
```powershell
# Provisionar biblioteca, cache e modelos (auto-detecta NVIDIA CUDA se --auto-cuda)
cargo run --release -p uv-cli -- setup --models-dir models --auto-cuda --strict --json

# Garantir bundle completo para instalador Offline CUDA
cargo run --release -p uv-cli -- setup --models-dir models --bundle-cuda --strict --json

# Verificar integridade SQLite / indexar / buscar / listar pessoas e duplicatas
cargo run -p uv-cli -- db check --library .\minha-biblioteca --json
cargo run -p uv-cli -- index --library .\minha-biblioteca --root D:\Fotos --profile full
cargo run -p uv-cli -- search "cachorro na praia" --library .\minha-biblioteca --mode deep --json
```

### Testes
```powershell
cargo test -p uv-ml
cargo test -p uv-ml real_directml_inference_all_models_smoke -- --nocapture
cargo test -p uv-cli
cargo test -p uv-app -- --test-threads=1
cargo xtask ci
```

---

## Documentação Adicional

- [docs/implementation_plan.md](file:///e:/projetos/ultavision-max/docs/implementation_plan.md) — Plano consolidado de arquitetura e changelog técnico das evoluções pós-M0.
- [docs/adr/ADR-001-architecture.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-001-architecture.md) — Isolamento de crates e fronteira `AppService`.
- [docs/adr/ADR-002-database-and-vectors.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-002-database-and-vectors.md) — SQLite WAL, vetores Matryoshka e coerência por `scene_id`.
- [docs/adr/ADR-003-ui-gpui-and-video.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-003-ui-gpui-and-video.md) — Gate de UI/vídeo e nota de evolução para `eframe`/`egui`.
- [docs/adr/ADR-004-hybrid-cuda-and-installers.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-004-hybrid-cuda-and-installers.md) — Arquitetura híbrida CUDA 13 + DirectML + CPU, troca em runtime e 3 variantes de instalador.
- [docs/gate-m0.md](file:///e:/projetos/ultavision-max/docs/gate-m0.md) e [docs/benchmarks/2026-11-12-m0-bench.md](file:///e:/projetos/ultavision-max/docs/benchmarks/2026-11-12-m0-bench.md) — Critérios de aceite e benchmarks históricos do Gate M0.
- [docs/ultravision-m0-spec.md](file:///e:/projetos/ultavision-max/docs/ultravision-m0-spec.md) — Especificação técnica baseline do Marco M0.
