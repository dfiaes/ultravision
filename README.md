# UltraVision

Aplicativo desktop local-first, privado e ultrarrápido em Rust para catalogação, organização e busca inteligente multimodal *in-place* em fotos, vídeos e áudios (sem mover nem alterar os arquivos originais do usuário).

---

## Visão Geral da Arquitetura

O workspace utiliza `resolver = "3"` (`edition = "2024"`) e separa estritamente domínio puro, persistência, mídia, inferência ONNX, plataforma Windows e interface desktop:

| Crate / Módulo | Responsabilidade |
|---|---|
| `crates/uv-core` | Tipos base (`AssetId`, `SceneId`, `PersonId`, `TsMs`, `ModelId`), erros, truncamento Matryoshka (`768d → 256d` + renormalização L2 unitária + `int8`), contratos `AppCommand`/`AppEvent` e traits de domínio puros (sem `rusqlite`, `ort`, `egui` ou `#[cfg(windows)]`). |
| `crates/uv-db` | SQLite WAL + `DbWriterActor` com fila dupla (`Interactive` vs `Bulk`), FTS5 PT-BR (`unicode61 remove_diacritics 2`) e tabelas relacionais de vetores e coerência temporal (`scene_id`). |
| `crates/uv-index` | Índice vetorial (`sqlite-vec int8[256]` + `vec_full_blobs fp16[768]` para Stage-2) e fusão RRF ($k = 60$). |
| `crates/uv-ml` | Gerenciador ONNX Runtime (`ort`), sonda NVIDIA/CUDA, fallback `CUDA 13 → DirectML → CPU`, extrator nativo ZIP/WHL (`flate2`), adapters de Embeddings, VAD, ASR, OCR, Faces, VLM e Reranker. |
| `crates/uv-media` | Hash rápido/conteúdo (`xxh3_128`), `phash` 64-bit DCT, EXIF (`kamadak-exif`), miniaturas `.webp` (`256px`/`1024px`) com extração de cor dominante, e pipeline FFmpeg/FFprobe com detecção de cenas e aceleração por hardware. |
| `crates/uv-ingest` | Pipeline idempotente de varredura e jobs com leases recuperáveis. |
| `crates/uv-search` | Normalizador PT-BR, parser determinístico sem censura, correspondência de limites de palavras com IDF/BM25, execução multimodal composta e agrupamento em `Moment` + `Evidence`. |
| `crates/uv-platform` | Único crate com `#[cfg(windows)]`: volumes, monitor de arquivos em tempo real (`notify`), mutex de instância única (`Local\UltraVision-app`), bandeja do sistema e integração nativa com o Windows Explorer (`explorer.exe /select,`). |
| `crates/uv-app` | Motor desktop completo (**`eframe 0.31` / `egui 0.31`**) + `AppService` assíncrono (`flume`), grade virtualizada 50k com zoom contínuo, player de vídeo 4K com timeline de cenas, visualizador de fotos, aba de pessoas com agrupamento/fusão, inspetor lateral e painel de *Configurações & Modelos*. |
| `crates/uv-cli` | CLI headless para `setup`, `db check`, `index`, `search`, `duplicates`, `people`, `bench` e `eval`. |
| `xtask` | Automação do workspace (`cargo xtask ci`, `models pin`, `fixtures fetch`, `fixture-check`). |

---

## Stack de IA 100% Real (Zero Mocks, CUDA 13 + cuDNN 9 + DirectML + CPU)

Todos os modelos e runtimes são verificados com rigor por tamanho (`bytes`), SHA-256 e BLAKE3 (`models/manifest.json`):

| Papel | Modelo / Componente | Implementação & Características |
|---|---|---|
| **Texto & Visão** | **SigLIP 2 Base 224** (`onnx-community/siglip2-base-patch16-224-ONNX`, INT8) | Alinhamento semântico cruzado texto ↔ imagem PT-BR/EN (`768d`, `pooler_output` alinhado, truncamento Matryoshka para `256d` com renormalização L2 unitária, padding lowercase de 64 tokens). |
| **VLM & Tagging Sem Censura** | **`UncensoredCaptioner`** (Florence-2 INT8 + Vocabulário Bilíngue PT-BR/EN) | Modelo local multimodal sem listas de bloqueio ou censura moral; gera descrições detalhadas (`ai_caption`) e tags semânticas (`ai_tags`) com vocabulário bilíngue em cache `OnceLock`. |
| **Detecção de Fala (VAD)** | **Silero VAD v5** (`fp32`) | Segmentação de voz em tempo real antes do ASR, descartando trechos de silêncio ou ruído. |
| **Transcrição (ASR)** | **Parakeet TDT 0.6B v3** (`int8`) (`ParakeetTranscriber`) | Transcrição de áudio em PT-BR e multilíngue (`nemo128.onnx`, `encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx`, `vocab.txt`). Transcrição integral de vídeos (`max_audio_transcribe_secs = 0` por padrão, sem corte de 120s). |
| **OCR de Alta Resolução** | **PP-OCRv3/Latin small** (`PpOcrRecognizer`) | Detecção e reconhecimento de texto em keyframes de alta resolução `thumb_1024`, com decodificação CTC calibrada em `0.35` e fallback nativo. |
| **Rostos & Pessoas** | **SCRFD 10G** + **ArcFace R100** (`buffalo_l`) | Detecção e alinhamento facial em `thumb_1024`, extração de embeddings `512d`, agrupamento tolerante a poses (até 5 protótipos de pose por pessoa), fixação de pessoa (`locked_person`), fusão manual de identidades (`MergePeople`), atribuição individual (`AssignFaceToPerson`), auto-merge em renomeações com mesmo nome e sugestões automáticas de mesclagem (`suggested_merges`). |
| **Cross-Encoder Reranker** | **BGE-Reranker-v2-m3** (`BgeReranker`, Q8) | Reranker cross-encoder sempre ativo em CUDA para máxima precisão tanto no modo `SearchMode::Fast` (Top-20) quanto no modo `SearchMode::Deep` (Top-60). |

---

## Busca Híbrida Sem Censura (`uv-search`)

A busca do UltraVision une precisão semântica profunda e recuperação lexical exata:

- **Livre de Censura e Bloqueios:** O parser de consulta não possui filtros ou listas de bloqueio. Todos os termos descritivos (incluindo cores, adjetivos, termos adultos/NSFW, gírias e orientações) são preservados na consulta livre, a menos que sejam explicitamente prefixados com filtros de metadados (`formato:paisagem`, `formato:retrato`, `tag:`, `pessoa:`).
- **Fusão Lexical & Semântica:**
  - Tokenização com correspondência por limite de palavras (`\b`), catálogo IDF e pontuação BM25 ($k_1=1.2, b=0.75$).
  - Bônus de frase exata (`+2.0`) e bônus de correspondência de nome de arquivo exato (`+1.5`).
  - Similaridade cosseno 768d no nível do ativo e por segmento de cena (`SceneSnippet.visual_vec_f32`).
  - Reranking final sempre ativo executado na GPU pelo `BgeReranker`.

---

## Ingestão em 2 Estágios, Cache Persistente e Monitoramento

1. **Extração de Cenas Acelerada por Hardware:** FFmpeg com decodificação automática por hardware (`-hwaccel auto -skip_frame nokey` com fallback para CPU), extraindo até 8 cenas representativas por vídeo com keyframes correspondentes.
2. **Ingestão em 2 Estágios:**
   - **Estágio 1 (Rápido):** Geração de miniaturas `256px` e `1024px`, extração de keyframes de cena, vetores visuais 768d, OCR e detecção facial de alta resolução.
   - **Estágio 2 (Profundo):** Transcrição integral de fala com Silero VAD + Parakeet TDT ASR e legendagem/tagging VLM com `UncensoredCaptioner`.
   - Rastreamento fino de flags de conclusão (`vlm_done`, `ocr_done`, `faces_done`, `asr_done`, `scenes_done`) e status de ativo consolidado (`is_asset_fully_indexed`).
3. **Persistência de Cache em Ejeção/Remoção de Pastas:**
   - A remoção de raiz (`remove_root`) ou ejeção de volume (`eject_volume`) é não-destrutiva: os ativos são transferidos para `LibraryCatalog.detached_assets`, mantendo o cache de miniaturas (`cache/`) preservado no disco.
   - Ao reconectar a pasta ou volume (`add_root` / `UpdateLibraryIndex`), os ativos e miniaturas são restaurados instantaneamente sem reprocessamento de IA, casando por caminho canônico ou par `(file_size_bytes, content_hash)`.
4. **Dois Modos Explícitos de Indexação:**
   - **Atualizar Indexação (`UpdateLibraryIndex`):** Modo inteligente (global ou por pasta raiz) que pula arquivos já indexados e processa apenas arquivos novos ou com indexação incompleta.
   - **Reindexar (`ReindexLibrary`):** Reprocessamento completo da biblioteca ou de raiz específica, preservando integralmente as anotações do usuário (estrelas, favoritos, tags manuais e nomes de pessoas agrupadas).
5. **Limpeza Sob Demanda do Cache:**
   - Comando `PurgeUnusedIndexCache` expõe o número de ativos desconectados (`detached_asset_count`) e o tamanho em disco (`unused_cache_bytes`), permitindo expurgar arquivos órfãos com um clique.
6. **Monitoramento em Tempo Real:**
   - Monitor de sistema de arquivos via `uv_platform::NotifyFileWatcher` com coalescing automático de eventos e opção configurável (`watch_directories_auto: true` por padrão).

---

## Desktop UI & UX 2.0 (`uv-app`)

Construído em Rust com **`eframe 0.31` / `egui 0.31`** sobre o barramento assíncrono `AppService`:

- **Grade Virtualizada de Alta Performance:** Suporta 50.000+ mídias a alta taxa de quadros, com 3 modos de visualização (**Grade Quadrada**, **Grade Proporcional** e **Lista Detalhada**), zoom contínuo de `64px` a `420px` e suporte a `Ctrl + Scroll` (comutando dinamicamente para miniaturas `thumb_1024` acima de `200px`).
- **Ordenação Completa:** Ordenação por Data de Criação/Captura, Data de Modificação, Nome, Tamanho de Arquivo, Duração do Vídeo, Avaliação em Estrelas e Relevância de Busca, com comutador Ascendente/Descendente.
- **Painéis Retráteis:** Barra lateral esquerda retrátil (pastas, volumes, status de monitoramento e contadores) e inspetor lateral direito retrátil com legenda da IA (`ai_caption`), tags semânticas clicáveis (`ai_tags`), linha do tempo de cenas de vídeo e ferramentas de reatribuição, divisão e fixação de rostos.
- **Visualizador de Fotos & Player de Vídeo 4K:** Janela redimensionável com modo Fullscreen (`F`), modos `Ajustar`, `1:1`, zoom contínuo de `50%` a `400%`, panorâmica (pan) com arrasto e navegação sequencial via teclas de seta (`←`/`→`) ou botões `Anterior`/`Próximo`.
- **Aba de Gestão de Pessoas (`👤 Pessoas`):** Visualização de pessoas agrupadas, seleção múltipla para mesclagem em lote, menu `"Agrupar com..."` e cards rápidos de sugestão de fusão (`suggested_merges`).
- **Armazenamento e Manutenção:** Seção dedicada em *Configurações & Modelos* com diagnóstico do cache de indexação, estatísticas de ativos desconectados e botão **`Limpar arquivos de indexação não utilizados`**.

---

## Aceleração GPU Híbrida (`CUDA 13 → DirectML → CPU`)

O UltraVision adota a estratégia **Híbrido Inteligente**:

1. **Prioridade Automática CUDA:** Nos modos `Auto` e `Cuda`, o sistema detecta hardware NVIDIA (`detect_nvidia_cuda_hardware`) e valida a integridade das DLLs em `models/cuda/` (ORT CUDA 13 + cuDNN 9 + bibliotecas CUDA Toolkit). Estando presentes, inicializa com `SetDllDirectoryW` e `preload_dylibs()`.
2. **Fallback Transparente:** Na ausência de GPU NVIDIA compatível ou runtime CUDA completo, o motor direciona a execução automaticamente para **DirectML GPU** e, em último caso, para **CPU**.
3. **Troca em Runtime:** Em *Configurações & Modelos*, o usuário pode alternar entre provedores. Caso o pacote CUDA não esteja presente em máquina NVIDIA, o app efetua o download em segundo plano e apresenta o botão **`🔄 Reiniciar UltraVision em CUDA agora`**.

---

## Instaladores Windows (Inno Setup 6)

O script [installer/build-installer.ps1](file:///e:/projetos/ultavision-max/installer/build-installer.ps1) gera 3 variantes em `dist/`, preservando integralmente os dados do usuário em `%LOCALAPPDATA%\UltraVision` e atualizando versões anteriores *in-place*:

| Variante | Artefato Gerado | Tamanho | Perfil & Conteúdo |
|---|---|---|---|
| **Offline 100% CUDA** | `dist\UltraVision-Setup-CUDA.exe` | **2.606,23 MB** (~2,61 GB) | Pacote completo autocontido com todos os modelos e runtime CUDA 13 + cuDNN 9 + DirectML + CPU. |
| **Offline DirectML + CPU** | `dist\UltraVision-Setup.exe` | **1.514,13 MB** (~1,51 GB) | Pacote completo com modelos, otimizado para qualquer GPU Windows via DirectML e CPU, sem embarcar DLLs CUDA. |
| **Online Híbrido** | `dist\UltraVision-Setup-Online.exe` | **19,07 MB** | Instalador leve que executa `uv-cli setup --auto-cuda` durante a instalação para baixar os pesos e provisionar CUDA apenas se detectar GPU NVIDIA. |

Comando para gerar todas as variantes:
```powershell
.\installer\build-installer.ps1 -Variant All
```

---

## Qualidade, Compilação e Suíte de Testes Verificada

O repositório está 100% verificado e em conformidade estrita com todos os padrões de engenharia:

- **Verificação Estrita:**
  ```powershell
  cargo check --workspace --all-targets
  ```
  *Resultado:* **0 errors, 0 compiler warnings, 0 manifest warnings**.

- **Build de Release:**
  ```powershell
  cargo build --release -p uv-app -p uv-cli
  ```
  *Resultado:* **0 errors, 0 warnings**.

- **Suíte de Testes Automatizados:**
  ```powershell
  cargo test --workspace -- --test-threads=1
  ```
  *Resultado:* **89 passed; 0 failed; 0 ignored** em todos os crates do workspace:
  - **26/26** testes em `crates/uv-app` (9 testes unitários + 9 testes de integração/spikes + 8 testes de backend e UI).
  - **21/21** testes em `crates/uv-ml` (incluindo **9/9** testes de inferência real em hardware GPU CUDA e DirectML).
  - **9/9** testes em `crates/uv-ingest` (pipeline de ingestão em estágios, faces, duplicação e reindexação).
  - **6/6** testes em `crates/uv-search` (parser sem censura, busca híbrida, ordenações e normalização PT-BR).
  - **6/6** testes em `crates/uv-index` (KNN vetorial, fusão RRF, personalizador e isolamento de modelos).
  - **6/6** testes em `crates/uv-media` (thumbnails 256/1024, detecção de cenas, pHash, EXIF e FFmpeg sidecar).
  - **5/5** testes em `crates/uv-core` (traits de domínio, Matryoshka 768d e tokens de cancelamento).
  - **4/4** testes em `crates/uv-platform` (file watcher em tempo real, tray, volumes e single instance).
  - **3/3** testes em `crates/uv-db` (persistência SQLite WAL, migrações e FTS5).
  - **3/3** testes em `crates/uv-cli` (comandos de setup, métricas e inspeção de pessoas/duplicatas).

---

## Execução e Comandos CLI

### Executar a interface gráfica em desenvolvimento
```powershell
$env:RUST_LOG="info,uv_app=debug,uv_search=debug,uv_ingest=debug,uv_ml=debug"
cargo run --profile dev-fast -p uv-app
```

### Comandos da CLI (`uv-cli`)
```powershell
# Provisionar modelos e auto-detectar aceleração NVIDIA CUDA
cargo run --release -p uv-cli -- setup --models-dir models --auto-cuda --strict --json

# Verificar integridade do banco SQLite e migrações
cargo run -p uv-cli -- db check --library .\minha-biblioteca --json

# Indexar pasta de fotos/vídeos
cargo run -p uv-cli -- index --library .\minha-biblioteca --root D:\Fotos --profile full

# Executar busca híbrida com reranker
cargo run -p uv-cli -- search "cachorro na praia" --library .\minha-biblioteca --mode deep --json
```

---

## Documentação Técnica do Projeto

- [docs/implementation_plan.md](file:///e:/projetos/ultavision-max/docs/implementation_plan.md) — Plano consolidado de arquitetura, contratos e changelog técnico completo.
- [docs/gate-m0.md](file:///e:/projetos/ultavision-max/docs/gate-m0.md) — Relatório formal de aprovação do Gate M0 e validação de critérios D1–D10.
- [docs/ultravision-m0-spec.md](file:///e:/projetos/ultavision-max/docs/ultravision-m0-spec.md) — Especificação técnica baseline do Marco M0.
- [docs/adr/ADR-001-architecture.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-001-architecture.md) — Isolamento de crates e fronteira `AppService`.
- [docs/adr/ADR-002-database-and-vectors.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-002-database-and-vectors.md) — SQLite WAL, vetores Matryoshka e coerência por `scene_id`.
- [docs/adr/ADR-003-ui-gpui-and-video.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-003-ui-gpui-and-video.md) — Gate de interface e evolução arquitetural para `eframe`/`egui`.
- [docs/adr/ADR-004-hybrid-cuda-and-installers.md](file:///e:/projetos/ultavision-max/docs/adr/ADR-004-hybrid-cuda-and-installers.md) — Arquitetura híbrida CUDA 13 / DirectML / CPU, troca em runtime e 3 instaladores.
- [docs/benchmarks/2026-11-12-m0-bench.md](file:///e:/projetos/ultavision-max/docs/benchmarks/2026-11-12-m0-bench.md) — Benchmarks históricos de throughput e latência.
