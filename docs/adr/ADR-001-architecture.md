# ADR-001: Arquitetura de Crates, Fronteira `AppService` e Portabilidade

- **Status:** Aceito (2026-11-12)
- **Contexto:** O UltraVision é um aplicativo desktop local-first em Rust que combina UI de alta performance, persistência SQLite/FTS5/vetores, decodificação de mídia, inferência ONNX e integração com o sistema operacional. O Marco M0 inclui um Gate de 4 semanas para validar GPUI no Windows; caso o GPUI falhe em critérios estruturais (D5/D6), a camada de UI deve poder ser substituída por Tauri v2 sem reescrever o motor.

## Decisão

1. **Isolamento estrito do núcleo (`uv-core`):**
   - `uv-core` não depende de nenhum outro crate do workspace e é proibido de importar `rusqlite`, `ort`, `gpui` ou usar `#[cfg(windows)]`.
   - Define tipos base (`AssetId`, `SceneId`, `PersonId`, `TsMs`, `ModelId`, `CancelToken`), erros (`UvError`), matemática pura (truncamento Matryoshka + quantização `i8`) e 17 traits de domínio (`Embedder`, `VectorIndex`, `MediaProbe`, `VideoDecoder`, `FileWatcher`, `VolumeProvider`, `ShellIntegration`, etc.).

2. **Fronteira assíncrona `AppService` (`uv-core::service` ↔ `uv-app`):**
   - A UI (`uv-app`) não executa SQL diretamente e não importa `rusqlite` nem `uv-db`.
   - Toda comunicação ocorre via `AppCommand` e `AppEvent` (com entrega de `SearchPartial` em ≤ 100 ms), desacoplando completamente a interface gráfica dos motores `uv-search` e `uv-ingest`.

3. **Isolamento de plataforma (`uv-platform`):**
   - Nenhum crate fora de `uv-platform` pode conter `#[cfg(windows)]` ou `#[cfg(target_os = ...)]`, regra auditada automaticamente por `cargo xtask ci`.
   - `uv-platform` encapsula enumeração de volumes Win32 + marcador `.uv-volume`, `FileWatcher` via `notify` com coalescing e `ShellIntegration` (`explorer.exe /select,`, bandeja e mutex `Local\UltraVision-*`).

4. **Pipeline de ingestão idempotente (`uv-ingest`):**
   - Máquina de estados persistida em SQLite (`jobs`) com renovação de lease, recuperação após crash e detecção de movimentação/renomeação via `quick_hash` + `content_hash` (`xxh3_128`), evitando reprocessamento de IA quando arquivos são apenas movidos ou renomeados.

## Consequências

- **Positivas:** Substituição segura de GPUI por Tauri v2 ou `eframe`/`egui` (adotado na entrega de produção), portabilidade futura para macOS/Linux concentrada em `uv-platform`, e testes unitários/integração do núcleo sem dependência de janela ou GPU.
- **Negativas:** Maior número de traits e DTOs na fronteira `uv-core` ↔ `AppService`, mitigado por automação de arquitetura em `xtask ci`.

## Nota de Evolução Consolidada (2026-11-14)

1. **Camada de UI em Produção (`uv-app`):** Entregue com **`eframe 0.31` / `egui 0.31`**, mantendo estritamente o isolamento da fronteira `AppService` (`flume`), sem dependências diretas de `rusqlite` ou `ort` na camada visual.
2. **Ingestão em 2 Estágios:** Pipeline assíncrono particionado entre Estágio 1 (metadados, miniaturas `256`/`1024`, cenas, vetores visuais `768d`, OCR e faces) e Estágio 2 (ASR integral com `ParakeetTranscriber` + VLM com `UncensoredCaptioner`), com rastreamento fino de flags de conclusão por recurso e status `is_asset_fully_indexed`.
3. **Plataforma e Watcher:** `uv_platform::NotifyFileWatcher` com monitoramento automático ativado por padrão (`watch_directories_auto: true`), coordenado de forma não-destrutiva com o gerenciamento de volumes e detached assets.
4. **Verificação:** 89 testes verdes no workspace (`cargo test --workspace -- --test-threads=1`), 0 erros e 0 warnings no build release (`cargo build --release -p uv-app -p uv-cli`).
