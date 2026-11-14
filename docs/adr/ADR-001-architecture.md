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

- **Positivas:** Substituição segura de GPUI por Tauri v2 (se necessário no Gate M0), portabilidade futura para macOS/Linux concentrada em `uv-platform`, e testes unitários/integração do núcleo sem dependência de janela ou GPU.
- **Negativas:** Maior número de traits e DTOs na fronteira `uv-core` ↔ `AppService`, mitigado por automação de arquitetura em `xtask ci`.
