# ADR 0001 — Fronteira de código de plataforma

- **Status:** aceito
- **Data:** 2026-11-14
- **Contexto:** tarefa `F0.13` do plano (`docs/plano/PLANO.md`)

## Contexto

O `xtask ci` proíbe `#[cfg(windows)]` e `#[cfg(target_os = ...)]` fora do crate `uv-platform`. Na linha de base havia 8 violações:

- `uv-ml/src/ort_runtime.rs`: 5 (import de `CommandExt`, `CREATE_NO_WINDOW`, `creation_flags` e `SetDllDirectoryW`);
- `uv-ml/src/ocr.rs`: 2 (`creation_flags` nos dois caminhos do Windows.Media.Ocr);
- `uv-app/src/service.rs`: 1 (ejeção de volume via PowerShell).

## Decisão

Mover o código dependente de plataforma para `uv-platform` em vez de abrir exceções no `xtask`:

- `uv_platform::configure_no_window(&mut Command)` — esconde o console no Windows; no-op nos demais sistemas;
- `uv_platform::set_dll_directory(&Path)` — chama `SetDllDirectoryW` no Windows; no-op nos demais;
- `uv_platform::eject_drive(&str)` — ejetor via shell do Windows.

`uv-ml` passa a depender de `uv-platform`. O `xtask` continua sem exceções e a regra permanece simples: só `uv-platform` pode conter `cfg` de plataforma.

## Consequências

- A carga de DLL do ONNX Runtime deixou de justificar uma exceção no `xtask`; o `unsafe` ficou confinado ao `uv-platform`.
- Qualquer novo código de SO deve ir para `uv-platform`, não para `uv-ml`, `uv-app` ou `uv-media`.
- Se uma exceção for inevitável no futuro, ela deve ser uma lista explícita de arquivos no `xtask`, com justificativa e referência a este ADR — nunca uma regra ampla.
- `eject_drive` mantém o comportamento anterior: só retorna erro se o processo do PowerShell não puder ser iniciado. A verificação do exit code e a ejeção condicional ficam para `F0.3`.
