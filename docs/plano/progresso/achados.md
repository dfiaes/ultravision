# Achados

> Problemas descobertos durante a execução que ainda não têm tarefa.
> O orquestrador decide se viram tarefa nova, backlog ou decisão.

| # | Data | Achado | Evidência | Impacto | Destino |
|---|---|---|---|---|---|
| A1 | 2026-11-14 | O clippy do workspace tinha ~30 erros adicionais em `uv-app`/`uv-cli`, escondidos atrás da falha de compilação de `uv-ml` | `cargo clippy --workspace --all-targets -- -D warnings` | O gate não fecharia corrigindo só os 12 de `uv-ml` | Absorvido por `F0.12` (escopo estendido ao workspace) |
