# Achados

> Problemas descobertos durante a execução que ainda não têm tarefa.
> O orquestrador decide se viram tarefa nova, backlog ou decisão.

| # | Data | Achado | Evidência | Impacto | Destino |
|---|---|---|---|---|---|
| A1 | 2026-11-14 | O clippy do workspace tinha ~30 erros adicionais em `uv-app`/`uv-cli`, escondidos atrás da falha de compilação de `uv-ml` | `cargo clippy --workspace --all-targets -- -D warnings` | O gate não fecharia corrigindo só os 12 de `uv-ml` | Absorvido por `F0.12` (escopo estendido ao workspace) |
| A2 | 2026-11-15 | `FaceSnippet.bbox[2]/[3]` é largura/altura no app, mas o importador/store os trata como x2/y2 | `import_json.rs`/`db_store.rs` vs `ui.rs` | Rostos no DB podem ter geometria deslocada | Resolvido em `F2.13` |
| A3 | 2026-11-15 | `preview_unavailable` não é persistido no DB; o marcador “sem preview” da F0.9 reseta ao abrir em modo DB | `CatalogDbStore` não tem coluna | Reindexação de HEIC/AVIF pode voltar | Resolvido em `F2.13` |
| A4 | 2026-11-15 | `locked_person` não é reconstruído ao carregar do DB | `faces` não tem flag; `face_feedback('assign')` não é lido | Fusões/atribuições fixadas podem se perder | Resolvido em `F2.13` |
| A5 | 2026-11-15 | Cenas, OCR e transcrições não fazem round-trip no DB (sem repos de listagem) | `db_store.rs` TODO | Perda de evidências ao cortar o JSON | `F2.14` |
