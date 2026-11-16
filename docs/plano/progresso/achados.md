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
| A6 | 2026-11-15 | Assets “detached” aparecem nas páginas do DB, mas não em `snapshot.assets` | `AssetRepo::list_page` não filtra status/detached | Grade e inspetor podem divergir | `F1.2`/`F2.5` follow-up |
| A7 | 2026-11-15 | Com busca ativa, a grade volta ao catálogo completo; resultados não são paginados | `filtered_assets` usa `assets` quando há query | Busca em 50k ainda não é paginada | `F2.6` follow-up |
| A8 | 2026-11-15 | Páginas não carregam vetores/embeddings nem OCR/transcrição/cenas; detalhes sob demanda pendentes | `CatalogDbStore::load_page` | Inspetor limitado no modo DB | `F1.2` |
| A9 | 2026-11-15 | Fallback SQL de vetores compara BLOB f32[768] com dimensão i8 e devolve zero candidatos; a matriz f16 funciona | `uv-index` stage-1 | Busca vetorial por linha quebrada fora do fast path | Resolvido em `F2.15` |
| A10 | 2026-11-15 | `IngestOrchestrator` não grava `asset_stage_status`; após reload do scan DB os estágios ficam `Pending` e o vetor não volta ao catálogo em memória | `uv-ingest` não usa `StageStatusRepo` | Proveniência ausente viola a regra “nada como real sem evidência” | Resolvido em `F2.16` |
| A11 | 2026-11-15 | Scan DB não recalcula duplicatas/best-shot; watcher ainda dispara varredura completa e `force_reprocess` segue no caminho legado | `uv-app` scan DB | UI sem grupos atualizados no modo DB | `F4.5`/`F5.12` |
| A12 | 2026-11-15 | `write_bulk` responde ao produtor antes do `COMMIT` do micro-lote; falha de commit não chega ao chamador | `DbWriterActor` | Contrato “resposta = durável” não vale para bulk | Resolvido em `F2.17` |
| A13 | 2026-11-15 | `persist_assets` exporta `library.json` inteiro a cada edição; em 50k o backup vira o custo dominante do clique | `uv-app` persist_assets | Gravação de uma mídia pode passar de 5 ms | Resolvido em `F2.18` |
| A14 | 2026-11-15 | Fallback SQL filtra `m.dim = q.dim`; consulta 256d não alcança linhas 768d fora da matriz residente | `uv-index` `load_filtered_candidates` | Busca vetorial do orquestrador perde hits no modo DB | Resolvido em `F2.19` |
| A16 | 2026-11-16 | Ingestão de 1.000 fotos medida em 493,6 s (2,03 img/s) no release; a linha de base F0 era 14,15 img/s com outro pipeline (sem tag e outro provider) | `uv-cli bench ingest` / `docs/benchmarks/2026-11-16-f4-ingest-1k.json` | A meta de 2× da F4 não foi demonstrada; custo do tag/caption e provider default precisam ser isolados | `F4.9` |
| A17 | 2026-11-16 | O seletor de pastas entrega `\\?\E:\...`; o DB gravava `root://?/...` e a UI recebia `//?/E:/...`, quebrando miniaturas, abrir e “Revelar no Explorer” (caía em Documentos) | `db_store::location_for`/`root_volume_id`, `show_in_os_explorer` | Mídias indexadas sem preview e não abríveis | Resolvido em `F5.15` |
| A18 | 2026-11-16 | `CatalogDbStore::load` recriava raízes a partir de qualquer volume `root:`/montagem, ressuscitando pastas removidas/ejetadas e adicionando `E:\download` quando só `E:\download\pt1` foi registrada | `db_store::load` + falta de poda de volumes | Bibliotecas com raízes fantasma e scans de 60k arquivos | Resolvido em `F5.16` |
| A19 | 2026-11-16 | A grade mostrava `pending` sem preview, `missing` e `ignored` como cards vazios; “N prontas” só chegava no próximo asset concluído | `AssetRepo::list_page`/`counts`, evento de progresso | Grade com “sujeira” e sensação de que o fast lane não existe | Resolvido em `F5.17` |
| A15 | 2026-11-16 | `target/` chegou a 38,6 GB com perfil morto: `build/` (17,9 GB) e `incremental/` (13,0 GB) sobreviveram sem `deps/` e `.fingerprint/`, então nada era reaproveitável; `build/uv-app/<hash>` acumulou ~320 diretórios de builds antigos | medição em `target/` em 2026-11-16 | Disco de desenvolvimento quase esgotado (15,4 GB livres em E:) sem ganho de cache | Regra 11 + Apêndice 8.4 (D28); `target/` removido |
