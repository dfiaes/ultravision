# Fase 2 — SQLite como armazenamento único

**Objetivo:** o app passa a usar `uv-db`/`uv-index`/`uv-search`; `library.json` vira exportação/backup.

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F2.1 | Migração `0002`: proveniência/status por etapa, `asset_tags` com `source`/`confidence`/`model_id`, embeddings de rosto, legenda/tags no `asset_fts` | S | feito | ae4bd07 | migração v2; testes `uv-db`/`uv-cli`; `schema_version=2` | Rostos já em `vec_face`; legenda adicionada ao FTS |
| F2.2 | Repositórios e testes para os campos novos; migração idempotente e reversível | S | feito | bc3e45d | migração v3; `StageStatusRepo`; `model_id` em tags; legenda no FTS; testes | Down migration explícita ainda pendente |
| F2.3 | Importador `library.json` → `library.db`: dry-run, idempotente, preserva notas/favoritos/tags manuais/pessoas/rostos fixados; IA legada como `legacy_unverified`, fora do FTS/ranking; JSON como backup; relatório de contagens | S | feito | b3e8d80 | teste end-to-end idempotente; `xtask ci` verde | Importador no `uv-cli` |
| F2.4 | Serviço grava pelo `DbWriterActor`; `LibraryCatalog` em memória deixa de ser fonte de verdade; transações e `busy_timeout` | S | feito | 3e0a9bf | store DB + `open_library`/`persist_catalog`; `xtask ci` verde | Gravação em transação direta; `DbWriterActor`/incremental em F2.12; cenas/OCR/transcrição em F2.14 |
| F2.5 | Grade paginada por consulta leve (keyset, não `OFFSET`); detalhes sob demanda no inspetor | S | feito | 3c82c58 | páginas 2/2/1; `paged_assets`; botão “Carregar mais”; teste | Busca não paginada; prefetch automático e detalhes sob demanda pendentes |
| F2.6 | Busca do app passa pelo `SearchOrchestrator`; remover a busca BM25/vetorial duplicada; avaliar o caminho do app, não só o CLI | S | feito | b8ebb93 | orquestrador no modo DB; ids remapeados; teste DB-only; `xtask ci` verde | Fallback JSON mantido; busca ainda síncrona no ator |
| F2.7 | Vetores em matriz contígua f16 por espaço, carregada sob demanda; interface pronta para ANN; orçamento de memória documentado | S | feito | 4da5065 | matriz f16 + cache LRU 512 MiB; kNN matricial; testes; `xtask ci` verde | 768d ≈ 1.556 B/linha; fallback SQL com bug f32/i8 (F2.15) |
| F2.8 | Unificar ingestão no `IngestOrchestrator` com fila `jobs`, leases e retomada | S | feito | f693b49 | scan DB pelo orquestrador; retomada de leases; 4 testes; `xtask ci` verde | Estágios não gravados (F2.16); legenda/tags e flags por estágio no caminho legado |
| F2.9 | Exportar/importar biblioteca e backup do banco; verificação de integridade | H | feito | c285518 | `db backup`/`restore` + `export-json`; round-trip e backup corrompido; `xtask ci` verde | Restore exige schema igual; cenas/OCR/transcrição fora do export (F2.14) |
| F2.10 | Testes de concorrência/corrupção: WAL, dois leitores + escritor, `busy_timeout`, fila com backpressure, crash no meio da escrita, `integrity_check` e restauração | S | feito | f4fa84d | filas bounded; 5 testes; tempos estáveis; `xtask ci` verde | `write_bulk` responde antes do COMMIT (F2.17) |
| F2.11 | Modo sombra: gravar no DB e comparar contagens/consultas com o JSON; cortar o JSON só após N execuções com divergência zero | S | cancelado | — | — | Cancelada por D23: corte imediato após importação |
| F2.12 | `DbWriterActor` + gravação incremental: não sincronizar o catálogo inteiro a cada persist; fila interativa/bulk, `busy_timeout` e testes | S | feito | 954bd49 | writer único; `save_assets` 1 asset ≈1,0 ms vs save 50 ≈33 ms; 3 testes; `xtask ci` verde | JSON completo ainda reescrito por edição (F2.18); poda só no save estrutural |
| F2.13 | Persistir `preview_unavailable` e `locked_person`; corrigir o mapeamento de `bbox` (largura/altura vs x2/y2) no importador/store; migração 0004 e testes | S | feito | 6c99111 | migração v4; round-trip preserva flags e bbox; `xtask ci` verde | DBs antigos precisam de reimportação para corrigir geometria |
| F2.14 | Round-trip de cenas, OCR e transcrições no DB e no importador (repos de listagem) | S | feito | 1a255cc | repos de listagem/delete; round-trip idempotente; import com quarentena; `xtask ci` verde | bbox/confiança do OCR preservados em F2.20; `transcript_words`/`scene_id` só na reindexação |
| F2.15 | Corrigir o fallback SQL de vetores: `vec_visual` grava f32[768] mas o stage-1 compara `blob.len() == i8 dim`; decodificar por tamanho e cobrir com teste | S | feito | 28a65ba | decodifica i8/f16/f32 pelo tamanho; 4 testes; `xtask ci` verde | Filtro `m.dim = q.dim` ainda bloqueia 768d×256d (F2.19) |
| F2.16 | Gravar `asset_stage_status` no `IngestOrchestrator` (status/modelo/provider/modo por etapa) e recarregar vetores com proveniência `done`; teste de round-trip do scan DB | S | feito | 8283a74 | estágios `running/done/skipped/failed`; vetor recarregado; 4 testes; `xtask ci` verde | `tags` via `embed_text`; tagger VLM pendente (F3.3) |
| F2.17 | Garantir “reply ⇒ durável” no `DbWriterActor`: responder ao produtor só depois do `COMMIT` do micro-lote (ou reenviar erro de commit); teste com falha de commit | S | feito | 3aef383 | `Reply` adiado pós-COMMIT; 2 testes; `xtask ci` verde | Produtor sequencial de bulk deixa de coalescer |
| F2.18 | Não reescrever `library.json` inteiro a cada edição no modo DB: marcar dirty e exportar pelo debounce existente (F1.12), mantendo o DB imediato | S | feito | fce3639 | debounce 5 s + flush no shutdown; 2 testes; `xtask ci` verde | Tick de 5 s sem teste dedicado (coberto por flush) |
| F2.19 | Matryoshka no fallback SQL: aceitar `m.dim >= q.dim`, truncar/renormalizar a linha e cobrir 768d×256d com teste comparando com a matriz | S | feito | 269b723 | 4 testes; fallback vs matriz Δcos < 1e-3; `xtask ci` verde | Fallback não deduplica por asset no stage-1 |
| F2.20 | Preservar bbox/confiança/idioma do OCR e idioma da transcrição no round-trip; evitar que `save_assets` sobrescreva evidência real com defaults | S | feito | f185302 | bbox/confiança/lang no snippet; round-trip e `save_assets` testados | `model_id` por bloco de OCR e `transcript_words`/`scene_id` pendentes |

## Aceite (50k sintéticos, hardware D9)

- [ ] Abrir em ≤ 2 s.
- [ ] RAM ≤ 800 MB.
- [ ] Gravar uma mídia em ≤ 5 ms.
- [ ] Busca p95 ≤ 150 ms.
- [ ] Migração sem perda; contagem de notas/favoritos/tags/pessoas/rostos fixados idêntica.
- [ ] Artefatos `legacy_unverified` não aparecem no FTS/ranking.
- [ ] `PRAGMA integrity_check` ok após crash simulado.
- [ ] Divergência zero no modo sombra antes do corte.
