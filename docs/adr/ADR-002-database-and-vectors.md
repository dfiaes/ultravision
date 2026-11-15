# ADR-002: Persistência SQLite WAL, Vetores Matryoshka e Coerência Temporal

- **Status:** Aceito (2026-11-12)
- **Contexto:** O UltraVision precisa catalogar dezenas de milhares de fotos, vídeos e áudios localmente em SSDs de desktop, suportando buscas híbridas (< 150 ms p95) com filtros estruturados, busca lexical PT-BR sem acentos e busca multimodal (visual, áudio, texto, fala, OCR e rostos), mantendo a UI responsiva durante ingestões em massa.

## Decisão

1. **SQLite WAL + `DbWriterActor` prioritário (`uv-db`):**
   - Banco configurado com `journal_mode = WAL`, `synchronous = NORMAL`, `foreign_keys = ON`, `busy_timeout = 5000`, `page_size = 8192`, `mmap_size = 256 MiB` e `cache_size = -65536`.
   - Como o SQLite WAL permite apenas um escritor por vez, toda escrita passa pelo `DbWriterActor` com fila dupla: `Interactive` (favoritos, ratings, tags, ações de UI) tem prioridade sobre `Bulk` (micro-lotes de ingestão), evitando bloqueios de UI.
   - Leituras de busca e UI usam conexões dedicadas `?mode=ro`.

2. **Busca lexical FTS5 PT-BR (`unicode61 remove_diacritics 2`):**
   - Tabelas virtuais `asset_fts`, `transcript_fts` e `ocr_fts` sincronizadas na mesma transação dos repositórios, permitindo busca insensível a acentos (`coracao` encontra `coração`).

3. **Matryoshka `768d -> 256d int8` + `vec_full_blobs fp16[768]` (`uv-index`):**
   - O truncamento de `768d` para `256d` (utilizando os pesos multimodais `SigLIP 2 Base 224` com `pooler_output` alinhado) passa obrigatoriamente por re-normalização L2 unitária (`truncate_l2_normalize_and_quantize_i8`) antes da quantização simétrica para `int8[256]`.
   - O índice rápido de busca varre `256d int8` (com `over-fetch` mínimo de `max(k * 5, 50)` e filtro estrito por `model_id`).
   - Os vetores completos `fp16[768]` ficam armazenados em `vec_full_blobs` (`WITHOUT ROWID`), permitindo re-ranking de alta precisão no Top-K via point-lookup por `rowid` sem inflar o índice de varredura em RAM.
   - Segmentos de cenas mantêm vetores visuais completos (`SceneSnippet.visual_vec_f32`) para correspondência temporal exata no vídeo.

4. **Coerência temporal direta via `scene_id`:**
   - `transcript_segments`, `ocr_blocks` e `faces` possuem `scene_id INTEGER REFERENCES scenes(id) ON DELETE SET NULL`, permitindo interseções compostas (ex.: pessoa + ação/cena + fala) por índice B-Tree exato e boost na fusão RRF (`k = 60`).

5. **Gerenciamento de Detached Assets e Flags Granulares:**
   - Ejeção de volume e remoção de raiz transferem registros para `detached_assets`, mantendo o cache de miniaturas preservado no disco.
   - Cada ativo rastreia flags booleanas de progresso por recurso (`vlm_done`, `ocr_done`, `faces_done`, `asr_done`, `scenes_done`) e o estado consolidado `is_asset_fully_indexed`.

## Consequências

- **Positivas:** Baixo consumo de RAM no índice vetorial, preservação de `Recall@10` com Stage-2 768d, escritas concorrentes sem travar interações do usuário, restauração instantânea de ativos desconectados e remoção em cascata consistente por `asset_id`.
- **Negativas:** Necessidade de manter `vec_map`, `vec_full_blobs`, `detached_assets` e tabelas FTS5 sincronizados transacionalmente nos repositórios de `uv-db`.

## Nota de Evolução Consolidada (2026-11-14)

- O pipeline vetorial e lexical foi validado com **SigLIP 2** (768d), **Florence-2** VLM, **Silero VAD + Parakeet TDT ASR**, **PP-OCRv3/Latin** (`thumb_1024`, CTC calibrado em 0.35), clusterização facial multi-protótipo tolerante a poses (**SCRFD 10G + ArcFace R100 512d**) e **BGE-Reranker-v2-m3 Q8** sempre ativo em CUDA nos modos `Fast` (Top-20) e `Deep` (Top-60). Todos os 3 testes de integração de persistência em `uv-db` e 6 testes de vetores em `uv-index` passaram com 100% de sucesso (integrando a suíte de 89 testes do workspace).

## Nota de Evolução (2026-11-15) — F2.10

- As duas filas do `DbWriterActor` passaram de `flume::unbounded` para `flume::bounded`
  (`WriterConfig::interactive_queue_capacity`, padrão 256; `WriterConfig::bulk_queue_capacity`,
  padrão 1024). `write_interactive`, `write_bulk` e `enqueue_bulk` bloqueiam o produtor quando a
  fila enche (backpressure); `DbHandle::try_enqueue_bulk` não bloqueia e devolve
  `UvError::Database("writer bulk queue full")`; `DbHandle::writer_queue_stats` expõe
  `interactive_queued`/`bulk_queued`/capacidades para diagnóstico. A prioridade interativa é
  preservada: a fila interativa é drenada antes de cada micro-lote e o micro-lote commita cedo
  assim que há comando interativo pendente.
- Cobertura em `crates/uv-db/tests/concurrency_tests.rs`: dois leitores `?mode=ro` durante escrita
  em micro-lotes (WAL, contagens monotônicas, sem `database is locked`), espera de `busy_timeout`
  entre escritores concorrentes, backpressure da fila limitada, snapshot com transação aberta
  (crash no meio da escrita) recuperando o último estado commitado, e restauração de backup após
  corrupção de header com `db_check` verde.
