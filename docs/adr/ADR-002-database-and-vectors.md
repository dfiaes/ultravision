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
   - O truncamento de `768d` para `256d` no EmbeddingGemma 2 passa obrigatoriamente por re-normalização L2 unitária (`truncate_l2_normalize_and_quantize_i8`) antes da quantização simétrica para `int8[256]`.
   - O índice rápido de busca varre `256d int8` (com `over-fetch` mínimo de `max(k * 5, 50)` e filtro estrito por `model_id`).
   - Os vetores completos `fp16[768]` ficam armazenados em `vec_full_blobs` (`WITHOUT ROWID`), permitindo re-ranking de alta precisão no Top-K via point-lookup por `rowid` sem inflar o índice de varredura em RAM.

4. **Coerência temporal direta via `scene_id`:**
   - `transcript_segments`, `ocr_blocks` e `faces` possuem `scene_id INTEGER REFERENCES scenes(id) ON DELETE SET NULL`, permitindo interseções compostas (ex.: pessoa + ação/cena + fala) por índice B-Tree exato e boost na fusão RRF (`k = 60`).

## Consequências

- **Positivas:** Baixo consumo de RAM no índice vetorial, preservação de `Recall@10` com Stage-2 768d, escritas concorrentes sem travar interações do usuário e remoção em cascata consistente por `asset_id`.
- **Negativas:** Necessidade de manter `vec_map`, `vec_full_blobs` e tabelas FTS5 sincronizados transacionalmente nos repositórios de `uv-db`.
