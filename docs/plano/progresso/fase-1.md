# Fase 1 — Responsividade sobre JSON

**Objetivo:** UI fluida e busca correta ainda sobre JSON, preparando a fronteira para a Fase 2.

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F1.1 | Modularizar `service.rs` e `ui.rs` sem mudar comportamento | S | em andamento | f446648, f52be16 | `theme`/`thumb_pool`/`stages`/`persistence` extraídos; actor/scan/search e views pendentes | D13: split pragmático |
| F1.2 | Separar `AssetSummary` de detalhes pesados | S | pendente | — | — | UI nunca recebe vetores |
| F1.3 | Snapshot como `Arc`, 10–20 Hz | S | pendente | — | — | — |
| F1.4 | Cache de IDs filtrados/ordenados | S | pendente | — | — | Invalidar em metadados |
| F1.5 | Busca em thread própria, debounce e cancelamento | S | feito | 41325d4 | debounce 250 ms; cache de tokens por revisão; `xtask ci` verde | Busca permanece no ator (O4); worker dedicado em F2.6 |
| F1.6 | Relevância padrão com consulta ativa | H | feito | f0d7e81 | `xtask ci` verde | Alterna para relevância e restaura a ordem anterior ao limpar |
| F1.7 | Unificar filtros num só predicado | S | pendente | — | — | — | D25: lugares adiados; data/cor/proporção/pessoa/volume seguem |
| F1.8 | Corrigir parser de filtros | S | feito | 830b362 | testes de prefixos; `xtask ci` verde | Ano/tag/deep/ocr/vertical exigem prefixo; pessoa implícita reforça e permanece |
| F1.9 | Pool de miniaturas por bytes/LRU/workers | S | feito | dd9984e | 256 MB; 3 workers; TTL 60 s; `xtask ci` verde | Prioridade explícita ao visível fica para F5 |
| F1.10 | Visualizador com thumb_1024 e decode em worker | S | pendente | — | — | — |
| F1.11 | Player reutiliza textura; aviso sem FFmpeg | H | pendente | — | — | — |
| F1.12 | JSON compacto, 30 s e fim do scan | H | feito | 2978785 | JSON compacto; persist a cada 30 s; `xtask ci` verde | I/O durante scan reduzido |
| F1.13 | Scan por HashMap e mtime/tamanho antes de hash | S | feito | add5c72 | teste de renomeação por hash; `xtask ci` verde | Índices de caminho/tamanho por scan; hash só com candidato de mesmo tamanho |
| F1.14 | Remover filename/path do blob semântico | H | feito | ef86d93 | teste de nomes renomeados; `xtask ci` verde | Bônus lexical de filename separado, peso 0,4 |
| F1.15 | Benchmark de regressão | S | feito | 7e73265 | release 10k: p95 27,5 ms, RSS 168,7 MB; `bench-check` no `ci-local` | GUI real e pior quadro ainda não medidos |

## Aceite

- [ ] Busca não trava; primeiro resultado p95 ≤ 150 ms.
- [ ] Zero clone de vetor no render.
- [ ] Quadro p95 ≤ 33 ms, p99 ≤ 50 ms, pior ≤ 100 ms.
- [ ] RAM 10k ≤ 500 MB.
- [ ] Data, proporção, cor, pessoa, lugar e volume filtram.
- [ ] Relevância padrão com consulta; restaura ordenação ao limpar.
- [ ] Nome de arquivo não é evidência semântica.
- [ ] Benchmark em `metricas.md`.
