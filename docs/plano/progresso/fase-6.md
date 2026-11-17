# Fase 6 — Backlog

> Itens fora do caminho crítico. Só entram em execução após a Fase 5, salvo decisão registrada em `decisoes.md`.

| ID | Item | Estado | Observações |
|---|---|---|---|
| F6.1 | Testes de ML separados dos herméticos; suite de GPU noturna/opcional | pendente | — |
| F6.2 | Assinatura de código e auto-update | pendente | — |
| F6.3 | Bandeja real do Windows (hoje é só estado em memória) | pendente | — |
| F6.4 | Álbuns e culling (pick/reject), com desfazer | pendente | — |
| F6.5 | Mapa/GPS e agrupamento por local | pendente | — |
| F6.6 | RAW e Live Photos | pendente | — |
| F6.7 | i18n e acessibilidade | pendente | — |
| F6.8 | Índice ANN, somente depois de medir a força bruta em 50k | pendente | — |
| F6.9 | `LICENSE`, `CONTRIBUTING`, `SECURITY` e política de privacidade | pendente | — |
| F6.10 | Crash reporting e telemetria opt-in, desligados por padrão | pendente | — |
| F6.11 | CI remoto (adiado de F0.17; sem remote/`gh`) | pendente | Condicional; ver ADR 0002 |
| F6.12 | Reaproveitar artefatos de duplicata exata: nova cópia entra como `duplicate_of` sem rodar modelos | implementado (fotos) | Migração 0007 + `AssetDuplicateRepo` (com resolução de cadeia/raiz e detecção de ciclo); scan cria cópia Ready com vetor visual/tags/caption e zero jobs; load resolve artefatos do canônico; selo/filtro “Duplicata”, hover com o canônico e guarda contra apagar a canônica. Testes de clone, scan e cadeia passando. Vídeos ainda caem no caminho normal; promoção automática se o canônico for removido externamente continua pendente; `eval`/UI ainda não mostram todos os detalhes do canônico. |
| F6.13 | Reorganização física com dry-run, move same/cross-volume, journal/undo, watcher gate e preservação de `asset_id` | implementado (fases A-C) | Fase A em `fb87926` (`uv-ingest::move_plan`). Fase B: executor/journal/undo em `uv-ingest::move_executor` (rename atômico same-volume; copy+fsync+hash+delete cross-volume; `AssetRepo::update_location` + FTS por transação; journal JSONL com retenção de 7 dias). Fase C: painel "Organizar...", quarentena `_Duplicatas/<grupo>/`, selo/filtro "Duplicata" e exclusão com guarda da canônica. Fase D (UUID de volume, rede/OneDrive) pendente. |
| F6.14 | Calibrar RRF/MMR/diversidade no conjunto congelado; reduzir resultados quase-duplicados | em andamento | Harness implementado: diversidade pHash/MMR em `uv-index`/`uv-search` (pHash ≤ 4 e MMR λ 0.9 por padrão; quase-duplicatas vão para o fim, nunca são descartadas) e `uv-cli eval calibrate` (sweep de pesos/limiares, exige `frozen.json` + rótulos humanos; pré-rótulos de IA só com `--allow-prelabels` e o relatório é marcado `prelabels`). Calibração real pendente do conjunto congelado revisado (F3.1/F3.12); nenhum número real foi medido. |
| F6.15 | Inspetor: limitar largura máxima, quebrar/truncar caminhos e tags, manter scroll próprio e nunca invadir a grade central | implementado (validação visual pendente) | Painel com `min_width=280`/`max_width=420`, caminho truncado e cada tag de IA/manual em linha própria com nome truncado (ações ✎/⬆/✖ continuam disponíveis). O conteúdo não deve mais crescer horizontalmente sobre a grade. Validar em 1024/1440/4K e com tags muito longas; se necessário, reduzir ainda mais o texto de ajuda. |
| F6.16 | Grade: reservar margem para o inspetor e scrollbar; colunas responsivas sem cortar a última coluna | implementado (validação visual pendente) | Cálculo de colunas passou a descontar 18 px da largura útil (grade proporcional, quadrada, lista e cards), cobrindo o card + margem do frame + scrollbar. O inspetor já é um `SidePanel` antes do painel central; o overflow horizontal das tags era o que pintava sobre a grade. Testar redimensionamento com o inspetor aberto/fechado e em 1024/1440/4K; ajustar a margem se o scrollbar do tema mudar. |
| F6.17 | Evidências da busca no card: chips compactos abaixo do nome, sem desperdiçar a linha, com detalhe no hover e resumo "por que apareceu" | implementado (validação visual pendente) | Card da grade virou layout vertical (frame + nome + chips) em vez de herdar o `horizontal` da linha; chips usam `horizontal_wrapped`, no máximo 3 + indicador `+N`, com detalhe no hover e clique para abrir/seek. Isso elimina o “Visual/Texto” empurrado para a direita e o espaço vazio do print. Validar em cards estreitos e com 6 evidências; se faltar contexto, mostrar um resumo textual curto no hover do card. |
| F6.18 | Busca por região: selecionar retângulo na imagem/frame do vídeo e buscar objetos/semelhantes apenas no recorte | pesquisado; desenho registrado | Desenho em [`docs/busca-por-regiao-e-nsfw.md`](../../busca-por-regiao-e-nsfw.md): recorte sob demanda com o mesmo SigLIP 2, bbox normalizada, `asset_regions`/`vec_map` com `ref_kind='region'`, proveniência por `model_id` e busca kNN + RRF com deduplicação por asset. Não indexar regiões em lote por padrão. Implementação pendente: migração 0008, seleção no visualizador/player, recorte/embedding e UI de resultados. |
| F6.19 | Refino NSFW/adulto: partes do corpo, poses, anatomia, idade aparente, ações/interações e falas explícitas, com tagger aberto e contexto | pesquisado; desenho registrado | Desenho em [`docs/busca-por-regiao-e-nsfw.md`](../../busca-por-regiao-e-nsfw.md): camadas sobre o score adulto existente (detector de partes do corpo, SigLIP 2 zero-shot para poses/tipo físico/ações, Florence-2/OCR/ASR para contexto e falas), taxonomia PT-BR/gírias/EN, proveniência por tag e filtro opt-in. NudeNet é AGPL-3.0 (conflito com PyPI); só como pacote opcional após revisão, com Grounding DINO/Florence-2 como alternativas permissivas. Implementação e avaliação humana pendentes; nenhum número real medido. |

## Aceite

Sem aceite próprio. Cada item entra com critério objetivo quando for promovido a tarefa.
