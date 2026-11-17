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
| F6.12 | Reaproveitar artefatos de duplicata exata: nova cópia entra como `duplicate_of` sem rodar modelos | pendente | Design em `docs/duplicatas-e-reorganizacao.md` (F5.24 do doc) |
| F6.13 | Reorganização física com dry-run, move same/cross-volume, journal/undo, watcher gate e preservação de `asset_id` | implementado (fases A-C) | Fase A em `fb87926` (`uv-ingest::move_plan`). Fase B: executor/journal/undo em `uv-ingest::move_executor` (rename atômico same-volume; copy+fsync+hash+delete cross-volume; `AssetRepo::update_location` + FTS por transação; journal JSONL com retenção de 7 dias). Fase C: painel "Organizar...", quarentena `_Duplicatas/<grupo>/`, selo/filtro "Duplicata" e exclusão com guarda da canônica. Fase D (UUID de volume, rede/OneDrive) pendente. |
| F6.14 | Calibrar RRF/MMR/diversidade no conjunto congelado; reduzir resultados quase-duplicados | em andamento | Harness implementado: diversidade pHash/MMR em `uv-index`/`uv-search` (pHash ≤ 4 e MMR λ 0.9 por padrão; quase-duplicatas vão para o fim, nunca são descartadas) e `uv-cli eval calibrate` (sweep de pesos/limiares, exige `frozen.json` + rótulos humanos; pré-rótulos de IA só com `--allow-prelabels` e o relatório é marcado `prelabels`). Calibração real pendente do conjunto congelado revisado (F3.1/F3.12); nenhum número real foi medido. |

## Aceite

Sem aceite próprio. Cada item entra com critério objetivo quando for promovido a tarefa.
