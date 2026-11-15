# Progresso da implementação — UltraVision

> **Plano:** [`../PLANO.md`](../PLANO.md)
> **Branch:** `ultravision-opencode`
> **Regra:** este diretório é o único lugar de andamento. O plano não registra progresso.

## Status por fase

| Fase | Objetivo | Estado | Tarefas | Concluídas |
|---|---|---|---|---|
| F0 | Integridade de dados e gate confiável | concluída | 19 | 19 |
| F1 | Responsividade sobre JSON | em andamento | 15 | 8 |
| F2 | SQLite como armazenamento único | em andamento | 20 | 18 |
| F3 | Qualidade de busca, tags e conteúdo sem censura | em andamento | 10 | 1 |
| F4 | Throughput de indexação | pendente | 8 | 0 |
| F5 | UX e produto | pendente | 14 | 0 |
| F6 | Backlog | pendente | 10 | 0 |

Atualizar a contagem sempre que uma tarefa mudar de estado. Uma fase só fecha quando o critério de saída do plano for medido e registrado em `metricas.md`.

## Arquivos

| Arquivo | Uso |
|---|---|
| `fase-0.md` … `fase-6.md` | Estado tarefa a tarefa |
| `metricas.md` | Linha de base e medições por fase |
| `decisoes.md` | Decisões do usuário e desvios aprovados |
| `achados.md` | Problemas descobertos fora do escopo |

## Estados permitidos

- `pendente`
- `em andamento`
- `feito`
- `bloqueado`
- `cancelado` (só com decisão registrada em `decisoes.md`)

## Fluxo de uma tarefa

1. Orquestrador escolhe a próxima tarefa respeitando dependências e arquivos livres.
2. Orquestrador escreve um briefing autocontido para o agente executor.
3. Executor implementa em um commit com o ID no assunto.
4. Orquestrador lê o diff, roda `cargo fmt`, `cargo check`, `cargo clippy` e os testes do crate.
5. Se o aceite falhar, a tarefa volta para `em andamento` com a observação.
6. Se passar, o orquestrador marca `feito`, registra commit e verificação e atualiza `metricas.md` quando aplicável.

## Definição de pronto

- Código + testes.
- `cargo fmt` e `clippy -D warnings` limpos no crate.
- Diff revisado pelo orquestrador.
- Nenhum dado sintético gravado em produção.
- Proveniência registrada quando gera artefato de IA.
- Documentação afetada atualizada.
- Entrada neste diretório atualizada.

## Foco atual

**Fase 0 — gate confiável.**

Gate local verde desde `facfe50` (`cargo xtask ci`).

Próximas tarefas recomendadas, em ordem:

**Fase 0 concluída em 2026-11-14** (gate local verde, baseline registrada).

Foco atual: **Fase 1 — responsividade**.

1. `F1.1` — modularizar `service.rs`/`ui.rs`
2. `F1.14` + `F1.8` — nome de arquivo fora do blob e parser de filtros
3. `F1.5` + `F1.6` — busca em thread própria, debounce e relevância
4. `F1.2` + `F1.3` + `F1.4` — resumo, snapshot `Arc` e cache de IDs
5. `F1.7` — filtros unificados
6. `F1.9`–`F1.15` — miniaturas, visualizador, player, persistência, scan e benchmark

Feitas: `F0.11` (`d52cace`), `F0.14` (`c788fcc`), `F0.12` (`9158496`), `F0.13` (`facfe50`), `F0.17` (`825e41b`), `F0.1` (`4578c81`), `F0.4`+`F0.10` (`39f73cd`), `F0.7`+`F0.19` (`8077bc8`), `F0.8` (`8d3fe0d`), `F0.9` (`f542553`), `F0.2` (`3d1c1da`), `F0.3` (`5565ba7`), `F0.5` (`fe0f89b`), `F0.6` (`968e0b1`), `F0.16` (`4cf57c9`), `F0.18` (`3e6e7f5`).

Depois: `F0.1`, `F0.4`, `F0.10`, `F0.7`, `F0.19`, `F0.8`, `F0.9`, `F0.2`, `F0.3`, `F0.5`, `F0.6`, `F0.16`, `F0.18`.

## Regras de coordenação

- Uma tarefa por agente.
- Dois agentes não editam o mesmo arquivo ao mesmo tempo.
- `service.rs` e `ui.rs` são seriais até `F1.1`.
- Tarefa `H` que falhar duas vezes vai para `S`.
- Sem push e sem merge em `main` sem pedido.
- Achado novo vai para `achados.md`, não para o meio da tarefa.
