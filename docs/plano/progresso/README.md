# Progresso da implementação — UltraVision

> **Plano:** [`../PLANO.md`](../PLANO.md)
> **Branch:** `ultravision-opencode`
> **Regra:** este diretório é o único lugar de andamento. O plano não registra progresso.

## Status por fase

| Fase | Objetivo | Estado | Tarefas | Concluídas |
|---|---|---|---|---|
| F0 | Integridade de dados e gate confiável | concluída | 19 | 19 |
| F1 | Responsividade sobre JSON | em andamento | 15 | 8 |
| F2 | SQLite como armazenamento único | concluída | 20 | 19 |
| F3 | Qualidade de busca, tags e conteúdo sem censura | concluída | 13 | 13 |
| F4 | Throughput de indexação | concluída (F4.9 aberta) | 12 | 11 |
| F5 | UX e produto | concluída | 25 | 25 |
| F6 | Backlog | em andamento (6 implementados + F6.20 fases 1-4 + F6.22 fases 1-2; F6.14 medido com defaults mantidos; F6.18/F6.19 pesquisados; F6.21 planejado com gate de grill-me) | 22 | 6 |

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
4. Orquestrador lê o diff, roda o **gate rápido** (`docs/gate-rapido.md`): `cargo fmt --check`,
   `clippy`/testes do crate tocado. O `cargo xtask ci` completo fica para fim de fase, release,
   instalador ou merge.
5. Se o aceite falhar, a tarefa volta para `em andamento` com a observação.
6. Se passar, o orquestrador marca `feito`, registra commit e verificação e atualiza `metricas.md` quando aplicável.

## Definição de pronto

- Código + testes focados no comportamento alterado.
- `cargo fmt` e `clippy -D warnings` limpos no crate.
- Teste de regressão para o bug (falha antes, passa depois).
- Diff revisado pelo orquestrador.
- Nenhum dado sintético gravado em produção.
- Proveniência registrada quando gera artefato de IA.
- Documentação afetada atualizada.
- Entrada neste diretório atualizada.
- Gate completo `cargo xtask ci` verde antes de fechar fase/release/instalador.

## Foco atual

**F0–F5 concluídas.** O gate local `cargo xtask ci` está verde e os instaladores v1.0.0 são gerados a partir deste estado.

Próximos passos (backlog condicional, D11):

1. F6.11 — CI remoto (quando houver remote/`gh`).
2. F6.x — ANN/`sqlite-vec`, avaliação real congelada com revisão humana, mapa/lugares (D25) e demais itens do backlog.
3. F1.1–F1.4/F1.7/F1.10/F1.11 — modularização restante, snapshot `Arc`, cache de IDs e filtros unificados.

## Regras de coordenação

- Uma tarefa por agente.
- Dois agentes não editam o mesmo arquivo ao mesmo tempo.
- `service.rs` e `ui.rs` são seriais até `F1.1`.
- Tarefa `H` que falhar duas vezes vai para `S`.
- Sem push e sem merge em `main` sem pedido.
- Achado novo vai para `achados.md`, não para o meio da tarefa.
