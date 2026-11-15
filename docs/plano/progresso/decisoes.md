# Decisões

> Toda decisão do usuário ou desvio aprovado do plano entra aqui com data e motivo.
> Sem decisão registrada, o orquestrador segue a recomendação do plano.

| # | Data | Decisão | Motivo | Impacto |
|---|---|---|---|---|
| O1 | 2026-11-14 | Estender `F0.12` de `uv-ml` para o workspace inteiro | Erros em `uv-app`/`uv-cli` só apareceram depois que `uv-ml` compilou; o aceite da fase exige clippy limpo | Correções mecânicas em 4 crates; nenhuma renuneração |
| O2 | 2026-11-14 | D7: adiar o CI remoto para `F6.11` e entregar `xtask ci-local` + hook de pré-push | Repositório sem remote Git, sem `gh` e sem `.github/workflows` | Gate local herméticos; CI remoto não bloqueia a Fase 0 |
| O3 | 2026-11-14 | Eventos de scan carregam `library_dir` em vez de `library_id` | `LibraryId` é sempre `lib-1` no catálogo atual, então não distingue bibliotecas | Invalidação por geração + diretório; coberto por teste de troca durante scan |
| D11 | 2026-11-14 | Fases 0–5 são o compromisso; F6 é backlog condicional | Decisão do usuário: F6 só entra se sobrar item diretamente ligado | Escopo de entrega e fechamento |
| D12 | 2026-11-14 | Rotulagem da avaliação: manual no app + dinâmica por IA, sem vocabulário fixo e sem censura, com termos adultos, gírias PT-BR e inglês | Decisão do usuário; os rótulos dele são indispensáveis para a F3.1 | Altera F3.1, F3.3 e F3.4 |
| O4 | 2026-11-15 | `F1.5` mantém a busca no ator, com debounce de 250 ms, cancelamento e cache de tokens/IDF; a thread própria fica para depois | Evita refatorar o compartilhamento do catálogo antes de `F1.3`; p95 de 65,8 ms em 10k já atende ≤ 150 ms | Worker dedicado entra em `F2.6`, com o `SearchOrchestrator` |

## Pendentes

| # | Decisão | Recomendação | Bloqueia |
|---|---|---|---|
| D1 | Tamanho-alvo da biblioteca | 50k como meta; 200k como teto de projeto | Fases 1–2 |
| D2 | Migrar o catálogo atual ou reindexar | Importar dados do usuário; IA legada como `legacy_unverified`; reindexar tudo na F3 | F2.3 |
| D3 | Modelos dentro de 6 GB de VRAM | SigLIP 2 + tagger zero-shot + decoder Florence-2 + BGE; um modelo pesado por vez | F3.3, F3.5, F4.8 |
| D4 | Regra de `cfg` | Mover para `uv-platform`; exceção estreita para DLL do ORT | F0.13 |
| D5 | HEIC/AVIF | FFmpeg sidecar; se ausente, sem preview | F0.9 |
| D6 | Windows-only | Sim, por enquanto | F0.13, F6 |
| D8 | Distribuição/licença dos modelos | Download sob demanda + hash; bundle offline opcional | F3.2, F3.5 |
| D9 | Hardware de referência | Windows 11, 16 GB, RTX 3060 6 GB, NVMe | Fases 1–4 |
| D10 | Conteúdo adulto | Score local, filtro opcional desligado por padrão | F3.8 |
