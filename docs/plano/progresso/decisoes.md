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
| D13 | 2026-11-15 | `F1.1` adota split pragmático: `service/` (actor, catalog, scan, search, persistence, stages) e `ui/` (grid, inspector, viewer, settings, theme, thumb_pool) | Decisão do usuário; libera a F2 com menos risco que o split completo | Dois commits: service, depois UI |
| D14 | 2026-11-15 | D2: importar o catálogo atual, manter metadados do usuário e colocar IA legada em `legacy_unverified`; reindexar na F3 | Decisão do usuário; integridade sem perder anotações | F2.3, F3.10 |
| D15 | 2026-11-15 | D1: meta de 50k, teto de projeto 200k | Decisão do usuário | Fases 2–4 |
| D16 | 2026-11-15 | D9: máquina atual (Ryzen 7 5800H, 31,4 GB, RTX 3060 6 GB) como referência, com perfil 16 GB documentado | Decisão do usuário | Benchmarks |
| D17 | 2026-11-15 | D3/D8: SigLIP 2 + zero-shot + Florence-2 + BGE; um modelo pesado por vez; instaladores offline com modelos e variante online | Decisão do usuário | F3.2, F3.3, F3.5, F4.8 |
| D18 | 2026-11-15 | F3.1: rotulagem por IA com revisão rápida do usuário; conjunto de teste congelado; amostra revisada vale como ground truth | Decisão do usuário (não rotulagem manual integral) | F3.1 |
| D19 | 2026-11-15 | F3.3: híbrido zero-shot SigLIP + tags livres de VLM, sem vocabulário fixo e sem censura; PT-BR, gírias e inglês | Decisão do usuário | F3.3, F3.4 |
| D20 | 2026-11-15 | F3.8: score adulto local persistido; filtro `adulto:` opcional e desligado por padrão; consulta livre sem censura | Decisão do usuário | F3.8 |
| D21 | 2026-11-15 | F5.11: saída de áudio real com `cpal`/`rodio`, sincronizada por PTS | Decisão do usuário | F5.11 |
| D22 | 2026-11-15 | CI remoto continua `ci-local` + hook; instaladores v1.0.0 não assinados, com aviso de SmartScreen documentado | Decisão do usuário; sem certificado de assinatura | F0.17, entrega |
| D23 | 2026-11-15 | F2: corte imediato para o SQLite após a importação; `F2.11` (modo sombra) cancelada | Decisão do usuário | F2.4, F2.11 |
| D24 | 2026-11-15 | F4.5: watcher incremental com debounce para add/modify/rename/delete | Decisão do usuário | F4.5 |
| D25 | 2026-11-15 | Lugares adiados: manter GPS lat/lon; mapa e agrupamento por local no F6; F1.7 fica parcial | Decisão do usuário; sem dataset/rede agora | F1.7, F6.5 |
| D26 | 2026-11-15 | F3.1: fila de revisão no app, ~200 mídias e ~50 consultas; IA pré-rotula e o usuário revisa | Decisão do usuário | F3.1 |
| D27 | 2026-11-15 | Manter o bundle offline dos modelos atuais, com avisos de licença no README/instalador | Decisão do usuário | F3.2, F3.5, instaladores |
| D28 | 2026-11-16 | Higiene obrigatória de `target/` ao fim de cada tarefa: nenhum perfil morto ou órfão, orçamento de 60 GB, limpeza só por perfil inteiro (`cargo clean -p` para crate isolado); `models/` e `dist/` fora da auditoria | Decisão do usuário; `target/` chegou a 38,6 GB com ~31 GB já inutilizáveis (sem `deps/` e `.fingerprint/`) e E: com 15,4 GB livres | Regra 11 em 2.2, item na Definição de pronto e Apêndice 8.4; nenhuma renumereração |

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
| D31 | F6.20: escopo do feedback no inspetor/lote e política de dados | Registrar localmente, export explícito, sem telemetria; feedback de um clique + fila ativa; pré-rótulos de IA são bootstrap, não revisão humana; grill-me de UX/dados antes de codar | F6.20 |
| D32 | F6.21: caminho de aprendizado (calibração → reranker → fine-tune neural/embeddings) | Começar por calibração e reranker leve; offline; treino só com `source: human`; promoção manual após dev+test; grill-me de modelo/stack/ganho | F6.21 |
| D33 | F6.22: duplicata de vídeo na busca/avaliação e promoção da cópia | Resolver grupo canônico na UI/avaliação primeiro; promoção quando a canônica sumir; clonar vetores só se necessário; grill-me de UX/avaliação | F6.22 |
| D34 | F6.19: NudeNet vs alternativas permissivas e empacotamento | NudeNet como pacote opcional após revisão AGPL; Grounding DINO/Florence-2 como alternativas; refino gated e opt-in; grill-me de licença/produto | F6.19 |
