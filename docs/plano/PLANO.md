# UltraVision — Plano Mestre de Implementação

> **Branch de trabalho:** `ultravision-opencode` (criada a partir de `main` em 2026-11-14).
> **Status:** plano aprovado para execução; nenhuma tarefa de implementação iniciada.
> **Fonte de verdade:** este arquivo.
> **Progresso:** `docs/plano/progresso/` (ver seção 3).
> **Regra de IDs:** IDs (`F0.1`, `F2.4`, ...) são estáveis e não devem ser renumerados. Tarefas novas recebem o próximo número livre da fase.

---

## 1. Diagnóstico consolidado

### 1.1 Fatos verificados no código

| Fato | Evidência |
|---|---|
| O app desktop usa `library.json` como fonte de verdade e tem busca própria; `uv-db`/`uv-index`/`uv-search` não são o caminho principal | `crates/uv-app/src/service.rs` (`LibraryCatalog`, `search`, `persist_catalog`) |
| Existe um caminho dormente de `SearchOrchestrator` quando um `library.db` existe, mas ele só é usado se `catalog.assets.is_empty()` | `service.rs:1826-1830`, `service.rs:2897-2909` |
| `library.json` real: 24.773.547 bytes para 675 mídias (~36,7 KB/mídia), reescrito inteiro com JSON pretty | medição em `%LOCALAPPDATA%\UltraVision\libraries\default`; `service.rs:3861-3872` |
| Catálogo inteiro (com vetores) é clonado no snapshot e a UI clona a lista filtrada por quadro | `service.rs:1696-1724`, `ui.rs:661`, `ui.rs:2186`, `ui.rs:3691` |
| 84 de 675 mídias (12,4%) têm legenda/tags; 43 tags distintas | medição no catálogo real |
| 675 mídias têm vetor visual 768d; 599 têm rostos 512d; 53 têm OCR; 157 têm transcrição | medição no catálogo real |
| Flags atuais: `vlm_done=675`, `ocr_done=84`, `faces_done=608`, `asr_done=193` — inconsistentes com o conteúdo real | medição no catálogo real |
| Flags `*_done` viram `true` quando a etapa está habilitada, mesmo falhando | `service.rs:2427-2435`, `service.rs:2597-2605`, `service.rs:2707-2708`, `service.rs:2731-2732` |
| `infer_legacy_feature_flags` retroalimenta as flags com qualquer artefato, inclusive sintético | `service.rs:4013-4030` |
| `is_asset_fully_indexed` confia nas flags, não na verificação do artefato | `service.rs:394-476` |
| Legenda Florence-2 nunca é gerada; `try_florence_caption` roda só o vision encoder e retorna `None` | `crates/uv-ml/src/vlm.rs:271-331` |
| A legenda é sintetizada a partir das tags; a confiança é fixa (`0.92`/`0.75`) | `vlm.rs:283-296` |
| Vocabulário de tags fixo (~100 conceitos) e limiar `sim > 0.05` sem calibração do SigLIP | `vlm.rs:71`, `vlm.rs:259` |
| `ModelLoadPolicy::DeterministicFallback` é o padrão; `StrictManifest` existe, mas não é usado no app | `crates/uv-ml/src/manager.rs:20-54` |
| Modelo ausente/compacto cai em embedding determinístico por hash/features | `embed_gemma2.rs:156-160`, `234-238`, `505-609` |
| Rostos e ASR têm fallbacks sintéticos (pele/simetria; `"[fala detectada]"`) | `face.rs:513`, `asr.rs:364-413` |
| `build_asset_text_blob` inclui `file_name` e `rel_path` no blob semântico | `service.rs:4589-4627` |
| `matches_filters` aplica rating, favorito, fala, texto, tipo, tags e pessoas; ignora data, lugares, volumes, cor e proporção | `service.rs:4734-4771` |
| A UI aplica cor/rating/favorito/pessoa/fala/texto no cliente, mas não data/aspecto/lugar/volume | `ui.rs:725-800` |
| Ordenação padrão é `CaptureDate::Desc`; `SortBy::Relevance` existe, mas não é o padrão | `ui.rs:552-553`, `ui.rs:771-782` |
| Busca roda na thread do ator, a cada tecla; o cancelamento não é efetivo enquanto a busca anterior não termina | `ui.rs:678-715`, `service.rs:2889-2909` |
| `&caption[..38]` corta UTF-8 por byte (panic com acentos) | `ui.rs:2329` |
| Guard de instância única existe no shell, mas não é chamado no `main` | `uv-platform/src/shell.rs:54`, `uv-app/src/main.rs:23` |
| `remove_root` ignora a opção “apagar itens indexados” (`_remove_assets`) | `service.rs:1941-1945` |
| `eject_volume` ignora o exit code do PowerShell; só verifica erro de spawn | `service.rs:1997-2004` |
| `open_library`/`create_library` não cancelam o scan ativo nem incrementam a geração | `service.rs:1727-1856` |
| HEIC/HEIF/AVIF são aceitos pelo scanner/probe, mas `thumb.rs` usa `image::ImageReader`; FFmpeg só é usado para vídeo | `uv-ingest/src/scanner.rs:29`, `uv-media/src/probe.rs:243-281`, `uv-media/src/thumb.rs:87-104` |
| Pool de miniaturas: limite por contagem (800), evicção FIFO, 1 thread, `clear()` não invalida a fila | `ui.rs:283-409` |
| Player calcula relógio A/V, mas não tem saída de áudio; “fullscreen” é janela maximizada; textura nova por frame | `uv-app/Cargo.toml`, `player.rs:196-216`, `ui.rs:3743`, `ui.rs:3809-3821` |
| Grade quadrada distorce fotos não quadradas (UV 0..1 em retângulo fixo) | `ui.rs:2585` |
| `navigate_grid`/`type_ahead_jump` existem e nunca são chamados; sem menu de contexto | `grid.rs:565-620`, `ui.rs` |
| Bandeja é só estado em memória | `uv-platform/src/shell.rs:22-52` |
| `cargo fmt --check` falha | execução em 2026-11-14 |
| `cargo clippy -p uv-ml --all-targets -- -D warnings` falha com 12 erros; `ocr.rs:343-344` e `vad.rs:52` parecem bugs de lógica | execução em 2026-11-14 |
| `cargo xtask ci` falha na checagem de arquitetura com 8 violações de `cfg` | `xtask/src/main.rs:179-208`; execução em 2026-11-14 |
| Métricas do Gate M0 vêm de fixtures sintéticas cujo nome contém a consulta, e de sessões de vídeo em memória | `fixtures/queries.jsonl`, `fixtures/golden.jsonl`, `uv-cli/src/fixtures.rs`, `player.rs:357`, `grid.rs:771` |
| `queries.jsonl` e `golden.jsonl` são o mesmo conjunto; os arquivos têm o texto da consulta no nome | `fixtures/queries.jsonl`, `fixtures/golden.jsonl` |
| Tabelas `vec_*` são BLOBs comuns; `sqlite-vec` não é usado | `uv-db/migrations/0001_init.sql:143-189`, `uv-index/src/vec_index.rs` |

### 1.2 Hipóteses ainda não verificadas

- Modelos ONNX INT8 (quantização dinâmica) caem para CPU no provider CUDA. Verificar por profiling (`F4.4`).
- O custo real de decodificar originais grandes no visualizador. Medir em `F1.10`/`F1.15`.

### 1.3 Leitura correta do catálogo atual

- **Não há proveniência.** Não é possível afirmar que os 675 vetores visuais vieram do SigLIP real. O caminho padrão permite fallback determinístico quando o modelo está ausente ou compacto.
- **As flags não são evidência.** Elas são marcadas por configuração e retroalimentadas por qualquer artefato; `is_asset_fully_indexed` confia nelas.
- **A cobertura é baixa e desigual.** 12,4% com legenda/tags, 7,9% com OCR, 23,3% com transcrição, 88,7% com rostos.
- **A avaliação atual não mede o app.** O `uv-cli eval` usa `SearchOrchestrator` sobre SQLite; o app usa JSON e busca própria. O resultado 1,0 é inflado por vazamento de nome de arquivo.

### 1.4 Critérios que o plano precisa satisfazer

1. Nenhum dado sintético pode ser gravado como se fosse real.
2. Todo artefato de IA precisa de proveniência (modelo, provider, modo, status, data).
3. O gate precisa ser reproduzível fora da máquina do usuário.
4. A avaliação de busca precisa ser cega e congelada.
5. A migração para SQLite não pode importar o legado não verificado como verdade.
6. A UI não pode clonar vetores nem bloquear durante busca/scan.
7. As metas de performance precisam de hardware de referência e linha de base.
8. Qualidade de busca/tags vem antes de polimento visual.

---

## 2. Orquestração

### 2.1 Papéis

| Papel | Perfil | Responsabilidade |
|---|---|---|
| Orquestrador | modelo de raciocínio forte | Lê este plano, despacha tarefas, revisa diffs, roda o gate, atualiza progresso, decide replanejamento |
| Executor **S** | modelo forte | Concorrência, schema, migração, ML, refatoração estrutural |
| Executor **H** | modelo rápido | Tarefas mecânicas, localizadas, com critério de aceite objetivo |

Os nomes “Opus/Sonnet/Haiku” são ilustrativos. O que importa é a divisão **S/H**. No OpenCode, mapear para os modelos disponíveis; não fixar nomes que não existem no ambiente.

### 2.2 Regras

1. Uma tarefa por agente, com briefing autocontido: ID, objetivo, arquivos, critério de aceite, testes, o que não tocar.
2. Dois agentes nunca editam o mesmo arquivo ao mesmo tempo. `service.rs` e `ui.rs` são monólitos: tarefas neles são **seriais** até `F1.1` terminar.
3. Tarefa `H` que falhar duas vezes no aceite é reatribuída a `S`.
4. Depois de cada tarefa: `cargo check --workspace --all-targets`, `cargo clippy` no crate tocado e testes do crate. O orquestrador lê o diff; relato de agente não é prova.
5. Um commit por tarefa, com o ID no assunto (`F0.3: ...`). Sem push e sem merge em `main` sem pedido.
6. Uma fase só fecha quando o critério de saída é **medido** e registrado em `progresso/metricas.md`.
7. Achado novo fora do escopo vira item em `progresso/achados.md`; não desvia a tarefa.
8. Toda correção de bug acrescenta um teste que falharia antes.
9. Nenhuma tarefa pode introduzir dado sintético no catálogo de produção. Fallback determinístico só em teste ou flag explícita de desenvolvimento.
10. Nenhuma meta de qualidade usa o conjunto de teste para ajuste. O conjunto de avaliação é congelado.
11. **Higiene de disco do `target/`:** nenhuma tarefa termina com artefato de build morto. Ao fechar a tarefa, rodar a auditoria do Apêndice 8.4 e garantir: (a) nenhum **perfil morto** — diretório de perfil sem `deps/` ou sem `.fingerprint/`, ou que só tenha `build/` e `incremental/`; (b) nenhum **perfil órfão** que a tarefa não usa (`target/dev-fast/`, `target/uv-cli-bench/`, `target/profiling/`, `target/tmp/`); (c) `target/` dentro do orçamento de **60 GB** somando os perfis ativos. Limpeza parcial é proibida: perfil se apaga inteiro (`target/debug`, `target/release`), nunca `deps/`, `.fingerprint/` ou `incremental/` isolados, porque isso deixa `build/` órfão ocupando disco **e** força rebuild completo sem devolver cache útil. Para um crate isolado, usar `cargo clean -p <crate>`. `models/` e `dist/` ficam fora da auditoria e só saem com decisão registrada em `decisoes.md`.

### 2.3 Definição de pronto

Uma tarefa só está pronta com:

- código + testes;
- `cargo fmt` e `clippy -D warnings` limpos no crate;
- diff revisado pelo orquestrador;
- nenhum dado sintético gravado;
- proveniência registrada quando gera artefato de IA;
- documentação afetada atualizada;
- higiene de disco conferida pelo Apêndice 8.4: nenhum perfil morto ou órfão em `target/` e total dentro do orçamento;
- entrada em `docs/plano/progresso/fase-N.md`.

### 2.4 Caminho crítico

```
F0.11 fmt → F0.14 toolchain → F0.12 clippy → F0.13 cfg → F0.17 CI
        ↓
F0.1 / F0.4 / F0.7 / F0.8 / F0.10
        ↓
F0.2 → F0.3
        ↓
F0.5 → F0.6 → F0.16
        ↓
F0.9 / F0.18 / F0.19
        ↓
F1.1 (service → ui) → F1.2 → F1.3 → F1.4 → F1.5/F1.6/F1.7
        ↓
F1.14 → F1.8 → F1.9–F1.13 → F1.15
        ↓
F2.1–F2.4 → F2.10/F2.11 → F2.5–F2.9
        ↓
F3.1 → F3.2/F3.3/F3.5 → F3.4/F3.6 → F3.10 → F3.7–F3.9
        ↓
F4.1–F4.8
        ↓
F5.1–F5.14
```

### 2.5 Não fazer

- Não começar F2 antes de F1.1–F1.8/F1.14; migrar JSON + busca ruim + dados não confiáveis só acelera o problema.
- Não começar F3 antes de F3.1 e F2.6.
- Não começar F5 antes de F3; polir produto com busca ruim é desperdício.
- Não implementar ANN antes de medir a força bruta em 50k.
- Não usar nome de arquivo ou caminho como evidência semântica.
- Não importar artefatos de IA legados como se fossem reais.
- Não confiar em `vlm_done`/`ocr_done`/`faces_done`/`asr_done` para decidir reindexação.
- Não trocar JSON, busca e modelos no mesmo commit.
- Não usar o spike sintético de 50k como prova de performance da UI real.
- Não fechar tarefa com perfil morto ou órfão em `target/`; limpeza parcial (`deps/`, `.fingerprint/`, `incremental/` isolados) é proibida.

---

## 3. Arquivos de progresso

Criados em `docs/plano/progresso/`:

| Arquivo | Conteúdo |
|---|---|
| `README.md` | Visão geral, status por fase e regras de atualização |
| `fase-0.md` … `fase-6.md` | Uma linha por tarefa: ID, estado (`pendente`/`em andamento`/`feito`/`bloqueado`), modelo, commit, verificação, observações |
| `metricas.md` | Linha de base e medições por fase (tempos, RAM, Recall/nDCG, cobertura de tags) |
| `decisoes.md` | Decisões do usuário e desvios do plano, com data e motivo |
| `achados.md` | Problemas descobertos durante a execução, ainda sem tarefa |

Este plano só muda quando uma decisão em `decisoes.md` altera escopo ou ordem.

---

## 4. Fases

Legenda: **M** = modelo (`H` Haiku, `S` Sonnet). **Dep** = dependências.

### Fase 0 — Integridade de dados e gate confiável

**Objetivo:** parar perda e corrupção de dados, parar de gravar dados falsos, deixar o gate verde e medir o estado real.

| ID | Tarefa | Arquivos | M | Dep |
|---|---|---|---|---|
| F0.1 | Chamar o guard de instância única no `main`; segunda instância foca a existente ou avisa e encerra; teste com dois processos | `uv-app/src/main.rs`, `uv-platform/src/shell.rs` | H | — |
| F0.2 | `open_library`/`create_library` cancelam o scan ativo, incrementam a geração, drenam eventos e limpam seleção, modal, busca e texturas; eventos de scan carregam `library_id` | `service.rs`, `ui.rs` | S | — |
| F0.3 | `remove_root` honra `remove_assets` (desanexar vs apagar + cache); `eject_volume` verifica o exit code do PowerShell e só desanexa em sucesso; confirmação com contagem | `service.rs`, `ui.rs`, `uv-platform` | S | F0.2 |
| F0.4 | Cortar legenda por caractere, não por byte; auditar outros `[..n]` em `String`; teste com acentos e emoji | `ui.rs` | H | — |
| F0.5 | Status por etapa (`Pending/Running/Done/Failed/Skipped`) com erro; `is_asset_fully_indexed` verifica artefato real + status, não flag; “Atualizar indexação” refaz failed/skipped; remover o reparo de tags da F0 | `service.rs` | S | — |
| F0.6 | Produção usa `StrictManifest`; modelo ausente = etapa `Skipped` + aviso, sem embedding/rosto/transcrição sintéticos; fallback determinístico só em teste/flag de dev; teste que impede gravação sintética | `uv-ml`, `service.rs` | S | F0.5 |
| F0.7 | Persistência atômica: `sync_all` no temporário, rename, backup rotativo (3), recuperação de `.tmp`/backup, erro visível e retry; remover `let _ = persist_catalog` | `service.rs`, `ui.rs` | S | — |
| F0.8 | Log em arquivo rotativo, panic hook com backtrace, botão “Abrir pasta de logs”, contexto de versão/OS/GPU/provider | `main.rs`, `ui.rs` | S | — |
| F0.9 | HEIC/HEIF/AVIF: decodificar via FFmpeg sidecar (ou habilitar AVIF no `image`) para miniatura; se falhar, marcar “sem preview” e não repetir; teste com fixture | `uv-media/src/thumb.rs`, `service.rs` | S | — |
| F0.10 | Confirmação com escopo/contagem em Reindexar, Reprocessar IA, Purgar cache, Ejetar e Remover raiz; ação destrutiva não executa sem confirmação | `ui.rs` | H | — |
| F0.11 | `cargo fmt` no workspace | todos | H | — |
| F0.12 | Corrigir os 12 erros de `clippy -D warnings`; tratar `ocr.rs:343-344` e `vad.rs:52` como possível bug de lógica, com teste, não como `allow` | `uv-ml` e outros | S | F0.11 |
| F0.13 | Corrigir as 8 violações de `cfg`: mover código para `uv-platform` onde couber; para carga de DLL do ORT, exceção explícita no `xtask` registrada em ADR | `xtask`, `uv-ml`, `uv-platform`, `docs/adr` | S | — |
| F0.14 | Fixar versão do toolchain | `rust-toolchain.toml` | H | — |
| F0.15 | README e `gate-m0.md` descrevem o estado real: JSON no desktop, métricas sintéticas, legenda ausente, `sqlite-vec` inexistente, gate vermelho | `README.md`, `docs/` | H | F0.13 |
| F0.16 | **Proveniência e quarentena:** cada artefato registra `model_id`, provider, modo real/determinístico, status, erro e data; artefatos atuais viram `legacy_unverified`; `is_asset_fully_indexed` e a busca não confiam neles; UI mostra o selo “IA legada não verificada” | `service.rs`, `uv-ml`, `ui.rs` | S | F0.5 |
| F0.17 | **CI remoto mínimo:** GitHub Actions Windows com `fmt`, `check`, `clippy -D warnings` e testes herméticos; excluir testes que exigem GPU/pesos; cache de Cargo. Se não houver remote, criar `xtask ci-local` + hook de pré-push e registrar D7 | `.github/workflows`, `xtask` | H | F0.11–F0.14 |
| F0.18 | **Linha de base reproduzível:** medir abertura, tempo de quadro p50/p95/p99, RAM, latência de busca, throughput de scan e cobertura de tags na biblioteca real (675) e em 10k sintéticos; registrar hardware e JSON/MD em `docs/benchmarks` | `uv-app`, `uv-cli`, `docs/benchmarks` | S | F0.1–F0.10 |
| F0.19 | **Testes de falha de persistência:** JSON truncado, `.tmp` órfão, diretório somente leitura, rename falhando, restauração de backup e salvamento concorrente com scan | `uv-app` | S | F0.7 |

**Aceite da Fase 0:**

- `cargo xtask ci` verde; `cargo fmt --check` e `clippy -D warnings` limpos.
- Duas instâncias não abrem a mesma biblioteca.
- Trocar de biblioteca durante o scan não mistura catálogos.
- `remove_root` apaga ou desanexa conforme a opção; ejeção com falha não desanexa.
- Nenhuma etapa falha fica `Done`; nenhum artefato sintético é gravado em produção.
- Falha de persistência aparece na UI e o backup restaura o estado anterior.
- Todo artefato de IA tem proveniência; o legado está marcado como não verificado.
- CI remoto verde ou, se D7 bloquear, `ci-local` + hook documentado.
- Linha de base registrada com hardware e números.
- Testes automatizados para F0.2, F0.3, F0.4, F0.5, F0.6, F0.16 e F0.19.

### Fase 1 — Responsividade sobre JSON

**Objetivo:** UI fluida e busca correta ainda sobre JSON, preparando a fronteira para a Fase 2.

| ID | Tarefa | Arquivos | M | Dep |
|---|---|---|---|---|
| F1.1 | Modularizar sem mudar comportamento: `service.rs` → `actor`, `catalog`, `scan`, `search`, `people`, `duplicates`, `persistence`; `ui.rs` → `shell`, `sidebar`, `grid_view`, `inspector`, `viewer`, `people`, `duplicates`, `settings`, `palette`, `theme`. Executar em dois commits: service, depois UI | `uv-app/src/` | S | Fase 0 |
| F1.2 | Separar `AssetSummary` (o que a grade desenha) de detalhes pesados; a UI nunca recebe `visual_vec_f32`, embeddings de rosto, transcrição/OCR completos; inspetor busca detalhe sob demanda | `uv-app` | S | F1.1 |
| F1.3 | Snapshot publicado como `Arc`; UI clona só o ponteiro; atualização limitada a 10–20 Hz durante o scan; versão/dirty flag | `uv-app` | S | F1.2 |
| F1.4 | Cache de IDs filtrados/ordenados; recalcular só quando filtro, ordenação, busca, versão do catálogo ou metadados (rating/favorito/tag/pessoa) mudarem | `uv-app` | S | F1.3 |
| F1.5 | Busca em thread própria, debounce de 250 ms, cancelamento checado dentro do laço, texto normalizado/tokenizado e IDF pré-computados; resultados carregam score; ator não bloqueia | `uv-app` | S | F1.3 |
| F1.6 | Com consulta ativa, ordenar por relevância; restaurar a ordenação anterior ao limpar; usar os scores de F1.5 | `uv-app` | H | F1.5 |
| F1.7 | Unificar filtros num só predicado: data, cor, proporção, pessoas, lugares, volumes, fala/texto, rating, favorito, tags e tipo; serviço e UI não podem divergir; testes por filtro | `uv-app` | S | F1.1 |
| F1.8 | Parser: ano só com `em/de AAAA` ou `ano:`; tags só com `tag:`/`#`; pessoa implícita vira reforço e o termo permanece; “vertical”, “ocr”, “deep” exigem prefixo; preservar termos adultos na consulta livre | `uv-search/src/parser.rs` | S | — |
| F1.9 | Pool de miniaturas: orçamento em bytes, LRU com toque no acerto, 2–4 workers, prioridade ao visível, invalidação por geração, cache de falha com TTL | `uv-app` | S | F1.1 |
| F1.10 | Visualizador: mostrar `thumb_1024` na hora; decodificar o original em worker limitado ao viewport; cancelar ao fechar | `uv-app` | S | F1.9 |
| F1.11 | Player: reutilizar textura entre frames; aviso explícito quando FFmpeg faltar; sem preview sintético fora de teste | `uv-app` | H | F1.1 |
| F1.12 | Persistência paliativa: JSON compacto, gravação por tempo (30 s) e ao fim do scan, só se houver mudança | `uv-app` | H | F0.7 |
| F1.13 | Casamento no scan por `HashMap` de caminho, `mtime`/tamanho antes de hash; tratar renomeação/movimentação por hash de conteúdo | `uv-app` | S | F1.1 |
| F1.14 | **Remover `file_name` e `rel_path` do blob semântico**; manter bônus lexical de nome de arquivo separado e explícito, com peso baixo; teste com arquivos renomeados | `uv-app` | H | F1.8 |
| F1.15 | **Benchmark de regressão:** usar o harness de F0.18 para medir p50/p95/p99 de quadro, RAM, latência de busca e abertura após F1; falhar o CI se ultrapassar o orçamento definido | `uv-app`, `xtask` | S | F1.3–F1.5 |

**Aceite da Fase 1** (biblioteca real + 10k sintéticos, hardware de D9):

- Digitar na busca não trava a janela; primeiro resultado p95 ≤ 150 ms.
- Nenhum clone de vetor no caminho de renderização.
- Quadro p95 ≤ 33 ms, p99 ≤ 50 ms; nenhum quadro > 100 ms.
- RAM ≤ 500 MB para 10k.
- “fotos de 2023” filtra por ano; “formato:retrato” filtra por proporção; cor, pessoa, lugar e volume funcionam.
- Busca com consulta ativa ordena por relevância; ao limpar, volta à ordenação anterior.
- Nome de arquivo não é evidência semântica.
- Benchmark registrado em `metricas.md`.

### Fase 2 — SQLite como armazenamento único

**Objetivo:** o app passa a usar `uv-db`/`uv-index`/`uv-search`; `library.json` vira exportação/backup.

| ID | Tarefa | Arquivos | M | Dep |
|---|---|---|---|---|
| F2.1 | Migração `0002`: proveniência/status por etapa, `asset_tags` com `source`/`confidence`/`model_id`, embeddings de rosto, legenda/tags no `asset_fts` | `uv-db` | S | Fase 1 |
| F2.2 | Repositórios e testes para os campos novos; migração idempotente e reversível | `uv-db` | S | F2.1 |
| F2.3 | Importador `library.json` → `library.db`: dry-run, idempotente, preserva notas/favoritos/tags manuais/pessoas/rostos fixados; IA legada entra como `legacy_unverified`, fora do FTS e do ranking; JSON mantido como backup; relatório de contagens | `uv-app` ou `uv-cli` | S | F2.2 |
| F2.4 | Serviço grava pelo `DbWriterActor`; `LibraryCatalog` em memória deixa de ser fonte de verdade; transações e `busy_timeout` | `uv-app` | S | F2.3 |
| F2.5 | Grade paginada por consulta leve (keyset, não `OFFSET`); detalhes sob demanda no inspetor | `uv-app` | S | F2.4 |
| F2.6 | Busca do app passa pelo `SearchOrchestrator`; remover a busca BM25/vetorial duplicada; avaliar o caminho do app, não só o CLI | `uv-app`, `uv-search` | S | F2.4 |
| F2.7 | Vetores em matriz contígua f16 por espaço, carregada sob demanda; interface pronta para ANN; orçamento de memória documentado | `uv-index` | S | F2.4 |
| F2.8 | Unificar ingestão no `IngestOrchestrator` com fila `jobs`, leases e retomada | `uv-ingest`, `uv-app` | S | F2.4 |
| F2.9 | Exportar/importar biblioteca e backup do banco; verificação de integridade | `uv-app` | H | F2.4 |
| F2.10 | **Testes de concorrência/corrupção:** WAL, dois leitores + escritor, `busy_timeout`, fila com backpressure, crash no meio da escrita, `integrity_check` e restauração | `uv-db`, `uv-app` | S | F2.4 |
| F2.11 | ~~**Modo sombra:** gravar no DB e comparar contagens/consultas com o JSON; cortar o JSON só após N execuções com divergência zero~~ **Cancelada por D23:** corte imediato após a importação; JSON vira export/backup | `uv-app` | S | F2.4 |

**Aceite da Fase 2** (50k sintéticos, hardware D9):

- Abrir em ≤ 2 s.
- RAM ≤ 800 MB.
- Gravar uma mídia em ≤ 5 ms.
- Busca p95 ≤ 150 ms.
- Migração sem perda; contagem de notas/favoritos/tags/pessoas/rostos fixados idêntica.
- Artefatos `legacy_unverified` não aparecem no FTS/ranking.
- `PRAGMA integrity_check` ok após crash simulado.
- Divergência zero no modo sombra antes do corte.

### Fase 3 — Qualidade de busca, tags e conteúdo sem censura

**Objetivo:** resultados relevantes para qualquer termo, com tags úteis em toda a biblioteca.

| ID | Tarefa | Arquivos | M | Dep |
|---|---|---|---|---|
| F3.1 | **Conjunto de avaliação real e sem vazamento:** 200–300 mídias do usuário, ~50 consultas (incluindo adultos, gírias PT-BR, inglês e negativas), relevância graduada, conjunto congelado, nomes de arquivo neutros, split dev/test; rótulos por IA com revisão rápida do usuário (D18); `uv-cli eval` e o app usam o mesmo caminho; linha de base registrada | `uv-cli`, `uv-app` | S | F2.6 |
| F3.2 | SigLIP 2 em fp16, redução com antialias, score por sigmoid com `logit_scale`/`bias`; testar provider real (CUDA/DirectML/CPU); bump de `model_id` e reindexação por versão | `uv-ml`, `models/manifest.json` | S | F3.1 |
| F3.3 | Tagger híbrido: zero-shot SigLIP com vocabulário aberto + tags livres de VLM, sem vocabulário fixo e sem censura (termos adultos, gírias PT-BR e inglês), calibração por tag no dev set, dicionário PT-BR com termo original; eliminar confiança fixa `0.92` | `uv-ml`, `uv-ingest` | S | F3.1 |
| F3.4 | Tags personalizadas: texto livre pontuado pelo SigLIP em toda a biblioteca, sem reindexar | `uv-search`, `uv-app` | S | F3.2 |
| F3.5 | Legenda real: usar o decoder do Florence-2 que já está no manifest (`encoder_model`, `embed_tokens`, `decoder_model_merged`) ou VLM pequeno; rodar em GPU; guardar `model_id`; proibido legenda sintetizada por tags | `uv-ml` | S | F3.1 |
| F3.6 | Fusão por RRF entre visual, legenda, FTS, OCR, fala e rosto; pesos ajustados no dev; reranker só para candidatos com evidência textual e só quando fizer sentido; remover a fusão própria do app | `uv-search`, `uv-index` | S | F2.6, F3.2 |
| F3.7 | Vídeo: keyframes proporcionais à duração (com teto), OCR e rostos em todos, deduplicação por pHash | `uv-ingest`, `uv-media` | S | F2.8 |
| F3.8 | Score de conteúdo adulto persistido; filtro `adulto:sim/não`; modo discreto opcional, desligado por padrão, local-only, sem censura | `uv-db`, `uv-search`, `uv-app` | H | F3.3 |
| F3.9 | Rostos: reclusterização em lote com filtro de qualidade; limiar de sugestão de fusão mais alto; desfazer fusão | `uv-app` ou `uv-index` | S | Fase 2 |
| F3.10 | **Reindexação de qualidade em lote:** reprocessar todos os assets com os modelos novos, preservando tags manuais e edições do usuário; relatório de cobertura e falhas; substituir artefatos `legacy_unverified` | `uv-app`, `uv-ingest` | S | F3.2, F3.3, F3.5 |

**Aceite da Fase 3:**

- Recall@10 e nDCG@10 acima da linha de base de F3.1 no conjunto congelado.
- Nenhum termo da consulta aparece no nome do arquivo do conjunto de teste.
- ≥ 95% das fotos com tags úteis; consultas fora do vocabulário antigo retornam resultados relevantes.
- Consultas adultas funcionam sem bloqueio; filtro adulto é opcional e desligado por padrão.
- Nenhuma legenda sintetizada por tags é gravada como real.
- Regressão zero nas consultas textuais que já funcionavam.
- Cobertura e falhas registradas por `model_id`.

### Fase 4 — Throughput de indexação

| ID | Tarefa | Arquivos | M | Dep |
|---|---|---|---|---|
| F4.1 | Pipeline por estágios com filas limitadas: varredura → miniaturas (CPU) → GPU em lote → tagger → rostos/OCR → fala; backpressure | `uv-ingest` | S | F2.8 |
| F4.2 | Passo rápido primeiro (miniatura + embedding); etapas pesadas em segundo plano | `uv-ingest` | S | F4.1 |
| F4.3 | Uma chamada ao FFmpeg por vídeo para todos os keyframes | `uv-media` | S | F3.7 |
| F4.4 | Profiling do provider realmente usado por modelo; exibir em Configurações; gravar na proveniência | `uv-ml`, `uv-app` | S | — |
| F4.5 | Watcher incremental por caminho, com debounce; renomear/mover/apagar sem reindexar a biblioteca | `uv-app`, `uv-platform` | S | F2.8 |
| F4.6 | Progresso com etapa, taxa e ETA | `uv-app` | H | F4.1 |
| F4.7 | **Pausa/retomada/crash:** teste de interrupção no meio do job, retomada sem duplicar trabalho, idempotência | `uv-ingest`, `uv-app` | S | F4.1 |
| F4.8 | **Orçamento de VRAM:** um modelo pesado por vez, unload/LRU, medir pico, evitar OOM em 6 GB; documentar combinações | `uv-ml`, `uv-app` | S | F4.4 |

**Aceite da Fase 4:**

- Taxa atual medida em F0.18 e meta de pelo menos 2× a linha de base registrada.
- Pausar e retomar sem refazer trabalho.
- Arquivo novo processa só esse arquivo.
- Nenhum OOM com a combinação de modelos aprovada em D3.
- Provider por modelo visível e registrado.

### Fase 5 — UX e produto

| ID | Tarefa | M | Dep |
|---|---|---|---|
| F5.1 | Módulo `theme`: tokens de cor, escala de espaçamento, fonte embutida, ícones vetoriais | S | F1.1 |
| F5.2 | Grade: recorte “cover” na grade quadrada, cantos recortados, hover com ações, card inteiro clicável | S | F5.1 |
| F5.3 | Teclado: setas, Shift/Ctrl, Enter/Espaço, F, 0–5, Ctrl+A, Home/End; ligar `navigate_grid` e `type_ahead_jump` | S | F1.4 |
| F5.4 | Menu de contexto e barra de ações em lote | S | F5.3 |
| F5.5 | Notificações com severidade, histórico e “Desfazer” para nota, favorito, tags e fusão | S | — |
| F5.6 | Chips de evidência no card e salto ao momento do vídeo | H | F2.6 |
| F5.7 | Facetas (tags com contagem, pessoas, anos) e autocomplete de `tag:`/`pessoa:` | S | F3.3 |
| F5.8 | Edição de tags de IA (remover, corrigir, promover a manual) e exportação XMP | S | F3.3 |
| F5.9 | “Buscar similares” a partir de uma mídia | H | F2.7 |
| F5.10 | Visualizador: pan por arrasto, zoom no cursor, fullscreen nativo, pré-carga dos vizinhos | S | F1.10 |
| F5.11 | Player: saída de áudio, apresentação por PTS, volume, transcrição sincronizada | S | F1.11 |
| F5.12 | Pessoas: nomear inline; duplicatas: comparar, manter melhor, ignorar grupo; pastas inteligentes: editar e remover | S | Fase 2 |
| F5.13 | Cabeçalho responsivo com menu de overflow; agrupamento por data com cabeçalho fixo | S | F5.1 |
| F5.14 | **Onboarding e modo degradado:** primeira execução, escolha de biblioteca, provisionamento de modelos, aviso claro quando IA está indisponível e o que fazer | S | F0.6, F5.1 |

**Aceite da Fase 5:**

- Nenhuma ação destrutiva sem confirmação ou desfazer.
- Navegação completa por teclado.
- Fluxos de pessoas, duplicatas e pastas inteligentes concluíveis sem trocar de tela.
- Onboarding explica o estado dos modelos e não promete IA que não está instalada.
- Fullscreen nativo, áudio real e transcrição sincronizada funcionando.

### Fase 6 — Backlog

| ID | Item |
|---|---|
| F6.1 | Testes de ML separados dos herméticos; suite de GPU noturna/opcional |
| F6.2 | Assinatura de código e auto-update |
| F6.3 | Bandeja real do Windows (hoje é só estado em memória) |
| F6.4 | Álbuns e culling (pick/reject), com desfazer |
| F6.5 | Mapa/GPS e agrupamento por local |
| F6.6 | RAW e Live Photos |
| F6.7 | i18n e acessibilidade |
| F6.8 | Índice ANN, somente depois de medir a força bruta em 50k |
| F6.9 | `LICENSE`, `CONTRIBUTING`, `SECURITY` e política de privacidade |
| F6.10 | Crash reporting e telemetria opt-in, desligados por padrão |
| F6.12 | Duplicata exata: reutilizar artefatos do canônico sem rodar modelos na cópia |
| F6.13 | Reorganização física com dry-run, move same/cross-volume, journal/undo, watcher gate e preservação de `asset_id` |
| F6.14 | Calibrar RRF/MMR/diversidade no conjunto congelado; reduzir resultados quase-duplicados |
| F6.15 | Inspetor: largura máxima, truncamento de caminhos/tags e scroll próprio, sem invadir a grade |
| F6.16 | Grade: margem para inspetor/scrollbar e colunas responsivas sem cortar a última coluna |
| F6.17 | Evidências da busca no card: chips compactos abaixo do nome, detalhe no hover e resumo “por que apareceu” |
| F6.18 | Busca por região: selecionar retângulo na foto/frame e buscar objetos/semelhantes só no recorte |
| F6.19 | Refino NSFW/adulto: partes do corpo, poses, anatomia, ações/interações e falas explícitas, com contexto e proveniência |
| F6.20 | Avaliação proativa no inspetor: marcar resultados relevante/irrelevante (individual ou lote), registrar termos/contexto e exportar como rótulos humanos para o conjunto de avaliação |
| F6.21 | Aprendizado ativo e fine-tuning opcional: calibração → reranker linear/GBDT → fine-tune neural → embeddings, sempre offline e com ganho medido em dev/test |
| F6.22 | Duplicatas de vídeo na busca e avaliação: resolver grupo canônico, incluir a canônica no eval, mapear rótulos e promover a cópia quando a canônica sumir |

> Desenho e decisões de F6.12/F6.13 em [`duplicatas-e-reorganizacao.md`](../duplicatas-e-reorganizacao.md).
> Pesquisa e desenho de F6.18/F6.19 em [`busca-por-regiao-e-nsfw.md`](../busca-por-regiao-e-nsfw.md).
> Desenho de F6.20 em [`avaliacao-proativa-e-feedback.md`](../avaliacao-proativa-e-feedback.md).
> Aprofundamento de F6.12/F6.14/F6.19/F6.20/F6.21/F6.22, com alternativas e checklist de
> grill-me, em [`duplicatas-video-finetuning-adulto.md`](../duplicatas-video-finetuning-adulto.md).
>
> **Gate de implementação F6.20–F6.22/F6.19:** antes de escrever código, o agente deve conduzir
> o grill-me detalhado do documento acima e registrar as escolhas em `progresso/decisoes.md`.

> Se D7 impedir o CI remoto, ele volta para cá como F6.11, sem bloquear a Fase 0.
>
> **D11:** a Fase 6 é backlog condicional. O compromisso de entrega são as Fases 0–5; itens da F6 só entram se sobrar algo diretamente ligado a eles.

---

## 5. Decisões pendentes

| # | Decisão | Recomendação | Bloqueia |
|---|---|---|---|
| D1 | Tamanho-alvo da biblioteca | 50k como meta de aceite; 200k como teto de projeto | Fases 1–2 |
| D2 | Migrar o catálogo atual ou reindexar | Importar dados do usuário; IA legada como `legacy_unverified`, fora do FTS/ranking; reindexar tudo na F3 | F2.3 |
| D3 | Modelos dentro de 6 GB de VRAM | SigLIP 2 + tagger zero-shot amplo + decoder Florence-2 + BGE; um modelo pesado por vez; captioner por último | F3.3, F3.5, F4.8 |
| D4 | Regra de `cfg` de plataforma | Mover para `uv-platform`; exceção estreita só para carga de DLL do ORT, com ADR | F0.13 |
| D5 | HEIC/AVIF via FFmpeg ou WIC | FFmpeg sidecar; se ausente, “sem preview” e não repetir | F0.9 |
| D6 | Windows-only como premissa | Sim, por enquanto | F0.13, F6 |
| D7 | CI remoto | GitHub Actions Windows com testes herméticos; promover para F0.17 | F0.17 |
| D8 | Distribuição e licença dos modelos | Download sob demanda com SHA-256/BLAKE3; bundle offline opcional; revisar licenças antes de shipped | F3.2, F3.5 |
| D9 | Hardware de referência das metas | Windows 11, 16 GB RAM, RTX 3060 6 GB ou equivalente DirectML, SSD NVMe; metas CPU-only separadas | Fases 1–4 |
| D10 | Conteúdo adulto | Score local, filtro opcional desligado por padrão, sem censura e sem telemetria | F3.8 |
| D11 | Escopo das fases | Fases 0–5 são o compromisso; F6 é backlog e só entra item diretamente ligado ao que sobrar | Fechamento |
| D12 | Rotulagem da avaliação | Rotulagem por IA com revisão rápida do usuário (D18), sem vocabulário fixo, sem censura, com termos adultos, gírias PT-BR e inglês | F3.1, F3.3, F3.4 |
| D13–D24 | Decisões de execução de 2026-11-15 | Split pragmático, importação com quarentena, 50k/200k, hardware atual, modelos, rótulos por IA, híbrido de tags, score adulto, áudio real, CI local, corte imediato e watcher incremental | Ver `progresso/decisoes.md` |

Sem resposta, o orquestrador segue a recomendação e registra em `progresso/decisoes.md`.

---

## 6. Riscos e mitigações

| Risco | Mitigação |
|---|---|
| Refatoração F1.1 quebra comportamento | Só mover código; suíte completa antes/depois; commit isolado; timebox e divisão service/UI |
| Migração SQLite perde dados | Dry-run, importador idempotente, JSON preservado, relatório de contagens, modo sombra F2.11 |
| IA legada contamina a busca | `legacy_unverified` fora do FTS/ranking; F3.10 substitui por artefatos com proveniência |
| Troca de modelo piora resultados | Nada entra sem ganho medido no conjunto congelado de F3.1; reverter é permitido |
| Avaliação vazada | Nomes neutros, holdout congelado, split dev/test, app e CLI no mesmo caminho |
| VRAM estoura em 6 GB | F4.8 com um modelo pesado por vez, unload e medição de pico |
| CI remoto indisponível | F0.17 condicionada a D7; fallback `ci-local` + hook de pré-push |
| Agentes colidem em `service.rs`/`ui.rs` | Regra 2; orquestrador declara arquivos; tarefas seriais até F1.1 |
| F1.1 vira refactor infinito | Timebox; se passar do limite, dividir sem renumerar e congelar o escopo |
| Windows: rename/fsync não atômico | `sync_all` no temporário, rename, backup rotativo, testes F0.19 |
| Métricas sintéticas enganam | Baseline F0.18 com biblioteca real + 10k; spikes sintéticos ficam só como teste unitário |

---

## 7. Primeiros passos sugeridos

1. **F0.11 → F0.14:** formatar, fixar toolchain, corrigir clippy e `cfg`.
2. **F0.17:** CI remoto mínimo ou `ci-local` + hook.
3. **F0.1, F0.4, F0.10:** instância única, UTF-8 e confirmações.
4. **F0.7 + F0.19:** persistência atômica e testes de falha.
5. **F0.8 + F0.9:** logs e HEIC/AVIF.
6. **F0.2 + F0.3:** troca de biblioteca, remoção e ejeção.
7. **F0.5 + F0.6 + F0.16:** status por etapa, proibição de sintéticos e proveniência.
8. **F0.18:** linha de base real.
9. **F1.1 → F1.7:** modularizar, separar resumo, snapshot, cache, busca, relevância e filtros.
10. **F1.14 + F1.8:** remover filename do blob e corrigir o parser; só então F2.

---

## 8. Apêndice — evidências e comandos

### 8.1 Comandos de verificação

```powershell
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy -p uv-ml --all-targets -- -D warnings
cargo xtask ci
cargo test --workspace -- --test-threads=1
```

### 8.2 Medições do catálogo real

```powershell
$p = Join-Path $env:LOCALAPPDATA 'UltraVision\libraries\default\library.json'
$j = Get-Content $p -Raw | ConvertFrom-Json
"assets=$($j.assets.Count)"
"size=$((Get-Item $p).Length)"
"with_caption=$(($j.assets | Where-Object { $_.ai_caption }).Count)"
"with_tags=$(($j.assets | Where-Object { $_.ai_tags.Count -gt 0 }).Count)"
"distinct_tags=$(($j.assets | ForEach-Object { $_.ai_tags } | Sort-Object -Unique).Count)"
"visual=$(($j.assets | Where-Object { $_.visual_vec_f32 }).Count)"
"faces=$(($j.assets | Where-Object { $_.face_entries.Count -gt 0 }).Count)"
"ocr=$(($j.assets | Where-Object { $_.ocr_blocks.Count -gt 0 }).Count)"
"transcript=$(($j.assets | Where-Object { $_.transcript_segments.Count -gt 0 }).Count)"
```

### 8.3 Fatos que não devem ser repetidos como verdade

- “O app usa `sqlite-vec`.” — Não usa.
- “O Gate M0 está verde.” — Não está.
- “A busca tem Recall@10 = 1,0.” — É vazamento do fixture.
- “Os 675 vetores visuais são do SigLIP real.” — Não há proveniência.
- “As flags `*_done` indicam conclusão.” — Não indicam.
- “O player tem áudio.” — Tem relógio A/V, não saída de áudio.
- “A grade 50k foi validada na UI real.” — Foi validada em spike sintético.
- “A instância única está ativa.” — O guard existe, mas não é chamado no `main`.

### 8.4 Higiene de disco do `target/` (regra 11)

```powershell
# 8.4.1 Auditoria: tamanho por perfil e estado (completo vs morto)
Get-ChildItem target -Directory -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -notin @('examples', 'tmp') } | ForEach-Object {
    $gb = [math]::Round((Get-ChildItem $_.FullName -Recurse -Force -File -ErrorAction SilentlyContinue |
        Measure-Object Length -Sum).Sum / 1GB, 2)
    $alive = (Test-Path (Join-Path $_.FullName 'deps')) -and (Test-Path (Join-Path $_.FullName '.fingerprint'))
    [PSCustomObject]@{ Perfil = $_.Name; GB = $gb; Estado = if ($alive) { 'completo' } else { 'MORTO (apagar)' } }
} | Sort-Object GB -Descending | Format-Table -AutoSize
```

```powershell
# 8.4.2 Total do target/ — orçamento de 60 GB somando os perfis ativos
[math]::Round((Get-ChildItem target -Recurse -Force -File -ErrorAction SilentlyContinue |
    Measure-Object Length -Sum).Sum / 1GB, 2)
```

```powershell
# 8.4.3 Limpeza correta: perfil inteiro ou crate isolado, nunca parcial
Remove-Item target\dev-fast -Recurse -Force   # perfil órfão, apagado por inteiro
cargo clean -p uv-app                         # crate isolado, resto do perfil preservado
```

Critérios: `target/` ≤ **60 GB** no total; nenhum perfil `MORTO` e nenhum perfil órfão ao fechar a tarefa. `deps/`, `.fingerprint/` e `incremental/` nunca são apagados isoladamente: sem eles o `build/` fica órfão, ocupa disco e força rebuild completo do mesmo jeito. `models/` e `dist/` não entram na auditoria.

Rodar a auditoria com a workspace ociosa (nenhum `cargo`/`rustc` ativo, nenhum teste rodando): durante um build o perfil é transitório e aparece como `MORTO` sem estar. A limpeza nunca roda em paralelo com build, teste ou agente que esteja editando o workspace.
