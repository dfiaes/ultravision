# UltraVision — Estado da implementação

> Branch `ultravision-opencode` · atualizado em 2026-12-03
> Fonte de verdade do escopo 1.x: [`plano/PLANO.md`](plano/PLANO.md); da 2.0: [`plano/PLANO-2.0.md`](plano/PLANO-2.0.md).
> Progresso operacional: [`plano/progresso/`](plano/progresso/).
> **Escopo V2:** Windows pessoal, sem distribuição/assinatura; macOS fora de escopo ([ADR-006](adr/ADR-006-personal-windows-v2-scope.md)).

## Resumo

| Fase | Estado | Tarefas feitas |
|---|---|---:|
| F0 — Integridade e gate | **concluída** | 19/19 |
| F1 — Responsividade sobre JSON | parcial (split pragmático, D13) | 8/15 |
| F2 — SQLite como armazenamento único | **concluída** | 19/20 (F2.11 cancelada por D23) |
| F3 — Qualidade de busca, tags e conteúdo | **concluída** | 13/13 |
| F4 — Throughput de indexação | **concluída** (F4.9 aberta) | 11/12 |
| F5 — UX e produto | **concluída** | 25/25 |
| F6 — Backlog | backlog condicional (D11) | 6/22 implementados + F6.20 fases 1-4 + F6.22 fases 1-2 (F6.12–F6.17; F6.14 com medição real e defaults mantidos; F6.18/F6.19 pesquisados; F6.21 planejado com gate de grill-me) |

O gate local `cargo xtask ci` (arquitetura + fmt + clippy + testes do workspace) está verde.
O CI remoto segue adiado para F6.11 (sem remote/`gh`); há `cargo xtask ci-local` + hook de pré-push.

## UltraVision 2.0 — medição em andamento

- **Continuidade 2026-12-03:** ADR-007 definiu Parakeet PT-BR INT8 no Windows; há candidato CUDA isolado com hashes verificados e dry-run, sem instalação. Smoke nativo PT-BR CUDA e legado CPU não substitui avaliação real ou CI no commit atual. G0/G4 seguem em andamento; consulte [handoff](plano/progresso/2.0/execucao/HANDOFF-TERRA.md), [registro](plano/progresso/2.0/execucao/registros/Windows-CUDA-Parakeet-PTBR.md) e [ledger](plano/progresso/2.0/GATES.md).

- **UV2-104 — FEITO:** schema 10 com gerações (`0009`) e tombstones append-only (`0010`), delta replay no publish, busca isolada por geração e `index reindex --vectors-only` retomável. Reindex real em 50 fotos publicou a geração 2 com 150 embeddings, 0 falhas e 14 tabelas não vetoriais inalteradas; a geração anterior continua ativa até o swap. Evidência: [`plano/progresso/2.0/evidence/UV2-104.md`](plano/progresso/2.0/evidence/UV2-104.md).
- **UV2-30 — FEITO:** benchmark sintético controlado mediu 50k/100k/500k (warm p95 24,76/65,72/293,48 ms; RAM/vetor e VRAM declarados). O caminho exato falha o orçamento de G2 em 100k e a escrita concorrente expõe a recarga da matriz. Evidência: [`plano/progresso/2.0/evidence/UV2-30.md`](plano/progresso/2.0/evidence/UV2-30.md).
- **UV2-103 — PARCIAL:** busca real com 50 fotos de 12,17–16,78 MP, 100 consultas, Fast strict e 32 fotos novas durante a janela medida: warm p95 100,67 ms, overlap comprovado, origem/WAL intactos e snapshot removido. Ainda faltam biblioteca real 100k/500k, HEIC/12–48 MP completo, filtros finos e Fast/Deep/perfis. Evidência: [`plano/progresso/2.0/evidence/UV2-103.md`](plano/progresso/2.0/evidence/UV2-103.md).
- **UV2-107 — PARCIAL:** `eval ablate` executa oito variantes sobre um snapshot SQLite do mesmo índice, sem reingerir mídia. A execução real em `dev`/Full manteve 880 vetores e fingerprint idênticos; `default_deep` reproduziu 41/41 top-10 do baseline. Faltam classes humanas anotadas nas consultas para a tabela por classe. Evidência: [`plano/progresso/2.0/evidence/UV2-107.md`](plano/progresso/2.0/evidence/UV2-107.md).
- **Gate hermético:** `cargo xtask ci-local` passou na árvore final de evidências (`9cc2cbe`) e no código `0662aa4`; o `ci` completo mais recente continua registrado em `4d976a3`.

## Fase 0 — concluída (19/19)

Instância única, troca de biblioteca, remoção/ejeção não destrutiva, UTF-8/legenda por caractere,
status por etapa, `StrictManifest`, persistência atômica, logs rotativos, HEIC/AVIF via FFmpeg,
confirmações, fmt/clippy/cfg, toolchain 1.100.0, `ci-local` + hook, proveniência/quarentena e baseline.
Commits em [`plano/progresso/fase-0.md`](plano/progresso/fase-0.md).

## Fase 1 — parcial (8/15, D13)

Feitas: F1.5 (debounce/cache), F1.6 (relevância), F1.8 (prefixos), F1.9 (pool de miniaturas),
F1.12 (JSON compacto/30 s), F1.13 (scan indexado), F1.14 (filename fora do blob), F1.15 (benchmark).
F1.1 extraiu `ui/theme`, `ui/thumb_pool`, `service/stages` e `service/persistence`; actor/scan/search/views
seguem no arquivo grande. F1.2–F1.4, F1.7 (parcial), F1.10 e F1.11 continuam pendentes.

## Fase 2 — concluída (19/20)

SQLite é a fonte de verdade do catálogo (`library.json` virou export/backup), com:

- migrações 0002–0010 (`asset_stage_status`, `asset_tags.model_id`, legenda no FTS, `preview_unavailable`,
  `locked_person`, `adult_score`, `person_merges`, `asset_duplicates`, `eval_feedback`, gerações de índice
  e tombstones), `schema_version=10`;
- importador `library.json` → `library.db` idempotente (IA legada como `legacy_unverified`, fora do FTS/ranking);
- `CatalogDbStore` com load/save, round-trip de cenas/OCR/transcrição e metadados de OCR;
- grade keyset (sem `OFFSET`) com “Carregar mais” e `paged_assets`;
- busca do app sempre pelo `SearchOrchestrator` (ids remapeados);
- vetores em matriz f16 por espaço (cache LRU 512 MiB, kNN matricial, Matryoshka no fallback SQL);
- ingestão unificada no `IngestOrchestrator` (fila `jobs`, leases, retomada, proveniência por etapa);
- `DbWriterActor` único com filas limitadas, `reply ⇒ COMMIT`, gravação incremental por asset
  (`save_assets`: ~1,0 ms vs ~33 ms para 50 assets) e backup JSON com debounce;
- backup/restore (`VACUUM INTO` + `integrity_check`) e `export-json`;
- testes de WAL/leitores concorrentes/`busy_timeout`/crash/corrupção/restauração.

`F2.11` (modo sombra) foi cancelada por D23. A F2.14/F2.20 fecharam o round-trip de cenas/OCR/transcrição.

## Fase 3 — concluída (13/13)

- **F3.1/F3.12:** `uv-cli eval build/freeze/run` (seleção determinística, nomes neutros, split dev/test,
  métricas graduadas) + fila de revisão no app (0–3, Enter, Ctrl+S, conjunto congelado somente leitura).
  Conjunto real construído em 2026-11-17: 200 mídias, 52 consultas, 757 rótulos humanos, `frozen.json`
  `1368a3f4…f875`; nada sintético foi comitado como real. Calibração F6.14 medida e encerrada com
  defaults mantidos em [`plano/progresso/metricas.md`](plano/progresso/metricas.md); a cobertura de
  rótulos ainda é o limite principal, tratado por F6.20.
- **F3.2:** SigLIP 2 calibrado (`sigmoid(logit_scale·dot + logit_bias)`), antialias por média de área,
  variante fp16 no manifesto com fallback int8, confiança derivada de evidência (sem `0.92`), `model_id` 1.1.
- **F3.3:** tagger híbrido de vocabulário aberto (tags livres do VLM + SigLIP para termos arbitrários),
  PT-BR/gírias/inglês, sem censura, dedup por fold, `asset_tags` com `source`/`model_id`.
- **F3.5:** legenda **real** do Florence-2 (encoder/embed/decoder, greedy); síntese por tags removida;
  `caption_source`; sem decoder → `skipped`, nunca legenda inventada.
- **F3.4:** tags personalizadas de texto livre por kNN visual, sem reindexar e sem gravar `asset_tags`.
- **F3.6:** canais RRF `Caption`/`Ocr`/`Speech`/`Face` separados; reranker só com evidência textual.
- **F3.7/F3.13:** keyframes proporcionais (5 s, piso 4, teto 32), dedupe por pHash, OCR/rostos em todos;
  correção do decoder d3d11va que devolvia frame lixo em vídeos pequenos (validação hw×sw + fallback).
- **F3.8:** score adulto local persistido (migração 0005), filtro `adulto:sim/não` opt-in, modo discreto
  opcional, sem censura.
- **F3.9:** reclusterização com filtro de qualidade, sugestão de fusão em 0,68, desfazer fusão (0006).
- **F3.10:** reindexação em lote preservando rating/favorito/nota/tags manuais/rostos fixados, com
  `reindex-report.json`.
- **F3.11:** app legado grava `caption_en` real e só marca estágios `done` com evidência.

## Fase 4 — concluída (11/12, F4.9 aberta)

- **F4.1:** scheduler por `StageClass` (Fast/Heavy/Maintenance), janela `max_inflight_jobs` (default 4) e
  backpressure por `Condvar`; exclusão por asset; métricas por classe/estágio.
- **F4.2:** passo rápido (probe/thumb/embed) antes do pesado; `AssetReady` entrega o card à grade cedo.
- **F4.3:** uma passada de FFmpeg por vídeo para todos os keyframes (≈3,9× vs N seeks), com fallback
  por timestamp.
- **F4.4:** provider/dtype/`load_ms` reais por sessão ONNX; Configurações e proveniência por etapa.
- **F4.5:** watcher incremental por caminho com debounce de 500 ms; rename mantém id, delete não reindexa.
- **F4.6:** etapa, taxa (janela 5 s) e ETA (clamp 24 h) no progresso, sem inventar número.
- **F4.7:** pausa/retomada/crash: lease devolvido, reexecução idempotente, OCR/ASR canceláveis.
- **F4.8:** orçamento de VRAM 5 GiB, estimativa 1,15× pelo manifesto, evicção LRU sem derrubar lease,
  `VramExhausted` em GPU / fail-open em CPU, `VramStats`.
- **F4.10:** fast lane: no máximo 1 job pesado em voo, deixando a janela para o passo rápido; o
  progresso mostra “N prontas” antes do enriquecimento.
- **F4.11:** jobs agrupados por estágio (`scene_detect→keyframes→vad→caption→tag→ocr→faces→asr→
  embed_audio→embed_text`) para manter o modelo carregado entre assets.
- **F4.12:** encoder de imagens processa N imagens por chamada ONNX, com fallback automático para
  uma imagem por chamada quando o modelo exportado tem batch fixo.
- **F4.9:** a taxa total de 1.000 fotos (2,03 img/s) ainda não bate a meta de 2×; medir com provider
  GPU e atacar o custo de tag/caption/batching.

## Fase 5 — concluída (18/18)

Tema semântico claro/escuro com contraste AA e ícones vetoriais; grade cover com hover e card clicável;
teclado completo (setas/Shift/Ctrl/Home/End/PageUp/PageDown, Enter/Espaço, F, 0–5, Ctrl+A, type-ahead);
menu de contexto e barra de lote; notificações com severidade, histórico e desfazer (nota/favorito/tags/fusão);
chips de evidência com salto ao momento; facetas e autocomplete; edição de tags de IA e XMP; “buscar similares”
com kNN real; visualizador com pan/zoom no cursor/fullscreen/pré-carga; player com áudio real (`cpal`),
PTS/drift < 20 ms, volume e transcrição sincronizada; pessoas/duplicatas/pastas inteligentes; cabeçalho
responsivo com datas sticky; onboarding e modo degradado honesto.

Correções pós-build: caminhos `\\?\` normalizados no catálogo/DB/UI/Explorer (F5.15); raízes
removidas não ressuscitam de volumes antigos e volumes `root:` sem assets são podados (F5.16);
a grade esconde `pending` sem preview, `missing`, `ignored` e `error`, e “N prontas” é publicado
no instante do `AssetReady` (F5.17); `uv-cli db reset --force` apaga DB/JSON/cache e recria o
schema vazio, com `vol-unrooted` criado para não falhar a FK ao salvar sem raízes (F5.18).
Player e busca agora sobrevivem a um scan incremental: o modal guarda o asset e resolve vizinhos
por `find_asset`, os hits cruzam catálogo + página, e o painel mostra “Indexação pesada: N/M
completas” (F5.19). A fila pesada passou a agrupar por etapa (faces→caption→tag→ocr→asr), o
clustering de rostos roda sozinho ao fim da detecção, e o ArcFace alinhado por landmarks substituiu
o crop 1×1 que colapsava todas as identidades (F5.20). O ícone do app está embutido no executável,
na janela e nos atalhos do instalador (F5.21). O player passou a cachear áudio em blocos de 10 s
em vez de abrir um FFmpeg por tick (F5.22); favoritos/estrelas viraram apenas desempate no ranking
e a fila coloca tag/OCR antes de caption (F5.23); a grade corrigiu o culling em coordenadas de tela
e os cartões de Pessoas empilham as sugestões de fusão sem sobrepor botões (F5.24). A abertura de
uma biblioteca já indexada não revarre mais todas as raízes: retoma jobs pendentes e requeueia
leases órfãos de um fechamento/crash, sem reiniciar o progresso (F5.25).

## Fase 6 — backlog condicional (D11)

- **F6.12 — implementado (fotos e vídeos):** `asset_duplicates` (migração 0007), resolução de
  artefatos pelo canônico no load, cópia `Ready` sem jobs, vetor visual para foto, FTS/tags/caption
  para a cópia. Vídeo reaproveita frames/cenas/OCR/transcrição do canônico; a busca vetorial ainda
  devolve a canônica. Promoção automática e resolução de grupo na UI ficam em F6.22.
- **F6.13 — implementado (fases A–C):** planner, move same/cross-volume, journal/undo, quarentena,
  selo/filtro “Duplicata” e guarda da canônica. Fase D (UUID de volume, rede/OneDrive) pendente.
- **F6.14 — feito (medição real; defaults mantidos):** conjunto congelado `1368a3f4…f875` (200 mídias,
  52 consultas, 757 rótulos humanos). Dev: baseline Recall@10 0,0347 / MRR 0,0957 / nDCG@10 0,0353;
  `w.visual=0.6` 0,0372 / 0,0990 / 0,0374. Test confirmou `w.visual=0.6` (0,0300 / 0,0583 / 0,0249).
  Defaults **não** alterados: cobertura de rótulos e dominância de frames de vídeo ainda limitam a
  medição. F6.20/F6.22 ficam como melhorias futuras, não bloqueiam o instalador. A próxima
  calibração usa bootstrap de IA + feedback em uso (F6.20), não outra revisão manual em massa.
- **F6.15/F6.16/F6.17 — implementados (validação visual pendente):** largura/scroll do inspetor,
  margem/colunas da grade e chips de evidência no card.
- **F6.18/F6.19 — pesquisados; desenho registrado:** busca por região e refino adulto. F6.19 tem
  alternativas de detector (NudeNet opcional/AGPL vs Grounding DINO/Florence-2) e exige avaliação
  humana antes de default.
- **F6.20 fases 1-4 / F6.22 fases 1-2 implementadas; F6.21 planejado:** feedback no inspetor,
  aprendizado ativo/fine-tuning opcional e resolução de duplicata de vídeo na busca/avaliação.
  O F6.20 já tem migração 0008 + `EvalFeedbackRepo`, comandos Set/Delete/Load/Batch, seção de um
  clique no inspetor (detalhes opcionais, desfazer e recarga por consulta), lote na grade, selo ✓,
  filtro “Não avaliados” e `eval feedback stats/export` com merge em `labels.jsonl` (`source:
  human`, frozen recusado); faltam fases 5-6 (expansão/re-rank opt-in e docs de privacidade). O
  F6.22 já colapsa duplicatas no `eval build`, resolve o rel map para a canônica e oferece “Ver
  cópias exatas” na UI; fases 3-4 (promoção/clonagem) pendentes. O F6.20 adota feedback de um
  clique + fila ativa; pré-rótulos de IA são bootstrap provisório, não revisão humana. Ver
  [`duplicatas-video-finetuning-adulto.md`](duplicatas-video-finetuning-adulto.md) e
  [`avaliacao-proativa-e-feedback.md`](avaliacao-proativa-e-feedback.md).

## Medições relevantes

| Métrica | Resultado | Origem |
|---|---|---|
| `save_assets` (1 asset) vs save completo (50) | ~1,0 ms vs ~33 ms | F2.12 |
| Keyframes de vídeo (4 s, 64×64) | 107 ms em 1 passada vs 416 ms em 4 | F4.3 |
| Matriz f16 768d | ~1.556 B/linha (~77 MB/50k, ~307 MB/200k) | F2.7 |
| Orçamento de VRAM | 5 GiB, 1,15× estimativa | F4.8 |
| Baseline F0 (real 56 / 10k) | abertura 392,9/1.812,4 ms; busca p95 1,2/65,8 ms | F0.18 |
| Calibração F6.14 (dev/test) | Recall@10 0,0347/0,0100; nDCG@10 0,0353/0,0110; melhor `w.visual=0.6` | F6.14, 2026-11-17 |

A meta de aceite da F2 com 50k sintéticos **não foi medida nesta máquina**; o caminho foi validado por
testes de keyset, matriz e concorrência. A linha de base da F3.1 foi construída e congelada em
2026-11-17 (200 mídias, 52 consultas, 757 rótulos humanos), mas a cobertura de rótulos ainda limita a
calibração (F6.20/F6.22).

## Limitações conhecidas

- F1.1/F1.2/F1.3/F1.4/F1.7/F1.10/F1.11 seguem parciais/pendentes (arquivo `service/mod.rs` ainda grande;
  páginas não carregam vetores/OCR no inspetor; filtros de data/cor/proporção no cliente).
- `library.json` é backup/export; um restore exige schema igual ao da build.
- Reexecução de `faces` pode duplicar detecções (pins preservados); reindexação normaliza.
- Cenas não guardam vetor próprio no DB; `transcript_words`/`scene_id` só voltam na reindexação.
- `xmp_exported` só persiste no modo JSON; no DB fica em memória.
- fp16 do SigLIP não foi executado localmente (só seleção/manifesto); `vram_bytes` é estimativa.
- Player: velocidade ≠ 1.0 reproduz sem áudio; fullscreen não é testável headless.
- Duplicata de vídeo: a cópia reaproveita artefatos, mas a busca **vetorial** devolve a canônica;
  o FTS/caption/tags podem devolver a cópia. Promoção quando a canônica desaparece e resolução de
  grupo na UI ficam em F6.22.

## 2.0 — onda de latência (2026-11-26)

Progresso detalhado e evidências em [`plano/progresso/2.0/STATUS.md`](plano/progresso/2.0/STATUS.md).

| Frente | Estado | Números |
|---|---|---|
| ANN HNSW persistente (UV2-31..34) | integrada opt-in; 100k/500k reais pendentes | 200 assets 768d: k-th-distance 1,0000; `--ann` p95 84,75 vs 90,91 ms |
| Cache de consulta (UV2-35) | fechado no escopo medido | 200 assets: p95 84,33 → 1,33 ms no hit; 1000 hits/100 misses |
| ReadPool (UV2-36) | adotado no runtime; telemetria no writer | 4 leitores + ingestão; p95 concorrente 91,97 ms |
| Canais paralelos (UV2-37) | mecanismo pronto, ganho não medido em escala | paridade 1×4; ruído em 200 assets |
| Streaming/head-first (UV2-38) | parcial limitado e antes do rerank | embed 61,8 ms de 71,9; p95 85,7 ms (10) / 94,0 ms (100) |
| Hidratação em lote (UV2-39) | sem N+1, contador de statements | 9 consultas para 125 assets (0,07/resultado); p95 95,3 ms em 100 |
| ANN incremental (UV2-31/32) | delta com watermark/journal, fallback exato | `sync.txt`/`keys.txt`; 11 testes de integração |
| Telemetria (UV2-36c) | evento síncrono + impressões em lote | 11 testes de atomicidade/lote |
| Distribuição pessoal (G4) | instalador 2.0.0 não assinado; smoke Online/Offline | DirectML 2,09 GiB instalado; Online 24,22 MiB; ver `evidence/G4.md` |
| Espaço (G6) | report/dry-run/hardlink/undo de duplicatas exatas | 10 testes + E2E; quarentena/UI pendentes |

G2 continua `BLOQUEADO`: faltam biblioteca real 100k/500k, filtros finos/fan-out de vídeo,
tie-break de recall estrito e revisores. O primeiro card não cumpre 50 ms neste host porque o
embedding da consulta (~65–70 ms) domina.
- A primeira calibração F6.14 ainda é limitada pela cobertura de rótulos (só pares do draft) e pela
  dominância de frames de vídeo; não promover `w.visual=0.6` a default antes de F6.20/F6.22.
- Instaladores v1.x são **não assinados** (D22): o SmartScreen pode avisar.

## Artefatos v1.0.10 (2026-11-17)

| Variante | Arquivo | Tamanho | SHA-256 |
|---|---|---:|---|
| Offline DirectML + CPU | `dist/UltraVision-Setup.exe` | 1.516,20 MB | `76CF16D59C792F8DFD81D7EAF87F350ACF7FF22E55307C6EE1CFED900752C1F7` |
| Offline CUDA 13 + cuDNN 9 | `dist/UltraVision-Setup-CUDA.exe` | 2.609,12 MB | `29AC7C9498121BE0C215F87A1DF6824C5D820D8A93DB52EC34CE0FAD63324439` |
| Online | `dist/UltraVision-Setup-Online.exe` | 21,14 MB | `72331324A6BD82709B0B3A43D0466E687C2644F79B6283278374E60E84918E67` |

Não assinados (D22): o SmartScreen pode avisar. Nesta sessão somente o **CUDA 1.0.10** foi
reconstruído; DirectML e Online continuam 1.0.8. Os instaladores preservam `%LOCALAPPDATA%\UltraVision`
e atualizam versões anteriores in-place.

## Como verificar

```powershell
cargo xtask ci          # gate completo
cargo xtask ci-local    # gate hermético (sem testes real_*)
cargo test --workspace --lib --tests
```

Instaladores:

```powershell
cargo build --release -p uv-app -p uv-cli
.\installer\build-installer.ps1 -Variant All -Version 1.0.0 -SkipTests -SkipBuild
```
