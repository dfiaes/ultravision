# UltraVision — Estado da implementação

> Branch `ultravision-opencode` · atualizado em 2026-11-16
> Fonte de verdade do escopo: [`plano/PLANO.md`](plano/PLANO.md).
> Progresso operacional: [`plano/progresso/`](plano/progresso/).

## Resumo

| Fase | Estado | Tarefas feitas |
|---|---|---:|
| F0 — Integridade e gate | **concluída** | 19/19 |
| F1 — Responsividade sobre JSON | parcial (split pragmático, D13) | 8/15 |
| F2 — SQLite como armazenamento único | **concluída** | 19/20 (F2.11 cancelada por D23) |
| F3 — Qualidade de busca, tags e conteúdo | **concluída** | 13/13 |
| F4 — Throughput de indexação | **concluída** (F4.9 aberta) | 11/12 |
| F5 — UX e produto | **concluída** | 25/25 |
| F6 — Backlog | backlog condicional (D11) | 0/19 (F6.12–F6.17 implementados; F6.14/F6.18/F6.19 pendentes) |

O gate local `cargo xtask ci` (arquitetura + fmt + clippy + testes do workspace) está verde.
O CI remoto segue adiado para F6.11 (sem remote/`gh`); há `cargo xtask ci-local` + hook de pré-push.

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

- migrações 0002–0007 (`asset_stage_status`, `asset_tags.model_id`, legenda no FTS, `preview_unavailable`,
  `locked_person`, `adult_score`, `person_merges`, `asset_duplicates`), `schema_version=7`;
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
  O conjunto real de ~200 mídias depende da biblioteca do usuário e da revisão humana; nada sintético foi
  comitado como real.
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

## Medições relevantes

| Métrica | Resultado | Origem |
|---|---|---|
| `save_assets` (1 asset) vs save completo (50) | ~1,0 ms vs ~33 ms | F2.12 |
| Keyframes de vídeo (4 s, 64×64) | 107 ms em 1 passada vs 416 ms em 4 | F4.3 |
| Matriz f16 768d | ~1.556 B/linha (~77 MB/50k, ~307 MB/200k) | F2.7 |
| Orçamento de VRAM | 5 GiB, 1,15× estimativa | F4.8 |
| Baseline F0 (real 56 / 10k) | abertura 392,9/1.812,4 ms; busca p95 1,2/65,8 ms | F0.18 |

A meta de aceite da F2 com 50k sintéticos **não foi medida nesta máquina**; o caminho foi validado por
testes de keyset, matriz e concorrência. A linha de base da F3.1 também depende do conjunto real revisado.

## Limitações conhecidas

- F1.1/F1.2/F1.3/F1.4/F1.7/F1.10/F1.11 seguem parciais/pendentes (arquivo `service/mod.rs` ainda grande;
  páginas não carregam vetores/OCR no inspetor; filtros de data/cor/proporção no cliente).
- `library.json` é backup/export; um restore exige schema igual ao da build.
- Reexecução de `faces` pode duplicar detecções (pins preservados); reindexação normaliza.
- Cenas não guardam vetor próprio no DB; `transcript_words`/`scene_id` só voltam na reindexação.
- `xmp_exported` só persiste no modo JSON; no DB fica em memória.
- fp16 do SigLIP não foi executado localmente (só seleção/manifesto); `vram_bytes` é estimativa.
- Player: velocidade ≠ 1.0 reproduz sem áudio; fullscreen não é testável headless.
- Instaladores v1.x são **não assinados** (D22): o SmartScreen pode avisar.

## Artefatos v1.0.9 (2026-11-17)

| Variante | Arquivo | Tamanho | SHA-256 |
|---|---|---:|---|
| Offline DirectML + CPU | `dist/UltraVision-Setup.exe` | 1.516,20 MB | `76CF16D59C792F8DFD81D7EAF87F350ACF7FF22E55307C6EE1CFED900752C1F7` |
| Offline CUDA 13 + cuDNN 9 | `dist/UltraVision-Setup-CUDA.exe` | 2.608,31 MB | `C38FED73F40617867166E921C2DD0DBE8441190289F8DEB4C963702B7EE4EF6B` |
| Online | `dist/UltraVision-Setup-Online.exe` | 21,14 MB | `72331324A6BD82709B0B3A43D0466E687C2644F79B6283278374E60E84918E67` |

Não assinados (D22): o SmartScreen pode avisar. Nesta sessão somente o **CUDA 1.0.9** foi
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
