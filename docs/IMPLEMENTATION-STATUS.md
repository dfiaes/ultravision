# UltraVision â€” Estado da implementaÃ§Ã£o

> Branch `ultravision-opencode` Â· atualizado em 2026-11-16
> Fonte de verdade do escopo: [`plano/PLANO.md`](plano/PLANO.md).
> Progresso operacional: [`plano/progresso/`](plano/progresso/).

## Resumo

| Fase | Estado | Tarefas feitas |
|---|---|---:|
| F0 â€” Integridade e gate | **concluÃ­da** | 19/19 |
| F1 â€” Responsividade sobre JSON | parcial (split pragmÃ¡tico, D13) | 8/15 |
| F2 â€” SQLite como armazenamento Ãºnico | **concluÃ­da** | 19/20 (F2.11 cancelada por D23) |
| F3 â€” Qualidade de busca, tags e conteÃºdo | **concluÃ­da** | 13/13 |
| F4 â€” Throughput de indexaÃ§Ã£o | **concluÃ­da** | 8/8 |
| F5 â€” UX e produto | **concluÃ­da** | 14/14 |
| F6 â€” Backlog | backlog condicional (D11) | 0/11 |

O gate local `cargo xtask ci` (arquitetura + fmt + clippy + testes do workspace) estÃ¡ verde.
O CI remoto segue adiado para F6.11 (sem remote/`gh`); hÃ¡ `cargo xtask ci-local` + hook de prÃ©-push.

## Fase 0 â€” concluÃ­da (19/19)

InstÃ¢ncia Ãºnica, troca de biblioteca, remoÃ§Ã£o/ejeÃ§Ã£o nÃ£o destrutiva, UTF-8/legenda por caractere,
status por etapa, `StrictManifest`, persistÃªncia atÃ´mica, logs rotativos, HEIC/AVIF via FFmpeg,
confirmaÃ§Ãµes, fmt/clippy/cfg, toolchain 1.100.0, `ci-local` + hook, proveniÃªncia/quarentena e baseline.
Commits em [`plano/progresso/fase-0.md`](plano/progresso/fase-0.md).

## Fase 1 â€” parcial (8/15, D13)

Feitas: F1.5 (debounce/cache), F1.6 (relevÃ¢ncia), F1.8 (prefixos), F1.9 (pool de miniaturas),
F1.12 (JSON compacto/30 s), F1.13 (scan indexado), F1.14 (filename fora do blob), F1.15 (benchmark).
F1.1 extraiu `ui/theme`, `ui/thumb_pool`, `service/stages` e `service/persistence`; actor/scan/search/views
seguem no arquivo grande. F1.2â€“F1.4, F1.7 (parcial), F1.10 e F1.11 continuam pendentes.

## Fase 2 â€” concluÃ­da (19/20)

SQLite Ã© a fonte de verdade do catÃ¡logo (`library.json` virou export/backup), com:

- migraÃ§Ãµes 0002â€“0006 (`asset_stage_status`, `asset_tags.model_id`, legenda no FTS, `preview_unavailable`,
  `locked_person`, `adult_score`, `person_merges`), `schema_version=6`;
- importador `library.json` â†’ `library.db` idempotente (IA legada como `legacy_unverified`, fora do FTS/ranking);
- `CatalogDbStore` com load/save, round-trip de cenas/OCR/transcriÃ§Ã£o e metadados de OCR;
- grade keyset (sem `OFFSET`) com â€œCarregar maisâ€ e `paged_assets`;
- busca do app sempre pelo `SearchOrchestrator` (ids remapeados);
- vetores em matriz f16 por espaÃ§o (cache LRU 512 MiB, kNN matricial, Matryoshka no fallback SQL);
- ingestÃ£o unificada no `IngestOrchestrator` (fila `jobs`, leases, retomada, proveniÃªncia por etapa);
- `DbWriterActor` Ãºnico com filas limitadas, `reply â‡’ COMMIT`, gravaÃ§Ã£o incremental por asset
  (`save_assets`: ~1,0 ms vs ~33 ms para 50 assets) e backup JSON com debounce;
- backup/restore (`VACUUM INTO` + `integrity_check`) e `export-json`;
- testes de WAL/leitores concorrentes/`busy_timeout`/crash/corrupÃ§Ã£o/restauraÃ§Ã£o.

`F2.11` (modo sombra) foi cancelada por D23. A F2.14/F2.20 fecharam o round-trip de cenas/OCR/transcriÃ§Ã£o.

## Fase 3 â€” concluÃ­da (13/13)

- **F3.1/F3.12:** `uv-cli eval build/freeze/run` (seleÃ§Ã£o determinÃ­stica, nomes neutros, split dev/test,
  mÃ©tricas graduadas) + fila de revisÃ£o no app (0â€“3, Enter, Ctrl+S, conjunto congelado somente leitura).
  O conjunto real de ~200 mÃ­dias depende da biblioteca do usuÃ¡rio e da revisÃ£o humana; nada sintÃ©tico foi
  comitado como real.
- **F3.2:** SigLIP 2 calibrado (`sigmoid(logit_scaleÂ·dot + logit_bias)`), antialias por mÃ©dia de Ã¡rea,
  variante fp16 no manifesto com fallback int8, confianÃ§a derivada de evidÃªncia (sem `0.92`), `model_id` 1.1.
- **F3.3:** tagger hÃ­brido de vocabulÃ¡rio aberto (tags livres do VLM + SigLIP para termos arbitrÃ¡rios),
  PT-BR/gÃ­rias/inglÃªs, sem censura, dedup por fold, `asset_tags` com `source`/`model_id`.
- **F3.5:** legenda **real** do Florence-2 (encoder/embed/decoder, greedy); sÃ­ntese por tags removida;
  `caption_source`; sem decoder â†’ `skipped`, nunca legenda inventada.
- **F3.4:** tags personalizadas de texto livre por kNN visual, sem reindexar e sem gravar `asset_tags`.
- **F3.6:** canais RRF `Caption`/`Ocr`/`Speech`/`Face` separados; reranker sÃ³ com evidÃªncia textual.
- **F3.7/F3.13:** keyframes proporcionais (5 s, piso 4, teto 32), dedupe por pHash, OCR/rostos em todos;
  correÃ§Ã£o do decoder d3d11va que devolvia frame lixo em vÃ­deos pequenos (validaÃ§Ã£o hwÃ—sw + fallback).
- **F3.8:** score adulto local persistido (migraÃ§Ã£o 0005), filtro `adulto:sim/nÃ£o` opt-in, modo discreto
  opcional, sem censura.
- **F3.9:** reclusterizaÃ§Ã£o com filtro de qualidade, sugestÃ£o de fusÃ£o em 0,68, desfazer fusÃ£o (0006).
- **F3.10:** reindexaÃ§Ã£o em lote preservando rating/favorito/nota/tags manuais/rostos fixados, com
  `reindex-report.json`.
- **F3.11:** app legado grava `caption_en` real e sÃ³ marca estÃ¡gios `done` com evidÃªncia.

## Fase 4 â€” concluÃ­da (8/8)

- **F4.1:** scheduler por `StageClass` (Fast/Heavy/Maintenance), janela `max_inflight_jobs` (default 4) e
  backpressure por `Condvar`; exclusÃ£o por asset; mÃ©tricas por classe/estÃ¡gio.
- **F4.2:** passo rÃ¡pido (probe/thumb/embed) antes do pesado; `AssetReady` entrega o card Ã  grade cedo.
- **F4.3:** uma passada de FFmpeg por vÃ­deo para todos os keyframes (â‰ˆ3,9Ã— vs N seeks), com fallback
  por timestamp.
- **F4.4:** provider/dtype/`load_ms` reais por sessÃ£o ONNX; ConfiguraÃ§Ãµes e proveniÃªncia por etapa.
- **F4.5:** watcher incremental por caminho com debounce de 500 ms; rename mantÃ©m id, delete nÃ£o reindexa.
- **F4.6:** etapa, taxa (janela 5 s) e ETA (clamp 24 h) no progresso, sem inventar nÃºmero.
- **F4.7:** pausa/retomada/crash: lease devolvido, reexecuÃ§Ã£o idempotente, OCR/ASR cancelÃ¡veis.
- **F4.8:** orÃ§amento de VRAM 5 GiB, estimativa 1,15Ã— pelo manifesto, evicÃ§Ã£o LRU sem derrubar lease,
  `VramExhausted` em GPU / fail-open em CPU, `VramStats`.

## Fase 5 â€” concluÃ­da (14/14)

Tema semÃ¢ntico claro/escuro com contraste AA e Ã­cones vetoriais; grade cover com hover e card clicÃ¡vel;
teclado completo (setas/Shift/Ctrl/Home/End/PageUp/PageDown, Enter/EspaÃ§o, F, 0â€“5, Ctrl+A, type-ahead);
menu de contexto e barra de lote; notificaÃ§Ãµes com severidade, histÃ³rico e desfazer (nota/favorito/tags/fusÃ£o);
chips de evidÃªncia com salto ao momento; facetas e autocomplete; ediÃ§Ã£o de tags de IA e XMP; â€œbuscar similaresâ€
com kNN real; visualizador com pan/zoom no cursor/fullscreen/prÃ©-carga; player com Ã¡udio real (`cpal`),
PTS/drift < 20 ms, volume e transcriÃ§Ã£o sincronizada; pessoas/duplicatas/pastas inteligentes; cabeÃ§alho
responsivo com datas sticky; onboarding e modo degradado honesto.

## MediÃ§Ãµes relevantes

| MÃ©trica | Resultado | Origem |
|---|---|---|
| `save_assets` (1 asset) vs save completo (50) | ~1,0 ms vs ~33 ms | F2.12 |
| Keyframes de vÃ­deo (4 s, 64Ã—64) | 107 ms em 1 passada vs 416 ms em 4 | F4.3 |
| Matriz f16 768d | ~1.556 B/linha (~77 MB/50k, ~307 MB/200k) | F2.7 |
| OrÃ§amento de VRAM | 5 GiB, 1,15Ã— estimativa | F4.8 |
| Baseline F0 (real 56 / 10k) | abertura 392,9/1.812,4 ms; busca p95 1,2/65,8 ms | F0.18 |

A meta de aceite da F2 com 50k sintÃ©ticos **nÃ£o foi medida nesta mÃ¡quina**; o caminho foi validado por
testes de keyset, matriz e concorrÃªncia. A linha de base da F3.1 tambÃ©m depende do conjunto real revisado.

## LimitaÃ§Ãµes conhecidas

- F1.1/F1.2/F1.3/F1.4/F1.7/F1.10/F1.11 seguem parciais/pendentes (arquivo `service/mod.rs` ainda grande;
  pÃ¡ginas nÃ£o carregam vetores/OCR no inspetor; filtros de data/cor/proporÃ§Ã£o no cliente).
- `library.json` Ã© backup/export; um restore exige schema igual ao da build.
- ReexecuÃ§Ã£o de `faces` pode duplicar detecÃ§Ãµes (pins preservados); reindexaÃ§Ã£o normaliza.
- Cenas nÃ£o guardam vetor prÃ³prio no DB; `transcript_words`/`scene_id` sÃ³ voltam na reindexaÃ§Ã£o.
- `xmp_exported` sÃ³ persiste no modo JSON; no DB fica em memÃ³ria.
- fp16 do SigLIP nÃ£o foi executado localmente (sÃ³ seleÃ§Ã£o/manifesto); `vram_bytes` Ã© estimativa.
- Player: velocidade â‰  1.0 reproduz sem Ã¡udio; fullscreen nÃ£o Ã© testÃ¡vel headless.
- Instaladores v1.0.0 sÃ£o **nÃ£o assinados** (D22): o SmartScreen pode avisar.

## Artefatos v1.0.0 (2026-11-16)

| Variante | Arquivo | Tamanho | SHA-256 |
|---|---|---:|---|
| Offline DirectML + CPU | `dist/UltraVision-Setup.exe` | 1.516,54 MB | `0845FC1DCA8A2F59B77CB986022014CE5685DE6F23C506CE863226252E4AD98A` |
| Offline CUDA 13 + cuDNN 9 | `dist/UltraVision-Setup-CUDA.exe` | 2.608,65 MB | `D5680F5C10EC1A1F32E5F3D03C8434E53C1F746413AFAAB28327E2F2ADF8CDB7` |
| Online | `dist/UltraVision-Setup-Online.exe` | 21,49 MB | `673C7BC701D207BFD6D02A6E23C980F9303E9E7480E2ACF13CA10C471731C5B6` |

NÃ£o assinados (D22): o SmartScreen pode avisar. Os instaladores preservam `%LOCALAPPDATA%\UltraVision`
e atualizam versÃµes anteriores in-place.

## Como verificar

```powershell
cargo xtask ci          # gate completo
cargo xtask ci-local    # gate hermÃ©tico (sem testes real_*)
cargo test --workspace --lib --tests
```

Instaladores:

```powershell
cargo build --release -p uv-app -p uv-cli
.\installer\build-installer.ps1 -Variant All -Version 1.0.0 -SkipTests -SkipBuild
```
