# UltraVision 2.0.0 — Ledger de Gates

> **Fonte de verdade:** [`docs/plano/PLANO-2.0.md`](../../PLANO-2.0.md)
> **Regra:** nenhuma onda começa sem o gate anterior `PASS` e assinado por implementador + revisor.
> **Regra:** `PASS` sem commit, comando e evidência é inválido.

## Status atual

| Gate | Onda | Status | Data | Commit | Implementador | Revisor | Comando | Evidência |
|---|---|---|---:|---|---|---|---|---|
| G0 — Verdade (G0-A + G0-B) | 0 | `EM ANDAMENTO` | 2026-11-26 | `0662aa4` + docs | agente OpenCode | pendente | G0-A tecnicamente completo (paridade CPU×CUDA e app×eval com pesos reais); falta assinatura de revisor e ci no commit de fechamento; G0-B parcial (UV2-95/96 feitos; UV2-107 medido; UV2-103/104/30 acrescentaram medição real/sintética, mas classes de consulta e UV2-97/98/99 ainda dependem de dados humanos) | [G0](evidence/G0.md) · [UV2-00](evidence/UV2-00.md) · [UV2-01](evidence/UV2-01.md) · [UV2-02](evidence/UV2-02.md) · [UV2-03](evidence/UV2-03.md) · [UV2-04](evidence/UV2-04.md) · [UV2-08](evidence/UV2-08.md) · [UV2-30](evidence/UV2-30.md) · [UV2-95](evidence/UV2-95.md) · [UV2-96](evidence/UV2-96.md) · [UV2-97](evidence/UV2-97.md) · [UV2-98](evidence/UV2-98.md) · [UV2-99](evidence/UV2-99.md) · [UV2-103](evidence/UV2-103.md) · [UV2-104](evidence/UV2-104.md) · [UV2-107](evidence/UV2-107.md) |
| G1 — Fundação de qualidade | 1 | `BLOQUEADO` | — | — | — | — | `uv-cli eval run --split validation --profile full --gate recall_at_10=0.55,ndcg_at_10=0.45` | — |
| G2 — Qualidade e latência | 2 | `BLOQUEADO` | — | — | — | — | `uv-cli eval run --split test --profile full --gate recall_at_10=0.75,ndcg_at_10=0.65` | [UV2-31](evidence/UV2-31.md) · [UV2-32](evidence/UV2-32.md) · [UV2-33](evidence/UV2-33.md) · [UV2-34](evidence/UV2-34.md) · [UV2-35](evidence/UV2-35.md) · [UV2-36](evidence/UV2-36.md) · [UV2-37](evidence/UV2-37.md) · [UV2-38](evidence/UV2-38.md) · [UV2-39](evidence/UV2-39.md) |
| G3 — Throughput | 2 | `BLOQUEADO` | — | — | — | — | `uv-cli bench ingest --min-fast 25 --min-full 5` | — |
| G4 — Pacote Windows pessoal | 2 | `EM ANDAMENTO` | 2026-11-26 | `2f2d034` | agente OpenCode | proprietário (pendente) | build All + verify-artifacts + smoke Online/Offline | [G4](evidence/G4.md) · [UV2-105](evidence/UV2-105.md) · [ADR-006](../../../adr/ADR-006-personal-windows-v2-scope.md) |
| G5 — macOS | 3 | `FORA DE ESCOPO` | 2026-11-26 | — | proprietário | — | ADR-006: V2 Windows pessoal, sem distribuição | [G5 fora de escopo](evidence/G5-out-of-scope.md) |
| G6 — Liberar espaço | 3 | `EM ANDAMENTO` | 2026-11-26 | `2f2d034` | agente OpenCode | pendente | `uv-cli space report/apply/undo` (report, dry-run, hardlink, undo) | [G6](evidence/G6.md) |
| G7 — Anti-drift | 4 | `BLOQUEADO` | — | — | — | — | `cargo xtask arch-check && cargo xtask plan-check` | [UV2-108](evidence/UV2-108.md) |

## Como fechar um gate

1. Rodar **todos** os comandos da seção do gate, na máquina de referência.
2. Salvar a saída em `evidence/G<X>.md` (modelo em [`evidence/TEMPLATE.md`](evidence/TEMPLATE.md)).
3. Preencher a linha do gate com data, commit, implementador, revisor, comando e link da evidência.
4. Abrir PR de fechamento de gate contendo **apenas** o ledger, a evidência e as atualizações de plano/status.
5. O revisor confere: comando reproduzível, hardware correto, números dentro do orçamento, nenhuma evidência inventada.
6. Só então a onda seguinte pode começar.

## Regras de invalidação

Um gate volta para `BLOQUEADO` se:

- o commit de fechamento não contém a evidência;
- o comando de aceite não passa no CI;
- um número foi medido em hardware diferente do declarado;
- uma tarefa `feito` da onda não tem `evidence/<ID>.md`;
- houve desvio de plano sem ADR.

## G0 — Verdade (G0-A + G0-B)

**Objetivo:** provar que a medição usa o runtime real, sem fallback determinístico, e que a baseline tem métricas, qrels e splits capazes de reprovar o produto. O baseline de 8,5% (11 consultas, M0) é smoke test, não qualidade.

### G0-A — Integridade do runtime

```powershell
cargo xtask ci
cargo xtask ci-local
uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-ai-labels --fail-on-deterministic --fail-on-ai-labels
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --require-real
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode deep --require-real
uv-cli eval explain --set E:\avaliacao-uv --split validation --limit 20
cargo xtask plan-check
```

**PASS somente se:**

- [x] `eval audit` retorna 0 artefatos determinísticos e 0 compactos.
- [x] O baseline registra `model_id`, `provider`, `dtype` e `mode` por espaço.
- [x] `fast` e `deep` usam o mesmo `SearchRuntime` do app com ONNX real/CUDA, não só fixture determinística (fast real em `baseline-test`; deep real em UV2-03).
- [x] Deep usa BGE real (`uv-cli eval run --mode deep --require-real`) — Full e M0; ver `evidence/UV2-03.md`.
- [x] Perfil Full executa caption/OCR/faces/ASR e registra cobertura por estágio (não M0): caption 100%, faces 69%, OCR 29,5%, transcript 5,5%, tags 52%; `onnx=6 deterministic=0 compact=0`. A completude por elegibilidade é G1.
- [x] `eval explain` de 20 consultas anexado (`evidence/UV2-05.md`).
- [x] Paridade numérica CPU×CUDA com pesos reais: texto cos 0,999272; BGE mesma ordem com Δsigmoid 0,024920 (`bba0e65`).
- [x] Paridade app×eval com pesos reais: `search_parity_real_tests` compara o top-10 do app e do eval no mesmo banco — listas idênticas, `embed_text` ONNX/CUDA não compacto (`9a1f1a5`).
- [x] O gate dourado de 100 consultas roda no CI como teste estrutural.
- [x] Evidência `evidence/G0.md` atualizada com Full/Deep e hashes (UV2-03).

### G0-B — Metodologia e baseline

```powershell
uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-ai-labels
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --require-real
uv-cli eval compare --baseline baseline-g0a.json --candidate baseline-g0b.json --paired --bootstrap 10000
cargo xtask plan-check
```

**PASS somente se:**

- [x] UV2-95: Recall@k convencional, recall normalizado, Success@10 e MRR@10/100 separados; baseline recalculado (`evidence/UV2-95.md`).
- [x] UV2-96: candidate recall medido por estágio (união, pré-fusão, rerank, pós-MMR, final) (`evidence/UV2-96.md`).
- [ ] UV2-97: mecanismo de origem/revisão/adjudicação e rejeição de IA pronto (`evidence/UV2-97.md`); falta preencher adjudicação, guideline e dupla anotação no conjunto real.
- [ ] UV2-98: `validation` e detecção de vazamento de texto/grupo prontas (`evidence/UV2-98.md`); faltam consultas de validation, lockbox e paráfrases agrupadas no conjunto real.
- [ ] UV2-99: `negative_kind`, FPR e curva risk–coverage prontos (`evidence/UV2-99.md`); faltam negativas classificadas, amostra maior e limiar de abstenção calibrado.
- [ ] UV2-107: ablações por estágio com índice congelado anexadas (`evidence/UV2-107.md`); harness e medição prontos, falta classe anotada nas consultas.
- [ ] Run manifest único por execução (set, split, perfil, modo, commit, modelos, config, geração); `eval ablate` já inclui esses campos, mas o baseline geral ainda não os consolida.
- [ ] Evidência `evidence/G0.md` com saída colada, hashes e links das tarefas acima.

> O test lacrado **não** é aberto em G0. A meta de 0,75/0,65 só pode ser avaliada em G2, depois de G0-B e G1.

## G1 — Fundação de qualidade

```powershell
uv-cli eval run --set E:\avaliacao-uv --split validation --profile full --mode fast --gate recall_at_10=0.55,ndcg_at_10=0.45
uv-cli eval compare --baseline baseline-g0b.json --candidate baseline-g1.json --paired --bootstrap 10000
uv-cli eval audit --set E:\avaliacao-uv --split validation --profile full --require-real --fail-on-ai-labels
```

**PASS somente se:**

- [ ] Cobertura ≥ 95% dos **elegíveis** por estágio (caption/tag/OCR/ASR/faces), com motivos de `skipped`.
- [ ] `judged@10` ≥ 0,80; itens não julgados declarados.
- [ ] `candidate recall@100` ≥ 0,80, medido por estágio.
- [ ] Nenhuma classe de consulta piora > 2 pp com IC 95%.
- [ ] Consultas negativas reportadas com abstenção calibrada e risk–coverage.
- [ ] 0 artefatos determinísticos.
- [ ] `eval explain` anexado para 10 consultas representativas.
- [ ] Test lacrado não foi usado para calibrar; run manifest presente.

## G2 — Qualidade alvo e latência

> O test lacrado é aberto **uma vez** neste gate. Toda calibração anterior usa validation.

```powershell
uv-cli eval run --set E:\avaliacao-uv --split test --profile full --mode fast --gate recall_at_10=0.75,ndcg_at_10=0.65
uv-cli eval run --set E:\avaliacao-uv --split test --profile full --mode deep --gate ndcg_at_10=0.68
uv-cli eval compare --baseline baseline-g1.json --candidate baseline-g2.json --paired --bootstrap 10000
uv-cli ann check --space visual --recall 0.98
uv-cli bench search --library <100k> --p95-ms 40
uv-cli bench search --library <500k> --p95-ms 120
uv-cli bench search --library <100k> --mode deep --p95-ms 250
uv-cli bench search --library <100k> --filter date:2020..2025 --p95-ms 60
uv-cli bench search --library <100k> --during-ingest --p95-ms 80
uv-cli eval frontier --set E:\avaliacao-uv --split validation --k 20,50,100 --report docs/benchmarks/rerank-frontier.md
```

**PASS somente se:**

- [ ] Recall@10 convencional ≥ 0,75 e nDCG@10 ≥ 0,65 no test lacrado; MRR@10 e Success@10 reportados.
- [ ] `judged@10` ≥ 0,85; nenhum item não julgado tratado como zero sem análise de sensibilidade.
- [ ] `candidate recall@100` ≥ 0,90 por estágio; se baixo, o gargalo é retrieval, não ranking.
- [ ] UV2-100/101/102/103/104 `feito`: fast path exato, sem cap de 100k, hidratação em lote, telemetria assíncrona, gerações de índice.
- [ ] ANN recall@10 ≥ 0,98 contra busca exata, com filtros e fan-out de vídeo.
- [ ] p95 dentro dos orçamentos da §3.2, com cache off/on separado e ingestão concorrente.
- [ ] Nenhuma regressão nas classes pessoa/OCR/fala/visual pura > 1 pp com IC.
- [ ] Benchmark JSON anexado com hardware/data e run manifest.
- [ ] UV2-90: o score do cross-encoder define a ordem do top-k reranqueado (não há bônus aditivo).
- [ ] UV2-91: orçamento de 512 tokens por item com corte por canal e trechos ordenados por relevância.
- [ ] UV2-92: `rerank-frontier.md` anexado e default escolhido dentro das regras da §3.5.
- [ ] UV2-93: resumo de 150 tokens ou embedding única com ≥8× itens/s em modo throughput opt-in e perda dentro da §3.5; ou descartado com medição/ADR anexado.
- [ ] Nenhuma configuração default custa > 1 pp de nDCG@10 por < 2× de throughput; o modo throughput opt-in (≥8×) pode aceitar até 2 pp com IC 95% e ADR.

> UV2-94 (batching por comprimento) é otimização de throughput, não critério de G2; entra depois do gate se o p95 Deep estiver no limite.

**Estado em 2026-11-26 (`a0b8094`):** ANN HNSW persistente com `ann build`/`ann check`, `--ann` opt-in em `search`/`bench search` (p95 84,75 ms vs 90,91 exato em 200 assets, 1400/1400 servidas) e reindex `--ann` sincronizando a geração; recall real 768d com k-th-distance **1,0000** (estrito 0,546 por rajadas quase idênticas). Cache LRU derruba o p95 de 200 assets para 1,33 ms no hit. `ReadPool` adotado, canais paralelos com paridade 1×4, busca concorrente a 32 fotos com p95 91,97 ms. Decomposição do primeiro card: embed 61,8 ms, retrieval 6,6, hydrate 0,9, aggregate 0,0; hidratação usa 9 statements para 125 assets; p95 85,7 ms (10 resultados) e 95,3 ms (100, após remover reagregação/diversidade O(n²)). O gate continua `BLOQUEADO`: falta 100k/500k reais, filtros/fan-out, tie-break de produto para recall estrito, orçamento de primeiro card e revisores.

## G3 — Throughput

```powershell
uv-cli bench ingest --root fixtures/photos-1k --min-fast 25 --min-full 5 --max-vram-gb 4.5
uv-cli bench ingest --root fixtures/videos-100 --min-fast 10 --min-full 2
```

**PASS somente se:**

- [ ] Fast lane ≥ 25 img/s; full ≥ 5 img/s na 3060, com **mídia real** (não só sintética 192×144).
- [ ] Fast e Full medidos separadamente; p95 até `AssetReady`.
- [ ] Sem OOM com orçamento de 4,5 GB.
- [ ] Provider real registrado por estágio.
- [ ] Retomada após interrupção sem duplicar trabalho.
- [ ] Métricas por estágio no JSON, com `skipped` explicado por elegibilidade/falha.

## G4 — Pacote Windows pessoal

> Escopo ADR-006: instalável não assinado para uso local; sem distribuição/comercialização.

```powershell
powershell -File installer/build-installer.ps1 -Version 2.0.0 -Variant All
powershell -File installer/verify-artifacts.ps1 -DistDir dist
uv-cli db migrate --to 10 --backup --fixture fixtures/db-10k
uv-cli db restore --backup <auto> && uv-cli db check --integrity
```

**PASS somente se:**

- [x] Build reproduzível com hashes e tamanhos dos três artefatos (Offline, CUDA, Online).
- [ ] Instalação limpa, upgrade 1.0.10 → 2.0.0 e rollback testados sem perder a biblioteca. (instalação/reinstalação/desinstalação OK; upgrade real pendente)
- [x] Online ≤ 35 MB; core ≤ 700 MB; full ≤ 2,2 GB instalado / ≤ 1,8 GB comprimido **demonstrado** (ADR-005; instalado vs comprimido declarado).
- [x] Migração 8→10 com backup, `integrity_check` ok e restore testado; geração de índice publicada atomicamente.
- [x] Manifesto mantém `LicenseRef-InsightFace-NonCommercial`; não há redistribuição.
- [x] Smoke test executa `uv-app.exe` e `uv-cli.exe` após instalar.

## G5 — macOS

**FORA DE ESCOPO** pela ADR-006. Não bloqueia a V2 Windows pessoal. Comandos originais ficam como referência para uma versão pública futura:

```bash
codesign --verify --deep --strict UltraVision.app
spctl -a -vv UltraVision.app
xcrun stapler validate UltraVision.dmg
cargo xtask ci-local
uv-cli bench search --library <100k> --p95-ms 30
uv-cli bench ingest --root fixtures/photos-1k --min-fast 60 --min-full 15
```

**PASS somente se:**

- [ ] App notarizado e staple válido.
- [ ] Paridade funcional com Windows na matriz de features.
- [ ] p95 ≤ 30 ms em 100k no M3 Max.
- [ ] Full ≥ 15 img/s e fast ≥ 60 img/s.
- [ ] Nenhum `#[cfg(platform)]` fora de `uv-platform`.

## G6 — Liberar espaço

```powershell
uv-cli space report --library <fixture> --json
uv-cli space apply --library <fixture> --dry-run --report space-dry.json
uv-cli space apply --library <fixture> --hardlink --journal space-journal.jsonl
uv-cli space undo --library <fixture> --journal space-journal.jsonl
```

**Implementado em `2f2d034`:** relatório, dry-run, hardlink e undo de duplicatas exatas passam em 10 testes. O gate continua `EM ANDAMENTO` porque quarentena/arquivo externo/lixeira, UI de vídeo e o relatório final de 10 GB (UV2-73..79) não foram entregues.

**PASS somente se:**

- [ ] Dry-run não toca nenhum arquivo.
- [ ] Hardlink libera espaço e mantém todos os caminhos válidos.
- [ ] Undo restaura 100% do estado anterior.
- [ ] Nenhuma última cópia é removida.
- [ ] Journal íntegro e auditável.

## G7 — Anti-drift

```powershell
cargo xtask ci
cargo xtask arch-check
cargo xtask plan-check
```

**PASS somente se:**

- [ ] Nenhum arquivo novo acima de 2.000 linhas.
- [ ] Toda tarefa `feito` tem `evidence/<ID>.md`.
- [ ] Todos os gates G0–G4 e G6 (incluindo G0-A/G0-B) têm commit, comando e revisor; G5 está fora de escopo pelo ADR-006.
- [ ] Toda execução de gate tem run manifest reproduzível.
- [ ] Nenhum P0 aberto.
- [ ] `PLANO-2.0.md`, `IMPLEMENTATION-STATUS.md` e `metricas.md` atualizados.

## Assinaturas

| Gate | Implementador | Data | Revisor | Data |
|---|---|---|---|---|
| G0 | | | | |
| G1 | | | | |
| G2 | | | | |
| G3 | | | | |
| G4 | | | | |
| G5 | | | | |
| G6 | | | | |
| G7 | | | | |

