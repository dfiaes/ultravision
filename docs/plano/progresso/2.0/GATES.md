# UltraVision 2.0.0 — Ledger de Gates

> **Fonte de verdade:** [`docs/plano/PLANO-2.0.md`](../../PLANO-2.0.md)
> **Regra:** nenhuma onda começa sem o gate anterior `PASS` e assinado por implementador + revisor.
> **Regra:** `PASS` sem commit, comando e evidência é inválido.

## Status atual

| Gate | Onda | Status | Data | Commit | Implementador | Revisor | Comando | Evidência |
|---|---|---|---:|---|---|---|---|---|
| G0 — Verdade | 0 | `EM ANDAMENTO` | 2026-11-18 | `6f0151d` + worktree | agente OpenCode | pendente | critérios técnicos OK; falta assinatura do revisor | [G0](evidence/G0.md) · [UV2-00](evidence/UV2-00.md) · [UV2-01](evidence/UV2-01.md) · [UV2-02](evidence/UV2-02.md) · [UV2-04](evidence/UV2-04.md) · [UV2-08](evidence/UV2-08.md) |
| G1 — Fundação de qualidade | 1 | `BLOQUEADO` | — | — | — | — | `uv-cli eval run --gate recall_at_10=0.55,ndcg_at_10=0.45` | — |
| G2 — Qualidade e latência | 2 | `BLOQUEADO` | — | — | — | — | `uv-cli eval run --gate recall_at_10=0.75,ndcg_at_10=0.65` | — |
| G3 — Throughput | 2 | `BLOQUEADO` | — | — | — | — | `uv-cli bench ingest --min-fast 25 --min-full 5` | — |
| G4 — Distribuição | 2 | `BLOQUEADO` | — | — | — | — | assinatura + migração/restore + tamanhos | — |
| G5 — macOS | 3 | `BLOQUEADO` | — | — | — | — | notarização + benchmark M3 Max | — |
| G6 — Liberar espaço | 3 | `BLOQUEADO` | — | — | — | — | `space apply --dry-run && space undo` | — |
| G7 — Anti-drift | 4 | `BLOQUEADO` | — | — | — | — | `cargo xtask arch-check && cargo xtask plan-check` | — |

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

## G0 — Verdade

**Objetivo:** provar que a medição usa o runtime real, sem fallback determinístico.

```powershell
cargo xtask ci
cargo xtask ci-local
uv-cli eval audit --set E:\avaliacao-uv --require-real --fail-on-deterministic
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --require-real
uv-cli eval run --set E:\avaliacao-uv --split test --mode deep --require-real
cargo xtask plan-check
```

**PASS somente se:**

- [x] `eval audit` retorna 0 artefatos determinísticos e 0 compactos.
- [x] O baseline registra `model_id`, `provider`, `dtype` e `mode` por espaço.
- [x] `fast` e `deep` usam o mesmo `SearchRuntime` do app.
- [x] O conjunto congelado tem hash e `label_count` válidos.
- [x] O gate dourado de 100 consultas roda no CI.
- [x] `plan-check` verde.
- [x] Evidência `evidence/G0.md` com saída colada e hash do baseline.
- [ ] Assinatura do revisor em `GATES.md`.

## G1 — Fundação de qualidade

```powershell
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --gate recall_at_10=0.55,ndcg_at_10=0.45
uv-cli eval compare --baseline baseline-g0.json --candidate baseline-g1.json
```

**PASS somente se:**

- [ ] Cobertura de caption/tag/OCR/ASR ≥ 95% no conjunto.
- [ ] Nenhuma classe de consulta piora > 2%.
- [ ] Consultas negativas ≤ 8% de falsos positivos.
- [ ] 0 artefatos determinísticos.
- [ ] `eval explain` anexado para 10 consultas representativas.

## G2 — Qualidade alvo e latência

```powershell
uv-cli eval run --set E:\avaliacao-uv --split test --mode fast --gate recall_at_10=0.75,ndcg_at_10=0.65
uv-cli eval run --set E:\avaliacao-uv --split test --mode deep --gate ndcg_at_10=0.68
uv-cli ann check --space visual --recall 0.98
uv-cli bench search --library <100k> --p95-ms 40
uv-cli bench search --library <500k> --p95-ms 120
uv-cli bench search --library <100k> --mode deep --p95-ms 250
uv-cli eval frontier --set E:\avaliacao-uv --k 20,50,100 --report docs/benchmarks/rerank-frontier.md
```

**PASS somente se:**

- [ ] Recall@10 ≥ 0,75 e nDCG@10 ≥ 0,65 no split de teste.
- [ ] ANN recall@10 ≥ 0,98 contra busca exata.
- [ ] p95 dentro dos orçamentos da §3.2.
- [ ] Nenhuma regressão nas classes pessoa/OCR/fala/visual pura.
- [ ] Benchmark JSON anexado com hardware/data.
- [ ] UV2-90: o score do cross-encoder define a ordem do top-k reranqueado (não há bônus aditivo).
- [ ] UV2-91: orçamento de 512 tokens por item com corte por canal e trechos ordenados por relevância.
- [ ] UV2-92: `rerank-frontier.md` anexado e default escolhido dentro das regras da §3.5.
- [ ] UV2-93: resumo de 150 tokens ou embedding única com ≥8× itens/s em modo throughput opt-in e perda dentro da §3.5; ou descartado com medição/ADR anexado.
- [ ] `candidate recall@100` ≥ 0,90 (o gargalo não é o ranking).
- [ ] Nenhuma configuração default custa > 1 pp de nDCG@10 por < 2× de throughput; o modo throughput opt-in (≥8×) pode aceitar até 2 pp com IC 95% e ADR.

> UV2-94 (batching por comprimento) é otimização de throughput, não critério de G2; entra depois do gate se o p95 Deep estiver no limite.

## G3 — Throughput

```powershell
uv-cli bench ingest --root fixtures/photos-1k --min-fast 25 --min-full 5 --max-vram-gb 4.5
uv-cli bench ingest --root fixtures/videos-100 --min-fast 10 --min-full 2
```

**PASS somente se:**

- [ ] Fast lane ≥ 25 img/s; full ≥ 5 img/s na 3060.
- [ ] Sem OOM com orçamento de 4,5 GB.
- [ ] Provider real registrado por estágio.
- [ ] Retomada após interrupção sem duplicar trabalho.
- [ ] Métricas por estágio no JSON.

## G4 — Distribuição

```powershell
powershell -File installer/verify-signature.ps1 -Path dist\UltraVision-Setup.exe
uv-cli db migrate --to 9 --backup --fixture fixtures/db-10k
uv-cli db check --integrity
uv-cli db restore --backup <auto>
```

**PASS somente se:**

- [ ] Assinatura `Valid` no app e no instalador.
- [ ] Online ≤ 35 MB; core ≤ 700 MB; full ≤ 1,8 GB.
- [ ] Migração 8→9 com backup, `integrity_check` ok e restore testado.
- [ ] Licenças de modelo presentes no instalador.
- [ ] Auto-update 1.0.10 → 2.0.0 e rollback testados.

## G5 — macOS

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
uv-cli space apply --dry-run --report space-dry.json
uv-cli space apply --hardlink --journal space-journal.jsonl
uv-cli space undo --journal space-journal.jsonl
```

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
- [ ] Todos os gates G0–G6 têm commit, comando e revisor.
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
