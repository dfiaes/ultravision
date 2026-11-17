# Gate rápido por tarefa

> Objetivo: manter o gate completo como critério de fase/release, mas não pagar 10–20 minutos de
> testes de GPU/modelos a cada micro-tarefa. O gate completo continua obrigatório antes de fechar
> fase, gerar instalador ou fazer merge.

## Quando usar cada gate

| Momento | Gate |
|---|---|
| Fim de uma tarefa pequena (UI, parser, doc, bug localizado) | **rápido** |
| Antes de commitar uma tarefa que toca DB/ingest/search | **rápido + testes do crate** |
| Fim de fase, release, instalador, merge | **completo** (`cargo xtask ci`) |
| Mudança em modelo/ONNX/GPU/VRAM | **completo** |

## Gate rápido

```powershell
# 1. Formatação (sempre)
cargo fmt --all -- --check

# 2. Clippy nos crates tocados (troque a lista)
cargo clippy -p uv-app -p uv-ingest --all-targets -- -D warnings

# 3. Testes focados no comportamento alterado
cargo test -p uv-app --lib <filtro>
cargo test -p uv-ingest --lib <filtro>
```

Descubra os crates tocados:

```powershell
git diff --name-only HEAD | ForEach-Object {
  if ($_ -match '^crates/([^/]+)/') { $Matches[1] }
} | Sort-Object -Unique
```

## Critérios de aceite mais baratos (sem perder o essencial)

- **Um teste de regressão por bug**: reproduz o caso que falhou; não precisa duplicar a matriz
  inteira.
- **Teste de unidade para a lógica pura** (planner, parser, ranking, cache); integração só quando
  o bug envolve DB/arquivo/processo.
- **Não rodar testes de modelo/GPU** (`real_`, `bench`, downloads) em tarefa que não toca modelo.
- **Não repetir o mesmo cenário** em três níveis (unit + integração + e2e). Escolha o nível que
  realmente pega a regressão.
- **Fixtures pequenas**: um PNG/MP4 de 1–2 s; evitar 1.000 fotos em teste de unidade.
- **Tempo-alvo**: gate rápido ≤ 2 min; se passar, o teste está pesado demais para tarefa.
- **Gate completo** no fim da fase/release; ele pode demorar, mas é exceção.

## O que continua obrigatório

- `cargo fmt --all -- --check`.
- `cargo clippy --workspace --all-targets -- -D warnings` no gate completo.
- Teste que falha antes da correção e passa depois.
- Nenhum dado sintético gravado como real.
- `xtask ci` verde antes de release/instalador.

## Observação sobre o gate completo atual

O `cargo xtask ci` inclui testes de ingestão longos (ex.: 160 fotos com move/rename/modify) e
testes que carregam modelos. Eles são valiosos no fechamento de fase, mas não precisam rodar a cada
ajuste de UI. Se um teste específico for intermitente, isole-o e registre em `achados.md` em vez de
rodar o workspace inteiro repetidamente.
