# G5 — macOS fora de escopo da V2 Windows pessoal

> **Status:** `FORA DE ESCOPO` conforme [ADR-006](../../../../adr/ADR-006-personal-windows-v2-scope.md).

## Identificação

- **Gate:** G5 — macOS
- **Data:** 2026-11-26
- **Decisão:** proprietário do UltraVision
- **ADR:** `docs/adr/ADR-006-personal-windows-v2-scope.md`

## Motivo

A V2 final será usada localmente no Windows, sem distribuição ou comercialização. CoreML,
notarização, Apple Developer ID, `.app`/DMG e benchmark M3 Max não são necessários para essa entrega.

## Consequência

G5 não bloqueia a V2 Windows pessoal. Os comandos originais de assinatura/notarização/benchmark
ficam como referência para uma versão pública multi-plataforma futura, que exigirá novo ADR e execução
completa do gate.

## Verificação

- `docs/plano/PLANO-2.0.md` registra D53 e o escopo do release.
- `docs/plano/progresso/2.0/GATES.md` marca G5 como `FORA DE ESCOPO`.
- `cargo xtask plan-check` deve continuar verde.
