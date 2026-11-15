# UltraVision — Regressão da Fase 1 (F1.15)

- **Data:** 2026-11-15
- **Build:** `release` (`cargo build --release -p uv-app -p uv-cli`)
- **Comando:** `uv-cli bench app`
- **Hardware:** Ryzen 7 5800H, 31,4 GB, RTX 3060 Laptop 6 GB, NVMe, Windows 11 Pro
- **JSONs:** [`2026-11-15-f1-app-real.json`](2026-11-15-f1-app-real.json), [`2026-11-15-f1-app-10k.json`](2026-11-15-f1-app-10k.json)
- **Linha de base:** [`2026-11-14-f0-baseline.md`](2026-11-14-f0-baseline.md)

## Resultados

| Métrica | F0 (debug) | F1 (release) | Orçamento | Status |
|---|---:|---:|---:|---|
| Abertura real (56) | 392,9 ms | 379,4 ms | — | medido |
| Abertura 10k | 1.812,4 ms | 1.013,2 ms | ≤ 2.000 ms | PASS |
| Busca p50 real | 0,9 ms | 0,9 ms | — | medido |
| Busca p95 real | 1,2 ms | 1,1 ms | ≤ 150 ms | PASS |
| Busca p50 10k | 52,8 ms | 19,4 ms | — | medido |
| Busca p95 10k | 65,8 ms | 27,5 ms | ≤ 150 ms | PASS |
| Busca p99 10k | 69,3 ms | 34,7 ms | — | medido |
| RAM 10k | 169,3 MB | 168,7 MB | ≤ 500 MB | PASS |
| Quadro p50 (spike 50k) | 0,67 ms | 0,48 ms | ≤ 33 ms | PASS (proxy) |
| Quadro p99 (spike 50k) | 1,29 ms | 0,91 ms | ≤ 50 ms | PASS (proxy) |
| Cobertura de tags | 100% (56/56) | 100% (56/56) | — | medido |

> A comparação F0 → F1 mistura debug (F0) com release (F1). A melhora de abertura/busca em 10k reflete o build release e o cache de tokens da F1.5. O RSS inclui o spike de grade de 50k executado no mesmo processo.

## Aceite da Fase 1 (parcial)

- [x] Busca não trava a janela; p95 de 27,5 ms em 10k (≤ 150 ms).
- [ ] Nenhum clone de vetor no caminho de renderização — pendente em F1.2/F1.3.
- [x] Quadro p95/p99 dentro do orçamento no proxy de 50k.
- [x] RAM de 10k ≤ 500 MB.
- [ ] Data, proporção, cor, pessoa, lugar e volume — parcial; F1.7 pendente.
- [x] Relevância padrão com consulta ativa e restauração ao limpar.
- [x] Nome de arquivo não é evidência semântica.
- [x] Benchmark registrado e orçamento verificável (`cargo xtask bench-check`).

## Orçamento no gate

`cargo xtask ci-local` executa `bench-check` sobre o JSON de 10k quando ele existe:

```powershell
cargo xtask bench-check --json docs/benchmarks/2026-11-15-f1-app-10k.json \
  --max-search-p95-ms 150 --max-open-ms 2000 --max-rss-mb 500
```
