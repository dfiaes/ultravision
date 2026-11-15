# Decisões

> Toda decisão do usuário ou desvio aprovado do plano entra aqui com data e motivo.
> Sem decisão registrada, o orquestrador segue a recomendação do plano.

| # | Data | Decisão | Motivo | Impacto |
|---|---|---|---|---|
| O1 | 2026-11-14 | Estender `F0.12` de `uv-ml` para o workspace inteiro | Erros em `uv-app`/`uv-cli` só apareceram depois que `uv-ml` compilou; o aceite da fase exige clippy limpo | Correções mecânicas em 4 crates; nenhuma renuneração |

## Pendentes

| # | Decisão | Recomendação | Bloqueia |
|---|---|---|---|
| D1 | Tamanho-alvo da biblioteca | 50k como meta; 200k como teto de projeto | Fases 1–2 |
| D2 | Migrar o catálogo atual ou reindexar | Importar dados do usuário; IA legada como `legacy_unverified`; reindexar tudo na F3 | F2.3 |
| D3 | Modelos dentro de 6 GB de VRAM | SigLIP 2 + tagger zero-shot + decoder Florence-2 + BGE; um modelo pesado por vez | F3.3, F3.5, F4.8 |
| D4 | Regra de `cfg` | Mover para `uv-platform`; exceção estreita para DLL do ORT | F0.13 |
| D5 | HEIC/AVIF | FFmpeg sidecar; se ausente, sem preview | F0.9 |
| D6 | Windows-only | Sim, por enquanto | F0.13, F6 |
| D7 | CI remoto | GitHub Actions Windows com testes herméticos | F0.17 |
| D8 | Distribuição/licença dos modelos | Download sob demanda + hash; bundle offline opcional | F3.2, F3.5 |
| D9 | Hardware de referência | Windows 11, 16 GB, RTX 3060 6 GB, NVMe | Fases 1–4 |
| D10 | Conteúdo adulto | Score local, filtro opcional desligado por padrão | F3.8 |
