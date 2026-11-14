# Fase 4 — Throughput de indexação

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F4.1 | Pipeline por estágios com filas limitadas: varredura → miniaturas (CPU) → GPU em lote → tagger → rostos/OCR → fala; backpressure | S | pendente | — | — | — |
| F4.2 | Passo rápido primeiro (miniatura + embedding); etapas pesadas em segundo plano | S | pendente | — | — | — |
| F4.3 | Uma chamada ao FFmpeg por vídeo para todos os keyframes | S | pendente | — | — | — |
| F4.4 | Profiling do provider realmente usado por modelo; exibir em Configurações; gravar na proveniência | S | pendente | — | — | — |
| F4.5 | Watcher incremental por caminho, com debounce; renomear/mover/apagar sem reindexar a biblioteca | S | pendente | — | — | — |
| F4.6 | Progresso com etapa, taxa e ETA | H | pendente | — | — | — |
| F4.7 | Pausa/retomada/crash: teste de interrupção no meio do job, retomada sem duplicar trabalho, idempotência | S | pendente | — | — | — |
| F4.8 | Orçamento de VRAM: um modelo pesado por vez, unload/LRU, medir pico, evitar OOM em 6 GB; documentar combinações | S | pendente | — | — | Depende de D3 |

## Aceite

- [ ] Taxa medida em F0.18 e meta de pelo menos 2× a linha de base registrada.
- [ ] Pausar e retomar sem refazer trabalho.
- [ ] Arquivo novo processa só esse arquivo.
- [ ] Nenhum OOM com a combinação de modelos aprovada em D3.
- [ ] Provider por modelo visível e registrado.
