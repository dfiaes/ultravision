# Fase 4 — Throughput de indexação

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F4.1 | Pipeline por estágios com filas limitadas: varredura → miniaturas (CPU) → GPU em lote → tagger → rostos/OCR → fala; backpressure | S | feito | b059ee6 | `StageClass`; janela 4; métricas; testes; `xtask ci` verde | Paralelismo limitado pelo gate de GPU; `embed_visual` de vídeo espera keyframes |
| F4.2 | Passo rápido primeiro (miniatura + embedding); etapas pesadas em segundo plano | S | feito | e47cab3 | `AssetReady`; prioridades por classe; grade recebe cedo; testes | Recarrega só a 1ª página no sinal |
| F4.3 | Uma chamada ao FFmpeg por vídeo para todos os keyframes | S | feito | 19e800f+f470b7c | `extract_frames_at` em 1 passada (~3,9× vs N); fallback por timestamp; testes | Passada única decodifica o clipe inteiro; pode não vencer em 4K longo |
| F4.4 | Profiling do provider realmente usado por modelo; exibir em Configurações; gravar na proveniência | S | feito | 8efc0ef | `runtime_inventory` por sessão; UI mostra provider/dtype/load; proveniência real; testes | `vram_bytes` fica `None` até F4.8; evicção mantém último snapshot |
| F4.5 | Watcher incremental por caminho, com debounce; renomear/mover/apagar sem reindexar a biblioteca | S | pendente | — | — | — |
| F4.6 | Progresso com etapa, taxa e ETA | H | pendente | — | — | — |
| F4.7 | Pausa/retomada/crash: teste de interrupção no meio do job, retomada sem duplicar trabalho, idempotência | S | feito | 028aacb | release de lease; limpeza idempotente; OCR/ASR canceláveis; testes | Reexecução de `faces` pode duplicar detecções (pins preservados) |
| F4.8 | Orçamento de VRAM: um modelo pesado por vez, unload/LRU, medir pico, evitar OOM em 6 GB; documentar combinações | S | feito | 6fb0d75 | orçamento 5 GiB; 1,15× estimativa; LRU com lease ativo; `VramStats`; testes | Estimativa, não medição do driver; modelo sem tamanho fica fora da conta |

## Aceite

- [ ] Taxa medida em F0.18 e meta de pelo menos 2× a linha de base registrada.
- [ ] Pausar e retomar sem refazer trabalho.
- [ ] Arquivo novo processa só esse arquivo.
- [ ] Nenhum OOM com a combinação de modelos aprovada em D3.
- [ ] Provider por modelo visível e registrado.
