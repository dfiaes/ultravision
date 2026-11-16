# Fase 4 — Throughput de indexação

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F4.1 | Pipeline por estágios com filas limitadas: varredura → miniaturas (CPU) → GPU em lote → tagger → rostos/OCR → fala; backpressure | S | feito | b059ee6 | `StageClass`; janela 4; métricas; testes; `xtask ci` verde | Paralelismo limitado pelo gate de GPU; `embed_visual` de vídeo espera keyframes |
| F4.2 | Passo rápido primeiro (miniatura + embedding); etapas pesadas em segundo plano | S | feito | e47cab3 | `AssetReady`; prioridades por classe; grade recebe cedo; testes | Recarrega só a 1ª página no sinal |
| F4.3 | Uma chamada ao FFmpeg por vídeo para todos os keyframes | S | feito | 19e800f+f470b7c | `extract_frames_at` em 1 passada (~3,9× vs N); fallback por timestamp; testes | Passada única decodifica o clipe inteiro; pode não vencer em 4K longo |
| F4.4 | Profiling do provider realmente usado por modelo; exibir em Configurações; gravar na proveniência | S | feito | 8efc0ef | `runtime_inventory` por sessão; UI mostra provider/dtype/load; proveniência real; testes | `vram_bytes` fica `None` até F4.8; evicção mantém último snapshot |
| F4.5 | Watcher incremental por caminho, com debounce; renomear/mover/apagar sem reindexar a biblioteca | S | feito | f1620ea | buffer com debounce 500 ms; create/rename/delete por caminho; 19 testes; `xtask ci` verde | Rename dividido e ambíguo cria asset novo; fallback JSON mantém rescan |
| F4.6 | Progresso com etapa, taxa e ETA | H | feito | ad8b30d | `ProgressView`; janela 5 s; ETA clamp 24 h; UI; testes | Scans <1 s mostram “calculando…”; barra some no fim |
| F4.7 | Pausa/retomada/crash: teste de interrupção no meio do job, retomada sem duplicar trabalho, idempotência | S | feito | 028aacb | release de lease; limpeza idempotente; OCR/ASR canceláveis; testes | Reexecução de `faces` pode duplicar detecções (pins preservados) |
| F4.8 | Orçamento de VRAM: um modelo pesado por vez, unload/LRU, medir pico, evitar OOM em 6 GB; documentar combinações | S | feito | 6fb0d75 | orçamento 5 GiB; 1,15× estimativa; LRU com lease ativo; `VramStats`; testes | Estimativa, não medição do driver; modelo sem tamanho fica fora da conta |
| F4.9 | Perfilhar e recuperar a taxa de ingestão: 1.000 fotos em 493,6 s (2,03 img/s) com o pipeline novo vs 14,15 img/s da linha de base; medir com provider GPU, separar custo de tag/caption e reduzir overhead por job | S | pendente | — | — | — |
| F4.10 | Fast lane: no máximo 1 job pesado em voo, deixando a janela para o passo rápido; progresso mostra “N prontas” antes do enriquecimento | S | feito | df067e6 | `max_heavy_inflight`; `ready_assets`; testes; `xtask ci` verde | Enriquecimento continua lento; batching em F4.11 |
| F4.11 | Lote por estágio: agrupar todos os jobs do mesmo modelo (cenas→keyframes→VAD→caption→tag→OCR→rostos→ASR) para evitar recarregar o modelo a cada asset | S | feito | 0d2a63e | `lease_next_in_class` ordena por etapa; testes de pipeline verdes | Batch tensorial de imagens fica para F4.12; a prioridade ainda vencia o `CASE` e a ordem real era ASR→OCR→rostos, corrigida em F5.20 |
| F4.12 | Batch tensorial: N imagens por chamada ONNX no encoder do SigLIP/Florence e OCR, com `batch_size` limitado pelo orçamento de VRAM e fallback para 1 quando o modelo não aceitar lote | S | feito | f680b95 | `infer_images_onnx` + fallback por imagem; teste de lote | OCR/Florence batch dependem da shape do ONNX; fallback seguro |

## Aceite

- [ ] Taxa medida em F0.18 e meta de pelo menos 2× a linha de base registrada.
- [ ] Pausar e retomar sem refazer trabalho.
- [ ] Arquivo novo processa só esse arquivo.
- [ ] Nenhum OOM com a combinação de modelos aprovada em D3.
- [ ] Provider por modelo visível e registrado.
