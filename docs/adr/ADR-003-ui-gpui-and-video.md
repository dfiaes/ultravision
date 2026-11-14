# ADR-003: Gate GPUI de 4 Semanas, Grade Virtualizada 50k e Pipeline de Vídeo 4K

- **Status:** Aceito (2026-11-12)
- **Contexto:** A experiência central do UltraVision exige rolagem fluida a 120 fps em bibliotecas com 50.000+ mídias, player de vídeo 4K com seek instantâneo e suporte completo a IME PT-BR e shell do Windows. O ecossistema GPUI no Windows é jovem em comparação a stacks web (Tauri v2), representando o principal risco tecnológico do M0.

## Decisão

1. **Gate empírico de 4 semanas (Critérios D5–D8):**
   - **Grade virtualizada (D5):** Cálculo O(1) de células visíveis + overscan de 2 linhas, cache LRU de texturas 256px com orçamento estrito de RAM, seleção múltipla Shift/Ctrl, rubber-band e navegação por teclado. Meta: `>= 120 fps`, `frame_time_p99 <= 8 ms`, `RAM < 800 MB`, `first_frame < 300 ms`.
   - **Player de vídeo 4K (D6):** Decodificação acelerada por hardware (`D3D11VA` / `NVDEC`) via FFmpeg sidecar entregando frames NV12/RGBA para textura GPU (evitando readback pesado na CPU em 4K 60fps), timeline de momentos (Visual/Fala/OCR), seek `< 150 ms`, frame-step `< 40 ms` e sincronia A/V `< 40 ms`.
   - **Shell e IME PT-BR (D7/D8):** Composição de teclas mortas (`~`, `´`, `` ` ``, `^`), clipboard, drag & drop, bandeja do sistema, single-instance mutex e instalador Inno Setup.

2. **Comparativo de pipeline de vídeo (Spike 8.2):**
   - **Abordagem A (`FfmpegGpuTexture`, escolhida):** decodificação `D3D11VA` / `NV12` via sidecar FFmpeg (com fallback determinístico em memória para CI) entregando texturas para composição unificada na UI, preservando overlays de `Moment`, barra de scrub, loop A/B e zero problemas de *airspace* / *z-order*.
   - **Abordagem B (`NativeChildWindow`, descartada):** janela nativa filha (`HWND`) impõe conflito de *airspace* com overlays de painel inspetor e timeline, além de maior latência de composição no seek.

3. **Critério objetivo de fallback para Tauri v2:**
   - Caso D5 ou D6 falhem de forma estrutural durante o Gate M0 (ex.: incapacidade de manter 120 fps em 50k itens, vazamento de VRAM/RAM ou falha de IME/video surface no Windows), a camada `uv-app` é substituída por Tauri v2 mantendo `uv-core`, `uv-db`, `uv-index`, `uv-ml`, `uv-media`, `uv-ingest`, `uv-platform` e `uv-search` intactos via fronteira `AppService`.

## Consequências

- **Positivas:** Decisão baseada em métricas reproduzíveis (`uv-app --spike-report` e `docs/gate-m0.md`) antes de investir em UI avançada nos marcos M1–M4.
- **Negativas:** Exige manutenção da abstração `AppCommand`/`AppEvent` e instrumentação explícita de spikes no M0.

## Nota de Evolução (2026-11-13)

- Preservando integralmente a fronteira assíncrona `AppService` (`flume`), o executável desktop atual em `crates/uv-app` foi entregue com **`eframe 0.31` / `egui 0.31`** (em vez de `gpui` / Tauri), mantendo o contrato desacoplado de UI sem dependências SQL ou ORT diretas na camada visual.
