# Fase 3 — Qualidade de busca, tags e conteúdo sem censura

**Objetivo:** resultados relevantes para qualquer termo, com tags úteis em toda a biblioteca.

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F3.1 | Conjunto de avaliação real e sem vazamento: 200–300 mídias do usuário, ~50 consultas (adultas, gírias PT-BR, inglês e negativas), relevância graduada, conjunto congelado, nomes de arquivo neutros, split dev/test; rótulos manuais do usuário no app + rotulagem dinâmica por IA; `uv-cli eval` e o app usam o mesmo caminho; linha de base registrada | S | pendente | — | — | — | D12: rótulos do usuário são indispensáveis |
| F3.2 | SigLIP 2 em fp16, redução com antialias, score por sigmoid com `logit_scale`/`bias`; testar provider real (CUDA/DirectML/CPU); bump de `model_id` e reindexação por versão | S | pendente | — | — | Depende de D8 |
| F3.3 | Tagger dinâmico por zero-shot SigLIP, sem vocabulário fixo e sem censura (adultos, gírias PT-BR e inglês), calibração por tag no dev set, dicionário PT-BR com termo original; modelo dedicado só se recall/precisão não bastarem; eliminar confiança fixa `0.92` | S | pendente | — | — | D3, D12 |
| F3.4 | Tags personalizadas: texto livre pontuado pelo SigLIP em toda a biblioteca, sem reindexar | S | pendente | — | — | — |
| F3.5 | Legenda real: usar o decoder do Florence-2 que já está no manifest (`encoder_model`, `embed_tokens`, `decoder_model_merged`) ou VLM pequeno; rodar em GPU; guardar `model_id`; proibido legenda sintetizada por tags | S | pendente | — | — | Depende de D3 |
| F3.6 | Fusão por RRF entre visual, legenda, FTS, OCR, fala e rosto; pesos ajustados no dev; reranker só para candidatos com evidência textual e só quando fizer sentido; remover a fusão própria do app | S | pendente | — | — | — |
| F3.7 | Vídeo: keyframes proporcionais à duração (com teto), OCR e rostos em todos, deduplicação por pHash | S | pendente | — | — | — |
| F3.8 | Score de conteúdo adulto persistido; filtro `adulto:sim/não`; modo discreto opcional, desligado por padrão, local-only, sem censura | H | pendente | — | — | Depende de D10 |
| F3.9 | Rostos: reclusterização em lote com filtro de qualidade; limiar de sugestão de fusão mais alto; desfazer fusão | S | pendente | — | — | — |
| F3.10 | Reindexação de qualidade em lote: reprocessar todos os assets com os modelos novos, preservando tags manuais e edições do usuário; relatório de cobertura e falhas; substituir artefatos `legacy_unverified` | S | pendente | — | — | — |

## Aceite

- [ ] Recall@10 e nDCG@10 acima da linha de base de F3.1 no conjunto congelado.
- [ ] Nenhum termo da consulta aparece no nome do arquivo do conjunto de teste.
- [ ] ≥ 95% das fotos com tags úteis; consultas fora do vocabulário antigo retornam resultados relevantes.
- [ ] Consultas adultas funcionam sem bloqueio; filtro adulto é opcional e desligado por padrão.
- [ ] Nenhuma legenda sintetizada por tags é gravada como real.
- [ ] Regressão zero nas consultas textuais que já funcionavam.
- [ ] Cobertura e falhas registradas por `model_id`.
