# Fase 3 — Qualidade de busca, tags e conteúdo sem censura

**Objetivo:** resultados relevantes para qualquer termo, com tags úteis em toda a biblioteca.

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F3.1 | Conjunto de avaliação real e sem vazamento: ~200 mídias, ~50 consultas (adultas, gírias PT-BR, inglês e negativas), relevância graduada, conjunto congelado, nomes de arquivo neutros, split dev/test; fila de revisão no app (IA pré-rotula, usuário revisa); `uv-cli eval` e o app usam o mesmo caminho; linha de base registrada | S | pendente | — | — | — | D18, D26 |
| F3.2 | SigLIP 2 em fp16, redução com antialias, score por sigmoid com `logit_scale`/`bias`; testar provider real (CUDA/DirectML/CPU); bump de `model_id` e reindexação por versão | S | feito | b63aa79 | `siglip_score`; antialias por média de área; fp16 no manifesto (fallback int8); 34 testes; `xtask ci` verde | fp16 não executado localmente; calibração provisória (F3.1) |
| F3.3 | Tagger híbrido: zero-shot SigLIP com vocabulário aberto + tags livres de VLM, sem vocabulário fixo e sem censura (adultos, gírias PT-BR e inglês), calibração por tag no dev set, dicionário PT-BR com termo original; eliminar confiança fixa `0.92` | S | feito | 3384771 | `score_tags`/`tag_image_hybrid`; job `tag` grava `asset_tags` com `model_id`; testes de fold/dedup; `xtask ci` verde | Tags livres = palavras do caption real; calibração por tag aguarda F3.1 |
| F3.4 | Tags personalizadas: texto livre pontuado pelo SigLIP em toda a biblioteca, sem reindexar | S | pendente | — | — | — |
| F3.5 | Legenda real: usar o decoder do Florence-2 que já está no manifest (`encoder_model`, `embed_tokens`, `decoder_model_merged`) ou VLM pequeno; rodar em GPU; guardar `model_id`; proibido legenda sintetizada por tags | S | feito | 636b66f | decoder greedy real; síntese removida; `caption_source`; testes reais e de skip; `xtask ci` verde | PT vazio sem tradutor real; ~4–5 s/imagem CPU; sem KV-cache |
| F3.6 | Fusão por RRF entre visual, legenda, FTS, OCR, fala e rosto; pesos ajustados no dev; reranker só para candidatos com evidência textual e só quando fizer sentido; remover a fusão própria do app | S | pendente | — | — | — |
| F3.7 | Vídeo: keyframes proporcionais à duração (com teto), OCR e rostos em todos, deduplicação por pHash | S | pendente | — | — | — |
| F3.8 | Score de conteúdo adulto persistido; filtro `adulto:sim/não`; modo discreto opcional, desligado por padrão, local-only, sem censura | H | pendente | — | — | Depende de D10 |
| F3.9 | Rostos: reclusterização em lote com filtro de qualidade; limiar de sugestão de fusão mais alto; desfazer fusão | S | pendente | — | — | — |
| F3.10 | Reindexação de qualidade em lote: reprocessar todos os assets com os modelos novos, preservando tags manuais e edições do usuário; relatório de cobertura e falhas; substituir artefatos `legacy_unverified` | S | pendente | — | — | — |
| F3.11 | App legado passa a gravar a legenda real (`caption_en` quando não há PT) e só marca `caption`/`tags` como `done` com saída real | S | feito | 40f9d12 | `real_caption_text`; teste unitário; `xtask ci` verde | — |

## Aceite

- [ ] Recall@10 e nDCG@10 acima da linha de base de F3.1 no conjunto congelado.
- [ ] Nenhum termo da consulta aparece no nome do arquivo do conjunto de teste.
- [ ] ≥ 95% das fotos com tags úteis; consultas fora do vocabulário antigo retornam resultados relevantes.
- [ ] Consultas adultas funcionam sem bloqueio; filtro adulto é opcional e desligado por padrão.
- [ ] Nenhuma legenda sintetizada por tags é gravada como real.
- [ ] Regressão zero nas consultas textuais que já funcionavam.
- [ ] Cobertura e falhas registradas por `model_id`.
