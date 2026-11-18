# Duplicatas de vídeo, fine-tuning e refino adulto — aprofundamento

> Documento de apoio às decisões de F6.12, F6.14, F6.19, F6.20, F6.21 e F6.22.
> Status: **pesquisa e desenho**. Nenhum código foi alterado por este documento.
> Regra de processo: **antes de implementar qualquer item daqui, o agente deve fazer um
> `grill-me` detalhado com o usuário** (checklist na §5) e registrar as decisões em
> [`plano/progresso/decisoes.md`](plano/progresso/decisoes.md).

## 1. Duplicata de vídeo e busca vetorial

### 1.1 Como funciona hoje

O F6.12 criou `asset_duplicates(asset_id, canonical_id)` e o `AssetDuplicateRepo`:

- a cópia mantém sua própria linha em `assets`, com caminho, volume e hash;
- o load do app resolve `artifact_id = canonical_id` e lê da canônica: estágios, cenas,
  frames, OCR, transcrição, rostos, derivados, tags e caption;
- `clone_artifacts` copia metadados técnicos, caption, `adult_score`, tags e o vetor visual
  **somente quando a mídia é foto** (`clone_photo_visual`);
- a cópia é criada `Ready`, sem jobs de modelo.

Em vídeo, os vetores são por frame/cena (`vec_map.asset_id = canônica`). A cópia não recebe
vetores próprios. Por isso o canal visual/kNN devolve a canônica, enquanto o FTS/caption/tags
podem devolver a cópia, porque o `clone_artifacts` atualiza o FTS da duplicata.

### 1.2 O que a limitação implica

1. **Busca visual de vídeo mostra a canônica.** Para conteúdo idêntico isso é aceitável, mas o
   usuário não vê a cópia como resultado separado.
2. **Busca textual pode mostrar as duas.** A limitação é do canal visual, não do FTS.
3. **A cópia perde busca visual se a canônica desaparecer.** A promoção automática da duplicata
   a canônica continua pendente. Se a canônica for removida/missing, a cópia fica na grade e no
   inspetor, mas sem vetores próprios.
4. **Impacto na avaliação.** O `eval build` copia só as mídias sorteadas. Se sortear a cópia sem
   a canônica, o `.eval` terá a cópia sem vetores de frame; o canal visual não a devolve. Se
   sortear as duas, a busca visual devolve a canônica e o rótulo da cópia não casa com o
   resultado. Isso pode deprimir Recall/nDCG e é um suspeito para os números baixos da primeira
   calibração.
5. **Organização/limpeza.** Quem encontra um vídeo pela busca e quer agir sobre a cópia precisa ir
   à grade/filtro “Duplicata”; o clique no resultado abre a canônica.
6. **Duplicata de duplicata.** O repositório achata a cadeia para a raiz, então o problema é
   sempre “grupo canônico”, não uma árvore.

### 1.3 Alternativas

| Alternativa | O que faz | Prós | Contras | Recomendação |
|---|---|---|---|---|
| A. Resolver grupo canônico na busca/UI | Resultado aponta para o grupo; UI mostra “canônica + cópias” e permite abrir a cópia | Barato, sem duplicar vetores, melhora a UX sem alterar o índice | Exige mudança no contrato de resultado e na UI | **Curto prazo** |
| B. Clonar frames/vetores para a cópia | Cópia ganha `vec_map`/frames próprios | Busca vetorial devolve a cópia também | Duplica armazenamento, dobra resultados quase idênticos, precisa dedup por grupo e reindexação | Só se A não bastar |
| C. Promover a cópia quando a canônica sumir | Copia/move artefatos e vetores para a cópia, atualiza `asset_duplicates` | Mantém o conteúdo pesquisável | Precisa detectar missing/delete e tratar concorrência | **Médio prazo** |
| D. Incluir a canônica no `eval build` | Ao sortear uma cópia, inclui a canônica e/ou mapeia o rótulo para o grupo | Evita falso negativo no conjunto | Pode aumentar o conjunto; precisa normalizar labels | **Curto prazo** |
| E. Dedup por grupo no ranking | Resultados colapsam canônica + cópias e mostram “N cópias” | Evita repetição, funciona com B se um dia existir | Exige identidade de grupo no resultado e critério de “melhor caminho” | **Sempre** |

### 1.4 Recomendação

Ordem sugerida:

1. **F6.22.1 (S):** `eval build`/`eval feedback export` passam a incluir a canônica quando uma
   cópia for sorteada e a normalizar o rótulo para o grupo canônico.
2. **F6.22.2 (S):** a UI resolve o grupo canônico via `UiSnapshot.duplicates` e mostra
   “ver cópias” e permite abrir a cópia escolhida, sem duplicar resultados vetoriais.
3. **F6.22.3 (M):** promoção automática quando a canônica estiver `Missing`/removida, com teste de
   concorrência e de reindexação.
4. **F6.22.4 (M, opcional):** clonar frames/vetores para a cópia, apenas se a busca por cópia for
   um requisito real; nesse caso o dedup por grupo (E) é obrigatório.

**Status (2026-11-17):** F6.22.1/F6.22.2 implementados — `eval build` colapsa a cópia para a
canônica (`duplicates_collapsed`), `eval run`/`calibrate` resolvem o rel map para a canônica e a UI
oferece “Ver cópias exatas” (menu de contexto/inspetor) + selo “N cópias”. F6.22.3/F6.22.4
pendentes.

Critérios de aceite:

- sortear uma cópia de vídeo no `eval build` não gera falso negativo por falta de vetor;
- busca visual mostra o conteúdo uma vez, com acesso às cópias;
- apagar/remover a canônica não deixa a cópia invisível para sempre;
- nenhum resultado duplicado idêntico no top 10;
- testes de grupo, promoção, label mapping e eval.

## 2. Fine-tuning na calibração, rótulos e contexto

### 2.1 Calibração não é fine-tuning

- **Calibração:** ajusta pesos, limiares e scores existentes (RRF, MMR, pHash, `visual`,
  `caption`, `adult_score`, threshold por tag). É barata, determinística e já tem harness.
- **Fine-tuning:** altera parâmetros de um modelo (reranker, embeddings, tagger) com dados
  humanos. Exige dataset, treino, validação, export ONNX, versionamento e, no caso de embeddings,
  reindexação completa.

O F6.14 atual é calibração. Fine-tuning seria um item novo (F6.21).

### 2.2 Níveis possíveis

| Nível | O que treina | Dados mínimos | Custo | Risco | Quando |
|---|---|---:|---:|---|---|
| 0. Calibração | Pesos/limiares | Centenas de pares | Baixo | Baixo | Agora |
| 1. Reranker linear/logístico | Pesos de features dos canais | ~1k–5k pares | Médio | Médio | Depois do F6.20 |
| 2. LambdaMART/GBDT | Função de ranking não linear | ~5k–20k pares | Médio | Médio | Com dados suficientes |
| 3. Fine-tune BGE reranker | Modelo neural de rerank | ~10k+ pares | Alto | Alto | Só com dataset grande e GPU |
| 4. Fine-tune SigLIP/EmbeddingGemma | Embeddings | ~50k+ pares ou pares sintéticos de qualidade | Muito alto | Muito alto | Último recurso; reindexar tudo |
| 5. Expansão por termos | Léxico consulta→termos | Centenas de contextos | Baixo | Baixo | Fase 5, opt-in |

### 2.3 Dados necessários

O feedback do F6.20 deve produzir um dataset com:

- `query_text`, `query_norm`, `asset_id`, `canonical_id`/grupo;
- `grade` 0–3 ou `verdict` relevante/irrelevante;
- `terms_json`, `context`;
- `search_mode`, canais/model_ids, timestamp, `source = human`;
- split por consulta/tempo — **nunca aleatório por linha** — para evitar vazamento;
- `test` intocado; `dev` para treino/seleção;
- dedup por grupo canônico;
- negativos difíceis (resultados que apareceram no top 10 e foram marcados irrelevantes);
- amostragem de resultados não vistos, para não aprender só com o top 10.

Com 757 rótulos atuais, o nível 0 é o único seguro. O nível 1 pode ser experimentado com
validação cruzada, mas o ganho precisa ser grande para justificar.

**Bootstrap com IA:** o dataset inicial pode usar pré-rótulos de IA para cobertura, sempre marcados
`ai_prelabel`; eles nunca contam como humano. A primeira calibração com eles é provisória
(`prelabels`). O dataset de treino só usa `source: human`; o feedback em uso (F6.20) é a fonte
principal.

**Aprendizado ativo:** a fila de revisão prioriza top 10 não rotulado, baixa confiança da IA e
discordância com o feedback anterior; não revisar todos os pares. O objetivo é alguns minutos por
sessão, não outra maratona de 757 perguntas.

### 2.4 Pipeline recomendado

```text
feedback (F6.20)
  → snapshot versionado (JSONL/Parquet + hash)
  → split por consulta/tempo
  → treino offline (Python/Burn/Candle, decisão aberta)
  → avaliação dev (mesmas métricas + negativos)
  → confirmação test
  → export ONNX + model_id + model card
  → flag/rollback
  → retreino periódico quando +N rótulos
```

Nada de treino online. A promoção é manual e registrada; o pipeline pode ser automático até o
relatório, mas o default só muda com decisão humana.

### 2.5 Alternativas de modelo e stack

- **Reranker linear/logístico:** interpretável, rápido, fácil de explicar no inspetor; bom
  primeiro passo.
- **LambdaMART/GBDT:** melhor para features heterogêneas; ainda barato; precisa de biblioteca
  externa ou implementação própria.
- **MLP pequeno:** meio-termo; risco de overfit com poucos dados.
- **Fine-tune BGE reranker:** maior ganho potencial, maior custo; precisa de pairs/listwise loss,
  export ONNX e cuidado com o tokenizer.
- **Fine-tune SigLIP/EmbeddingGemma:** só com dataset grande; reindexação total; risco de
  esquecimento catastrófico.
- **Expansão por termos humanos:** não é treino; usa `terms_json`/contexto como sinônimos e
  consultas relacionadas; mede no dev/test.

Decisão em aberto: treinar em Python (PyTorch/ONNX) ou no ecossistema Rust (Burn/Candle). O
critério deve ser reprodutibilidade, export ONNX e facilidade de CI, não preferência de linguagem.

### 2.6 Riscos

- viés de feedback (só o top 10 é julgado);
- poucos negativos e classes desbalanceadas;
- overfitting ao gosto de um usuário;
- vazamento de test;
- esquecimento catastrófico em embeddings;
- custo de GPU e de reindexação;
- dificuldade de explicar o ranking;
- licença de modelos/pesos.

Mitigação: aprendizado ativo, amostragem aleatória, holdout por consulta, calibração de
probabilidade, modelos pequenos, early stopping, model card e rollback.

### 2.7 Recomendação

Criar **F6.21** com fases:

1. export/snapshot do feedback (F6.20) + estatísticas de cobertura;
2. calibração de pesos/limiares com o dataset ampliado;
3. reranker linear/GBDT como candidato no modo `Deep`/`Fast`, atrás de flag;
4. fine-tune neural do reranker só se o ganho justificar;
5. fine-tune de embeddings só como último recurso, com reindexação e orçamento de GPU;
6. expansão de consulta por termos, opt-in, medida separadamente.

Nenhum default muda sem `dev` + `test` + `metricas.md`.

### 2.8 Perguntas de grill-me (fine-tuning)

- O objetivo é ranking, classificação de mídia, tags ou os três?
- Quantos rótulos você aceita revisar por rodada? (orçamento humano)
- O feedback pode ser usado para treino local? Há restrição de privacidade?
- Aceita treinar em Python ou quer tudo em Rust?
- O modo `Deep` pode ficar mais lento? Qual orçamento de latência?
- Reindexar a biblioteca é aceitável? Quanto tempo/energia?
- Qual o critério de ganho para promover? (ex.: +10% nDCG, sem piorar negativos)
- Como fazer rollback? Modelo anterior fica instalado?
- Quem aprova o model card e a licença?

## 3. NudeNet e conteúdo adulto

### 3.1 Estado atual

O F3.8 calcula:

```text
adult_tag = max(score de tags adultas do SigLIP zero-shot)
skin      = proporção de pele na região central (0..1)
score     = adult_tag * (0.75 + 0.25 * skin)
limiar    = 0.5 (ADULT_SCORE_THRESHOLD)
```

Proveniência em `assets.adult_score_model` (ex.: `siglip2-base-224@1.1@fp16#adult-score@1.0`).
O filtro é opt-in e desligado por padrão. Não há localização de partes do corpo nem distinção
exposto/coberto.

### 3.2 O que o NudeNet adiciona

- Detecção de 18 classes de partes do corpo com bbox, classe e confiança.
- Distinção entre partes expostas e cobertas.
- Evidência para filtros como “genitália exposta”, “seios expostos” e para o inspetor explicar
  “por que é adulto”.
- Pode aumentar precisão/recall do filtro adulto e reduzir a dependência da proporção de pele.

### 3.3 O que o NudeNet não resolve

- Poses, ações, interações e falas explícitas — isso é SigLIP zero-shot + caption + OCR + ASR.
- Idade aparente — não é função dele; qualquer estimativa exige cautela humana/legal.
- Desenho/anime — treinado em fotos, cai nesses casos.
- Falsos positivos em praia, academia, fisioterapia, arte/escultura, close de corpo.

### 3.4 Alternativas

| Alternativa | Licença | Força | Fraqueza | Papel |
|---|---|---|---|---|
| NudeNet 320n/640m | AGPL-3.0 no repo; PyPI declara MIT (conflito) | Bbox de anatomia, 18 classes, direto | Licença, fotos, queda em anime | Pacote opcional após revisão |
| Grounding DINO Tiny | Apache-2.0 | Open-vocabulary, prompts “breast/buttocks/genitalia” | Menos especializado, mais pesado | Alternativa permissiva |
| Florence-2 | MIT (já no stack) | Region caption/detection, contexto | Lento, sem score calibrado | Contexto e casos ambíguos |
| SigLIP zero-shot | Já no stack | Poses, tipo físico, ações, termos abertos | Sem bbox, score grosseiro | Camada semântica |
| API externa | — | Rápida de integrar | Privacidade, custo, dependência | **Não recomendado** |

### 3.5 Licença e empacotamento

- NudeNet AGPL-3.0 no repositório; o PyPI declara MIT. O conflito precisa de revisão jurídica.
- Não pode ser dependência obrigatória do instalador principal sem essa revisão.
- Caminhos: pacote opcional baixado pelo usuário; ONNX alternativo com licença declarada
  Apache-2.0 (verificar pesos upstream); ou Grounding DINO/Florence-2 como padrão permissivo.
- Modelo separado do núcleo; instalador CUDA não baixa automaticamente modelo de licença incerta.

### 3.6 Arquitetura de integração

1. **Porteiro barato:** `adult_score >=` limiar baixo (ex.: 0,2) ou ação explícita “refinar”.
2. **Detector:** 320n para varredura; 640m sob demanda.
3. **Persistência:** `adult_evidence`/tags com `bbox`, `ts_ms`, `class`, `confidence`, `model_id`,
   `created_at`; nunca sobrescrever tag manual.
4. **Fusão:** nova versão do score (`adult-score@2.0`) combinando tag SigLIP + evidência de parte
   do corpo, com pesos calibrados; manter o score antigo para rollback.
5. **UI:** chips “seios expostos”, “genitália coberta”, bbox no frame, botão “refinar”, filtro
   opt-in; sem censura.
6. **Performance:** um modelo pesado por vez; descarregar após a etapa; CPU/DirectML fallback;
   medir VRAM/latência.

### 3.7 Avaliação

- Conjunto humano ~200 positivos e ~200 negativos difíceis (praia, piscina, academia,
  fisioterapia, médico, arte/escultura, lingerie não explícita, casal vestido, close de rosto,
  mãos, pés, bebê).
- Métricas por classe: precisão, recall, F1, AUROC; matriz de confusão; revisão de FP/FN.
- Limiar por tag no dev, confirmação no test; `human_reviewed` explícito.
- Relatório com `model_id`, versão da fórmula e licença do modelo.

### 3.8 Impacto

Positivo: filtro adulto mais preciso, melhor explicação, base para F6.18/F6.19.

Custo: mais um modelo ONNX, VRAM/CPU, tempo de indexação, armazenamento, instalador, manutenção,
revisão de licença.

Risco: AGPL, falsos positivos, queda em anime/ilustração, uso indevido para decisão automática de
idade ou bloqueio. O projeto deve manter o filtro opt-in, sem censura e com revisão humana.

### 3.9 Recomendação

Tratar o NudeNet como **camada opcional de detecção de partes do corpo**, combinada com SigLIP
zero-shot (poses/ações) e texto (contexto). Não substitui o score atual e não entra no núcleo
obrigatório enquanto a licença não estiver resolvida. Se a licença travar, usar Grounding DINO
Tiny ou Florence-2 como alternativa permissiva. Medir antes de ativar default.

### 3.10 Perguntas de grill-me (adulto)

- O filtro adulto é prioridade de produto ou de avaliação?
- O usuário aceita baixar um pacote opcional separado?
- Há restrição jurídica para AGPL no instalador?
- O objetivo é bbox/partes ou só score melhor?
- Qual o orçamento de VRAM/latência por mídia?
- O que fazer com falsos positivos em arte/medicina/praia?
- Idade aparente entra ou fica fora por decisão explícita?
- O filtro continua opt-in e desligado por padrão?

## 4. Fila consolidada

| Item | Conteúdo | Depende de | Gate |
|---|---|---|---|
| F6.20 | Avaliação proativa no inspetor + `eval_feedback` + export (fases 1-4 feitas: migração, repo, Set/Delete/Load/Batch, seção de um clique, lote, selo/filtro e `eval feedback stats/export`) | F3.12, F6.14 | Grill-me de UX/dados |
| F6.21 | Aprendizado ativo e fine-tuning opcional (calibração → reranker → embeddings) | F6.20, dataset | Grill-me de modelo/stack/ganho |
| F6.22 | Duplicatas de vídeo na busca/avaliação + promoção | F6.12, F6.14 | Grill-me de UX/avaliação |
| F6.19 | Refino adulto; NudeNet opcional/alternativas | F3.8, F6.18 | Grill-me de licença/produto |

Ordem sugerida: **F6.22.1/F6.22.2** (barato, corrige avaliação) → **F6.20 fases 1–4**
(feedback/export) → **F6.21 fase 1–3** (calibração/reranker) → **F6.19** (adulto) →
**F6.21 fase 4–5** (fine-tune neural/embeddings) se os dados justificarem.

## 5. Grill-me obrigatório antes de implementar

O agente deve conduzir uma sessão de perguntas antes de codar qualquer item desta fila. O objetivo
é dar contexto e permitir que o usuário escolha o caminho. Checklist mínimo:

### 5.1 Escopo e prioridade

1. Qual dor dói mais: resultados ruins na busca, classificação de mídia, filtro adulto ou
   duplicatas?
2. O que entra no próximo ciclo e o que fica para depois?
3. Qual o orçamento de tempo humano por rodada de avaliação?
4. O que é “bom o suficiente” para promover? (métrica e limite)

### 5.2 Dados e privacidade

5. O feedback pode ser armazenado localmente e usado para treino? Há opt-in?
6. Pode exportar dataset anonimizado? Para onde?
7. Quanto tempo reter o histórico? Precisa de purge/export?
8. Feedback de menores/idade aparente tem tratamento legal especial?

### 5.3 Duplicatas de vídeo

9. O usuário quer ver a cópia na busca ou basta “ver cópias” no grupo?
10. O `eval build` deve incluir a canônica automaticamente? Isso pode aumentar o conjunto?
11. Como mapear rótulos da cópia para a canônica sem distorcer Recall?
12. Promover a cópia quando a canônica sumir é obrigatório no v1?
13. Clonar frames/vetores é aceitável? Qual o custo de armazenamento aceitável?

### 5.4 Fine-tuning

14. Ranking, tags, adulto ou os três?
15. Reranker linear/GBDT basta ou precisa de neural?
16. Treinar em Python ou Rust? Export ONNX é requisito?
17. Reindexar a biblioteca é aceitável? Quanto tempo?
18. Qual o ganho mínimo para promover? (ex.: +10% nDCG, sem piorar negativos)
19. Como fazer rollback e manter dois modelos?
20. Retreinar a cada quantos rótulos? Quem aprova?

### 5.5 Adulto/NudeNet

21. Pacote opcional é aceitável? O usuário aceita baixar separado?
22. AGPL é bloqueante? Precisamos de Grounding DINO/Florence-2?
23. O objetivo é bbox, score ou ambos?
24. Qual o orçamento de VRAM/latência?
25. Idade aparente entra? (recomendação: não no v1)
26. O filtro continua opt-in e desligado por padrão?
27. Como avaliar FP em praia/arte/medicina sem censurar?

### 5.6 Critérios de aceite e rollback

28. Quais testes e métricas provam que funcionou?
29. O que acontece se o modelo novo piorar? Rollback automático ou manual?
30. Onde registrar a decisão? (`decisoes.md`, `metricas.md`, model card)

## 6. Referências internas

- [`duplicatas-e-reorganizacao.md`](duplicatas-e-reorganizacao.md) — F6.12/F6.13/F6.14.
- [`avaliacao-proativa-e-feedback.md`](avaliacao-proativa-e-feedback.md) — desenho do F6.20.
- [`busca-por-regiao-e-nsfw.md`](busca-por-regiao-e-nsfw.md) — F6.18/F6.19.
- [`plano/PLANO.md`](plano/PLANO.md) — backlog.
- [`plano/progresso/fase-6.md`](plano/progresso/fase-6.md) — estado e observações.
- [`plano/progresso/metricas.md`](plano/progresso/metricas.md) — primeira calibração real.
- Código: `crates/uv-db/src/repos/duplicate.rs`, `crates/uv-ingest/src/orchestrator.rs`,
  `crates/uv-cli/src/eval_set.rs`, `crates/uv-ml/src/adult.rs`.
