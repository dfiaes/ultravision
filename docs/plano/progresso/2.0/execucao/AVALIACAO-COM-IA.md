# Avaliação com IA: proposta local

**Estado:** proposta de fluxo; importador local experimental implementado, não aprovado como gate.
**Escopo:** automação local de preparação e triagem, mantendo julgamentos humanos como referência de aceitação.

## Decisão proposta

Usar IA para gerar candidatos, localizar possíveis evidências e priorizar revisão humana. Nenhuma saída de modelo vira `gold` por geração, consenso entre modelos, confiança declarada ou aprovação automática. O conjunto para gate continua sendo humano, revisado/adjudicado e congelado. Rótulos assistidos por IA ficam em arquivos de rascunho fora de `labels.jsonl` e `moments.jsonl` até que uma pessoa julgue a evidência.

Esta proposta não altera gates nem critérios de aceite. Trocar a exigência de julgamento humano, permitir rótulo automático no gate ou redefinir o que conta como evidência exige ADR explícita, revisão e atualização coordenada do plano/gates. Nada disso está sendo feito aqui.

## Importador local de decisões (experimental)

O script `scripts/import-temporal-judgments.py` importa decisões estruturadas para triagem local; não chama modelos, não inspeciona mídia e não produz `gold`. Consulte `python -B scripts/import-temporal-judgments.py --help` para a interface. O contrato exige candidatos JSONL com `candidate_id`, `query_id`, `media`, `start_ms`, `end_ms` e `split="dev"`; decisões JSONL com `candidate_id`, `judge_id`, `model_revision`, `grade` (0–3 ou `abstain`) e `evidence`; e exatamente dois `--judge-id` distintos. O `--output` deve apontar para um diretório novo. O resultado contém `moments.jsonl` para concordâncias sem abstenção e `review.jsonl` para desacordo, abstenção ou decisão ausente; os momentos recebem `source="ai_prelabel"`.

Exemplo de validação do importador, sem criar `__pycache__` no checkout:

```powershell
python -B -m unittest discover -s docs/plano/progresso/2.0/execucao/scripts -p test_import_temporal_judgments.py
```

Dois IDs distintos são apenas uma declaração de identidade: o importador não comprova que os juízes são independentes, não executa inferência nem confere os IDs de mídia ou o split `dev` contra o acervo/manifesto. Use somente cópias autorizadas de desenvolvimento; revisão humana continua obrigatória. O gate permanece humano, sem alteração.

**Estado da inferência local:** há um executor textual experimental com Ollama, descrito no adendo abaixo; ele não lê mídia nem gera candidatos. Ainda faltam o gerador de candidatos, proveniência verificável das passagens e controles de independência/cegamento, validação de split e identidade da mídia contra o manifest autorizado, e execução do fluxo em fixtures/dev autorizados seguida de revisão humana. O importador continua apenas consumindo decisões preparadas.

## O que já existe

- `crates/uv-cli/src/eval_set.rs` define as linhas de `queries.jsonl`, `labels.jsonl` e do sidecar opcional `moments.jsonl`; `eval freeze` produz `frozen.json`. `moments.jsonl` usa `query_id`, `media`, `grade`, `start_ms`, `end_ms`, além de âncora/proveniência opcionais.
- `eval build` mantém consultas e pré-rótulos em rascunhos (`queries.draft.jsonl`, `labels.draft.jsonl`); a revisão humana pode gravar `labels.jsonl`. `eval audit` e `eval calibrate` oferecem controles contra rótulo de IA no conjunto usado como referência.
- `GUIA-JULGAMENTO-TEMPORAL.md` propõe coleta humana, graus 0–3, intervalo semiaberto em milissegundos, simultaneidade, casos desconhecidos/revisão, agrupamento e lockbox. O guia diz expressamente que saídas de modelos só ajudam a localizar candidatos.
- O registro UV2-110 informa um rascunho local de piloto com 9 anotações para 6 arquivos. O rascunho não está lacrado nem aceito para avaliação; há uma coincidência de hash com o manifesto cujo split não foi estabelecido. O registro não apresenta resultado de concordância ou métrica. Esses dados permanecem locais e não são reproduzidos aqui.
- O mesmo registro aponta que o inventário elegível anterior não comprova exclusão do test nem grupos de origem, e não cobre vídeos longos. Portanto, ele não aprova split, lockbox ou gate.

## Fluxo local proposto

### 1. Separar os conjuntos e registrar identidade

Trabalhar em cópias locais autorizadas. Primeiro, o owner verifica origem, autorização, duplicatas/derivados, grupo e split sem expor caminhos, conteúdo ou hashes individuais no Git. Manter juntos no mesmo grupo os derivados da mesma mídia/evento, falantes quando relevantes, e consultas/paráfrases da mesma evidência.

Congelar a atribuição de grupos a `dev`, `validation` e `lockbox` antes de gerar candidatos. Calcular SHA-256 dos manifests e arquivos de entrada dentro do ambiente local e guardar a lista de hashes somente no registro restrito do corpus/run. Uma mudança de membros, consulta, grupo ou rótulo invalida o freeze e exige novo snapshot versionado; não se reutiliza um freeze antigo nem se move uma linha para outro split depois de ver resultados.

`dev` pode receber assistência de IA e revisão iterativa. `validation` só é consultado para decisões previamente planejadas. O `lockbox` permanece lacrado: nenhum prompt, amostra, pré-rótulo, resumo ou saída de sistema pode ser produzido a partir dele antes de autorização pelo gate existente.

### 2. Criar verdade temporal por construção em fixtures

Antes de usar IA para acelerar anotação real, validar o mecanismo com fixtures artificiais locais, sem mídia ou dados privados. Um gerador determinístico cria pequenos vídeos/áudios sintéticos a partir de uma tabela de eventos conhecida: por exemplo, blocos de cor com início/fim exatos, tons/impulsos sonoros em intervalos definidos e pistas simultâneas ou deliberadamente separadas. Ele emite junto um manifesto de verdade (`fixture_id`, evento esperado, início/fim em ms, condição positiva/negativa) calculado dos parâmetros de geração, não por modelo ou anotador.

Gerar pares adversariais: pista no instante correto versus minuto errado; duas pistas sobrepostas versus distantes; intervalo vazio; borda inclusiva/exclusiva; evento duplicado em outro trecho. A verdade por construção só valida geração, conversão de relógio, seleção/localização de candidato e avaliadores sobre dados artificiais. Não demonstra qualidade de busca em mídia natural, não se mistura ao corpus real e nunca preenche rótulos do gate.

### 3. Gerar candidatos a partir de estrutura conhecida

Para cada consulta humana aprovada em desenvolvimento, produzir localmente uma lista limitada de candidatos `(query_id, media, start_ms, end_ms)` por busca ou por modelo de proposta de intervalo. Registrar ferramenta/modelo/versão/configuração e preservar a saída bruta como artefato local de triagem. A consulta continua literal; sugestões de paráfrase do modelo são candidatos separados e precisam de revisão humana antes de entrar em `queries.jsonl`.

Um gerador pode ainda criar consultas candidatas para as fixtures artificiais a partir do manifesto de eventos. Essas consultas são explicitamente sintéticas e só permanecem no conjunto de fixtures. Em mídia natural, o sistema não inventa consulta, evento, transcrição ou resposta como se fosse observação.

Converter candidatos aceitos para os campos já conhecidos: `queries.jsonl` com `id`, `query`, `lang`, `split`, `negative`, `negative_kind` e `group_id`; pares de julgamento podem ser materializados como objetos compatíveis com `EvalLabel` em `labels.draft.jsonl`; candidatos temporais podem ser registrados em um sidecar de triagem local com as chaves de `EvalMoment`, adicionando metadados operacionais em arquivo separado. `source="ai_prelabel"` identifica pré-rótulo, nunca julgamento humano. Não ampliar o schema de ingestão silenciosamente.

### 4. Fazer uma segunda passagem independente

Submeter cada candidato elegível a uma segunda passagem independente: outro modelo ou uma configuração/prompt isolado, sem revelar a resposta da primeira passagem, seus rótulos, ranking ou confiança. A segunda passagem deve examinar a evidência local e retornar uma decisão estruturada: `accept_candidate`, `reject_candidate` ou `abstain`, grau sugerido 0–3 quando justificável, intervalo sugerido e motivo curto em categoria controlada. Registrar separadamente a identidade/versionamento das duas passagens.

Concordância entre passagens serve apenas para ordenar a fila de revisão. Ela não é adjudicação. Divergência de decisão/grau, incompatibilidade temporal, falta de evidência, evidência fora do intervalo, confiança insuficiente ou falha de leitura tornam o caso `abstain/review`; sem saída forçada e sem grau zero implícito. Em consultas de simultaneidade, só propor grau 2/3 quando a evidência de todas as pistas se sobrepõe. A pessoa revisora inspeciona mídia e consulta independentemente; divergências humanas seguem a adjudicação prevista no guia.

### 5. Amostrar revisão humana de modo estratificado

Definir a amostra antes de inspecionar os resultados: estratificar por classe (foto, ação, OCR, fala, som, simultaneidade, negativa difícil), duração, dificuldade, faixa de grau sugerido, concordância/desacordo entre passagens e abstenção. Incluir aleatoriamente casos concordantes e discordantes, mais uma fração explícita de abstenções e candidatos rejeitados. Guardar seed, regra, contagens e probabilidades de inclusão localmente para que a amostragem seja repetível. Não deixar o sistema selecionar somente exemplos fáceis ou de alta confiança.

Dois anotadores humanos, cegos para os rótulos de IA e entre si, julgam a amostra com a guideline versionada; um terceiro adjudica divergências conforme protocolo. Relatar concordância ordinal de grau (por exemplo, kappa ponderado, com tratamento de não julgados declarado) e concordância temporal (IoU de intervalos ou tolerância de borda previamente definida), sempre com denominadores, exclusões e intervalo de confiança de 95%. Para proporções, usar intervalo binomial apropriado; para estimativas ponderadas pela amostragem, preservar pesos de inclusão e calcular intervalo que respeite estratos/grupos. Não divulgar estimativas nem afirmar desempenho antes de coletar e calcular os dados. A amostra mede qualidade da triagem/assistência; não substitui revisão humana das linhas que serão gold.

### 6. Promover somente julgamento humano

A pessoa autorizada, vendo a consulta e a mídia, confirma ou corrige arquivo, grau e intervalo, ou marca `unjudged/review`. A proveniência do anotador/revisor/adjudicador e versão da guideline fica registrada. Pré-rótulos não revisados permanecem em `labels.draft.jsonl` e no sidecar de triagem; nenhum processo os copia diretamente para `labels.jsonl`/`moments.jsonl` como referência.

Após revisão humana e adjudicação, validar relações entre IDs, limites `0 <= start_ms < end_ms`, âncora dentro do intervalo, grupos disjuntos e conteúdo da proveniência. Fazer snapshot e freeze local em cópia. Antes de qualquer avaliação de gate, rodar os comandos/controles já vigentes — inclusive `eval audit` com falha em rótulos de IA — e obter revisão/assinatura humana requerida. Se `moments.jsonl` não estiver incluído no hash/validação do freeze existente, o snapshot precisa registrar separadamente seu SHA-256 e a lacuna do suporte; não declarar freeze temporal completo por inferência.

## Validação JSONL proposta com `jq`

Os exemplos abaixo são validações de forma sobre JSONL local, não comandos atualmente fornecidos pelo produto. Executar contra cópias sem lockbox e não imprimir linhas com conteúdo privado em logs compartilhados. `jq -s` consome um objeto JSON por linha. Ajustar aos nomes de campos realmente presentes e rejeitar linhas desconhecidas somente depois de confirmar o contrato da versão.

```powershell
# Estrutura básica de consultas e IDs únicos
jq -s -e '
  all(.[]; (.id | type == "string" and length > 0) and
           (.query | type == "string" and length > 0) and
           (.split | IN("dev", "validation", "test", "lockbox")) and
           (.group_id | type == "string")) and
  ((map(.id) | length) == (map(.id) | unique | length))
' queries.jsonl

# Labels: chave única por consulta/mídia, grau válido e origem explícita
jq -s -e '
  all(.[]; (.query_id | type == "string") and
           (.media | type == "string") and
           (.grade | type == "number" and floor == . and . >= 0 and . <= 3) and
           (.source | type == "string")) and
  ((map([.query_id, .media] | @json) | length) ==
   (map([.query_id, .media] | @json) | unique | length))
' labels.draft.jsonl

# Momentos/candidatos temporais: intervalo válido e âncora opcional interna
jq -s -e '
  all(.[]; (.query_id | type == "string") and
           (.media | type == "string") and
           (.grade | type == "number" and floor == . and . >= 0 and . <= 3) and
           (.start_ms | type == "number" and floor == . and . >= 0) and
           (.end_ms | type == "number" and floor == .) and (.end_ms > .start_ms) and
           ((.anchor_ms == null) or
            ((.anchor_ms | type == "number" and floor == .) and .anchor_ms >= .start_ms and .anchor_ms < .end_ms)))
' moments.draft.jsonl
```

Os filtros ilustram validações locais; atenção especial a precedência e escopo de variáveis em `jq` antes de torná-los validador oficial. O verificador de produção precisa também conferir referência cruzada a consulta/mídia do manifest, divisão por `group_id`, hashes/snapshot, proveniência e política de `unjudged`. Não escrever arquivos de produção com estes exemplos sem implementar/revisar testes do validador.

## Estado e próximos passos

| Item | Estado constatado | Próxima etapa proposta |
|---|---|---|
| Esquemas de consultas, labels, momentos e freeze | Existem na CLI; `moments.jsonl` é sidecar opcional | Confirmar cobertura do hash e da auditoria para freeze temporal |
| Pré-rótulos e fila de revisão | Existem em build/review; audit/calibrate distinguem rótulo de IA | Manter IA somente em draft e exigir revisão humana |
| Importação de decisões temporais | Importador experimental aceita somente `dev`, exige dois IDs distintos e separa consenso de casos para revisão; não valida independência nem split contra acervo | Usar somente para triagem local controlada; completar validações antes de qualquer inferência |
| Guia de julgamento temporal e protocolo do baseline | Documentados | Owner humano aprova guideline e fluxo, sem abrir lockbox |
| Piloto privado | Rascunho local registrado; split/grupos e aceite continuam pendentes | Resolver a colisão de identidade apontada em registro local por IDs restritos; não usar item de split incerto |
| Fixtures temporais com verdade conhecida | Propostas aqui; não identificadas como implementadas | Criar gerador local e verificar intervalos adversariais sintéticos |
| Inferência e segunda passagem independente | Executor textual experimental implementado para uma passagem; não lê mídia, não gera candidatos e não comprova independência | Completar controles e gerador; exercitar o fluxo somente em fixtures/dev autorizados |
| Amostra, concordância e IC humanos | Guia prevê dupla anotação e método prévio; resultados não registrados | Pré-registrar estratos, anotadores e método antes da amostra; publicar apenas agregados autorizados |
| Mudança do gate para aceitar IA | Não aprovada | Somente após ADR explícita; gate atual permanece humano |

Não houve leitura de mídia privada, execução de inferência, acesso ao lockbox, alteração de JSONL do corpus, produção de medidas ou mudança de gate para escrever esta proposta.

## Adendo: executor textual local temporal (experimental)

O script `scripts/run-local-temporal-judge.py` acrescenta uma passagem de pré-julgamento textual com Ollama local. Sua CLI exige `--judge-id`, `--model`, `--input` e `--output`; `--port` é opcional e usa `11434` por padrão. A entrada é JSONL não vazio, com um objeto por candidato e os campos `candidate_id`, `query`, `evidence_packet` e `split`. O `candidate_id` deve ser único; `split` precisa ser exatamente `dev`. `query` e `evidence_packet` têm limites de 10.000 e 50.000 caracteres, respectivamente. Um pacote vazio é aceito como entrada, mas resulta em `abstain`. O executor não exige nem valida `query_id`, mídia ou intervalo temporal; esses dados continuam no arquivo de candidatos usado pelo importador.

Cada linha de saída contém `candidate_id`, o único `judge_id` declarado nessa execução, `model_revision`, `grade` (inteiro 0–3 ou `abstain`) e `evidence`. `model_revision` registra `--model` junto do digest SHA-256 retornado por `/api/tags`. O script lê esse digest antes do lote e o confere novamente depois; se mudar, falha sem gravar o arquivo de decisões. A saída precisa ser um arquivo inexistente. Chamadas para `/api/tags` e `/api/generate` são feitas somente a `127.0.0.1` na porta indicada; o código rejeita nomes de modelos cloud e exige digest local válido. Isso não autentica o serviço escutando no loopback e o executor confia que o Ollama acessado pertence ao operador.

Uma execução representa um juiz e um modelo. Para fornecer as duas passagens exigidas por `import-temporal-judgments.py`, execute separadamente com IDs de juiz distintos, entradas preparadas sem revelar a decisão da outra passagem e, idealmente, observações e contexto de prompt independentes; depois reúna as linhas de decisão num JSONL. O importador recebe esse arquivo em `--decisions` e exige os dois `--judge-id`. Ele ainda precisa receber em `--candidates` linhas com `candidate_id`, `query_id`, `media`, `start_ms`, `end_ms` e `split="dev"`, associadas aos mesmos IDs. O executor não copia esses campos para sua saída, então a correspondência deve ser mantida pelo `candidate_id` ao preparar a entrada. O diretório `--output` do importador deve ser novo. A concordância produz apenas `moments.jsonl` com `source="ai_prelabel"`; abstenções, decisões ausentes e desacordos vão para `review.jsonl`, e os aceitos também ficam registrados em `accepted.jsonl`.

O `evidence_packet` é texto fornecido por quem prepara a entrada. O script não abre áudio, vídeo, imagem ou qualquer mídia, e não verifica origem, independência, completude ou vínculo do texto com o intervalo indicado. O campo `evidence` de saída é justificativa gerada pelo modelo, não prova de proveniência. IDs de juiz distintos, dois modelos ou duas execuções também não demonstram independência real. Não use a transcrição do próprio ASR avaliado como evidência de referência. A revisão humana da consulta e da mídia permanece necessária, e nenhuma dessas saídas vira `gold` automaticamente.

Antes de qualquer lote com material real, o próximo passo é exercitar o caminho primeiro com fixtures sintéticas e verdade temporal conhecida: formar pacotes textuais a partir da especificação da fixture, executar cada passagem, conferir a persistência de digest e o formato das decisões, e então verificar o encaixe com o importador. Isso valida o encadeamento técnico em dados artificiais; não demonstra desempenho em mídia natural nem fecha gate. Nenhum resultado de smoke ou de inferência é afirmado neste adendo.

### Registro de smoke sintético

No driver do commit `9932beb`, um smoke local com `Qwen2.5:1.5b` (`sha256:65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`) processou três descrições textuais fictícias: sobreposição recebeu grau 2, sequência recebeu grau 0 e evidência insuficiente recebeu `abstain`. A saída foi gravada em `target/uv2-runs/judge-smoke-01`; nenhum acervo foi usado. Os 10 testes Python passaram. Permanecem pendentes um segundo juiz e extração de mídia; este smoke não demonstra acurácia nem fecha gate.

### Amostrador para revisão humana

`scripts/sample-temporal-review.py` lê `accepted.jsonl` e `review.jsonl` de `--triage` e grava um arquivo JSONL novo em `--output`. Exemplo local: `python -B scripts/sample-temporal-review.py --triage .\triage --output .\review-sample.jsonl --seed 42 --per-stratum 2`. Os estratos são aceitos por grade (0–3) e casos de revisão por motivo (`missing_decision`, `abstain`, `disagreement`); `--seed` é obrigatório e `--per-stratum` aceita 1–100, com padrão 2. A seleção é determinística para seed e IDs. A saída contém IDs, mídia como identificador, intervalo, status e grade ou motivo, além dos tamanhos do estrato e da amostra; não exporta `evidence` nem transcrições. Gerar esse arquivo só seleciona casos: não significa que a revisão humana ocorreu. Naquele registro, ainda não havia resultado de smoke dual.

### Smoke dual e extrator sintético

No smoke dual local em `target/uv2-runs/judge-smoke-02`, sobre três descrições fictícias, Qwen retornou `2/0/abstain` e `Gemma3:1b` retornou `3/2/1` (digest `sha256:97558784bdc9175075a72655bf360b15da17df6b3b9e5182af9f8c0c8e58ba7c`). Houve duas divergências de grau e uma abstenção, portanto zero pré-rótulos. A amostra com seed 42 e `--per-stratum 1` selecionou os casos de sequência e evidência insuficiente. Nenhuma mídia ou acervo real foi usado.

O extrator `observe-temporal-fixture.py`, no commit `1d40c14`, lê WAV em janelas de 10 ms e não lê o gabarito; seu uso permanece limitado a fixtures sintéticas. O conjunto acumulado tem 13 testes Python aprovados. Próximos passos: definir interseção determinística quando a evidência contiver intervalos estruturados e calibrar rubric/ranking em dados de controle, sem relaxar o consenso exigido. Não houve mudança de gate; o smoke não demonstra acurácia em dados reais nem aprovação de gate.

### Revisão de rota de modelos (02/12/2026)

Esta revisão considera como alvo imediato uma RTX 3060 Laptop com 6 GB de VRAM em Windows; Apple Silicon Pro fica como plataforma posterior. Os smokes de `Qwen2.5:1.5b` e `Gemma3:1b` são controles do fluxo, não seleção de modelo: no smoke dual houve divergência/abstenção e zero aceites. Não extrapolar esses resultados para qualidade de modelo ou mídia natural.

| Uso | Candidato/controle | Rota proposta e limite |
|---|---|---|
| ASR PT-BR | [Parakeet TDT v3 PT-BR ONNX](https://huggingface.co/alefiury/parakeet-tdt-v3-ptBR-30s-onnx) | Candidato principal para avaliação de fala local; a página do autor reporta 12,9% WER em fala espontânea FP32. É resultado reportado pelo autor, não medição deste projeto. |
| Comparação de áudio | [LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) | Observador comparativo de áudio; verificar compatibilidade do backend e memória antes de inferência. |
| Texto/imagem | [Qwen3.5 2B no Ollama](https://ollama.com/library/qwen3.5:2b) | Candidato local; catálogo indica arquivo de aproximadamente 3,1 GB. O tamanho do arquivo não garante que pesos, contexto e runtime caibam nos 6 GB de VRAM. |
| Multimodal | [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | Candidato para avaliação multimodal; confirmar backend, formatos e consumo antes de qualquer comparação. |
| Embedding experimental | [EmbeddingGemma 2 no Ollama](https://ollama.com/library/embeddinggemma-2) | Considerar apenas em índice experimental, sem migração do índice vigente. O catálogo apresenta variantes de 270M (texto), 440M (texto/imagem) e 740M (texto/imagem), com arquivo de cerca de 1,3 GB para a maior variante. A arquitetura declara suporte mais amplo a áudio/vídeo; validar suporte real do backend e pipeline antes de usar essas modalidades. |
| Alternativa experimental | [Jina Embeddings v5 Omni Nano Retrieval GGUF](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano-retrieval-GGUF) | Não priorizar no primeiro ciclo: a integração local requer patches. |

[Qwen3.8](https://ollama.com/library/qwen3.8/tags) aparece no catálogo com mínimo listado de 18 GB e fica fora do alvo de 6 GB. [Gemma4 E2B](https://registry.ollama.com/library/gemma4/tags) não oferece folga operacional suficiente para esta configuração e também fica fora do primeiro ciclo. Estas são decisões de planejamento baseadas nas informações de catálogo fornecidas, não benchmarks executados neste projeto.

Preservar os baselines rápidos já usados para controle. Avaliar candidatos separadamente, um peso por vez, registrando modelo/revisão, backend, configuração, VRAM de pico, latência e abstenção. Para fala, usar WER e recall de fala em recortes PT-BR autorizados; para localização temporal, Recall@k e tIoU nos conjuntos e splits já permitidos. Manter consultas e evidências pareadas entre candidatos e registrar denominadores, condições e falhas. Ainda não há comparação ou superioridade medida a declarar. Esta rota não altera os gates, critérios de aceite, lockbox ou protocolo humano.

### Verificador de interseção temporal em fixtures

O script `scripts/check-temporal-overlap.py` lê JSONL e recebe exatamente dois argumentos posicionais: arquivo de entrada e arquivo de saída. Exemplo de uso no PowerShell, em diretório de trabalho onde `overlap-out.jsonl` ainda não exista:

```powershell
python -B scripts/check-temporal-overlap.py .\overlap-in.jsonl .\overlap-out.jsonl
```

Exemplo sintético de uma linha de entrada (dois intervalos semiabertos se cruzam entre 1200 e 1500 ms):

```json
{"candidate_id":"fixture-01","start_ms":0,"end_ms":3000,"left":[{"start_ms":1000,"end_ms":1600}],"right":[{"start_ms":1200,"end_ms":1800}],"left_complete":true,"right_complete":true}
```

O resultado para essa linha é `status="overlap"`, interseção `[1200, 1500)` e motivo `intersecao_observada`. Cada linha aceita somente `candidate_id`, `start_ms`, `end_ms`, arrays `left`/`right` com intervalos válidos e os booleanos opcionais `left_complete`/`right_complete`. IDs precisam ser únicos; campos extras, limites inválidos e intervalos duplicados dentro do mesmo lado causam erro. A saída deve ser um caminho inexistente. O script classifica `overlap` se encontrar qualquer interseção não vazia dentro da janela da consulta; classifica `no_overlap` apenas quando ambos os lados declaram cobertura completa e nenhuma interseção foi encontrada; nos demais casos sem interseção, retorna `abstain` por evidência incompleta.

O utilitário só compara intervalos numéricos que já foram fornecidos: não lê mídia, não confirma a origem ou completude semântica das evidências, não valida consulta, split, manifesto, hashes ou proveniência, não estima WER/Recall@k/tIoU e não cria nem aprova rótulos. Portanto, seu uso demonstrativo é limitado a fixtures sintéticas com verdade conhecida; não valida desempenho em mídia natural nem modifica qualquer gate.

## Protocolo relacionado

Para o desenho experimental de comparação de ASR PT-BR (Parakeet atual, Parakeet PT-BR ONNX e LFM3-Audio-2B), métricas e ablações, consulte [PROTOCOLO-ASR-PTBR.md](PROTOCOLO-ASR-PTBR.md). O runner ASR pareado existe e foi validado em CPU/CUDA; ainda faltam referências naturais e a etapa real de chunks. Não há comparação de modelos nem vencedor declarado.

### Registro de smoke Qwen3.5:2b

Execução exploratória em `target/uv2-runs/judge-qwen35-2b-smoke`, com Qwen3.5:2b, digest `0689d44085e06d165161a8a9a1731344278cfb5aade63a3c3dbdb48ab54b130a` e contexto configurado para 4096. `ollama ps` mostrou 2,4 GB e 100% GPU para esse modelo; Gemma permanecia residente durante a observação. O uso observado foi 5738/6144 MiB de memória GPU total do sistema naquele momento; não é medição isolada do Qwen nem pico garantido. Os três casos levaram 111,38 s no total; esse tempo agregado não deve ser interpretado como latência por clipe.

Nos três casos sintéticos, o caso de sobreposição terminou em `abstain` por saída inválida/indisponível; o caso sequencial recebeu grau 3 apesar de a resposta reconhecer ausência de sobreposição; e o caso de evidência insuficiente terminou em `abstain`. O grau 3 do caso sequencial não confirma evidência temporal positiva.

Uma repetição isolada do caso de sobreposição via endpoint local `/api/chat`, com `think:false` e o mesmo prompt/schema, respondeu HTTP 200 com JSON de grau 1 em 0,797 s e sem campo `thinking`. Request e response estão em `target/uv2-runs/judge-qwen35-2b-smoke/chat-think-false-utf8-{request,response}.json`. Essa repetição não confirma a causa da abstenção original: o driver esconde o erro, e o endpoint/configuração usados na repetição diferem dos da execução inicial.

Decisão: manter Qwen3.5:2b como candidato local, sem promovê-lo como juiz de simultaneidade. Próximo incremento: testar explicitamente `think` e tratamento/registro de falhas por backend, e usar intervalos estruturados como teste da relação temporal. Não inferir superioridade, resultado de benchmark ou mudança de gate; o tempo registrado é do lote de três casos, não latência por clipe.

## Passagem curta (02/12/2026)

Manter o ASR atual como padrão. Tratar o candidato PT-BR como experimento em CUDA, começando por uma amostra pequena; a próxima evidência deve cobrir recortes realistas e a cadeia de produção. Qwen pode auxiliar a triagem, mas não será juiz temporal; a IA auxilia e a revisão humana residual continua necessária para G0-B. Conforme ledger/impedimentos, `validation` está em 0 e não há lockbox. Para G4, o smoke do pacote Windows pessoal segue pendente; macOS fica para fase posterior. Esta passagem não altera gates nem declara evidência nova.
