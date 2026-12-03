# Protocolo experimental de comparação ASR PT-BR

> Desenho experimental para orientar uma rodada futura. O runner genérico abaixo tem testes sintéticos; isso não demonstra compatibilidade dos candidatos nem fecha tarefa ou gate. Não escolhe vencedor.

## Escopo e estado verificado

- Baseline real atual no código: `asr.parakeet-tdt-0.6b-v3@1.0@int8`, ligado a `ParakeetTranscriber`; o app usa Silero VAD v5. No extrator atual, a configuração é `VadOptions::default()` (threshold 0,5; fala mínima 250 ms; silêncio mínimo 100 ms; speech pad 30 ms), padding adicional de 250 ms por borda, merge de regiões com lacuna até 1.200 ms e limite de aproximadamente 25 s por chunk. `TranscribeOptions::default()` não pede timestamps por palavra.
- A evidência UV2-03 registra ASR em 43/200 assets (21,5%) no run histórico Full/Deep e cobertura de transcript de 5,5%; não é medição de qualidade ASR nem baseline adjudicado.
- Candidatos a avaliar: Parakeet PT-BR ONNX indicado por UV2-121 (`alefiury/parakeet-tdt-v3-ptBR-30s-onnx`) e LFM3-Audio-2B. O primeiro não é o modelo atual nem está declarado vencedor. O segundo não consta no manifesto/código pesquisado; compatibilidade de pesos, runtime, timestamps, licença e execução local ainda precisam ser verificadas antes de agendar GPU.
- `eval run` mede retrieval e reingere a biblioteca; não seleciona backend ASR nem emite WER/erros de deleção. `eval ablate` varia estágios de busca em índice já existente, não VAD/padding/chunking de áudio. `uv-cli eval compare` aparece no plano/ledger, mas `cargo run -p uv-cli -- eval compare --help` retornou `unrecognized subcommand`; não citar como comando executável até implementação/verificação.

## Pré-condições e proteção do conjunto

1. Quando a rodada for designada, registrar owner, hardware Windows, diretório/run IDs e cópia local autorizada; anotar se a máquina é a Dell G15 de referência. A execução exploratória automática não exige aprovação adicional.
2. Usar apenas áudio sintético ou mídia autorizada para avaliação. Sem copiar mídia privada para o repositório; paths, transcrições identificáveis e hashes por arquivo ficam em armazenamento local protegido. Compartilhar somente agregados autorizados.
3. Construir referências humanas em PT-BR antes de rodar: transcrição literal, palavras/trechos críticos, limites temporais da fala e regiões de silêncio. Incluir fala limpa, fala com ruído/música, fala contínua, pausas, fala sobreposta quando autorizada, sotaques/variação e português informal. Incluir gírias e palavrões reais apenas em conteúdo autorizado; manter grafia e palavreado na referência, sem sanitização ou expansão editorial.
4. Agrupar clipes por origem, tema e quase duplicata; manter grupos/paráfrases inteiros no mesmo split. Usar `dev` para depuração e `validation` revisado para seleção. Não usar `test` lacrado nem lockbox para ajustar modelos, VAD ou parâmetros; abertura de test apenas no gate aplicável. Hoje o ledger mantém G0 em andamento, G1 bloqueado, e UV2-98 informa validation vazio e lockbox ausente: não presumir esses conjuntos prontos. Se validação humana/split não existir, limitar a execução a dev autorizada e declarar resultado exploratório, sem decisão de default.
5. Parear os modelos pelos mesmos arquivos de áudio, cortes de referência, amostras, taxa/canais após um pré-processamento comum, idioma/opções e ordem aleatorizada. Congelar hashes/configuração antes da rodada. Executar um único modelo de inferência GPU por vez; descarregar sessão/pesos e confirmar VRAM liberada antes do próximo. Não manter candidatos concorrentes na GPU.

## Rodadas

### A — Comparação pareada de modelos

Executar em separado o baseline atual Parakeet TDT v3 int8, o candidato Parakeet PT-BR ONNX e LFM3-Audio-2B, com a mesma lista congelada de clipes e exatamente as mesmas referências. Preservar saídas brutas, falhas, idioma reportado, segmentos/palavras e tempos. Se um candidato não carregar no runtime disponível, registrar a falha como compatibilidade/cobertura; não substituir silenciosamente por CPU, fallback determinístico ou outro modelo.

Para cada execução registrar modelo e hashes reais de pesos/tokenizer, licença/origem, backend/provider observado, dtype, versão do runtime/driver, commit/dirty, config hash, split/set hash autorizado, início/fim, tempo de carregamento, duração processada, throughput real-time (duração de áudio / tempo de inferência), p50/p95 de latência por clipe, pico de VRAM e RAM, OOM/erro/cancelamento. No Windows/RTX 3060 Laptop 6 GB, manter telemetria de GPU e demais cargas; distinguir cold-start e inferência warm. Não extrapolar performance de outra GPU.

### B — Ablação de VAD, padding, segmentação e mix

Usar o mesmo modelo por vez e comparar uma alteração de cada vez, sempre com os mesmos clipes e configuração restante congelada. Registrar os valores efetivos, não só o nome da variante.

| Fator | Referência atual | Variantes a medir |
|---|---|---|
| VAD | Silero v5 real; defaults acima | VAD atual; sem hard cut/áudio integral; versões VAD alternativas só se runtime e pesos forem verificados. Distinguir VAD ONNX real do fallback heurístico. |
| Padding | +250 ms aplicado pelo app por borda (além do speech pad do VAD) | zero; configuração atual; valor(es) adicional(is) pré-registrados pelo owner. Não confundir os dois paddings. |
| Segmentação | une gaps ≤1.200 ms, chunks ≤25 s; ASR Parakeet também corta internamente em janelas de 20 s sem overlap | limites/política atual; janelas 20 s com overlap 1 s e merge de bordas conforme UV2-118; fluxo contínuo sem corte quando suportado. Preservar repetições verdadeiras ao deduplicar. |
| Mix | áudio original sem transformação | áudio original e cópias sintéticas/autorizadas com ruído ou música adicionados em níveis registrados. Manter referência e alinhamento temporal; registrar relação sinal/ruído e receita do mix. |

Fazer primeiro a matriz controlada, variando um fator por vez. Combinações entre fatores só depois e em tabela explícita; não atribuir ganho de combinação a um único fator.

## Métricas e revisão

Reportar global e por condição (fala limpa, ruído/música, fala contínua, informal/gíria/palavrão, silêncio; outras classes conforme anotação):

- WER com substituições, **deleções**, inserções e total de palavras de referência; declarar normalização usada e manter também a transcrição literal bruta. Não remover gírias/palavrões da avaliação.
- Segmentos/eventos de fala de referência recuperados, perdidos e falsos; denominador explícito, critério de correspondência temporal definido antes da rodada, precisão/recall e motivos de não processamento. Separar “fala não detectada pelo VAD” de “fala detectada, mas omitida pela ASR”.
- Erro absoluto de início/fim de timestamp em ms (mediana e p95), segmentos sem tempo válido, palavras críticas com localização correta e taxa de trechos críticos transcritos literalmente. Definir tolerância temporal com o revisor antes de olhar resultados; publicar a tolerância utilizada.
- Alucinações: texto produzido em regiões anotadas sem fala, contagem de clipes com falso texto e taxa por minuto de silêncio. Distinguir fala fraca/ambígua adjudicada de silêncio verdadeiro.
- Custo por condição: latência/throughput, VRAM/RAM, falhas/OOM e cobertura elegível. Marcar cada saída sem modelo/provider/hash verificável como inválida para comparação real.

As métricas automáticas são o padrão da rodada exploratória. Fazer revisão humana residual por amostra estratificada quando houver ambiguidade semântica ou quando uma promoção de default/gate já exigir julgamento humano. A segunda revisão/adjudicação é necessária somente nos casos previstos pelo plano (por exemplo, amostra de qrels de G1/G2) ou quando uma divergência impede a decisão. Registrar guideline, anotador(es), divergência e adjudicação quando aplicável. Revisão não é requisito para cada clipe exploratório. Métricas automáticas não resolvem residual de grafia, segmentação, pontuação, fala ambígua nem se uma diferença literal muda o sentido; manter exemplos locais protegidos.

## Decisão, evidência e comandos

- Runs exploratórios podem relatar métricas automáticas descritivas sem limiar novo de aprovação. Para seleção formal, usar `validation` válido; comparar pareado e calcular IC 95% por bootstrap sobre grupos de clipes, não sobre palavras individuais correlacionadas. O plano exige comparação pareada e IC 95% para mudança de default/gate, mas não define limiar ASR específico. Aplicar os critérios já existentes do plano/gate, sem criar aprovação adicional; se não cobrirem uma decisão, relatar evidência e incerteza sem promover default.
- Promover modelo/configuração somente pelo processo e critérios já aplicáveis, com proveniência reproduzível e revisão humana residual apenas nos casos acima. Se métricas conflitarem ou IC for inconclusivo, registrar a limitação; este protocolo não declara peso vencedor.
- Manter o manifesto completo e hashes de arquivos/set/config/binário/pesos no run local protegido, fora do Git. O protocolo-base requer hashes reais para reprodução, mas proíbe compartilhar hashes por arquivo; compartilhar apenas agregados autorizados. Seguir o template de evidência; a assinatura por implementador/revisor é exigida no fechamento de gate pelo ledger, não em cada execução exploratória. Protocolo ou medição não fecha G0/G1/G2.

Comandos CLI verificados por código e `--help` nesta revisão:

```powershell
cargo run -p uv-cli -- eval run --help
cargo run -p uv-cli -- eval ablate --help
```

Eles confirmam que `eval run` aceita `--set`, `--split dev|validation|test`, `--profile full|m0`, `--mode fast|deep`, `--require-real` e `--json`; `eval ablate` recebe set/library/out/split/profile e opera sobre índice existente. Nenhum desses comandos é runner ASR pareado.

O workspace também contém o scorer experimental `scripts/score-asr-ptbr.py`, que lê pares de referência/hipótese e calcula WER, substituições, deleções e inserções sem incluir transcrições na saída. Interface confirmada no código:

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/score-asr-ptbr.py $pairsJsonl $scoresJson
```

Cada linha JSONL de entrada contém exatamente `clip_id`, `reference` e `hypothesis`; `clip_id` deve ser único. A saída nova contém IDs, contagens por clipe e agregadas, mas não os textos. Normalização: NFC, casefold e pontuação Unicode tratada como separador; acentos são preservados. Com zero palavras na referência, WER é `null` e inserções continuam contabilizadas. Manter entrada e saída em diretório protegido; usar IDs pseudônimos. O script não lê áudio, chama modelo, compara timestamps nem mede VAD, alucinação no silêncio, VRAM ou latência.

## Runner pareado experimental

`scripts/run-asr-paired.py` aceita manifesto JSONL e configuração JSON UTF-8. Por exemplo, em armazenamento local protegido, com um WAV PCM previamente preparado e autorizado:

```jsonl
{"clip_id":"c01","audio_path":"audio/c01.wav","reference":"texto de referência"}
```

```json
{"backends":[{"id":"baseline","argv":["C:/caminho/uv-cli.exe","asr","transcribe","--provider","cpu","--models-dir","C:/caminho/models"]},{"id":"candidato","argv":["C:/caminho/.venv/Scripts/python.exe","C:/caminho/asr-parakeet-ptbr-onnx.py","--model-dir","C:/caminho/model-int8","--provider","CPUExecutionProvider","--quantization","int8"]}]}
```

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/run-asr-paired.py $manifestJsonl $configJson $novoDiretorio --timeout 60
python -B docs/plano/progresso/2.0/execucao/scripts/score-asr-ptbr.py "$novoDiretorio/baseline.pairs.jsonl" $scoresJson
```

O exemplo usa caminhos ilustrativos: não fornece nem valida modelos. O candidato Parakeet PT-BR requer ambiente Python e pesos compatíveis locais; aceita WAV PCM de até 30 s e não aplica VAD. Verifique suas dependências e compatibilidade antes de executar. O adapter baseline implementado neste workspace usa `argv` como `["C:/caminho/para/uv-cli.exe", "asr", "transcribe"]`; substitua pelo caminho real do binário local. Ele declara `model_id` `asr.parakeet-tdt-0.6b-v3@1.0@int8` e `provider` observado `cuda`, `directml` ou `cpu`, e usa FFmpeg para decodificar mono 16 kHz f32le. O smoke sintético de CPU descrito abaixo verificou esse caminho com os pesos locais; não constitui avaliação de qualidade. Cada linha do manifesto contém exatamente `clip_id`, `audio_path` e `reference`; IDs devem ser únicos, caminhos relativos são resolvidos a partir do manifesto, e WAV PCM não vazio é validado sem impor taxa ou número de canais específicos. A compatibilidade do áudio com cada backend precisa ser confirmada pelo operador. O destino deve ser um diretório ainda inexistente cujo pai exista. IDs de backend usam letras ASCII, números, `_` ou `-`, iniciam com letra ou número e não podem ser nomes reservados do Windows. As listas `argv` são executadas diretamente, sem shell.

Para cada clipe, em ordem, o runner inicia um processo do primeiro backend e só passa ao próximo backend após percorrer todo o manifesto. O processo recebe no stdin um objeto JSON UTF-8 com `clip_id` e `audio_path` absoluto e deve produzir no stdout um único objeto JSON UTF-8 contendo `hypothesis` como string; string vazia explícita é válida. `clip_id`, se presente na resposta, deve coincidir. `model_id` e `provider` opcionais são registrados apenas quando contêm até 160 caracteres ASCII dos conjuntos letras, números, `._:/@+-`; outros campos são ignorados. O runner não autentica a proveniência declarada pelo adaptador. Erro, timeout, JSON inválido, hipótese ausente ou ID divergente não geram hipótese substituta. Saídas e erros brutos do subprocesso não são copiados ao relatório.

O relatório `report.json` contém SHA-256 por clipe congelado antes da inferência e verificado imediatamente antes de cada chamada, latência por tentativa em segundos, status, motivo de falha e código de saída quando disponível. A latência inclui inicialização do processo e verificação de hash; não é medição isolada de inferência nem distingue cold/warm. O relatório informa cobertura por backend e `paired_complete`; se falso, não interprete isoladamente WER dos pares disponíveis como comparação pareada completa. Arquivos `<id>.pairs.jsonl` usam exatamente o formato do scorer e podem conter subconjuntos diferentes em caso de falha. Código 0 indica todas as chamadas bem-sucedidas; 1 indica uma ou mais falhas de clipe; 2 indica entrada/configuração/destino inválido ou erro operacional. O destino pode conter resultados parciais após interrupção ou erro operacional.

Hashes, IDs, pares e transcrições devem permanecer em armazenamento protegido fora do Git. O runner não controla aleatorização, split, VAD, timestamps, VRAM, liberação de GPU ou hashes de pesos; estes e demais requisitos da rodada permanecem responsabilidade do operador. Um processo por clipe não garante que serviços externos ou processos filhos sejam descarregados. Testes sintéticos do runner não são evidência de qualidade, desempenho, compatibilidade de pesos ou fechamento de gate. `eval compare` continua indisponível na CLI verificada; não use `eval run` para simular ASR-only, pois reingere a biblioteca e mistura retrieval/ingestão.


### Smoke sintético do baseline em CPU

Em 2026-12-02, foi executado um clipe de silêncio sintético de 1 s, mono, 16 kHz e PCM16, com referência vazia. O runner terminou com código 0, cobertura 1/1, `provider` `cpu` e `model_id` `asr.parakeet-tdt-0.6b-v3@1.0@int8`; a tentativa levou 5,938 s, incluindo inicialização e hash. O scorer terminou com código 0 e zero palavras de hipótese; WER é `null` porque não há palavras na referência. Essa observação não mede qualidade em fala nem compara modelos. Embora o relatório marque `paired_complete`, havia somente um backend.

Os artefatos locais ficam em `target/uv2-runs/asr-cpu-synthetic-98cdb20afac4418d82c794e4996abbf8/`: `silence.wav`, `manifest.jsonl`, `config.json`, `result/baseline-cpu.pairs.jsonl`, `result/report.json` e `scores.json`. Esse smoke usou `uv-cli asr transcribe --provider cpu --models-dir E:/projetos/ultavision-max/models` e FFmpeg local para decodificar para mono 16 kHz f32le. Para outras máquinas, ajustar os caminhos e verificar FFmpeg, pesos, manifesto e runtime locais antes da execução. O resultado não fecha gate e não extrapola desempenho ou qualidade.

Após rebuild do adapter com `-nostdin` no FFmpeg, rejeição de PCM vazio e verificação do provider exigido, o mesmo smoke foi repetido: runner e scorer retornaram 0, provider observado `cpu`, cobertura 1/1, hipótese vazia e WER `null`; latência 4,250 s incluindo inicialização e hash. Os novos artefatos são `result-rebuild/baseline-cpu.pairs.jsonl`, `result-rebuild/report.json` e `scores-rebuild.json` no mesmo diretório.

### Próximo candidato: LFM3-Audio-2B

Para uma rodada futura, o [model card oficial LFM3-Audio-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) descreve ASR com `llama cli`, `--audio`, prompt de sistema e temperatura zero, em llama.cpp b11960/v0.8.0 ou posterior. Para o baseline PT-BR, pré-fixar o prompt `Perform ASR in Portuguese.` e preparar áudio mono 16 kHz; verificar e registrar a versão, o GGUF e o projetor de áudio mmproj locais e seus hashes antes de testar. O exemplo do card com `-hf` baixa arquivos; uma execução offline precisa de arquivos locais e um adapter para o contrato JSON do runner. O card não documenta timestamps para esse caminho ASR; não pressupor suporte. Ele menciona entrada de áudio no Ollama para macOS, sem estabelecer suporte equivalente no Windows. Nenhuma execução LFM3 foi feita nesta rodada.

### Smoke pareado CPU com áudio sintético

Em 2026-12-02, o runner executou em sequência o baseline Parakeet int8 e o candidato `alefiury/parakeet-tdt-v3-ptBR-30s-onnx` int8, ambos em CPU, sobre silêncio e uma única frase neutra gerada localmente pela voz offline Microsoft Maria PT-BR (Windows SAPI), convertida por FFmpeg a WAV mono PCM16/16 kHz. Os dois backends processaram 2/2 clipes; `paired_complete` foi verdadeiro e runner e os dois scorers retornaram 0. Na fala sintética, cada um teve zero erros em 10 palavras de referência. No silêncio, o baseline produziu zero palavras e o candidato produziu uma inserção; WER por clipe de silêncio é `null`. Os agregados são 0/10 e 1/10, respectivamente. Uma frase sintética e um silêncio não medem qualidade geral, não validam uso em produção e não selecionam modelo.

O baseline usou o binário `target/debug/uv-cli.exe` construído após a validação de identidade/role do manifesto e a correção de Clippy; provider observado `cpu`. O candidato usou `CPUExecutionProvider`, `onnx-asr` 0.12.0 e `onnxruntime` 1.32.0 em ambiente local, sem VAD; os cinco arquivos de modelo foram verificados contra tamanho e SHA-256 da revisão fixa `467eab0884532adfb9d532c074efa1230962ce34`, com registro local em `target/uv2-runs/asr-parakeet-ptbr-cpu-467eab0/model-manifest.txt` e dependências em `pip-freeze.txt` no mesmo diretório. Latências de silêncio/fala foram 4,500/4,859 s para baseline e 3,594/2,781 s para candidato; incluem inicialização, carregamento e hash de cada processo, não representam inferência warm nem benchmark de throughput.

Manifesto, configuração, WAVs e resultados estão em `target/uv2-runs/asr-paired-synthetic-dd48c552efc84ee39f39f2e94493d432/`: `manifest.jsonl` (SHA-256 `e3b19ca18b91d9023142ec5ec13421fb6b0e82abbde95d6468060f857b7b2154`), `config.json`, `result/report.json`, `result/baseline-cpu.pairs.jsonl`, `result/candidate-cpu.pairs.jsonl`, `baseline-scores.json` e `candidate-scores.json`. Os hashes individuais dos áudios permanecem no relatório local, não nesta documentação. A normalização de WER é a especificada pelo scorer acima. Este smoke não fecha gate.

### Matriz sintética de cortes, música e silêncio

Esta matriz exploratória compara cada condição com um controle limpo da mesma origem, usando uma execução do scorer por backend. O arquivo de pares, preparado em UTF-8, identifica os clipes já presentes no relatório de score:

```json
{"pairs":[{"clip_id":"fala_corte","control_id":"fala_limpa","condition":"corte"},{"clip_id":"fala_musica","control_id":"fala_limpa","condition":"musica"}],"silence_ids":["silencio"]}
```

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/compare-asr-conditions.py $scoresJson $comparacoesJson $comparacaoJson
```

O comparador valida IDs e contagens, exige denominadores de referência iguais e positivos em cada par e referência vazia para o silêncio. Produz WER por par e condição, diferença assinada de WER e deleções (condição menos controle) e inserções no silêncio, sem textos. A diferença de deleções depende do alinhamento de Levenshtein e não identifica diretamente as palavras perdidas. Referências com o mesmo número de palavras não são necessariamente iguais: a preparação deve verificar a identidade textual antes da pontuação. Em cortes que usam a referência integral de origem, o WER inclui fala removida intencionalmente do áudio; quando o gerador oferecer referências da fala fisicamente retida, pontuá-las separadamente para distinguir esse efeito. Não interpretar silêncio como WER: o denominador é zero.

No Windows com GPU de 6 GB, executar um modelo por vez e registrar memória e falhas observadas. Selecionar `CUDAExecutionProvider` no ONNX Runtime não significa que todos os nós rodem na GPU: o runtime ainda pode atribuir alguns nós à CPU. Registrar o provider e as atribuições efetivamente observados; não tratar essa execução como inteiramente na GPU sem verificação.

### Execução exploratória CUDA com fixtures sintéticas

Em 2026-12-02, baseline Parakeet TDT v3 int8 (`provider=cuda`) e candidato Parakeet PT-BR ONNX int8 (`CUDAExecutionProvider`) processaram sequencialmente cinco fixtures locais de Maria SAPI: fala completa, a mesma fala com música senoidal sintética, silêncio digital e cortes após as frases 2 e 3. Cobertura foi 5/5 para ambos e `paired_complete=true`. Cada condição tem apenas um clipe e a fala foi gerada por uma voz SAPI; os resultados são descritivos e não representam áudio real ou uso em produção.

| Clipe/condição | Baseline: WER original | Candidato: WER original | Baseline: WER retida | Candidato: WER retida | Latência baseline/candidato (s) |
|---|---:|---:|---:|---:|---:|
| `speech_full` | 4,76% (1 substituição, 1 inserção / 42 palavras) | 0% | 4,76% | 0% | 8,468 / 6,875 |
| `speech_music` | 4,76% (1 substituição, 1 inserção / 42) | 0% | 4,76% | 0% | 8,204 / 6,922 |
| `silence` | WER nulo; 0 inserções | WER nulo; 0 inserções | WER nulo; 0 inserções | WER nulo; 0 inserções | 5,953 / 5,469 |
| corte após frase 2 | 52,38% (22 deleções / 42) | 52,38% (22 deleções / 42) | 0% (0/20 palavras retidas) | 0% (0/20) | 6,172 / 5,281 |
| corte após frase 3 | 23,81% (10 deleções / 42) | 23,81% (10 deleções / 42) | 0% (0/32 palavras retidas) | 0% (0/32) | 7,515 / 5,891 |

As referências originais dos cortes mantêm o texto completo de 42 palavras da origem; por isso as 22 e 10 deleções são as frases realmente removidas pelo corte. A pontuação contra referências limitadas à fala retida é zero erro para ambos nos dois cortes. Música não alterou WER nem deleções frente à fala limpa nesta única amostra. Nos scores originais, o agregado baseline foi 36 erros/168 palavras (21,43%) e o candidato 32/168 (19,05%); contra referências retidas, foram 4/136 (2,94%) e 0/136, respectivamente. Esses agregados são dominados pelos cortes repetidos na referência integral e não devem ser lidos como estimativa de qualidade geral.

O CSV local contém 67 amostras: memória usada da GPU entre 4.165 e 4.960 MiB e memória livre entre 1.035 e 1.830 MiB. Os logs registram nós `Memcpy` e nós não atribuídos ao provider preferido; no candidato constam 742 e 21 nós `Memcpy` nos grafos ONNX. Assim, `CUDAExecutionProvider`/`cuda` identifica o provider solicitado/observado pelo adapter, mas não prova execução integral de todos os nós na GPU. Esta rodada não aplicou nem variou VAD e não mede a cadeia de produção com Silero, padding, merge de regiões ou chunking do app; ela transcreveu os WAVs de fixture conforme fornecidos. Latências incluem processo, inicialização e hashes, e não isolam inferência warm.

Artefatos e transcrições permanecem locais, fora do Git, em `target/uv2-runs/asr-cuda-smoke-20261202/` (runner `matrix-result/report.json`, scores `*.original.scores.json` e `*.retained.scores.json`, comparações `*.conditions.json`, telemetria `matrix-vram.csv`). Atenção à proveniência do manifesto: o arquivo persistido `matrix-manifest.jsonl` aponta para a geração `asr-ptbr-fixtures-20261202T233245Z-7bf1d578`, cujos hashes não coincidem com os hashes congelados no relatório do runner. Os cinco hashes do relatório coincidem com a geração corrigida `target/uv2-runs/asr-ptbr-fixtures-20261202T233624Z-152a1ac9`; para reproduzir a comparação use o `manifest.jsonl` e o `pairs.json` dessa geração. O comparador produziu `baseline-cuda.conditions.json` e `candidate-cuda.conditions.json` a partir dos scores originais e pares de condições dessa fonte. Não trate o manifesto antigo persistido como entrada efetiva da execução.

### Máscara Silero com duração preservada

As observações Silero reais foram geradas em CPU em `target/uv2-runs/asr-vad-20261203T015102Z/observations.jsonl` a partir das fixtures sintéticas corrigidas. Cada linha contém `clip_id` e `intervals` (`start_ms`, `end_ms`, com confiança opcional); a execução usou Silero v5 FP32, threshold 0,5, fala mínima 250 ms, silêncio mínimo 100 ms e speech pad 30 ms. O helper mascara com zeros as amostras fora desses intervalos, mantendo o número total de frames, a taxa de 16 kHz, os IDs e as posições temporais; converte milissegundos para amostras semiabertas usando `floor(start)` e `ceil(end)`. É uma máscara controlada sobre o WAV original, não o recorte, merge ou reindexação dos chunks reais de produção.

Recriar o conjunto local:

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/make-asr-vad-masked.py `
  target/uv2-runs/asr-ptbr-fixtures-20261202T233624Z-152a1ac9/manifest.jsonl `
  target/uv2-runs/asr-vad-20261203T015102Z/observations.jsonl `
  target/uv2-runs/asr-vad-masked-20261203T015102Z
```

O manifesto runner e os metadados resultantes estão em `target/uv2-runs/asr-vad-masked-20261203T015102Z/manifest.jsonl`, `metadata.jsonl` e `run-metadata.json`. O manifesto conserva exatamente `clip_id`, `audio_path` e a mesma `reference` da fonte. Os metadados suplementares guardam hashes SHA-256 da origem e do WAV mascarado, frames totais/retidos, duração retida, cobertura e intervalos em amostras. A geração foi conferida com o loader do runner; todos os IDs/referências e hashes passaram, cada saída conserva o número de frames e uma comparação amostra a amostra confirmou que amostras internas são idênticas à fonte e as externas são zero. Os frames inicial e final continuam nas mesmas posições do arquivo; seus valores são zero quando ficam fora da fala detectada. Scores ASR dessa máscara ainda não estão registrados aqui; aguardar o resultado da rodada CUDA antes de documentar uma comparação.

Para a execução pareada futura, use o config local já preparado e um diretório de resultado ainda inexistente:

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/run-asr-paired.py `
  target/uv2-runs/asr-vad-masked-20261203T015102Z/manifest.jsonl `
  target/uv2-runs/asr-cuda-smoke-20261202/matrix-config.json `
  target/uv2-runs/asr-vad-masked-20261203T015102Z/asr-result --timeout 120
```

### Smoke CUDA pareado da máscara Silero

Em 2026-12-03, controle original e máscara de duração preservada foram processados em diretórios separados com a mesma configuração CUDA e as mesmas referências retidas. Os hashes dos cinco WAVs mascarados no relatório conferem com os arquivos em `target/uv2-runs/asr-vad-masked-20261203T015102Z/`; ambos backends concluíram 5/5 clipes em controle e máscara. Os scores abaixo usam WER contra a fala retida nos cortes e contra a referência integral na fala completa/música.

| Clipe | Baseline WER: controle → máscara | Candidato WER: controle → máscara |
|---|---:|---:|
| `speech_full` | 4,76% → 4,76% | 0% → 0% |
| `speech_music` | 4,76% → 4,76% | 0% → 0% |
| `silence` | nulo (0 inserções) → nulo (0) | nulo (0 inserções) → nulo (0) |
| `speech_cut_after_sentence_2` | 0% → 0% (20 palavras retidas) | 0% → 0% (20) |
| `speech_cut_after_sentence_3` | 0% → 0% (32 palavras retidas) | 0% → 0% (32) |

Todos os deltas de WER por clipe entre controle e máscara foram zero. O agregado baseline permaneceu 2,94% nos dois conjuntos e o candidato 0%; o baseline alterou a transcrição literal em fala completa e música, apesar do WER igual, enquanto a transcrição literal do candidato não mudou. Os quatro scores de silêncio registraram zero inserções. É uma amostra de cinco WAVs sintéticos com uma voz SAPI, sem generalização para fala real. A máscara deixa o áudio no mesmo eixo temporal e zera regiões fora da fala detectada; isso difere do fluxo do app, que extrai chunks e pode aplicar padding, merge e concatenação. Portanto, o resultado não mede consequências de bordas, concatenação ou reindexação de chunks no app.

A telemetria em `target/uv2-runs/asr-vad-cuda-paired-20261203/vram.csv` tem 114 amostras e registrou uso de GPU entre 4.293 e 5.088 MiB. Saídas, scores, logs e hashes permanecem em `target/uv2-runs/asr-vad-cuda-paired-20261203/{control,masked}/`, fora do Git. Os reports indicam `cuda` para baseline e `CUDAExecutionProvider` para candidato; a seleção desses providers não prova que todos os nós foram executados na GPU. Esta rodada não fecha gate nem avalia qualidade geral.

### Diagnóstico das janelas de produção

O helper experimental reproduz o padding de 250 ms por borda, o merge com gap de até 1.200 ms e limite de 25 s para a fusão, a conversão para amostras e o descarte de chunks de até 100 ms de `extract_speech_snippets` em `crates/uv-app/src/service/mod.rs`. Um segmento individual pode exceder 25 s. Ele registra janelas e lacunas no eixo original, clamp ao fim do áudio e cobertura dos intervalos de síntese por frase; não executa ASR nem inclui transcrições no relatório.

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/asr-check-production-windows.py `
  target/uv2-runs/asr-ptbr-fixtures-20261202T233624Z-152a1ac9/manifest.json `
  target/uv2-runs/asr-vad-20261203T015102Z/observations.jsonl `
  | Set-Content -Encoding utf8 target/uv2-runs/asr-vad-20261203T015102Z/production-windows-report.json
```

Nas cinco fixtures, houve um chunk em cada uma das quatro com fala e nenhum no silêncio. Os eventos anteriores ao último tiveram cobertura integral; o último evento teve cobertura de 91,68% para fala completa e música, 91,75% no corte após a frase 2 e 90,78% no corte após a frase 3. As lacunas finais foram, respectivamente, 504 ms, 491 ms e 504 ms. Os intervalos de síntese incluem silêncio e não são timestamps de palavras: essas lacunas não provam corte de palavra. Nenhum timestamp ASR foi avaliado. O relatório local está em `target/uv2-runs/asr-vad-20261203T015102Z/production-windows-report.json`; três testes de limites, clamp e cobertura passaram. Esta análise é exploratória e não fecha gate.

A próxima medição é transcrever os WAVs dos chunks e remontar os resultados com os offsets de início, usando a mesma configuração para comparação. Essa medição precisa de referências temporais apropriadas para avaliar corte de palavras.

### Gírias e palavrões: smoke sintético CPU

Em 2026-12-03, quatro frases curtas com gírias, contrações e palavrões foram fixadas como referência antes da síntese offline por Microsoft Maria SAPI, em WAV mono PCM16/16 kHz. O runner pareado usou sequencialmente a configuração CPU existente do baseline Parakeet TDT v3 int8 e do candidato Parakeet PT-BR ONNX int8, sem VAD. Ambos concluíram 4/4 clipes (`paired_complete=true`), com providers registrados `cpu` e `CPUExecutionProvider`. O scorer registrou para cada backend WER 0/26 (0%), zero deleções, substituições e inserções. As hipóteses coincidiram literalmente com as quatro referências; os alvos `caramba`, `cacete`, `pô`, `tô`, `saco cheio`, `merda`, `rolê`, `beleza`, `porra`, `tá` e `zoado` foram preservados literalmente em ambos.

Manifesto, WAVs, pares, relatório e scores locais estão em `target/uv2-runs/asr-ptbr-girias-cpu-20261203/`; a configuração usada é `target/uv2-runs/asr-paired-synthetic-dd48c552efc84ee39f39f2e94493d432/config.json`. Uma única voz sintética e quatro frases limpas não representam diversidade de fala real, ruído, sotaques ou palavreado; este smoke não seleciona modelo, não mede a cadeia VAD do app e não fecha gate.
