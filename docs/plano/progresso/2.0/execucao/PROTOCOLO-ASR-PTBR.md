# Protocolo experimental de comparação ASR PT-BR

> Desenho experimental para orientar uma rodada futura; não é um runbook executável enquanto faltar harness ASR. Nenhuma mídia foi aberta e nenhuma inferência foi executada. Não escolhe vencedor, não fecha tarefa ou gate.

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

Eles confirmam que `eval run` aceita `--set`, `--split dev|validation|test`, `--profile full|m0`, `--mode fast|deep`, `--require-real` e `--json`; `eval ablate` recebe set/library/out/split/profile e opera sobre índice existente. Nenhum é runner ASR pareado.

O workspace também contém o scorer experimental `scripts/score-asr-ptbr.py`, que lê pares de referência/hipótese e calcula WER, substituições, deleções e inserções sem incluir transcrições na saída. Interface confirmada no código:

```powershell
python -B docs/plano/progresso/2.0/execucao/scripts/score-asr-ptbr.py $pairsJsonl $scoresJson
```

Cada linha JSONL de entrada contém exatamente `clip_id`, `reference` e `hypothesis`; `clip_id` deve ser único. A saída nova contém IDs, contagens por clipe e agregadas, mas não os textos. Normalização: NFC, casefold e pontuação Unicode tratada como separador; acentos são preservados. Com zero palavras na referência, WER é `null` e inserções continuam contabilizadas. Manter entrada e saída em diretório protegido; usar IDs pseudônimos. O script não lê áudio, chama modelo, compara timestamps nem mede VAD, alucinação no silêncio, VRAM ou latência.

**Lacuna de inferência:** não há CLI/harness verificado que injete os três backends, controle a matriz de áudio e produza as demais métricas; `eval compare` também não está implementado na CLI consultada. Este documento especifica o desenho experimental, não passos executáveis para inferência. Quando houver runner, confirmar compatibilidade LFM3 antes do uso. Não executar `eval run` para simular ASR-only: ele grava/recria `.eval`/baseline e mistura medição com retrieval/ingestão.
