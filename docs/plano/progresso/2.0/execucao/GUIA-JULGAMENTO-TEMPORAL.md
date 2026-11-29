# Guia de julgamento humano temporal — UV2-110

> Preparação para coleta e adjudicação. Este documento não contém julgamentos nem exemplos de mídia do acervo. A aceitação humana permanece pendente até o piloto ser feito e revisado por pessoas.

## Objetivo e limites

Construir qrels que permitam avaliar se a busca encontra o arquivo certo e, em áudio/vídeo, o trecho temporal certo. Cobrir consultas naturais em PT-BR sobre fotos, ações, OCR, fala, sons comuns e pistas simultâneas. Julgamentos são humanos. Saídas de modelos, captions ou transcrições automáticas podem ajudar a localizar candidatos, mas nunca estabelecem relevância.

Preservar a transcrição literal em PT-BR: verbos e flexões, gíria, hesitações relevantes e palavrões. Não normalizar nem polir. Registrar somente o que a mídia permite ouvir ou ver; não inferir intenção, identidade ou contexto ausente. Conteúdo real, datasets e pesos permanecem privados e locais.

## Plano de coleta

### Piloto de 30–50 clipes

1. Selecionar 30–50 clipes de forma estratificada: clipes curtos, mídias de 10–60 minutos e uma amostra de stress acima de 1 hora. Variar duração, qualidade e origem sem deixar uma única fonte dominar.
2. Distribuir casos entre fala, texto/OCR, ações visuais, eventos sonoros não verbais, simultaneidade, positivos difíceis, negativos de minuto errado e pistas distantes.
3. Coletar consultas formuladas naturalmente por pessoas que conheçam o acervo, antes de mostrar resultados do buscador. Guardar formulação literal, classe primária e secundárias quando aplicável. Paráfrases do mesmo pedido não viram consultas independentes.
4. Calibrar as instruções com conceitos neutros, revisar divergências e versionar a guideline antes da rodada principal. O piloto testa o protocolo e a cobertura; seus julgamentos não viram automaticamente gold.

### Expansão até 500 consultas

Ampliar até o alvo de 500 consultas naturais, preenchendo lacunas de classe e dificuldade com consultas genuínas, não inventadas para atingir uma cota. Registrar plano de amostragem antes de examinar métricas do sistema. Se uma classe estiver ausente, declarar a lacuna.

Criar desenvolvimento, validation e lockbox com grupos de origem disjuntos. Validation precisa ter grupos que não aparecem no desenvolvimento. O lockbox permanece lacrado e não é aberto para calibrar modelos, ranking, limiares ou consultas; responsável designado registra autorização, data e comando quando o gate permitir abertura.

## Classes mínimas

Atribuir uma classe primária. Evidências secundárias podem ser anotadas sem apagar a classe principal.

- Foto/cena: objeto, pessoa, lugar ou atributo visual diretamente observável.
- Ação: evento visual dinâmico e seu momento, como início, execução ou conclusão.
- OCR/texto visível: texto em imagem/vídeo; transcrever literalmente quando legível.
- Fala/transcrição: frase ou palavra audível; manter literal PT-BR, inclusive gíria e palavrões.
- Som comum não verbal: ruído, música, alarme ou ambiente; não converter em fala.
- Simultaneidade: duas ou mais pistas precisam coexistir no mesmo intervalo, por exemplo fala junto com ação.
- Negativa difícil: ausência, negação, minuto errado ou pistas presentes em momentos distantes.

Incerteza, mídia inacessível, áudio inaudível, texto ilegível ou falta de inspeção são unjudged/needs review, nunca grau zero.

## Julgar arquivo e trecho separadamente

### Por arquivo

Para cada consulta e arquivo inspecionado, julgar se o arquivo contém evidência que responde ao pedido. Preservar compatibilidade com o mecanismo de labels já existente. Esta tarefa não edita, migra, reescreve nem preenche labels.jsonl.

### Por trecho

Para cada evidência localizada em mídia temporal, registrar uma linha opcional em moments.jsonl. Um arquivo pode ter nenhum, um ou vários intervalos relevantes. Arquivo relevante não torna todos os minutos relevantes.

Registrar trecho negativo de grau zero somente quando aquele trecho/candidato foi realmente inspecionado e não satisfaz a consulta, como um evento parecido no minuto errado. Se não houver trecho positivo, não inventar intervalo: manter o julgamento negativo por arquivo no fluxo existente. Ausência de linha temporal pode significar unjudged, não automaticamente irrelevância.

## Grau de relevância: 0 a 3

| Grau | Definição |
|---:|---|
| 0 — não relevante | Trecho inspecionado não satisfaz a consulta; inclui minuto errado, coincidência superficial ou pista isolada quando a consulta exige simultaneidade. |
| 1 — fraco/parcial | Evidência relacionada, mas insuficiente ou incompleta. Para “enquanto”, uma pista isolada recebe no máximo 1 e não responde à consulta completa. |
| 2 — relevante | Evidência clara que satisfaz a maior parte do pedido, com imprecisão menor. Para simultaneidade, ambas as pistas precisam se sobrepor. |
| 3 — resposta forte | Evidência direta e específica no momento correto. Para simultaneidade, todas as pistas pedidas se sobrepõem no mesmo intervalo. |

O grau avalia a evidência do arquivo/trecho perante a consulta, não a qualidade do modelo. Não usar zero para dúvida ou falha de acesso. Não tirar média automática de anotações divergentes.

## Localização em milissegundos

Usar relógio da mídia original, desde o início do asset, com timestamps inteiros em milissegundos. Marcar o menor intervalo contínuo que contenha a evidência e o contexto necessário.

- start_ms é inclusivo; end_ms é exclusivo.
- Exigir 0 <= start_ms < end_ms.
- anchor_ms é opcional; quando informado, deve estar em [start_ms, end_ms).
- Para fala, incluir a expressão necessária; para som, o evento audível; para ação, o período em que é observável.
- Para simultaneidade, marcar a interseção em que todas as pistas requeridas coexistem. Sem interseção, não dar grau 2/3 à consulta simultânea; pistas isoladas são parciais.
- Se relógio ou instante não puder ser confirmado, enviar à revisão em vez de estimar com falsa precisão.

Formato planejado de uma linha JSON por evidência/intervalo:
> Exemplo inventado, neutro e não pertencente ao acervo: {"query_id":"EXEMPLO-NAO-DADOS-Q1","media":"EXEMPLO-NAO-DADOS-M1","grade":3,"start_ms":12500,"end_ms":17800,"anchor_ms":14300,"source":"EXEMPLO-NAO-DADOS","annotator":"EXEMPLO-NAO-DADOS","reviewed_by":"EXEMPLO-NAO-DADOS","adjudicated_by":"EXEMPLO-NAO-DADOS","guideline":"EXEMPLO-NAO-DADOS-v1"}

Campos obrigatórios: query_id, media, grade, start_ms e end_ms. anchor_ms e proveniência source, annotator, reviewed_by, adjudicated_by e guideline são opcionais no formato de ingestão; registrar a proveniência disponível na coleta controlada para auditoria. O exemplo acima é só forma de campos, não julgamento. labels.jsonl permanece inalterado.

## Simultaneidade e negativos difíceis

- “Enquanto” exige sobreposição temporal, não mera presença no mesmo arquivo.
- Quando há duas pistas, anotar cada ocorrência e a interseção. Só a interseção sustenta grau 2/3 para a consulta completa; uma pista única é parcial.
- Minuto errado: localizar o candidato realmente inspecionado e dar grau 0 a esse trecho; se a evidência correta existir em outro minuto, registrar seu próprio intervalo.
- Pistas distantes não podem ser unidas em um intervalo artificial.
- Distinguir negação explícita, ausência, termo parecido e evento semelhante. “Não encontrado” não prova “não existe” sem inspeção suficiente.

## Agrupamento, splits e vazamento

A unidade de split é grupo de origem, não linha. Atribuir group_id estável e manter juntos:

- mesmo vídeo/asset e segmentos, crops, keyframes, transcrições ou extrações;
- mesmo falante quando voz ou frase pode vazar resposta;
- duplicatas, recodificações, cortes derivados e cópias do mesmo evento;
- paráfrases ou consultas derivadas do mesmo pedido/evidência;
- origem/sessão de coleta cujo compartilhamento permita vazamento.

Registrar as regras e contagens agregadas, verificar vazamento de texto e grupo antes de congelar. Se o grupo for ambíguo, mantê-lo unido ou excluí-lo do lockbox até revisão. Lockbox não participa de desenvolvimento nem calibração.

## Revisão e adjudicação

1. Anotadores recebem consulta literal, mídia e instrução de classe; não veem ranking, score ou rótulo alheio antes de decidir.
2. Definir previamente amostra de dupla anotação e método para concordância ordinal e temporal. Não selecionar só casos fáceis depois de ver resultados.
3. Registrar justificativa concisa baseada em evidência observável. Evitar copiar conteúdo sensível para fora do sistema autorizado.
4. Revisor inspeciona divergências de classe/grau, limites temporais e simultaneidade. Se persistir desacordo, adjudicador autorizado decide e registra regra aplicada e proveniência.
5. Após o piloto, revisar e versionar a guideline; reanotar casos afetados de modo consistente e preservar trilha das decisões iniciais.
6. Caso ambíguo, inacessível ou com relógio incerto permanece unjudged/bloqueado para o split, sem ser convertido em zero.

## Privacidade

Não inserir paths, nomes, consultas reais, excertos de transcript ou resultados derivados em este guia, commits, issues ou logs compartilhados. Usar somente IDs conceituais e exemplos neutros marcados como inventados. Não copiar/modificar acervo, abrir lockbox, executar inferência ou usar GPU nesta preparação.

## Critério de conclusão da preparação

Este guia prepara o protocolo, mas não fecha UV2-110. O aceite permanece pendente até pessoas autorizadas executarem o piloto, calibrarem e versionarem a guideline, documentarem revisão/concordância/adjudicação, criarem splits agrupados e aprovarem a revisão de privacidade. Relatar apenas totais agregados; não inventar rótulos.
