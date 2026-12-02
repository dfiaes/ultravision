# Guia de julgamento humano temporal — UV2-110

> Preparação para coleta e adjudicação. Este documento não contém julgamentos nem exemplos de mídia do acervo. A aceitação humana permanece pendente até o piloto ser feito e revisado por pessoas.

## Objetivo e limites

Construir qrels que permitam avaliar se a busca encontra o arquivo certo e, em áudio/vídeo, o trecho temporal certo. Cobrir consultas naturais em PT-BR sobre fotos, ações, OCR, fala, sons comuns e pistas simultâneas. Julgamentos são humanos. Saídas de modelos, captions ou transcrições automáticas podem ajudar a localizar candidatos, mas nunca estabelecem relevância.

Preservar a transcrição literal em PT-BR: verbos e flexões, gíria, hesitações relevantes e palavrões. Não normalizar nem polir. Registrar somente o que a mídia permite ouvir ou ver; não inferir intenção, identidade ou contexto ausente. Conteúdo real, datasets e pesos permanecem privados e locais.

## Plano de coleta

### Início rápido: um vídeo

Este é um primeiro exercício para aprender a localizar evidência; não fecha o piloto nem cria rótulo automaticamente.

1. Com o responsável pelo acervo, escolha um vídeo de uma coleção nova e autorizada. Antes de abri-lo, confirme que está fora do split `test`, que não é duplicata/derivado de outra mídia e que seu grupo de origem está identificado. Não use o inventário atual como aprovação: ele não comprova essas condições.
2. Abra o vídeo no player local que você já usa. Mantenha o arquivo no dispositivo e não o envie ao chat. Anote para si um identificador neutro autorizado para a mídia; não cole caminho, nome privado ou conteúdo sensível.
3. Escreva uma consulta como você a faria para encontrar algo no vídeo, em PT-BR. Use uma necessidade real e específica que conheça; não a derive de resultado de busca, legenda ou sugestão automática. Não invente uma consulta só para preencher o formulário.
4. Reproduza e pause quando encontrar evidência que atende à consulta. Volte alguns segundos e avance aos poucos para estimar o menor intervalo contínuo que ainda mostra/contém a evidência e o contexto necessário. Anote o relógio exibido pelo player no início e no fim. Para fala, preserve as palavras ouvidas literalmente; para “enquanto”, confirme que as pistas coexistem.
5. Se o relógio não for claro ou só puder ser estimado com muita incerteza, marque “revisar” e deixe os tempos em branco. Não transforme dúvida, falta de acesso ou trecho não inspecionado em grau 0. O começo rápido não exige upload nem cópia da mídia.

Exemplo sintético, apenas para explicar a conversão: `01:23.450` significa 1 minuto e 23,450 segundos, isto é, `83,450 ms`. Se a evidência começar em `01:23.450` e terminar em `01:25.000`, anote `start_ms = 83450` e `end_ms = 85000`. O início é inclusivo e o fim exclusivo. Use o relógio desde o início da mídia, não o horário do dia; precisão aparente não substitui confirmação humana.

Para pedir ajuda para converter suas anotações, cole no chat somente texto não sensível e IDs neutros autorizados. Preencha o que souber; deixe em branco o que não foi decidido. O agente pode preparar JSONL depois que IDs e julgamento humano estiverem definidos, mas não deve completar campos de relevância por conta própria:

```text
Consulta literal (PT-BR):
ID da consulta já atribuído (se houver):
ID neutro da mídia já atribuído (sem caminho/nome privado):
Grau humano decidido (0–3; deixe em branco se não julgado):
Início no relógio da mídia (hh:mm:ss.mmm ou mm:ss.mmm):
Fim no relógio da mídia (hh:mm:ss.mmm ou mm:ss.mmm):
Instante central opcional, se confirmado (mesmo formato):
O que foi observado, em poucas palavras e sem detalhe sensível:
Estado: julgado / revisar / não inspecionado
```

Sem ID, grau humano ou tempo confirmado, a anotação permanece rascunho/revisão e não vira uma linha de `moments.jsonl`. Na conversão, `start_ms` e `end_ms` devem ser inteiros, com `0 <= start_ms < end_ms`; `anchor_ms`, se usado, fica dentro do intervalo. O formulário é para o chat, não para o corpus: não altere o original nem adicione este exemplo ou dados pessoais ao conjunto de avaliação.

### Do primeiro exercício ao piloto completo

O objetivo inicial é praticar com um vídeo local escolhido sob acesso controlado e aprender a formular uma consulta e localizar um trecho. O piloto completo continua sendo de 30–50 clipes, com cobertura de clipes curtos, gravações de 10–60 minutos e amostra acima de 1 hora, incluindo consultas variadas, validação de classes/grupos/splits e revisão humana de divergências e tempos. Um vídeo curto não comprova essa cobertura nem aprova o protocolo. Timestamps podem ser aproximados durante a anotação; quando não forem confirmáveis, devem ir para revisão, sem falsa precisão.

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
