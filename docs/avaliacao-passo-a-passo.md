# Avaliação passo a passo — UltraVision

> Guia prático para construir, revisar, congelar e medir o conjunto de avaliação da F3.1.
> O conjunto é usado para comparar busca Fast/Deep, pesos RRF, modelos e mudanças de indexação.
>
> **Estado real em 2026-11-17:** `E:\avaliacao-uv` foi construído, revisado e congelado
> (`1368a3f4…f875`): 200 mídias, 52 consultas, 757 rótulos humanos. A primeira calibração
> dev/test está em [`plano/progresso/metricas.md`](plano/progresso/metricas.md). Os números ainda
> são limitados pela cobertura de rótulos e pela dominância de frames de vídeo; não promova
> defaults antes de F6.20/F6.22.
>
> **Formato futuro:** este guia descreve o conjunto inicial (revisão em massa). A partir de F6.20,
> a avaliação principal é o feedback em uso (um clique), com fila ativa; não é necessário repetir
> a revisão de 757 pares. Pré-rótulos de IA são bootstrap provisório, não revisão humana.

## 0. Pré-requisitos

- Biblioteca indexada e estável. Espere terminar **tag, OCR, caption e ASR**; consultas
  derivadas de texto incompleto tornam o conjunto enviesado.
- `uv-cli` da mesma versão do app. Use o instalado:
  ```powershell
  & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" --help
  ```
  Ou, durante o desenvolvimento:
  ```powershell
  & "E:\projetos\ultavision-max\target\release\uv-cli.exe" --help
  ```
- **Confirme que o binário tem `calibrate`** (builds antigas não têm):
  ```powershell
  cargo build --release -p uv-cli
  cargo build --release -p uv-app
  & "E:\projetos\ultavision-max\target\release\uv-cli.exe" eval --help
  ```
  A saída precisa listar `build`, `freeze`, `run` **e** `calibrate`. Se faltar `calibrate`, o
  binário é antigo: rode o `cargo build` acima e use o caminho de `target\release` nos comandos.
- Espaço em disco para `media/` (o build copia as mídias reais, não gera dados sintéticos).

## 1. Construir o conjunto

```powershell
& "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval build `
  --library "$env:LOCALAPPDATA\UltraVision\libraries\default" `
  --root "E:\download\pt1" `
  --out "E:\avaliacao-uv" `
  --count 200 --queries 50 --force
```

- `--library`: pasta da biblioteca ou o `library.db`.
- `--root`: a pasta que foi indexada. Sem ele, o DB pode só ter o volume `root:...`.
- `--count`: mídias amostradas (padrão 200).
- `--queries`: sugestões de consulta derivadas de caption/tag reais (padrão 50).
- `--force`: recria a pasta de saída.

Saída esperada:

```
E:\avaliacao-uv\
  manifest.json
  queries.draft.jsonl   (ou queries.jsonl)
  labels.draft.jsonl    (ou labels.jsonl)
  media\
```

## 2. Abrir no app

1. Abra o UltraVision.
2. Menu lateral: **Avaliação → Revisão de avaliação**.
3. Informe `E:\avaliacao-uv` (ou use **Escolher...**).
4. Clique **Abrir**.

Se o conjunto ainda não tiver labels/pré-rótulos, o app avisa que não há itens para revisar.
Nesse caso, confira se `queries.draft.jsonl`/`labels.draft.jsonl` existem e se o `eval build`
selecionou mídia real.

## 3. Revisar

Para cada par **consulta × mídia**, dê uma nota:

| Nota | Significado |
|---:|---|
| 0 | irrelevante |
| 1 | pouco relevante |
| 2 | relevante |
| 3 | muito relevante |

Atalhos:

- `0`–`3`: define a nota.
- `Enter`: aceita o pré-rótulo de IA (quando existir).
- `Espaço` ou `→`: próximo item.
- `←`: item anterior.
- `Ctrl+S`: salva `labels.jsonl`.

Dicas:

- Salve com `Ctrl+S` a cada bloco de revisão; o app mantém o progresso em memória, mas o arquivo
  é a fonte de verdade.
- Seja consistente: “relevante” significa que a mídia responde à consulta, não que é bonita.
- Consultas negativas (`negative: true`) devem ter nota alta quando a mídia **não** corresponde.
- Não invente notas para “fechar” o conjunto; itens sem certeza podem ficar para uma segunda passada.

### 3.1 O que conta como revisão humana

O `eval build` grava duas coisas diferentes:

- `labels.draft.jsonl`: sugestões da IA, todas com `source: "ai_prelabel"`. **Não** são revisão.
- `labels.jsonl`: começa vazio. Só o app escreve aqui, e o item que você nota (`0`–`3`) ou aceita
  com `Enter` é gravado com `source: "human"`.

Por isso `eval calibrate` recusa um conjunto cujo `labels.jsonl` ainda contenha `ai_prelabel`: ele
não trata sugestão de IA como se fosse humana. A saída do erro diz exatamente isso — é o
comportamento correto, não um bug.

Antes de congelar, confira no PowerShell:

```powershell
# 1. O labels.jsonl tem itens? (precisa ser > 0)
(Get-Content "E:\avaliacao-uv\labels.jsonl" | Measure-Object -Line).Lines

# 2. Ainda há algum pré-rótulo de IA? (precisa ser 0)
(Select-String -Path "E:\avaliacao-uv\labels.jsonl" -Pattern 'ai_prelabel' -SimpleMatch).Count
```

Se o item 2 for maior que zero, volte ao app e revise/aceite esses pares; o `Ctrl+S` regrava
`labels.jsonl` com `source: "human"` para tudo que foi tocado.

**Ação humana obrigatória:** nesta etapa nenhum comando ou IA pode substituir você. O `eval` não
sabe se a mídia responde à consulta; ele só sabe ler as notas que você salvou.

### 3.2 Promover a lista de consultas

O `eval build` grava as sugestões em `queries.draft.jsonl`; o `eval freeze` exige
`queries.jsonl` (lista aprovada). O app usa o draft enquanto o aprovado não existe, mas **não**
cria o `queries.jsonl` por você. Depois de conferir as consultas no seletor da revisão, promova:

```powershell
# O parser de consultas ignora os campos extras do draft (source/relevance).
Copy-Item "E:\avaliacao-uv\queries.draft.jsonl" "E:\avaliacao-uv\queries.jsonl"
```

Se você remover ou reescrever uma consulta, remova também os rótulos dela em `labels.jsonl` antes
de congelar. O `freeze` recusa rótulos que apontem para consultas fora da lista aprovada.

## 4. Congelar

Depois de revisar (ou antes de comparar versões):

```powershell
& "E:\projetos\ultavision-max\target\release\uv-cli.exe" eval freeze --set "E:\avaliacao-uv"
```

Antes de gravar, o `freeze` valida que toda consulta positiva tem pelo menos uma mídia com nota
`>= 1`. Se ele reclamar de consultas sem mídia relevante, volte ao app e nota/aceite ao menos um
item relevante de cada consulta listada — não preencha “no escuro” só para passar.

O `frozen.json` grava o hash de `media/**` e dos labels. A partir daí o app recusa notas
(`Ctrl+S` e botões ficam desabilitados). Para revisar de novo, edite uma cópia do conjunto ou
use `--force` conscientemente.

Confira o congelamento:

```powershell
Test-Path "E:\avaliacao-uv\frozen.json"   # precisa ser True
Get-Content "E:\avaliacao-uv\frozen.json" | Select-String 'set_sha256|label_count|media_count'
```

## 5. Rodar a linha de base

```powershell
& "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval run `
  --set "E:\avaliacao-uv" --split test --mode fast

& "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval run `
  --set "E:\avaliacao-uv" --split test --mode deep
```

Métricas:

- **Recall@10**: fração das consultas com pelo menos um item relevante no top 10.
- **MRR**: posição do primeiro item relevante.
- **nDCG@10**: qualidade da ordem, usando as notas 0–3.

Compare sempre o mesmo conjunto/split. Mudou o conjunto? Refaça a linha de base.

## 5.1 Calibrar RRF, MMR e diversidade

O harness `eval calibrate` varre pesos de canais e limiares de diversidade no conjunto
**congelado**. Ele exige `frozen.json` e `labels.jsonl` com rótulos humanos:

```powershell
& "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval calibrate `
  --set "E:\avaliacao-uv" --split dev --out "E:\avaliacao-uv\calibracao-dev.json"
```

- Use `--split dev` para escolher os candidatos e confirme o vencedor em `--split test`.
- O relatório JSON e a tabela `.md` mostram nDCG@10, MRR e Recall@10 por candidato.
- Se o conjunto só tiver `labels.draft.jsonl` (pré-rótulos de IA), o comando **recusa**. O flag
  `--allow-prelabels` gera um relatório marcado `prelabels`, que não é revisão humana e não
  serve para declarar calibração real.
- Ajuste os defaults de `RrfConfig`/`SearchDiversityConfig` somente depois de confirmar o
  vencedor no split de teste; registre os números em `metricas.md`.

## 6. Usar o resultado para melhorar a busca

1. Rode Fast e Deep; se Deep for claramente melhor em consultas contextuais, use-o como padrão
   para consultas longas.
2. Ajuste um parâmetro por vez (peso visual, FTS, caption, OCR, speech, face; boosts de cena/tempo).
3. Rode de novo e compare; não confie em “parece melhor”.
4. Só promova uma mudança se ela melhora o conjunto **e** não piora os casos negativos.
5. Registre o resultado em `docs/plano/progresso/metricas.md` ou no relatório da tarefa.

## 7. Erros comuns

- **“Nenhum conjunto aberto”**: caminho errado ou `manifest.json` ausente.
- **“O conjunto não tem pré-rótulos”**: `eval build` não gerou labels draft; confira se havia
  captions/tags na biblioteca.
- **“Conjunto congelado”**: você rodou `eval freeze`; edite uma cópia para revisar.
- **Resultados iguais para tudo**: a biblioteca ainda não tem caption/tag/OCR; espere a indexação
  pesada ou use o modo Deep.
- **Não use `--accept-prelabels` e chame de revisão humana**: ele promove pré-rótulos de IA e serve
  apenas para destravar um teste consciente.
