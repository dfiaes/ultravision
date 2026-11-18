# F6.20 — Avaliação proativa e feedback humano no inspetor

> Status: **planejado** (backlog F6). Desenho registrado em 2026-11-17.
> Depende de F3.12 (revisão de avaliação), F6.14 (harness de calibração), F6.12 (duplicatas) e do
> inspetor da F5. Não substitui a revisão do conjunto congelado; alimenta esse conjunto com
> evidência de uso real.
> O que vem depois do feedback (calibração → reranker → fine-tuning opcional) e o checklist de
> grill-me estão em [`duplicatas-video-finetuning-adulto.md`](duplicatas-video-finetuning-adulto.md).
> Nenhuma implementação começa sem esse grill-me.
>
> **Status 2026-11-18:** fases 1–4 implementadas — migração 0008 (`eval_feedback`), repositório,
> comandos Set/Delete/Load/Batch, seção no inspetor com um clique, detalhes opcionais e desfazer,
> lote na grade com selo ✓/filtro “Não avaliados” e `eval feedback stats/export` com merge em
> `labels.jsonl` (`source: human`; frozen recusado). Fases 5–6 (expansão/re-rank opt-in e docs de
> privacidade) pendentes.

## 1. Problema

Hoje a avaliação é um fluxo separado: `uv-cli eval build` cria pares consulta × mídia a partir de
caption/tag, o app abre esses pares em “Revisão de avaliação” e o humano dá notas 0–3. Isso funciona
para o conjunto inicial, mas tem três limites:

1. **Cobertura de rótulos baixa.** O `labels.jsonl` só contém os pares sugeridos pela IA. Uma mídia
   que aparece no top 10 da busca mas não estava no draft fica sem rótulo e é contada como
   irrelevante. Na primeira calibração real (2026-11-17), o split dev tinha 757 rótulos para 200
   mídias × 40 consultas positivas; o Recall@10 ficou em 3,47% e o top 10 foi dominado por vídeos
   que não estavam nos pares rotulados. O número mede a lacuna de rótulos tanto quanto a busca.
2. **O feedback de uso não vira dado de avaliação.** Se uma busca retorna resultados ruins, o
   usuário não tem como marcar “isto não é o que eu quis” no inspetor nem registrar os termos que
   fariam sentido. O clique em resultado (`search_events`) registra interesse, não julgamento.
3. **A IA não aprende com a correção humana.** Tags e caption podem ser editadas no inspetor, mas a
   correção não é associada à consulta, ao contexto e ao resultado que a motivou. Sem esse vínculo,
   não há como medir nem melhorar a classificação futura.

## 2. Objetivo

Permitir que a avaliação aconteça **no fluxo normal de uso**:

- selecionar um ou vários resultados e marcar **irrelevante / relevante / nota 0–3** no inspetor;
- registrar **termos e contexto** que explicam o julgamento (ex.: “não é praia, é piscina”,
  “queria biquíni, não maiô”);
- exportar esses julgamentos como rótulos humanos para o conjunto de avaliação;
- usar os termos como expansão de consulta **opt-in**, medida no conjunto congelado.

O feedback é local, auditável e reversível. Nenhum modelo é treinado online nem alterado sem uma
rodada de avaliação.

## 2.1 Estratégia: bootstrap com IA + feedback em uso

A revisão manual em massa do conjunto congelado **não** é o formato principal. O conjunto inicial
pode ser construído com pré-rótulos de IA (marcados `ai_prelabel`) e uma amostra pequena revisada
por humano; a calibração real vem do feedback durante o uso.

Fluxo:

1. **Bootstrap:** `eval build` gera pré-rótulos; `eval freeze --accept-prelabels` e
   `eval calibrate --allow-prelabels` produzem uma linha de base **provisória**, marcada
   `prelabels`. Isso nunca é chamado de revisão humana.
2. **Feedback em uso (F6.20):** o usuário marca relevante/irrelevante com um clique no inspetor ou
   na grade; nota 0–3, termos e contexto são **opcionais**.
3. **Fila ativa:** o app/CLI mostra apenas itens não rotulados do top 10, casos de baixa confiança
   da IA e discordâncias entre IA e humano. Não pede para revisar centenas de pares.
4. **Consolidação:** `eval feedback export` grava `labels.jsonl` com `source: human`; o conjunto é
   refeito/congelado e a calibração roda de novo.
5. **Promoção:** só muda default com ganho em dev e confirmação em test.

O conjunto de 757 rótulos humanos de 2026-11-17 continua válido como linha de base; não é
necessário repetir aquele formato de revisão em massa.

## 3. Não objetivos (v1)

- Fine-tuning automático de SigLIP, Florence, tagger ou reranker a partir de cliques.
- Alterar o ranking em produção sem passar pelo `eval run`/`eval calibrate`.
- Enviar feedback para servidor/telemetria; tudo fica em `library.db`.
- Apagar mídia, mover arquivo ou substituir tags de IA silenciosamente.
- Usar o split `test` para escolher termos/pesos (só confirmação).

## 4. Desenho de UX

### 4.1 Inspetor

Nova seção **“Avaliação / Feedback”**, abaixo de “Por que apareceu”:

- ação principal: **Relevante** / **Irrelevante** com um clique (grava `grade >= 1` / `grade = 0`);
- nota `0`–`3` **opcional** para quem quiser graduar, com atalhos `Alt+0..3`;
- campo **“Termos que fariam sentido”** opcional (chips, um por linha ou separados por vírgula);
- campo **“Contexto”** opcional (texto curto: o que a consulta queria e por que o resultado falhou);
- indicador de proveniência: `humano`, consulta original, modo Fast/Deep e data;
- **Desfazer** no toast/atalho `Ctrl+Z` para o último feedback.

O feedback é por **(consulta normalizada, asset)**. Reavaliar o mesmo par atualiza o registro; o
histórico fica em uma tabela de eventos, não é sobrescrito sem rastro. A nota, os termos e o
contexto nunca são obrigatórios: o caminho de um clique deve bastar para o uso normal.

### 4.2 Lote

Na grade de resultados, com seleção múltipla:

- barra de ações: **“Marcar irrelevante”**, **“Marcar relevante”**, **“Adicionar termo/contexto”**;
- aplica a todos os selecionados, mostrando “N itens” e um toast com desfazer;
- limita o lote a um teto configurável (ex.: 500) para não travar a UI;
- a ação não muda nota/favorito do usuário; é um canal separado.

### 4.3 Cartões e busca

- selo discreto **“avaliado”** no card quando existe feedback humano para a consulta atual;
- filtro opcional “não avaliados” para sessões de anotação;
- o “por que apareceu” continua mostrando canal e score; o feedback não reescreve a explicação.

### 4.4 Fila de revisão ativa

A revisão não deve ser uma lista enorme de pares. A fila prioriza:

1. resultados do **top 10** que ainda não têm rótulo humano;
2. itens em que a IA ficou perto do limiar ou discordou do feedback anterior;
3. consultas com **poucos** rótulos humanos;
4. negativos difíceis (resultados que apareceram no top 10 e foram marcados irrelevantes).

Itens fáceis com pré-rótulo de IA confiável não entram na fila até o usuário pedir “revisar tudo”.
O objetivo é alguns minutos por sessão, não uma maratona de centenas de perguntas.

### 4.5 Como usar (passo a passo)

O feedback é sempre **por mídia + consulta atual**, nunca global:

1. Faça uma busca e selecione uma mídia na grade.
2. No inspetor, seção **“Avaliação desta mídia”**, clique em **Relevante** ou **Irrelevante**.
   O toast confirma o nome da mídia; o selo ✓ aparece antes do nome dela.
3. Para detalhar, abra **“Detalhes opcionais”**, escolha a nota 0–3 e preencha termos/contexto.
   O botão **“Salvar detalhes desta mídia”** só aparece quando há alteração.
4. **Remover avaliação** apaga o julgamento daquela mídia; **Desfazer** restaura a ação anterior.
5. Para várias mídias, selecione 2+ na grade e use **Relevante/Irrelevante** na barra de lote;
   **Desfazer avaliação** reverte o lote.
6. O filtro **“Não avaliados”** (barra superior) esconde o que já recebeu feedback nesta consulta.
7. Nada muda no ranking automaticamente. O feedback fica local no `library.db`.

Para exportar e calibrar:

```powershell
uv-cli eval feedback stats --library "$env:LOCALAPPDATA\UltraVision\libraries\default"

# a cópia do conjunto precisa ter queries.jsonl e NÃO pode estar congelada
Copy-Item "E:\avaliacao-uv" "E:\avaliacao-uv-copia" -Recurse
Remove-Item "E:\avaliacao-uv-copia\frozen.json"
uv-cli eval feedback export --library "$env:LOCALAPPDATA\UltraVision\libraries\default" --set "E:\avaliacao-uv-copia"
# use --new-queries para adicionar consultas feitas no app que ainda não existem no conjunto
uv-cli eval freeze --set "E:\avaliacao-uv-copia"
uv-cli eval calibrate --set "E:\avaliacao-uv-copia" --split dev --out "E:\avaliacao-uv-copia\calibracao.json"
```

O export grava `labels.jsonl` com `source: "human"`; rótulos humanos existentes vencem
pré-rótulos de IA. Conjunto congelado é recusado: copie, remova `frozen.json` da cópia e exporte
para ela. Consultas que não estão em `queries.jsonl` são contadas como “sem consulta” e ignoradas;
`--new-queries` as adiciona ao conjunto (split dev por padrão).

## 5. Modelo de dados

Migração nova (coordenar o número com F6.18; proposta `0008_eval_feedback.sql` se F6.18 ainda não
tiver ocupado):

```sql
CREATE TABLE eval_feedback (
    id              INTEGER PRIMARY KEY,
    query_norm      TEXT NOT NULL,       -- consulta normalizada (trim/fold)
    query_text      TEXT NOT NULL,       -- texto como o usuário digitou
    asset_id        INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    grade           INTEGER,             -- 0..3; NULL quando só termos/contexto
    verdict         TEXT NOT NULL,       -- 'irrelevant' | 'relevant' | 'graded'
    terms_json      TEXT,                -- ["biquíni", "piscina"] (opcional)
    context         TEXT,                -- explicação curta (opcional)
    search_mode     TEXT,                -- 'fast' | 'deep'
    model_ids_json  TEXT,                -- proveniência dos canais no momento
    source          TEXT NOT NULL DEFAULT 'human',
    created_at_ms   INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    UNIQUE(query_norm, asset_id)
);

CREATE INDEX idx_eval_feedback_asset ON eval_feedback(asset_id);
CREATE INDEX idx_eval_feedback_query ON eval_feedback(query_norm);
```

Regras:

- `source` sempre `human`; IA nunca escreve nesta tabela.
- `grade = 0` é julgamento explícito e **conta** no denominador do Recall; ausência de linha
  continua sendo “não julgado”, não “irrelevante”.
- exportar para `labels.jsonl` com `source: "human"` e merge “humano vence IA”; nunca rebaixar um
  rótulo humano para `ai_prelabel`.
- `terms_json`/`context` não entram no FTS automaticamente; são usados só por expansão opt-in.

## 6. CLI

```powershell
# estatísticas locais (quantos pares julgados por consulta/split)
uv-cli eval feedback stats --library "<library.db>"

# exporta o feedback para um conjunto de avaliação (labels.jsonl), sem tocar no frozen
uv-cli eval feedback export --library "<library.db>" --set "E:\avaliacao-uv" --split dev

# opcional: criar consultas novas a partir dos termos/contexto registrados
uv-cli eval feedback export --library "<library.db>" --set "E:\avaliacao-uv" --new-queries
```

`export`:

- recusa escrever em conjunto com `frozen.json` (o conjunto é somente leitura); trabalhe em cópia;
- valida consulta/asset contra o `manifest.json` do conjunto;
- escreve `labels.jsonl` de forma atômica (`tmp` + rename), preservando rótulos existentes;
- imprime um resumo: pares novos, atualizados, ignorados e consultas sem rótulo.

## 7. Uso na busca (fase posterior, opt-in)

1. **Expansão de consulta por termos humanos**: ao buscar “biquíni”, termos registrados para a mesma
   consulta normalizada (ex.: “praia”, “piscina”) entram como sinônimos com peso pequeno.
2. **Re-rank com evidência de feedback**: um resultado marcado “irrelevante” para a consulta pode
   ser rebaixado (nunca removido) quando a consulta for equivalente; um “relevante” sobe.
3. **Calibração**: medir no split `dev` e confirmar no `test`; sem ganho em nDCG/Recall, a expansão
   fica desligada por padrão.
4. **Classificação de mídia**: tags corrigidas manualmente no inspetor já são `source = manual`; o
   feedback deve linkar a tag/termo para que a correção não se perca na próxima reindexação.

## 8. Fases de implementação

| Fase | Entrega | Tamanho | Critério de saída |
|---|---|---:|---|
| 1 | Migração `eval_feedback`, repositório, comandos de serviço e testes de DB | S | gravar/ler/atualizar/undo por par; cascade ao apagar asset |
| 2 | Inspetor: seção de avaliação, nota, irrelevante/relevante, termos/contexto, desfazer | M | feedback persiste após reiniciar; atalhos não conflitam com a grade |
| 3 | Lote na grade de resultados + selo “avaliado” + filtro “não avaliados” | M | marcar N itens em uma ação, com undo e limite |
| 4 | `eval feedback export/stats` + merge em `labels.jsonl` | M | export reproduce rótulos humanos; frozen recusado; resumo correto |
| 5 | Expansão de consulta/re-rank opt-in usando termos e feedback | M | ganho medido no dev e confirmado no test; defaults intactos até lá |
| 6 | Documentação, telemetria local e política de privacidade | S | docs + testes; nenhum envio de rede |

Fase 1–4 destravam o valor principal (avaliação e cobertura de rótulos). Fase 5 só entra depois de
nova calibração real; Fase 6 pode acompanhar a implementação.

## 9. Critérios de aceite

- Marcar um resultado como irrelevante/relevante no inspetor grava feedback local e sobrevive a
  reinício.
- Marcar um lote de resultados aplica a mesma ação a todos, com desfazer.
- É possível registrar termos/contexto sem dar nota, e dar nota sem termos.
- `eval feedback export` grava `labels.jsonl` com `source = "human"` e nunca com `ai_prelabel`.
- O `eval freeze` continua recusando conjunto sem rótulos; o export não contorna o freeze.
- Nenhuma mudança de ranking acontece sem `eval run`/`eval calibrate` e registro em `metricas.md`.
- Apagar uma mídia remove o feedback dela (cascade), sem afetar o feedback de outras mídias.
- Nenhum dado sai da máquina; a política de privacidade documenta o armazenamento local.

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Feedback esparso ou enviesado | medir cobertura por consulta; priorizar “não avaliados” no fluxo de anotação |
| Sobreajuste ao usuário | split `test` intocado para confirmação; feedback de uso não entra no test sem revisão |
| Feedback contraditório | histórico de eventos + “último humano vence” + undo |
| Video frames dominando resultados | investigar limite por asset/frames na F6.14 antes de concluir calibração |
| Migração/concorrência | `DbWriterActor`, transação curta, testes de concorrência e cascade |
| Privacidade | local-only por padrão; export explícito; sem telemetria |

## 11. Motivação medida (2026-11-17)

Conjunto real `E:\avaliacao-uv`: 200 mídias (157 fotos, 43 vídeos), 52 consultas (50 positivas + 2
negativas), 757 rótulos humanos, `frozen.json` `1368a3f4…f875`.

| Split | Recall@10 | MRR | nDCG@10 | Observação |
|---|---:|---:|---:|---|
| dev (41 consultas) | 0,0347 | 0,0957 | 0,0353 | 757 rótulos; top 10 quase todo vídeo |
| test (11 consultas) | 0,0100 | 0,0333 | 0,0110 | confirmação; candidato `w.visual=0.6` |

Esses números **não** justificam mudar defaults: a cobertura de rótulos é baixa e o top 10 é
dominado por frames de vídeo não rotulados. O F6.20 é o caminho para fechar essa lacuna com
julgamentos reais de busca; depois disso a F6.14 pode ser reavaliada com um conjunto mais completo.
