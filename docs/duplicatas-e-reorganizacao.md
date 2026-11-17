# Duplicatas, reorganização física e qualidade de busca

> Documento de estudo/design. Não implementa nada por si só; as decisões pendentes estão no
> “Grill-me” no fim. Referências de código: `uv-ingest/src/orchestrator.rs` (scan/dup),
> `uv-ingest/src/organize.rs` (`find_duplicates`), `uv-app/src/ui/mod.rs` (Duplicatas & Limpeza),
> `uv-db` (assets/derivatives/vectors/faces).

## 1. O que o sistema faz hoje com duplicatas

### 1.1 Mesmo caminho, conteúdo igual (reindexação)

O scan compara `size_bytes`, `mtime_ns`, `quick_hash` e `content_hash` com o registro do caminho.
Se o conteúdo não mudou, o asset é marcado como `skipped_unchanged` e **nenhum job** é enfileirado.
Ou seja, reindexar o mesmo arquivo no mesmo lugar não refaz o trabalho pesado.

### 1.2 Arquivo movido/renomeado dentro do mesmo volume

Na “Pass B”, um caminho novo com `content_hash` igual a um asset existente **cujo caminho antigo
não foi visto** é tratado como move/rename: o registro é atualizado (`volume_id`, `rel_path`,
`file_name`), o `asset_id` é preservado e não há reindexação. Derivadas, vetores, OCR, fala e
rostos continuam válidos.

### 1.3 Cópia real (dois arquivos iguais em pastas diferentes)

Se o caminho antigo **continua existindo**, ele não entra no match de move/rename. A cópia vira um
**novo asset** e passa por toda a indexação (probe, thumb, embed visual, legenda, tags, OCR, rostos,
ASR...). O `find_duplicates` só **detecta** o grupo depois; ele não reaproveita artefatos.

**Resposta curta:** o sistema evita retrabalho em reindexação e em move/rename, mas **não** evita
o custo de indexação de uma cópia nova. Isso é o F6.12 proposto abaixo.

## 2. F6.12 - Reaproveitar artefatos de duplicata exata

> Implementado para **fotos e vídeos**: migração 0007 (`asset_duplicates`), `AssetDuplicateRepo`,
> resolução de artefatos no load e cópia do vetor visual (fotos)/tags/caption no scan, sem jobs de
> modelo. A cópia de vídeo reaproveita frames, cenas, OCR e transcrição do canônico; a busca vetorial
> continua devolvendo a canônica (não uma segunda linha idêntica). Promoção automática se o canônico
> for removido fica pendente.

Objetivo: incluir a cópia na biblioteca (o usuário pode querer as duas pastas) sem rodar modelos.

### Desenho recomendado

1. No scan, calcular `content_hash` **antes** de criar o asset (já acontece na Pass B).
2. Procurar um asset `Ready` com o mesmo hash e artefatos completos.
3. Criar o novo asset com `status = Ready` e uma coluna nova `duplicate_of = <asset_id>` (migração
   0007), ou copiar as linhas de artefato para o novo `asset_id`.
4. Preferir `duplicate_of` (leitura) a copiar linhas (escrita):
   - busca e grade resolvem `duplicate_of` para o asset canônico quando precisam de vetor/legenda;
   - o card mostra o caminho da cópia e um selo “Duplicata de ...”;
   - remover a cópia não apaga o canônico;
   - se o canônico for apagado/missing, promover a cópia a canônico e copiar os artefatos.
5. Exceções: arquivos com conteúdo igual mas metadados diferentes (EXIF, sidecar XMP) precisam de
   decisão; o padrão é tratar como duplicata e manter os metadados do arquivo físico.
6. Nunca apagar a cópia automaticamente. “Duplicatas & Limpeza” oferece “mover para quarentena”,
   “manter melhor” e “ignorar grupo”.

### Critério de aceite

- Indexar duas cópias: a segunda não executa caption/tag/OCR/faces/ASR/embeddings; o tempo da
  segunda cópia é próximo do custo de hash + insert.
- Busca e inspetor da cópia funcionam com os dados do canônico.
- Se o canônico sumir, a cópia continua pesquisável.

## 3. F6.13 - Reorganização física com preservação de índice

> Fases A-C implementadas. Fase A: planner puro em `uv-ingest/src/move_plan.rs` (template,
> sanitização, colisão e orçamento de caminho). Fase B: executor/journal/undo em
> `uv-ingest/src/move_executor.rs` (rename same-volume, copy+fsync+hash+delete cross-volume,
> atualização transacional de `volume_id`/`rel_path`/`file_name` + FTS, journal JSONL e undo de
> 7 dias). Fase C: painel "Organizar..." e quarentena `_Duplicatas/<grupo>/` em `uv-app`, selo
> "Duplicata" e filtro na grade, exclusão com guarda da canônica. Rede/OneDrive e identidade de
> volume por UUID continuam na fase D.
>
> Limitações conhecidas: `person_group` e `place` não têm dados no catálogo atual e são pulados;
> o modo copiar não cria uma linha nova de asset (é um caminho de teste/exportação, sem
> reindexação); eventos do watcher ocorridos durante o move são descartados (os caminhos do plano
> são atualizados direto no DB); um crash entre a cópia e a atualização do DB pode deixar um
> `.uv-move-*.tmp` órfão, que nunca é apagado pela undo porque não há entrada `done`.

### 3.1 Princípios

- **Nunca** reindexar por causa de um move. O `asset_id` é a identidade; caminho é localização.
- Toda movimentação é **planejada** (dry-run), **verificada** e **desfazível**.
- O destino precisa estar dentro de uma raiz registrada; se não estiver, a raiz é anexada antes.
- O watcher é pausado/ignorado para os caminhos do plano (evita reindexação em cascata).
- O cache de miniaturas é content-addressed: mover o original não invalida o cache.
- Derivadas (`thumb`, `poster`, `waveform`) e vetores não guardam caminho absoluto; continuam
  válidos. O que muda é `assets.volume_id`, `assets.rel_path`, `assets.file_name` e o FTS.

### 3.2 Arquitetura

```
UI (Duplicatas & Limpeza / Nova organização)
  -> MovePlanner (puro, testável)
       entradas: assets selecionados, critério, template, raiz destino, colisões
       saída: MovePlan { moves: [{asset_id, from, to, expected_hash, action}], warnings }
  -> MoveExecutor (worker)
       same-volume: rename atômico
       cross-volume: copy -> fsync -> hash verify -> rename temp -> delete source
       DB: transação única por arquivo (ou lote) atualizando localização
  -> WatcherGate (pausa + suppress path/hash)
  -> MoveJournal (JSONL no diretório da biblioteca, com move_id e hashes)
  -> Reload da página/contagens, sem reindexar
```

### 3.3 Critérios de agrupamento

- **Pessoa**: pasta por pessoa dominante (maior rosto/qualidade) ou por todas as pessoas.
- **Grupo de pessoas**: cluster manual (ex.: “Família”, “Trabalho”).
- **Termo pesquisado**: resultado de uma busca salva; mover para `Buscas/<termo>/`.
- **Semelhantes**: grupo de duplicatas/quase-duplicatas; manter o melhor e mover o resto.
- **Data / câmera / local / tipo**: `2026/03`, `iPhone15`, `Praia`, `Vídeos`.
- Template configurável, ex.: `{pessoa}/{ano}/{tipo}`; sanitizar `<>:"/\|?*`, nomes reservados,
  espaços e Unicode; colisão recebe sufixo ` (2)`.
- “Não mover” para assets sem evidência (sem rosto, sem data) em vez de criar `Sem pessoa`.

### 3.4 Segurança

- Dry-run obrigatório com contagem, tamanho e espaço livre no destino.
- Detectar volume offline, permissão negada, arquivo aberto, caminho > 260 caracteres, junction/
  symlink e arquivo somente leitura.
- Cross-volume: verificar hash do destino antes de apagar a origem; nunca `delete` antes do
  `rename`/verify.
- Journal com `move_id`, origem, destino, hash, timestamp e status; “Desfazer” move de volta.
- Nunca mover arquivos fora das raízes registradas sem confirmação explícita.
- Modo “copiar em vez de mover” para quem quer testar.

### 3.5 Ejetar/religar volumes

- Hoje ejetar mantém os dados; ao religar, o volume é reconhecido pelo id `root:<path>`.
- Proposta: identidade estável por **UUID/serial do volume** (não letra de drive), com fallback
  para caminho. Se a letra mudar, o app reencontra os assets por UUID + `rel_path`.
- Movimentos entre volumes atualizam `volume_id`; o asset continua o mesmo.
- Se o destino for um volume novo, anexar a raiz antes de executar o plano.

### 3.6 Fases de entrega

- **A**: planner + dry-run + move same-volume + DB location + journal + watcher gate + undo.
- **B**: cross-volume copy/verify/delete + espaço livre + retomada após crash.
- **C**: templates por pessoa/grupo/termo/semelhantes + quarentena de duplicatas.
- **D**: identidade de volume por UUID + mover entre volumes + testes de ejeta/religa.

## 4. Qualidade de busca — por que parece repetitiva

1. **Faltava evidência textual**: enquanto caption/tag/OCR estavam na fila (ASR rodava antes), a
   busca dependia quase só do vetor visual. Fotos parecidas retornam os mesmos vizinhos.
2. **Consulta longa em um único vetor**: “mulher de vermelho na praia ao pôr do sol” vira um vetor
   médio; o modelo visual não faz composição de atributos como um cross-encoder.
3. **Favoritos**: o RRF aplicava `favorite_boost = 0.008`, ~20% de um score típico, o suficiente
   para favoritos não relacionados subirem. Correção F5.23: favorito/estrelas viram desempate
   (0.0001/0.00002).
4. **Diversidade**: muitos resultados são quase-duplicatas (mesma modelo/pose). Sem MMR/dedup por
   pHash, a primeira página parece igual para qualquer termo.
5. **Modo Fast**: o `Deep (Rerank)` é o que compara texto com texto; para consultas contextuais,
   use Deep.

### Melhorias propostas (F5.23/F6)

- Query planning: separar sujeito, atributo, lugar e ação; rodar canais por termo e fundir.
- Reranker textual só em candidatos com legenda/OCR/tag; hoje já é assim, mas falta calibração.
- MMR/diversidade por pHash + pessoa + cena para não repetir o mesmo ensaio.
- Pesos RRF calibráveis pelo conjunto congelado (F3.1); não chutar 1.15/1.1.
- Caption em PT-BR? Hoje o Florence-2 produz EN; o `caption_pt` só existe com tradutor. Tags PT-BR
  ajudam; considerar um tradutor local pequeno ou manter EN + normalização.
- Feedback: cliques/“não é isso” já existem em `search_events`; usar para personalizar sem
  sacrificar relevância (aprendizado só em re-rank, com limite).
- Avaliação: usar `uv-cli eval build/freeze/run` e a “Revisão de avaliação” para medir Recall@10,
  MRR e nDCG@10 antes/depois de cada mudança.

### 4.1 F6.14 — diversidade e calibração (medição real concluída; defaults mantidos)

O código do F6.14 já existe e a medição real foi concluída em 2026-11-17 no conjunto
`E:\avaliacao-uv` congelado e revisado (200 mídias, 52 consultas, 757 rótulos humanos). O que está
implementado:

- **Diversidade depois do RRF**: `SearchDiversityConfig` (`uv-index`) roda depois da fusão e antes
  de fechar a lista de `Moment`s. Duas mídias diferentes com `assets.phash` a uma distância de
  Hamming `<= 4` são quase-duplicatas; a primeira fica e as demais vão para o **fim** da lista (nunca
  são descartadas). Se sobrarem poucos resultados distintos, as quase-duplicatas preenchem as vagas
  na ordem original. Mídia sem `phash` não é comparada nem colapsada.
- **MMR simples e determinístico**: `mmr_lambda = 0.9` por padrão; a similaridade vem só do `phash`
  (`1 - distância / 64`) e empates mantêm a ordem de relevância. Não usa favoritos/estrelas: eles
  continuam apenas como desempate (`favorite_boost = 0.0001`).
- **Harness de calibração**: `uv-cli eval calibrate --set <DIR> --out <FILE>` varre, um canal por
  vez, `visual/text/fts/caption/ocr/speech/face` e limiares de diversidade (`--diversity-phash`,
  `--mmr-lambdas`), calcula Recall@10, MRR e nDCG@10 com o mesmo `score_graded_ranking` do
  `eval run` e grava JSON + tabela Markdown. A ordem do relatório é determinística; o “melhor” é
  escolhido por nDCG@10, depois MRR, depois Recall@10.
- **Honestidade dos rótulos**: o comando exige `frozen.json` e `labels.jsonl` com rótulos. Se
  houver `source = "ai_prelabel"`, ele recusa a execução a menos que `--allow-prelabels` seja
  passado; nesse caso o relatório sai com `label_source: "prelabels"` e `human_reviewed: false`.
  Ele **não** promove `labels.draft.jsonl` sozinho nem chama pré-rótulo de revisão humana.
- **Primeira medição real**: dev (41 consultas) baseline Recall@10 `0,0347`, MRR `0,0957`, nDCG@10
  `0,0353`; melhor candidato `w.visual=0.6` com `0,0372 / 0,0990 / 0,0374`. Test (11 consultas)
  confirmou o mesmo candidato (`0,0300 / 0,0583 / 0,0249`).
- **Decisão**: a medição foi concluída; os números não justificam mudar defaults. A cobertura de rótulos cobre só
  os pares sugeridos pelo `eval build` (mídias não rotuladas contam como irrelevantes) e o top 10 é
  dominado por frames de vídeo sem deduplicação por asset. O F6.20
  ([`avaliacao-proativa-e-feedback.md`](avaliacao-proativa-e-feedback.md)) fecha a lacuna de rótulos
  com julgamentos reais de busca; o F6.22
  ([`duplicatas-video-finetuning-adulto.md`](duplicatas-video-finetuning-adulto.md)) trata a
  duplicata de vídeo na busca/avaliação. Eles são melhorias futuras, não bloqueiam o instalador.
  Até uma nova calibração, `pHash <= 4`, `MMR λ 0.9` e `visual=1.0` continuam priors, não valores calibrados.

## 5. Performance de indexação — onde atacar

- **Fila**: tag antes de caption (tag usa o embedding visual já pronto; caption é autoregressivo e
  lento). Ordem atual: faces → tag → OCR → caption → ASR.
- **Batch**: F4.12 já loteia o encoder visual; OCR/Florence têm batch fixo e caem para 1.
- **Duplicatas**: F6.12 evita repetir tudo em cópias.
- **Vídeo**: uma passada de FFmpeg (F4.3) e keyframes deduplicados; não reprocessar frames iguais.
- **Modelos**: um modelo pesado por vez (F4.10), mas a fila por etapa evita recarregar; medir
  `load_ms` e VRAM.
- **Cache**: miniaturas e keyframes content-addressed; nunca regerar se o hash não mudou.
- **Medição**: F4.9 ainda aberta; rodar `uv-cli bench ingest` com 1.000 fotos e separar
  probe/thumb/embed/tag/caption/OCR/faces/ASR. Sem isso, “2×” é chute.

## 6. Grill-me (decisões que preciso de você)

1. **Duplicata exata**: você quer as duas cópias na biblioteca (com selo “duplicata”) ou uma única
   entrada canônica? O padrão proposto é manter as duas e reaproveitar artefatos.
2. **Reorganização**: mover é o padrão ou copiar? Quer um “dry-run” obrigatório?
3. **Escopo do move**: só dentro do mesmo volume/raiz ou também entre HDs/unidades?
4. **Destino**: sempre dentro de uma raiz registrada? Se a pasta não existir, o app pode criá-la e
   anexá-la automaticamente?
5. **Critério principal**: pessoa, grupo de pessoas, termo pesquisado, semelhantes, data, câmera,
   local ou uma combinação? Qual template de pasta você quer (ex.: `Pessoa/Ano/Tipo`)?
6. **Duplicatas**: manter a melhor e **mover** as outras para `_Duplicatas/` (quarentena), apagar
   só com confirmação, ou apenas marcar?
7. **Desfazer**: por quanto tempo o journal de moves deve permitir desfazer? Uma sessão, 7 dias,
   até o próximo scan?
8. **Pessoa**: o agrupamento usa só rostos automáticos ou também nomes manuais/grupos? O que fazer
   com mídia sem rosto?
9. **Ejetar/religar**: você usa letras de drive fixas? Pode mudar? Aceita identidade por UUID do
   volume?
10. **Watcher**: pode pausar a indexação durante a reorganização? (Recomendado: sim, e reaplicar
    eventos depois.)
11. **Arquivos abertos/em uso**: falhar o item e continuar o lote, ou abortar o plano inteiro?
12. **Colisão de nome**: sufixo ` (2)`, hash curto, ou abortar?
13. **Rede/OneDrive**: a reorganização precisa suportar caminhos de rede/arquivos offline?
14. **Busca**: posso remover totalmente favoritos/estrelas do ranking (só desempate) e usar MMR
    para diversificar? Você prefere relevância pura ou “meus favoritos primeiro” em algum modo?
15. **Avaliação**: você vai revisar ~200 mídias × 50 consultas? Sem isso, não há como calibrar
    pesos/RRF com honestidade.

## 7. Decisões do grill-me (2026-11-17)

1. **Duplicata exata**: manter as duas cópias na biblioteca, com selo “duplicata” e
   `duplicate_of`; a cópia reaproveita os artefatos da canônica.
2. **Mover/copiar**: escolher por plano na confirmação; dry-run sempre disponível.
3. **Escopo**: permitir entre volumes, com confirmação extra e verificação de hash/espaço.
4. **Destino**: sempre dentro de raiz registrada; criar/anexar a raiz automaticamente se preciso.
5. **Critério**: combinação personalizada, com prioridade para pessoa, grupo de pessoas, termo
   pesquisado e semelhantes/duplicatas.
6. **Template**: ordem configurável de pastas; cada critério vira subpasta quando existir.
7. **Duplicatas físicas**: marcar para filtrar, apagar uma ou em lote, ou mover para quarentena.
8. **Undo**: configurável, padrão 7 dias.
9. **Pessoas**: rostos automáticos + nomes/grupos manuais por padrão; configurável para perguntar
   por plano.
10. **Sem rosto**: deixar fora do plano, listando como “sem evidência”.
11. **Volume**: identidade por UUID/serial com fallback de caminho.
12. **Indexação durante move**: pausar e reaplicar eventos ao terminar.
13. **Arquivo em uso**: falhar o item e continuar o lote; relatório com o motivo.
14. **Colisão de nome**: sufixo ` (2)`.
15. **Rede/OneDrive/offline**: local primeiro; rede/OneDrive em fase posterior com copy+verify.
16. **Busca**: relevância pura + MMR; favoritos/estrelas só desempatam.
17. **Avaliação**: revisar ~200 mídias × 50 consultas; tutorial na seção 8.

### Ordem de implementação acordada

1. Planner + dry-run + move same-volume + DB location + journal/undo + watcher gate.
2. Cross-volume com confirmação extra, copy+verify+delete e retomada após crash.
3. Templates por pessoa/grupo/termo/semelhantes, quarentena e filtros de duplicatas.
4. Identidade de volume por UUID + ejeta/religa + rede/OneDrive.

## 8. Avaliação passo a passo (revisão humana)

1. **Espere a indexação pesada terminar** (tag, OCR, caption, ASR). Consultas derivadas de
   caption/tag incompletas tornam o conjunto enviesado.
2. **Confirme a versão** do `uv-cli` (use o da build 1.0.8):
   ```powershell
   & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" --help
   ```
3. **Construa o conjunto**:
   ```powershell
   & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval build `
     --library "$env:LOCALAPPDATA\UltraVision\libraries\default" `
     --root "E:\download\pt1" `
     --out "E:\avaliacao-uv" `
     --count 200 --queries 50 --force
   ```
   `--root` é a pasta que foi indexada; sem ele o DB pode só ter o volume `root:...`.
4. **Confira a saída**: `manifest.json`, `queries.draft.jsonl`/`queries.jsonl`,
   `labels.draft.jsonl`/`labels.jsonl` e `media/`. Nada de mídia sintética: o build copia mídia real.
5. **Abra no app**: Avaliação → Revisão de avaliação → escolha `E:\avaliacao-uv` → **Abrir**.
6. **Revise**:
   - `0` = irrelevante; `1` = pouco relevante; `2` = relevante; `3` = muito relevante.
   - Use os botões `0..3` ou as teclas `0..3`.
   - `Enter` aceita o pré-rótulo de IA; `Espaço`/`→` avança; `←` volta; `Ctrl+S` salva.
   - O progresso mostra “N de M revisados”; o app recusa notas se o conjunto já estiver congelado.
7. **Congele**:
   ```powershell
   & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval freeze --set "E:\avaliacao-uv"
   ```
   O `frozen.json` guarda o hash de `media/**` e dos labels. A partir daqui, só leitura.
8. **Rode a linha de base**:
   ```powershell
   & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval run --set "E:\avaliacao-uv" --split test --mode fast
   & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval run --set "E:\avaliacao-uv" --split test --mode deep
   ```
9. **Compare** Recall@10, MRR e nDCG@10 entre Fast/Deep e entre versões. Só mude pesos/RRF depois
   de ter uma linha de base revisada; caso contrário, é ajuste no escuro.
10. **Calibre candidatos (F6.14)** no split `dev` e confirme no `test`:
    ```powershell
    & "$env:LOCALAPPDATA\Programs\UltraVision\uv-cli.exe" eval calibrate `
      --set "E:\avaliacao-uv" --out "E:\avaliacao-uv\calibracao-dev.json" --split dev
    ```
    O comando exige `frozen.json` e rótulos humanos; se `labels.jsonl` ainda tiver
    `source: "ai_prelabel"`, ele recusa, a menos que você passe `--allow-prelabels` — e então o
    relatório sai marcado como `prelabels`, não como revisão humana. O sweep grava JSON + tabela
    Markdown, mas **não** altera defaults: promover um vencedor a default exige mudança de código
    e uma nova rodada de avaliação.
11. **Não use `--accept-prelabels`** para chamar de revisão humana: ele promove pré-rótulos de IA e
    serve só para destravar um teste consciente.
