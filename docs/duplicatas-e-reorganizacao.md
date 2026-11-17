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

## 2. F6.12 — Reaproveitar artefatos de duplicata exata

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

## 3. F6.13 — Reorganização física com preservação de índice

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

## 7. Avaliação — como usar a “Revisão de avaliação”

1. Construa o conjunto (não congela ainda):
   ```powershell
   uv-cli eval build --library "%LOCALAPPDATA%\UltraVision\libraries\default" `
     --root "E:\download\pt1" --out "E:\avaliacao-uv" --count 200 --queries 50
   ```
2. No app: **Avaliação → Revisão de avaliação**, escolha `E:\avaliacao-uv`, **Abrir**. Para cada
   par consulta/mídia, dê nota 0–3 (0 irrelevante, 3 muito relevante). `Ctrl+S` grava
   `labels.jsonl`.
3. Congele:
   ```powershell
   uv-cli eval freeze --set "E:\avaliacao-uv"
   ```
   O `frozen.json` guarda o hash de `media/**` e dos labels; a partir daí o app não escreve mais.
4. Rode a linha de base:
   ```powershell
   uv-cli eval run --set "E:\avaliacao-uv" --split test --mode fast
   uv-cli eval run --set "E:\avaliacao-uv" --split test --mode deep
   ```
   Compare Recall@10, MRR e nDCG@10. Use o mesmo conjunto para medir cada mudança de peso/modelo.
5. Só depois de revisar o conjunto, promova os labels de IA (`--accept-prelabels` é uma exceção
   consciente; o padrão é revisão humana).
