# Busca por região e refino NSFW/adulto (F6.18/F6.19)

> Pesquisa e desenho para os itens F6.18 e F6.19 do backlog. Nada aqui foi medido em dados
> reais ainda: os números e limiares só entram depois de um conjunto adulto revisado por humano.
> Decisões propostas no fim do documento; elas não substituem `decisoes.md` até aprovação.

## 1. Busca por região (F6.18)

### 1.1 Problema e experiência desejada

Hoje a busca por semelhança usa a mídia inteira. O usuário quer selecionar com o mouse um
retângulo dentro de uma foto ou de um frame de vídeo e procurar **apenas aquele recorte**:
“onde mais aparece este objeto/parte?”. Isso é diferente de busca por imagem inteira e não
pode depender de o arquivo ter sido pré-segmentado.

Fluxo proposto:

1. Abrir a foto no visualizador ou pausar o vídeo no frame desejado.
2. Segurar `Shift` e arrastar um retângulo (ou usar o botão “Selecionar área”).
3. O overlay mostra as dimensões e o botão “Buscar nesta área”.
4. A busca retorna mídias com o recorte semelhante, com o retângulo destacado no card e no
   visualizador; clicar abre a mídia no timestamp/frame correspondente.
5. “Limpar seleção” volta à busca normal.

Para vídeo, o recorte é sempre de um frame real e guarda `frame_id` + `ts_ms`. Se o frame não
existir mais (reindexação/re-extração), a região é invalidada em vez de apontar para outro
conteúdo.

### 1.2 Desenho técnico

**Extração do recorte**

- Foto: decodificar o original (respeitando orientação EXIF), converter para RGB e recortar em
  resolução nativa. Se o recorte tiver menos de 32 px no menor lado, recusar com mensagem clara
  (não ampliar e inventar detalhe).
- Vídeo: usar o frame já decodificado no player; se não houver frame em memória, extrair o frame
  no `ts_ms` atual e usar a mesma imagem para o recorte.
- Pré-processamento: exatamente o mesmo do encoder visual já usado nos assets (SigLIP 2 base,
  `224`/`256`, normalização e resize). O vetor do recorte fica no mesmo espaço dos vetores de
  imagem inteira, então o índice visual existente pode ser consultado.
- Normalizar o vetor (L2) e quantizar como os demais vetores (`i8`/`f16` conforme o índice).

**Persistência e proveniência**

O recorte não é um asset novo. Ele é uma **região de um asset existente**, com bbox
normalizada (0..1) para sobreviver a mudanças de resolução/cache:

```sql
-- Migração 0008 (proposta)
CREATE TABLE asset_regions (
  id          INTEGER PRIMARY KEY,
  asset_id    INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  frame_id    INTEGER REFERENCES frames(id) ON DELETE SET NULL,
  ts_ms       INTEGER,
  x           REAL NOT NULL CHECK (x >= 0.0 AND x <= 1.0),
  y           REAL NOT NULL CHECK (y >= 0.0 AND y <= 1.0),
  w           REAL NOT NULL CHECK (w > 0.0 AND w <= 1.0),
  h           REAL NOT NULL CHECK (h > 0.0 AND h <= 1.0),
  model_id    TEXT NOT NULL,
  vec_rowid   INTEGER NOT NULL,
  created_at  INTEGER NOT NULL
);
```

`vec_map.ref_kind` hoje aceita `('photo','scene','audio_window','transcript_segment','ocr_block','face')`.
Para regiões, a migração precisa reconstruir `vec_map` com `'region'` no `CHECK` (SQLite não
altera `CHECK` no lugar) ou criar uma tabela `vec_regions` separada. A primeira opção mantém um
único índice visual e uma única busca kNN; a segunda isola o risco da migração. **Recomendação:**
reconstruir `vec_map` com `'region'` em uma migração testada com banco real e backup automático,
porque a busca por região deve participar do mesmo ranking e do mesmo índice.

Cada região guarda `model_id` (ex.: `siglip2-base-224.vision@1.1@int8`) e `created_at`. O
recorte em si não é persistido como arquivo; ele é reconstruído a partir do asset + bbox. Isso
evita duplicar mídia e mantém a proveniência no asset original.

**Busca**

- Consulta kNN no espaço `visual` filtrando `ref_kind = 'region'`.
- Deduplicar por asset (melhor score por asset) e, se o usuário quiser, mostrar todas as regiões.
- Combinar com os demais canais via RRF quando a consulta também tiver texto (“pessoa de
  vermelho nesta área”): o vetor da região entra como canal visual e o texto como canal textual.
- O card mostra o recorte com um selo “Região” e o hover mostra o caminho, o timestamp e o
  `model_id`. O visualizador desenha o bbox ao abrir.
- A busca não altera o índice global nem reindexa a biblioteca; ela só grava a região consultada
  (com proveniência) para reutilização.

**Desempenho**

- Um recorte = uma passada do vision encoder (SigLIP 2 base) e uma consulta kNN; na RTX 3060
  6 GB deve ficar abaixo de 1 s, mas isso precisa ser medido.
- O decode do original pode dominar em fotos grandes; usar o cache de thumbnail 1024 quando o
  recorte couber nele e decodificar o original só quando o usuário pedir “qualidade máxima”.
- Não indexar regiões em lote por padrão: o custo cresceria sem demanda. Indexação em lote pode
  ser um comando explícito no futuro (ex.: regiões de rostos/objetos detectados).

### 1.3 Casos de borda

- Recorte fora dos limites, invertido ou degenerado: normalizar/clamp e recusar área zero.
- Foto rotacionada: aplicar a mesma orientação usada na indexação; nunca usar coordenadas de
  tela sem converter para o espaço da imagem.
- Vídeo com frame reextraído: comparar `frame_id`/`ts_ms`; se não bater, marcar a região como
  obsoleta e pedir nova seleção.
- Modelo visual ausente: erro explícito; não gerar vetor determinístico de fallback para uma
  região “real”.
- Assets duplicados: a região pertence ao asset selecionado; se ele for duplicata, a busca
  continua funcionando porque o vetor está no próprio asset, mas o card deve mostrar o selo de
  duplicata e o canônico no hover.

### 1.4 Critérios de aceite

- Selecionar uma região em uma foto e encontrar o mesmo objeto em outras fotos/vídeos.
- O resultado mostra o bbox e abre o frame/timestamp correto.
- Nenhuma reindexação global é disparada; a região consultada tem `model_id` e `created_at`.
- Recorte pequeno/inválido e modelo ausente falham com mensagem clara, sem dado sintético.
- Teste unitário do recorte/bbox e teste de integração com imagens sintéticas de teste
  (permitido dentro de testes; nunca gravado como catálogo real).

## 2. Refino NSFW/adulto (F6.19)

### 2.1 Objetivo

O score adulto atual (F3.8) é um sinal grosseiro por imagem. O usuário quer um refino
**contextual e sem censura**, capaz de distinguir:

- partes do corpo e estado (exposta/coberta): seios, nádegas, genitais, ânus, barriga, coxas,
  pés, axilas;
- poses e apresentação: sensual, provocante, nua, seminu, lingerie, biquíni, transparente;
- anatomia e tipo físico: magra, magrinha, curvilínea, musculosa, alta, baixa, plus size,
  grávida, tatuada;
- ações e interações: beijo, abraço, massagem, masturbação, sexo oral, penetração, sexo
  vaginal/anal, brinquedos, BDSM, ménage, strip, pole dance;
- falas e contexto: gemidos, pedidos sexuais, elogios corporais, humilhação, termos explícitos
  em PT-BR, gírias e inglês;
- contexto da cena: legenda, OCR, texto na tela, objetos e interações.

O objetivo não é “bloquear”: é **descrever e permitir filtrar** com proveniência. O filtro
adulto continua opt-in e desligado por padrão (D20).

### 2.2 Arquitetura em camadas

1. **Score adulto existente (F3.8)** — SigLIP 2 zero-shot + proporção de pele, persistido em
   `assets.adult_score`/`adult_score_model`. Serve de porteiro barato: só as mídias acima de um
   limiar baixo (ou uma solicitação explícita do usuário) passam para o refino pesado.
2. **Detector de partes do corpo** — caixas + classes + confiança por frame. Opções:
   - **NudeNet 320n/640m (ONNX, YOLOv8)** — 18 classes de partes expostas/cobertas; é o caminho
     mais direto para bbox de anatomia. **Licença AGPL-3.0 no repositório** (o PyPI declara MIT;
     há conflito) e o modelo é treinado em fotos, com queda em ilustração/anime. Só entra como
     **pacote opcional** depois de revisão de licença; não pode ser dependência obrigatória do
     instalador sem essa revisão.
   - **Grounding DINO Tiny (ONNX, Apache-2.0)** — open-vocabulary com prompts como “female
     breast”, “buttocks”, “genitalia”, “anus”; mais permissivo, porém menos especializado e mais
     pesado. Útil como alternativa padrão ou para complementar o NudeNet.
   - **Florence-2 (MIT, já no stack)** — open-vocabulary detection/region caption; mais lento e
     sem scores calibrados, mas sem custo de licença adicional. Bom para contexto e para casos
     ambíguos, não para varredura de toda a biblioteca.
3. **Tagger zero-shot SigLIP 2** — multi-label com vocabulário aberto e prompts em PT-BR,
   gírias e inglês para poses, tipo físico, roupa/estado e ações. Calibrar por tag no conjunto
   humano (mesmo mecanismo do F3.3/F6.14); não usar um limiar único para tudo.
4. **Contexto textual** — Florence-2 caption, OCR e ASR (Parakeet) alimentam:
   - léxico explícito PT-BR/gírias/EN (`sexo`, `transar`, `trepar`, `gozar`, `chupar`, `punheta`,
     `boquete`, `anal`, `oral`, `nude`, `horny`, `cum`, `dick`, `pussy`, `ass`, `tits`, ...);
   - regras de contexto (ex.: “praia” + “biquíni” não é o mesmo que “quarto” + “nua”);
   - `ts_ms` para falas e trechos de vídeo.
5. **Fusão e persistência** — cada evidência vira uma tag com `source`, `confidence`,
   `model_id`, `bbox`/`ts_ms` e `created_at`. Tags manuais nunca são sobrescritas; o refino é
   reexecutável e versionado. O inspetor mostra “por que é adulto” com chips de evidência
   (parte do corpo, pose, ação, fala), sem censurar a mídia.

### 2.3 Taxonomia inicial (exemplos, não lista fechada)

| Grupo | Exemplos de termos |
|---|---|
| Partes | seios, peitos, mamas, bunda, bumbum, traseiro, vagina, buceta, xoxota, pênis, pau, piroca, ânus, cu, cuzinho, barriga, coxas, pés, axilas |
| Estado | exposta, coberta, nua, nua parcial, seminu, lingerie, biquíni, maiô, transparente, molhada |
| Pose | sensual, provocante, deitada, sentada, de quatro, pernas abertas, curvada, agachada, dançando, selfie, close |
| Corpo | magra, magrinha, curvilínea, musculosa, alta, baixa, plus size, grávida, tatuada, piercing |
| Ação | beijo, abraço, massagem, masturbação, sexo oral, penetração, sexo vaginal, sexo anal, tribadismo, ejaculação, brinquedo, BDSM, ménage, strip, pole dance |
| Fala | gemido, pedido sexual, elogio corporal, humilhação, fala explícita, orgasmo |
| Contexto | quarto, motel, praia, piscina, academia, estúdio, espelho, webcam, selfie |

O parser de busca preserva os termos livres (D19) e ganha prefixos estritos opcionais:
`adulto:sim/não`, `parte:peitos`, `pose:sensual`, `acao:sexo_oral`, `fala:explicita`,
`corpo:magra`. Sem prefixo, o termo continua sendo texto livre e não é censurado.

> **Idade aparente:** se entrar no refino, é uma estimativa descritiva de baixa confiança,
> nunca uma decisão automática. Ela não deve bloquear, recomendar ou afirmar a idade real, e o
> filtro adulto não pode depender dela. Qualquer tag desse grupo exige revisão humana e
> proveniência explícita.

### 2.4 Avaliação e limiares

- Conjunto humano com ~200 mídias adultas e ~200 negativas difíceis: praia, piscina, academia,
  fisioterapia, médico, arte/escultura, lingerie não explícita, casal vestido, close de rosto,
  mãos, pés, bebê, etc.
- Métricas por tag: precisão, recall, F1 e AUROC para o score adulto; matriz de confusão por
  grupo; revisão manual dos falsos positivos e falsos negativos.
- Limiar por tag calibrado no split dev e confirmado no test; nenhum número “real” antes disso.
- O relatório deve dizer `human_reviewed: true/false` e a versão do modelo; pré-rótulos de IA
  não contam como revisão humana (mesma regra do F6.14).

### 2.5 Desempenho e empacotamento

- RTX 3060 6 GB: não manter SigLIP 2 + Florence-2 + detector + ASR residentes ao mesmo tempo.
  Carregar por etapa, descarregar ao terminar e reutilizar a sessão ONNX quando possível.
- Detector 320n para a varredura; 640m sob demanda (“refinar esta mídia”).
- CPU/DirectML como fallback; se o modelo não estiver instalado, o refino fica indisponível e a
  UI explica, sem gravar tag sintética.
- Pacotes de modelo separados: núcleo (SigLIP 2/Florence-2 já existentes), pacote “partes do
  corpo” opcional e pacote “contexto adulto” opcional. O instalador CUDA não deve baixar
  automaticamente modelo com licença incerta.

### 2.6 Critérios de aceite

- Consultas explícitas em PT-BR/gírias/EN retornam resultados sem bloqueio.
- O filtro adulto continua desligado por padrão e é opt-in.
- Cada tag de refino tem `model_id` e confiança; tags manuais sobrevivem a reindexação.
- O inspetor explica a evidência (parte/pose/ação/fala) e o card não é censurado.
- Relatório de avaliação humana com precisão/recall por grupo e limiares registrados.
- Nenhum modelo com licença não revisada entra no instalador principal.

## 3. Decisões propostas (aguardando aprovação)

- **D29 (proposta):** busca por região usa recorte sob demanda + bbox normalizada e
  proveniência; não indexa regiões em lote por padrão. A região participa do mesmo índice
  visual e do mesmo RRF, com deduplicação por asset.
- **D30 (proposta):** refino adulto é uma camada opt-in sobre o score existente, com detector
  de partes do corpo e tagger zero-shot; NudeNet só como pacote opcional após revisão de licença
  (AGPL), com alternativa permissiva Grounding DINO/Florence-2. Sem censura e sem filtro
  obrigatório.

## 4. Referências pesquisadas

- SigLIP 2 (Apache-2.0): https://arxiv.org/abs/2502.14786 e
  https://github.com/google-research/big_vision
- Florence-2 (MIT): https://huggingface.co/microsoft/Florence-2-base
- Grounding DINO (Apache-2.0): https://github.com/IDEA-Research/GroundingDINO
- NudeNet (AGPL-3.0; PyPI declara MIT, conflito a revisar):
  https://github.com/notAI-tech/NudeNet e https://pypi.org/project/nudenet/
- NudeNet ONNX alternativo (Apache-2.0 declarado, verificar pesos upstream):
  https://modelscope.cn/models/deepghs/nudenet_onnx
