# ADR-005: Licenças dos pesos de rosto, composição dos packs e orçamento de tamanho

- **Status:** aceito
- **Data:** 2026-11-23
- **Contexto:** `UV2-105` (WS-4/G4), decisão `D48` e §3.4 do `docs/plano/PLANO-2.0.md`

## Contexto

1. **Licença.** `models/manifest.json` marcava `face.scrfd@1.0@fp16` e `face.arcface-r100@1.0@fp16`
   como `"MIT"`. A licença MIT do InsightFace cobre o **código**; os pesos pré-treinados do
   *model zoo* (`buffalo_l`, que contém o SCRFD e o reconhecedor de 512d) são oferecidos para
   **pesquisa não comercial**. O manifesto, o schema do banco (`models.license`) e a UI passavam
   a afirmar uma licença permissiva que não existe, o que bloqueia a distribuição (G4).
2. **Schema.** `uv_ml::manifest::ManifestModel` (`crates/uv-ml/src/manifest.rs`) declara
   `pub license: String` — texto livre, sem enum nem allowlist, e sem `deny_unknown_fields`.
   Não é necessário (nem desejável) inventar campo novo: um `LicenseRef` SPDX-like cabe no campo
   existente e não muda parser, serializador, banco nem UI.
3. **Cópia embutida.** O binário usa `include_str!("../../../models/manifest.json")` em
   `crates/uv-ml/src/downloader.rs` (`embedded_default_manifest_json()`); não existe `build.rs`
   nem JSON gerado. Portanto há **uma** fonte de verdade (`models/manifest.json`) e o teste novo
   garante que a cópia embutida não divirja.
4. **Orçamento.** A §3.4 promete "Offline full (com ASR, caption, rerank) ≤ 1,8 GB" e "Offline
   core (texto+visão+faces) ≤ 700 MB", sem dizer se o número é **instalado** ou **comprimido**.
   A tarefa `UV2-105` exige demonstrar o número ou revisar a meta com ADR, além de provar que os
   packs não duplicam pesos CPU/GPU.

## Decisão

### 1. Licença dos pesos de rosto

1. `face.scrfd@1.0@fp16` e `face.arcface-r100@1.0@fp16` passam a declarar
   `"license": "LicenseRef-InsightFace-NonCommercial"` (identificador SPDX `LicenseRef-*`,
   deliberadamente local e autoexplicativo, porque a licença dos pesos não é um item SPDX/OSI).
2. Nenhum campo novo no manifesto: `license` continua `String`; o valor apenas flui para
   `uv-db` e para a tela de modelos, o que é o comportamento desejado.
3. Guarda hermética em `crates/uv-ml/tests/ml_tests.rs`:
   - `manifest_face_weights_are_not_labeled_permissive` — qualquer papel `face_det`/`face_emb`
     rotulado `MIT`, `MIT-0`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`,
     `Unlicense`, `CC0-1.0` ou `MPL-2.0` falha o teste, e o valor precisa ser um `LicenseRef-*`
     contendo `NonCommercial`;
   - `manifest_declares_a_license_for_every_model_entry` — toda entrada precisa de licença não
     vazia e o manifesto embutido (`include_str!`) precisa ser igual ao do disco;
   - `manifest_packs_do_not_declare_duplicate_weight_payloads` — SHA-256 repetido entre
     arquivos baseline/variantes falha o teste (packs não podem duplicar payload).
   A guarda é intencionalmente estrita para **qualquer** papel `face_det`/`face_emb`: adotar um
   substituto permissivo (YuNet + SFace) exige alterar a guarda numa revisão explícita, junto com
   a decisão de produto — não pode acontecer por acidente num bump de manifesto.
4. A licença honesta **não concede direito de redistribuir**. A decisão de produto continua
   aberta: (a) obter permissão comercial do InsightFace, (b) manter os pesos como download
   opcional do usuário final, ou (c) trocar por YuNet + SFace (Apache-2.0/MIT), para o qual os
   traits `FaceDetector`/`FaceEncoder` já estão preparados. Enquanto não houver decisão
   explícita, `buffalo_l` não entra em instalador distribuído (D48, §9 do plano).

### 2. Composição dos packs

- **Pack full (CPU/DirectML)** = 8 diretórios de pesos (`text`, `vision`, `vad`, `asr`, `ocr`,
  `face`, `rerank`, `vlm`) + `models/onnxruntime.dll` (flavor DirectML) +
  `onnxruntime_providers_shared.dll` + `models/manifest.json`. **Não inclui** `models/cuda/`.
- **Pack CUDA** = o mesmo conjunto de pesos + `models/cuda/` (runtime CUDA 13/cuDNN 9, incluindo
  o `onnxruntime.dll` do flavor CUDA). O runtime CUDA é um **download opcional pós-instalação**
  (ADR-004) e nunca é somado ao orçamento do pack CPU.
- Variantes `fp16` do SigLIP 2 são **alternativas** (`variants[].files` substituem o baseline),
  não adicionais; só contam no orçamento se forem instaladas.

### 3. Orçamento: revisar o número instalado, manter o número comprimido

1. **Core ≤ 700 MB instalado: demonstrado** (603,66 MB medidos).
2. **Full ≤ 1,8 GB instalado: não demonstrado.** O pack full CPU/DirectML mede **2.151,98 MB**
   de pesos (2.169,35 MB com o runtime ORT). A meta instalada é revista para **≤ 2,2 GB**
   (2.098 MiB), com o valor medido como linha de base.
3. **1,8 GB permanece como orçamento de download/instalador comprimido.** O ADR-004 registra o
   instalador offline DirectML+CPU (`BundleModels=1`, `BundleCuda=0`) em **1.514,13 MB**, abaixo
   de 1,8 GB com margem ≥ 280 MB. O número por pack só será medido com build do instalador
   (fora do escopo desta tarefa, que é proibida de baixar/rede).
4. O runtime CUDA (**1.626,80 MB**) fica fora dos dois orçamentos; o instalador CUDA completo
   (2.606,23 MB, ADR-004) é a soma pesos + runtime, não um pack.

## Medições (herméticas, sem rede, 2026-11-23)

Método: `models/manifest.json` lido como JSON e somado por papel; `Get-ChildItem -Recurse -File`
em `models/` para o disco. Nada foi baixado; nenhum hash foi recalculado contra a origem.
Unidades: MB = 10^6 bytes, MiB = 2^20 bytes.

### Declarado no manifesto (baseline instalável, 21 arquivos)

| Papel | Bytes | MB | MiB |
|---|---:|---:|---:|
| `embed` (SigLIP 2 texto + visão, int8) | 412.354.647 | 412,35 | 393,25 |
| `vad` (Silero VAD v5) | 2.327.524 | 2,33 | 2,22 |
| `asr` (Parakeet TDT 0.6B v3, int8) | 670.619.706 | 670,62 | 639,55 |
| `ocr` (PP-OCR Latin small) | 10.294.339 | 10,29 | 9,82 |
| `face_det` (SCRFD 10G) | 16.923.827 | 16,92 | 16,14 |
| `face_emb` (reconhecedor 512d) | 174.383.860 | 174,38 | 166,31 |
| `rerank` (bge-reranker-v2-m3 q8) | 587.809.994 | 587,81 | 560,58 |
| `vlm` (Florence-2 base int8) | 277.269.494 | 277,27 | 264,42 |
| **Total full** | **2.151.983.391** | **2.151,98** | **2.052,29** |
| *Core (embed + face_det + face_emb)* | *603.662.334* | *603,66* | *575,70* |
| *Variantes fp16 (alternativas, 2 arquivos)* | *750.901.746* | *750,90* | *716,11* |

- Full − meta 1,8 GB = **+351,98 MB (+19,6 %)**.
- Full com as variantes fp16 instaladas (substituindo os `.onnx` int8 do embed) = **2.524,89 MB**.
- Nenhum arquivo declarado tem `sha256` "TODO"/inválido (23/23 pinados).

### Em disco (`E:\projetos\ultavision-max\models`, 41 arquivos)

| Diretório/arquivo | Bytes | MB | MiB |
|---|---:|---:|---:|
| `text/` | 317.801.314 | 317,80 | 303,08 |
| `vision/` | 94.553.333 | 94,55 | 90,17 |
| `vad/` | 2.327.524 | 2,33 | 2,22 |
| `asr/` | 670.619.706 | 670,62 | 639,55 |
| `ocr/` | 10.294.339 | 10,29 | 9,82 |
| `face/` | 191.307.687 | 191,31 | 182,45 |
| `rerank/` | 587.809.994 | 587,81 | 560,58 |
| `vlm/` | 277.269.494 | 277,27 | 264,42 |
| `onnxruntime.dll` (DirectML) | 17.328.152 | 17,33 | 16,53 |
| `onnxruntime_providers_shared.dll` | 22.040 | 0,02 | 0,02 |
| `manifest.json` | 11.475 | 0,01 | 0,01 |
| **Total sem `cuda/`** | **2.169.345.058** | **2.169,35** | **2.068,85** |
| `cuda/` (17 DLLs, runtime CUDA 13/cuDNN 9) | 1.626.801.912 | 1.626,80 | 1.551,44 |
| **Total com `cuda/`** | **3.796.146.970** | **3.796,15** | **3.620,29** |

- Pesos em disco = **2.151.983.391 bytes**, idênticos ao total declarado: a instalação atual é
  exatamente o baseline do manifesto (int8/fp32), sem variante fp16 e sem arquivo órfão.
- Diferença sem `cuda/` = 17,36 MB de runtime ORT + manifesto.
- `cuda/` não tem nenhum peso de modelo; é só runtime.

### Duplicação de pesos

- **0 grupos de `sha256` repetido** entre os 23 arquivos declarados (21 baseline + 2 variantes) e
  **0 caminhos repetidos**.
- **0 pesos duplicados CPU/GPU**: `models/cuda/` contém apenas DLLs; não há cópia CUDA de
  `text/model.onnx`, `face/emb.onnx` etc. Os packs compartilham os mesmos pesos e diferem só no
  runtime de execução.
- Os únicos binários "duplicados por função" são os dois `onnxruntime.dll` **de flavors
  diferentes** — DirectML (`E7EEDEC6…`) e CUDA (`89442B8C…`), hashes distintos. Nesta máquina de
  desenvolvimento os dois estão presentes (31,76 MB somados), mas cada pack deve embarcar apenas
  o seu; a presença simultânea é conveniência de dev, não composição de pack.

## Consequências

- **Positivas:** o manifesto deixa de afirmar uma licença falsa; CI falha se alguém voltar a
  rotular rosto como permissivo, se uma entrada ficar sem licença, se o manifesto embutido
  divergir do disco ou se um pack duplicar payload. O orçamento passa a ter número medido e
  reprodutível (core 603,66 MB; full 2.151,98 MB instalado; ~1,51 GB comprimido), em vez de uma
  meta sem unidade.
- **Negativas/riscos residuais:**
  1. **Redistribuição continua bloqueada** até decisão explícita (permissão comercial, download
     opcional pelo usuário, ou substituição por YuNet/SFace). O `LicenseRef` descreve o problema;
     não o resolve juridicamente. Falta o texto da licença/URL canônica no NOTICES do instalador
     (`UV2-55`): o model zoo do InsightFace (`https://github.com/deepinsight/insightface`) e a
     página de licenciamento (`https://www.insightface.ai/`) são as referências; a redação exata
     precisa ser copiada na íntegra para o notice.
  2. **Nome/hash/origem ainda não conferem (D48):** o `id` `face.arcface-r100@1.0@fp16` e o nome
     "ArcFace R100" não batem com o pacote oficial `buffalo_l`, cujo reconhecedor é
     `w600k_r50` (ResNet50, ~174 MB — tamanho compatível com o arquivo declarado, não com um
     R100). O `id` está gravado em `model_ids`, no banco e na proveniência; renomear exige
     migração e fica fora desta tarefa. A conferência de hash contra a origem exige rede e
     também não foi feita.
  3. **Orçamento comprimido** por pack não foi medido; o valor de 1.514,13 MB é o instalador
     completo registrado no ADR-004, não um pack isolado. Um build de instalador (sem download
     de modelos) pode fechar esse número.
  4. Se as variantes fp16 entrarem no pack full, o orçamento instalado sobe para 2.524,89 MB e
     este ADR precisa ser revisto; hoje elas são alternativas e não estão instaladas.
  5. `cuda/` (1.626,80 MB) domina o disco e é opcional; qualquer número de "tamanho total"
     precisa declarar se inclui CUDA, senão volta a ambiguidade que gerou esta tarefa.

## Como reproduzir

```powershell
# Declarado, por papel e total (sem rede)
$m = Get-Content models\manifest.json -Raw | ConvertFrom-Json
$m.models | ForEach-Object {
  $b = ($_.files | Measure-Object bytes -Sum).Sum
  [pscustomobject]@{ id = $_.id; role = $_.role; license = $_.license; bytes = $b }
}
($m.models | ForEach-Object { $_.files } | Measure-Object bytes -Sum).Sum

# Em disco, por diretório de topo e total com/sem cuda
Get-ChildItem models -Directory | ForEach-Object {
  [pscustomobject]@{ dir = $_.Name; bytes = (Get-ChildItem $_.FullName -Recurse -File | Measure-Object Length -Sum).Sum }
}

# Guardas de licença/duplicação
cargo test -p uv-ml --test ml_tests manifest
```
