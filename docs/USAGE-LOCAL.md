# UltraVision — Uso local no Windows

Guia prático para instalar, indexar, buscar, reindexar e fazer backup da biblioteca no uso pessoal. Todos os comandos usam a CLI **2.0.0** e caminhos Windows.

> **Instalação e release:** [`RELEASE-WINDOWS-PERSONAL.md`](RELEASE-WINDOWS-PERSONAL.md). Este guia assume o pacote 2.0.0 já instalado em `%LOCALAPPDATA%\Programs\UltraVision`.

## 1. Onde ficam os dados

| Item | Caminho padrão |
|---|---|
| Binários | `%LOCALAPPDATA%\Programs\UltraVision` |
| Dados do usuário | `%LOCALAPPDATA%\UltraVision` |
| Biblioteca padrão | `%LOCALAPPDATA%\UltraVision\libraries\default` |
| Catálogo | `<biblioteca>\library.db` (SQLite WAL, fonte de verdade) |
| Miniaturas | `<biblioteca>\cache` (content-addressed) |
| Logs | `%LOCALAPPDATA%\UltraVision\logs` |
| Modelos | `%LOCALAPPDATA%\Programs\UltraVision\models` (instalado) ou `%LOCALAPPDATA%\UltraVision\models` |
| FFmpeg/FFprobe | `%LOCALAPPDATA%\UltraVision\bin` |

Defina os atalhos usados neste guia:

```powershell
$uv  = Join-Path $env:LOCALAPPDATA "Programs\UltraVision\uv-cli.exe"
$app = Join-Path $env:LOCALAPPDATA "Programs\UltraVision\uv-app.exe"
$lib = Join-Path $env:LOCALAPPDATA "UltraVision\libraries\default"
```

Se estiver rodando a partir do repositório, troque `$uv` por `cargo run -p uv-cli --` e `$app` por `cargo run -p uv-app --`.

## 2. Primeira execução

### 2.1 Pela interface

1. Abra `uv-app.exe`.
2. Na tela **Bem-vindo ao UltraVision**, escolha a **Biblioteca** (o padrão é `%LOCALAPPDATA%\UltraVision\libraries\default`).
3. Escolha a **Pasta raiz** que será indexada. Sem pasta raiz, nenhum scan começa.
4. Confira **Modelos de IA**. Se faltar modelo, use **Provisionar modelos** ou rode o `setup` da seção 2.2.
5. Clique em **Começar** para indexar com IA, ou **Continuar sem IA** para usar apenas grade, notas, favoritos, tags manuais e busca textual.

O app não move nem altera os arquivos originais. Pastas adicionais entram depois por **Adicionar Pasta**.

### 2.2 Pela CLI

```powershell
& $uv setup --library $lib
```

O `setup` cria/verifica a biblioteca, provisiona modelos e ONNX Runtime, verifica FFmpeg/FFprobe, OCR do Windows e detecção de GPU. A saída informa `models`, `ffmpeg`, `ffprobe` e `system_ocr`.

Variações úteis:

```powershell
# Sem rede: usa apenas o que já está provisionado
& $uv setup --library $lib --offline

# Falha em vez de gerar stubs compactos quando faltar um modelo
& $uv setup --library $lib --strict

# Detecta NVIDIA e baixa o runtime CUDA 13 + cuDNN 9
& $uv setup --library $lib --auto-cuda

# Diagnóstico em JSON
& $uv setup --library $lib --json
```

Se `ffmpeg`/`ffprobe` não aparecerem, instale e abra um terminal novo:

```powershell
winget install --id Gyan.FFmpeg -e
```

## 3. Indexar (scan)

```powershell
& $uv index --library $lib --root "D:\Fotos"
```

- `--profile full` (padrão) executa todas as etapas disponíveis; `--profile m0` é o perfil reduzido de smoke.
- `--limit 200` limita o scan para um teste rápido.
- `--json` imprime o relatório estruturado (adicionados, ignorados, movidos, miniaturas, embeddings, falhas e throughput).

O primeiro scan é o mais pesado. A grade recebe os cards no passo rápido (probe/miniatura/embedding) antes de legenda, tags, OCR, rostos e fala. Depois da primeira indexação, o watcher do app processa criações, alterações, renomeações e remoções de forma incremental.

A indexação é **in-place**: os originais permanecem onde estão. Remover uma raiz da biblioteca não apaga os arquivos do disco.

## 4. Buscar

```powershell
& $uv search "praia ao pôr do sol" --library $lib --limit 20
& $uv search "aniversário de criança" --library $lib --mode deep --limit 10
& $uv search "cachorro" --library $lib --ann --json
```

- `--mode fast` (padrão) é o caminho de menor latência; `--mode deep` habilita o reranker quando há evidência textual.
- `--limit` controla o número de momentos retornados (padrão 20).
- `--ann` usa o índice HNSW publicado; sem uma ANN válida, o comando falha e indica `ann build`. O caminho exato continua sendo o padrão.
- `--json` retorna momentos, scores, caminhos relativos e evidências por canal.

A consulta livre aceita os prefixos documentados no [README](../README.md#busca), como `tag:`, `pessoa:`/`@`, `ano:`, `formato:`, `texto:`, `ocr:` e `modo:deep`.

## 5. Reindexar vetores e ANN

Use quando trocar o pack de modelos ou precisar reconstruir os embeddings. O comando só re-embeda vetores; legendas, OCR, rostos, transcrições e FTS compartilhados **não** são recalculados.

```powershell
# Reconstrói os vetores e, ao publicar a nova geração, a ANN de cada (space, model)
& $uv index reindex --library $lib --vectors-only --ann
```

- `--vectors-only` é obrigatório; o reindex completo de artefatos ainda não é isolado por geração.
- `--root "D:\Fotos"` é opcional quando os volumes já estão registrados; use se a resolução dos caminhos falhar.
- `--profile full` é o padrão; `--require-real` também é o padrão (não use `--allow-deterministic` fora de teste).
- O relatório é gravado em `<biblioteca>\reindex-report.json`; `--out` e `--json` mudam o destino/saída.

Se o comando falhar no meio, a geração anterior continua publicada e a nova fica em `building`. Retome com a mesma política de modelo:

```powershell
& $uv index reindex --library $lib --vectors-only --resume --ann
```

Se a falha for de caminho de mídia, acrescente `--root` também no `--resume`. O `--ann` republica a ANN ao final; se você não o usou na primeira tentativa, pode rodar `ann build` separadamente depois.

### 5.1 ANN: build e check

```powershell
& $uv ann build --library $lib --space visual
& $uv ann check --library $lib --space visual --recall 0.98 --k 10 --queries 100
```

- Espaços aceitos: `visual`, `audio`, `text` e `face` (desde que existam vetores publicados para o espaço).
- `ann build` publica a ANN correspondente à geração SQLite publicada.
- `ann check` compara a ANN com o caminho exato e retorna status diferente de zero se o recall ficar abaixo de `--recall` (padrão `0.98`). Ajuste `--k`, `--queries`, `--seed` e `--tie-eps` se necessário.
- Repita o par para `text`, `audio` e `face` conforme o uso.

Depois de qualquer reindexação vetorial, rode `ann build` novamente (ou use `index reindex --ann`, que já publica as ANNs). ANN é **opt-in** na busca: sem `--ann`, a CLI usa o caminho exato.

## 6. Backup e restore

### 6.1 Backup

```powershell
$backupDir = Join-Path $env:USERPROFILE "Documents\UltraVision-Backups"
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null

& $uv db backup --library $lib --out "$backupDir\library-2026-11-26.db"
```

O `db backup` faz checkpoint do WAL, copia com `VACUUM INTO` e valida a cópia com `integrity_check`/`foreign_key_check`. Use `--force` para sobrescrever um arquivo existente. Pode rodar com o app aberto; para um ponto no tempo mais previsível, feche o app antes.

### 6.2 Verificação e restore

```powershell
& $uv db check --library $lib --json

# Feche o app antes de restaurar; --force substitui a library.db existente
& $uv db restore --library $lib --backup "$backupDir\library-2026-11-26.db" --force
& $uv db check --library $lib --json
```

O restore valida o backup antes de tocar na biblioteca atual e troca o arquivo de forma atômica. O backup contém apenas `library.db`; o cache de miniaturas não entra e é regenerado sob demanda.

**Compatibilidade:** o restore exige o schema esperado pela build que executa o comando. Um backup feito pela 2.0.0 não restaura em uma build 1.x; guarde o backup pré-upgrade feito pela versão antiga (veja o [guia de release](RELEASE-WINDOWS-PERSONAL.md)).

### 6.3 Export portátil

```powershell
& $uv export-json --db $lib --out "$backupDir\library.json" --force
```

`library.json` é export/backup legível, não a fonte de verdade. O restore de JSON para DB usa `import-json` (fluxo de migração de catálogo legado).

## 7. Espaço em disco

`space` relata o tamanho lógico, duplicatas exatas e bytes recuperáveis, e pode substituir as cópias exatas por hardlinks para a canônica. Comece pelo relatório e pelo dry-run:

```powershell
$spaceDir = Join-Path $env:USERPROFILE "Documents\UltraVision-Backups"
New-Item -ItemType Directory -Force -Path $spaceDir | Out-Null

& $uv space report --library $lib --json
& $uv space apply --library $lib --dry-run --report "$spaceDir\space-dry.json"
```

O `--dry-run` apenas verifica e grava o relatório por grupo, sem tocar nos arquivos. Para aplicar (somente no mesmo volume):

```powershell
& $uv space apply --library $lib --hardlink --journal "$spaceDir\space-journal.jsonl"
```

Guarde o journal. Para desfazer e restaurar os hardlinks registrados:

```powershell
& $uv space undo --library $lib --journal "$spaceDir\space-journal.jsonl"
```

Faça backup antes de aplicar e leia o dry-run. `space` cobre **duplicatas exatas**; para grupos exatos e quase duplicados (inclusive entre volumes), use a listagem e decida manualmente:

```powershell
& $uv duplicates --library $lib --json
```

Não use `db reset` para “liberar espaço”: ele apaga o catálogo, o export e, por padrão, o cache.

## 8. Diagnóstico

```powershell
# Migrações idempotentes + integrity_check + foreign_key_check
& $uv db check --library $lib --json

# Gerações de índice e ponteiros published/building
& $uv index generation list --library $lib --json

# Modelos, FFmpeg, OCR, GPU e runtime CUDA
& $uv setup --library $lib --json

# Duplicatas e pessoas detectadas
& $uv duplicates --library $lib --json
& $uv people --library $lib --json
```

Logs do app:

```powershell
$logs = Join-Path $env:LOCALAPPDATA "UltraVision\logs"
Get-ChildItem $logs | Sort-Object LastWriteTime -Descending | Select-Object -First 5

$latest = Get-ChildItem $logs -Filter *.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath $latest.FullName -Tail 100
```

O app também aceita `--log-check`, que imprime o diretório de logs e encerra sem abrir a interface:

```powershell
& $app --log-check
```

Para log detalhado da CLI, use `RUST_LOG`:

```powershell
$env:RUST_LOG = "debug"
& $uv search "teste" --library $lib --limit 5
Remove-Item Env:RUST_LOG
```

Arquivos úteis em caso de problema:

- `<biblioteca>\reindex-report.json` — última reindexação vetorial;
- `<biblioteca>\library.db` — catálogo (não edite à mão);
- `%LOCALAPPDATA%\UltraVision\logs` — logs diários do app;
- `dist\build-manifest.json` — hashes/versão do pacote instalado (veja o guia de release).

## 9. Rotina sugerida

1. Faça backup com `db backup` antes de upgrade, troca de modelos ou reindexação grande.
2. Deixe o app aberto para o watcher indexar mudanças incrementais; use `uv-cli index` para scans headless.
3. Depois de trocar o pack de modelos, rode `index reindex --vectors-only --ann` e `ann check`.
4. Verifique `db check` após restore, upgrade ou falha de energia.
5. Mantenha os originais: o UltraVision nunca os move nem apaga.

## 10. Limitações desta build

- A busca vetorial exata é o padrão; ANN é opt-in e precisa ser construída por espaço.
- `index reindex` só cobre vetores (`--vectors-only`); legendas, OCR, rostos, fala, FTS e cenas não são recalculados por esse comando.
- `uv-cli space` só consolida duplicatas exatas e exige hardlink no mesmo volume; quase duplicatas continuam exigindo decisão manual.
- O instalador 2.0.0 não é assinado (ADR-006); o SmartScreen pode avisar.
- Suporte a macOS está fora do escopo desta entrega.
