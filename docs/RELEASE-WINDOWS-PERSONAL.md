# UltraVision 2.0.0 — Release pessoal Windows

Guia de build, verificação, instalação e rollback do pacote **2.0.0** para uso pessoal no Windows x64.

> **Escopo:** [ADR-006](adr/ADR-006-personal-windows-v2-scope.md). O produto é local, sem distribuição pública, sem assinatura Authenticode, sem auto-update público e sem macOS. **Não redistribua** o instalador nem os pesos de modelo. Os pesos mantêm as licenças originais (o `buffalo_l` continua `LicenseRef-InsightFace-NonCommercial`).

## Resumo

| Item | Valor |
|---|---|
| Versão | `2.0.0` |
| Plataforma | Windows 10/11 x64 |
| Binários | `uv-app.exe` (interface) e `uv-cli.exe` (headless) |
| Instalação | `%LOCALAPPDATA%\Programs\UltraVision` |
| Dados do usuário | `%LOCALAPPDATA%\UltraVision` (biblioteca, cache, modelos, logs e `bin`) |
| Artefatos | `dist\UltraVision-Setup*.exe` + `dist\build-manifest.json` |
| Assinatura | Nenhuma (esperado neste escopo; o SmartScreen pode avisar) |
| Raiz do repositório | `E:\projetos\ultavision-max` |

## 1. Pré-requisitos

- **Windows x64** com PowerShell 5.1 ou PowerShell 7.
- **Git**, necessário para o `build-manifest.json` registrar o commit `HEAD`.
- **Rust 1.100.0** via `rustup` (o `rust-toolchain.toml` fixa a versão) com `rustfmt` e `clippy`.
- **MSVC Build Tools** com a carga “Desenvolvimento para desktop com C++” para linkar os binários.
- **Inno Setup 6** instalado (`ISCC.exe`). O script procura em:
  - `%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe`
  - `%ProgramFiles%\Inno Setup 6\ISCC.exe`
  - `%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe`
- **Modelos locais** em `models\` para as variantes offline:
  - `models\manifest.json`;
  - pesos `.onnx` reais (não stubs compactos);
  - `onnxruntime.dll` e `onnxruntime_providers_shared.dll`;
  - `models\cuda\` para a variante CUDA.
- Espaço livre em disco suficiente para `target\` e para `dist\` (as variantes offline somam vários GB).

Confira o ambiente:

```powershell
Set-Location E:\projetos\ultavision-max

rustc --version
cargo --version
git rev-parse --short HEAD

# Modelos offline
Test-Path .\models\manifest.json
@(Get-ChildItem .\models -Filter *.onnx -Recurse -File).Count

# Inno Setup 6
$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
$iscc
```

Provisione o pack local antes do build offline (a variante Online baixa no setup, mas o `.iss` ainda espera `models\manifest.json`):

```powershell
cargo run -p uv-cli -- setup --models-dir .\models --strict
# Para a variante CUDA, baixe também o bundle CUDA 13 + cuDNN 9:
cargo run -p uv-cli -- setup --models-dir .\models --bundle-cuda --strict
```

## 2. Gate local antes de empacotar

```powershell
cargo xtask ci-local
```

`ci-local` é o gate hermético: arquitetura, `fmt`, `clippy`, testes sem os `real_*` de GPU/pesos e orçamentos de benchmark. O `build-installer.ps1` executa esse gate por padrão. Para o gate completo, use `cargo xtask ci`.

Não empacote com o gate vermelho. `-SkipTests` existe apenas para reconstruir um pacote já validado e deve ser usado de forma consciente.

## 3. Build do pacote

```powershell
Set-Location E:\projetos\ultavision-max

# Opcional: evite artefatos antigos no pacote final
Remove-Item .\dist -Recurse -Force -ErrorAction SilentlyContinue

.\installer\build-installer.ps1 -Version 2.0.0 -Variant All
```

O script:

1. executa `cargo xtask ci-local` (salvo `-SkipTests`);
2. compila `uv-app` e `uv-cli` em release (`cargo build --release -p uv-app -p uv-cli`);
3. valida o bundle CUDA com `uv-cli setup --bundle-cuda --strict` quando necessário;
4. chama o `ISCC.exe` para cada variante;
5. grava bytes e SHA-256 em `dist\build-manifest.json`.

Variantes e saídas:

| `-Variant` | Artefato | Conteúdo |
|---|---|---|
| `DirectML` | `dist\UltraVision-Setup.exe` | Modelos + runtime DirectML/CPU |
| `Cuda` | `dist\UltraVision-Setup-CUDA.exe` | Modelos + runtime CUDA 13/cuDNN 9 |
| `Online` | `dist\UltraVision-Setup-Online.exe` | Instalador leve; baixa modelos no setup |
| `All` (padrão) | Os três acima | Pacote completo |

Opções úteis:

```powershell
# Recompilar apenas o instalador, reutilizando binários release já construídos
.\installer\build-installer.ps1 -Version 2.0.0 -Variant All -SkipTests -SkipBuild

# Somente a variante online
.\installer\build-installer.ps1 -Version 2.0.0 -Variant Online
```

O script **não altera** `Cargo.toml`. A versão do instalador vem de `-Version` (ou de `workspace.package.version` quando omitida).

## 4. Verificação de hashes e tamanhos

Execute o verificador de artefatos (o `-Variant All` produz as três variantes, então exija todas):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\verify-artifacts.ps1 -DistDir dist -RequireAllVariants
```

Para o gate de release, confirme também que o commit do manifesto é o `HEAD`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\verify-artifacts.ps1 -DistDir dist -RequireAllVariants -CheckGitHead
```

O verificador valida o manifesto, os SHA-256, os tamanhos, as variantes, o `SHA256SUMS.txt` e os orçamentos (Online ≤ 35 MiB; Full instalado ≤ 2,2 GiB). Ele cria o `SHA256SUMS.txt` quando ausente. Depois do smoke, com o app instalado, passe a medição real do diretório para substituir a estimativa:

```powershell
$installed = Join-Path $env:LOCALAPPDATA "Programs\UltraVision"
$fullBytes = (Get-ChildItem -LiteralPath $installed -Recurse -File | Measure-Object -Property Length -Sum).Sum

powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\verify-artifacts.ps1 `
    -DistDir dist -RequireAllVariants -FullInstalledBytes $fullBytes
```

O `dist\build-manifest.json` é a fonte primária:

```powershell
$manifest = Get-Content .\dist\build-manifest.json -Raw | ConvertFrom-Json
$manifest | Select-Object product, version, commit, timestampUtc
$manifest.artifacts | Format-Table variant, file, bytes, sha256, estimatedInstalledBytes
```

Reconferência manual de cada artefato:

```powershell
foreach ($artifact in $manifest.artifacts) {
    $path = Join-Path .\dist $artifact.file
    $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    $bytes = (Get-Item -LiteralPath $path).Length
    [pscustomobject]@{
        File      = $artifact.file
        HashOk    = ($hash -eq $artifact.sha256)
        BytesOk   = ($bytes -eq $artifact.bytes)
        Bytes     = $bytes
    }
}
```

Se `dist\SHA256SUMS.txt` existir, confira também:

```powershell
Get-Content .\dist\SHA256SUMS.txt
```

## 5. Instalação limpa e smoke test

O instalador é **por usuário**, instala em `%LOCALAPPDATA%\Programs\UltraVision` e preserva `%LOCALAPPDATA%\UltraVision`. O `AppId` é fixo e `UsePreviousAppDir=yes` mantém o diretório em upgrades. O instalador fecha `uv-app.exe`/`uv-cli.exe` em execução antes de substituir os binários.

> **Upgrade sem rede:** use a variante **Offline DirectML**. O `.iss` limpa `{app}\models` antes de copiar os arquivos; a variante Online não traz pesos e tentaria baixá-los novamente no setup.

### 5.1 Smoke automatizado

O script `installer\smoke-install.ps1` instala em um diretório temporário (`-DIR`), usa uma biblioteca e um `models` temporários e **não toca** em `%LOCALAPPDATA%\UltraVision`. Feche o UltraVision antes. Rode uma variante por vez:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\smoke-install.ps1 -Variant Online
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\smoke-install.ps1 -Variant Offline
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\smoke-install.ps1 -Variant CUDA
```

Para inspecionar o plano sem instalar, ou preservar os logs do workdir:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\smoke-install.ps1 -Variant Offline -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\smoke-install.ps1 -Variant Offline -KeepWorkDir
```

O smoke:

- instala em silêncio e confere `uv-app.exe`, `uv-cli.exe`, `setup-dependencies.ps1`, `models\manifest.json` e `unins000.exe`;
- executa `uv-cli --version` (com fallback para `--help`, pois o clap ainda não expõe versão) e `uv-cli setup --offline --json` na biblioteca temporária;
- valida `db check` e a integridade/foreign keys;
- reinstala por cima e confirma que a biblioteca temporária não mudou;
- desinstala e confirma que a biblioteca e o marcador continuam lá;
- mede o payload instalado e imprime o comando `verify-artifacts.ps1 -FullInstalledBytes ...` correspondente.

O workdir padrão é `%TEMP%\ultravision-smoke-*`; em caso de falha ele é mantido para diagnóstico (`install-1.log`, `install-2.log`).

### 5.2 Smoke manual em instalação real

Use uma máquina/diretório de teste limpo. Se já houver uma instalação, desinstale antes (preserve `%LOCALAPPDATA%\UltraVision`). Instalação silenciosa com log:

```powershell
$setup = ".\dist\UltraVision-Setup.exe"
$log = Join-Path $env:TEMP "ultravision-2.0.0-install.log"

$process = Start-Process -FilePath $setup -Wait -PassThru -ArgumentList @(
    "/VERYSILENT",
    "/SUPPRESSMSGBOXES",
    "/NORESTART",
    "/LOG=`"$log`""
)
if ($process.ExitCode -ne 0) { throw "Setup falhou: $($process.ExitCode)" }
```

Validação dos binários:

```powershell
$app = Join-Path $env:LOCALAPPDATA "Programs\UltraVision"

Test-Path (Join-Path $app "uv-app.exe")
Test-Path (Join-Path $app "uv-cli.exe")
Test-Path (Join-Path $app "models\manifest.json")

& (Join-Path $app "uv-cli.exe") --help
& (Join-Path $app "uv-app.exe") --log-check
```

`uv-app.exe --log-check` imprime o diretório de logs e encerra sem abrir a interface. Para abrir o app de verdade, execute `uv-app.exe` sem argumentos.

Desinstalação (a pasta de dados do usuário não é removida):

```powershell
$uninstaller = Join-Path $app "unins000.exe"
Start-Process -FilePath $uninstaller -Wait -ArgumentList @(
    "/VERYSILENT",
    "/SUPPRESSMSGBOXES",
    "/NORESTART"
)

Test-Path (Join-Path $env:LOCALAPPDATA "UltraVision")
```

## 6. Hotfix de remoção de pasta

Se a remoção de uma pasta falhar com `FOREIGN KEY constraint failed`, aplique o hotfix portátil
`dist\UltraVision-2.0.0-hotfix-f8e1e43.zip`:

```powershell
# feche uv-app.exe e uv-cli.exe
Expand-Archive .\dist\UltraVision-2.0.0-hotfix-f8e1e43.zip -DestinationPath .\dist\hotfix
powershell -NoProfile -ExecutionPolicy Bypass -File .\dist\hotfix\apply-hotfix.ps1
```

O script faz backup dos binários em `backup-<timestamp>`. Depois, remova a pasta antiga pela
interface e reindexe. Detalhes e comandos de reindexação estão no README do hotfix.

## 7. Upgrade 1.0.10 → 2.0.0

O upgrade é feito por cima da instalação 1.0.10; o `AppId` fixo mantém o diretório e os dados. Guarde o instalador 1.0.10 em uma pasta separada (o build 2.0.0 sobrescreve `dist\UltraVision-Setup.exe`) e faça backup **com a CLI 1.0.10** antes de executar o instalador 2.0.0, porque o próprio instalador roda `setup-dependencies.ps1` → `uv-cli setup` e aplica as migrações de schema durante a instalação.

```powershell
$lib = Join-Path $env:LOCALAPPDATA "UltraVision\libraries\default"
$backupDir = Join-Path $env:USERPROFILE "Documents\UltraVision-Backups"
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null

# Ainda com a 1.0.10 instalada
$oldCli = Join-Path $env:LOCALAPPDATA "Programs\UltraVision\uv-cli.exe"
& $oldCli db check --library $lib --json
& $oldCli db backup --library $lib --out "$backupDir\pre-2.0.0.db"
```

Depois instale o 2.0.0 (GUI ou linha de comando) e valide:

```powershell
$cli = Join-Path $env:LOCALAPPDATA "Programs\UltraVision\uv-cli.exe"
& $cli db check --library $lib --json
& $cli index generation list --library $lib --json
```

`db check` aplica migrações idempotentes e roda `integrity_check`/`foreign_key_check`. Confirme na interface que a biblioteca abriu, que as contagens estão corretas e que busca, tags e favoritos continuam funcionando.

## 8. Rollback para 1.0.10

O rollback exige o backup feito **antes** do upgrade. O `db restore` só aceita backup com o schema esperado pela build que executa o comando; um backup criado pela 2.0.0 não restaura na 1.0.10.

1. Feche o UltraVision.
2. Desinstale a 2.0.0 (Configurações → Aplicativos, ou `unins000.exe`).
3. Reinstale o instalador 1.0.10 preservado.
4. Restaure o backup pré-upgrade com a CLI 1.0.10:

```powershell
$lib = Join-Path $env:LOCALAPPDATA "UltraVision\libraries\default"
$backupDir = Join-Path $env:USERPROFILE "Documents\UltraVision-Backups"
$oldCli = Join-Path $env:LOCALAPPDATA "Programs\UltraVision\uv-cli.exe"

& $oldCli db restore --library $lib --backup "$backupDir\pre-2.0.0.db" --force
& $oldCli db check --library $lib --json
```

A desinstalação remove os binários e `{app}\models`, mas **não** remove `%LOCALAPPDATA%\UltraVision`. Ainda assim, mantenha o backup até validar o rollback.

## 9. Logs e artefatos

| O que | Onde |
|---|---|
| Manifesto do build | `dist\build-manifest.json` |
| Hashes em texto | `dist\SHA256SUMS.txt` (criado/validado por `verify-artifacts.ps1`) |
| Log do instalador (smoke) | `%TEMP%\ultravision-smoke-*\install-1.log` e `install-2.log` (mantidos em falha ou com `-KeepWorkDir`) |
| Log do instalador (manual) | caminho passado em `/LOG=...` (ex.: `%TEMP%\ultravision-2.0.0-install.log`) |
| Logs do app | `%LOCALAPPDATA%\UltraVision\logs` (diário, rotação de 14 arquivos) |
| Relatório de reindexação | `<biblioteca>\reindex-report.json` |
| Backups do banco | diretório escolhido em `db backup --out` |
| Binários instalados | `%LOCALAPPDATA%\Programs\UltraVision` |
| Dados do usuário | `%LOCALAPPDATA%\UltraVision` |

Para diagnosticar a instalação, guarde o log do Inno Setup, o `build-manifest.json`, o SHA-256 do `.exe` usado e a saída de `uv-cli db check --json`.

## 10. Checklist de release

- [ ] `cargo xtask ci-local` verde.
- [ ] `build-installer.ps1 -Version 2.0.0 -Variant All` concluído.
- [ ] `verify-artifacts.ps1 -DistDir dist -RequireAllVariants -CheckGitHead` verde.
- [ ] Hashes e tamanhos dos três artefatos conferem com o manifesto.
- [ ] Instalação limpa validada; `uv-cli.exe --help` e `uv-app.exe --log-check` executam.
- [ ] Upgrade 1.0.10 → 2.0.0 validado com backup prévio e `db check` verde.
- [ ] Rollback para 1.0.10 validado com restore do backup.
- [ ] `%LOCALAPPDATA%\UltraVision` preservado após upgrade, rollback e desinstalação.
- [ ] Manifesto registra o commit e a versão `2.0.0`.
- [ ] Nenhum artefato foi redistribuído.
