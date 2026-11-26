<#
.SYNOPSIS
    Smoke test de instalacao/desinstalacao do instalador Windows do UltraVision.

.DESCRIPTION
    Executa o instalador Inno Setup em modo silencioso dentro de um diretorio
    temporario e valida o ciclo de vida sem tocar na biblioteca real do usuario:

      1. instala com /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR=<temp>;
      2. confere os binarios, executa `uv-cli --version` (com fallback conhecido)
         e `uv-cli setup --offline` numa biblioteca temporaria;
      3. valida o banco com `uv-cli db check --json`;
      4. reinstala por cima no mesmo diretorio e confirma que a biblioteca
         temporaria nao mudou;
      5. desinstala e confirma que a biblioteca e o marcador continuam la.

    O instalador recebe ULTRAVISION_SMOKE=1. O ultravision.iss usa essa
    variavel para pular setup-dependencies.ps1, o taskkill de processos e as
    entradas [Icons]: sem isso, um /DIR temporario ainda gravaria em
    %LOCALAPPDATA%\UltraVision, baixaria modelos, alteraria o PATH do usuario
    e criaria/removeria atalhos reais.

    O AppId e o mesmo do produto, portanto o instalador silencioso sobrescreve
    a chave HKCU de Apps & Features. Se ela existir antes do teste, o smoke
    exporta com reg.exe e restaura apos a desinstalacao; se nao existir,
    confirma que o uninstaller removeu a chave.

    Nada e executado contra a biblioteca real. O diretorio de trabalho e sempre
    um subdiretorio unico `ultravision-smoke-*`; em caso de falha ele e mantido
    para diagnostico. Em sucesso, e removido, salvo -KeepWorkDir.

    Limitacao conhecida: uv-cli ainda nao expoe `--version` (clap sem
    version=). O script executa o comando, aceita a mensagem de argumento
    desconhecido como gap e valida `--help`; use -RequireCliVersion para
    transformar o gap em falha quando o binario for corrigido.

.PARAMETER SetupPath
    Caminho do instalador .exe. Se omitido, procura em dist\ conforme -Variant.

.PARAMETER Variant
    Auto (padrao), Online, Offline ou CUDA. Auto prefere Online, depois
    Offline-DirectML, depois CUDA.

.PARAMETER WorkDir
    Diretorio base para o subdiretorio temporario. Padrao: %TEMP%.

.PARAMETER ExpectedVersion
    Versao esperada no VersionInfo do instalador e em `uv-cli --version`.
    Padrao: 2.0.0. Use "" para nao exigir.

.PARAMETER InstallerTimeoutSeconds
    Timeout de cada execucao do instalador/desinstalador. Padrao: 900.

.PARAMETER CommandTimeoutSeconds
    Timeout de cada comando uv-cli. Padrao: 300.

.PARAMETER RequireCliVersion
    Falha se `uv-cli --version` nao for suportado (hoje e um gap conhecido).

.PARAMETER DryRun
    Resolve o instalador e imprime o plano sem instalar nem criar diretorios.

.PARAMETER KeepWorkDir
    Mantem o diretorio temporario mesmo em sucesso (logs e biblioteca).

.PARAMETER Help
    Mostra esta ajuda e sai com 0.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File installer\smoke-install.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File installer\smoke-install.ps1 -Variant Offline -ExpectedVersion 2.0.0

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File installer\smoke-install.ps1 -SetupPath dist\UltraVision-Setup-Online.exe -DryRun

.NOTES
    Codigos de saida: 0 sucesso; 1 falha do smoke; 2 uso/instalador ausente.
    Feche o UltraVision antes de rodar: o instalador usa AppMutex e o smoke nao
    mata processos do usuario.
#>
[CmdletBinding()]
param(
    [Alias("Installer")]
    [string]$SetupPath = "",
    [ValidateSet("Auto", "Online", "Offline", "CUDA")]
    [string]$Variant = "Auto",
    [string]$WorkDir = "",
    [string]$ExpectedVersion = "2.0.0",
    [int]$InstallerTimeoutSeconds = 900,
    [int]$CommandTimeoutSeconds = 300,
    [switch]$RequireCliVersion,
    [switch]$DryRun,
    [switch]$KeepWorkDir,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @'
UltraVision smoke install

Usage:
  powershell -NoProfile -ExecutionPolicy Bypass -File installer\smoke-install.ps1 [opcoes]

Opcoes:
  -SetupPath <exe>             instalador explicito (senao procura em dist\)
  -Variant Auto|Online|Offline|CUDA
  -WorkDir <dir>               base do diretorio temporario (padrao %TEMP%)
  -ExpectedVersion 2.0.0       versao esperada ("" ignora)
  -InstallerTimeoutSeconds 900
  -CommandTimeoutSeconds 300
  -RequireCliVersion           exige que `uv-cli --version` funcione
  -DryRun                      apenas resolve e imprime o plano
  -KeepWorkDir                 preserva logs/biblioteca apos sucesso
  -Help                        esta ajuda

Ciclo testado:
  instala -> uv-cli --version/setup/db check -> reinstala -> desinstala
  A biblioteca temporaria e um marcador devem sobreviver a reinstalacao e a
  desinstalacao. O diretorio %LOCALAPPDATA%\UltraVision nao e usado.
  Atalhos sao pulados via ULTRAVISION_SMOKE e a chave HKCU de Apps & Features
  existente e salva/restaurada com reg.exe.

Saida:
  0 sucesso; 1 falha; 2 uso/instalador ausente.
'@
    exit 0
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
# Manter em sincronia com AppId de installer\ultravision.iss.
$UninstallKeyPath = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{8D6D4A7E-5D9F-4C4B-9C4E-3A1F0E8B2D01}_is1'
$UninstallKeyRegPath = 'HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\{8D6D4A7E-5D9F-4C4B-9C4E-3A1F0E8B2D01}_is1'

function Stop-Usage {
    param([string]$Message)
    Write-Host "[FAIL] $Message" -ForegroundColor Red
    exit 2
}

function Assert-File {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,
        [Parameter(Mandatory = $true)]
        [string]$Label
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Label ausente: $Path"
    }
}

function Assert-UnderRoot {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,
        [Parameter(Mandatory = $true)]
        [string]$Root
    )
    $fullPath = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    $fullRoot = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    if (-not ($fullPath.Equals($fullRoot, [System.StringComparison]::OrdinalIgnoreCase))) {
        if (-not $fullPath.StartsWith($fullRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Caminho fora do diretorio de trabalho: $Path (root: $Root)"
        }
    }
}

function Get-Field {
    param(
        [Parameter(Mandatory = $true)]
        $Object,
        [Parameter(Mandatory = $true)]
        [string]$Name
    )
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property) {
        return $null
    }
    return $property.Value
}

function ConvertTo-ArgumentString {
    param([string[]]$Arguments)
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($argument in $Arguments) {
        if ($null -eq $argument -or $argument.Length -eq 0) {
            $parts.Add('""')
            continue
        }
        if ($argument -match '[\s"]') {
            $escaped = [regex]::Replace($argument, '(\\*)"', '$1$1\"')
            $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
            $parts.Add('"' + $escaped + '"')
        } else {
            $parts.Add($argument)
        }
    }
    return ($parts -join ' ')
}

function Format-Output {
    param([string]$Text)
    if ($null -eq $Text) {
        return ""
    }
    $trimmed = $Text.Trim()
    if ($trimmed.Length -gt 4000) {
        return $trimmed.Substring(0, 4000) + "`n[... truncado ...]"
    }
    return $trimmed
}

function Invoke-Exe {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [string[]]$Arguments = @(),
        [int]$TimeoutSeconds = 300,
        [string]$WorkingDirectory = ""
    )

    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $FilePath
    $startInfo.Arguments = ConvertTo-ArgumentString -Arguments $Arguments
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    if (-not [string]::IsNullOrWhiteSpace($WorkingDirectory)) {
        $startInfo.WorkingDirectory = $WorkingDirectory
    }

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo
    [void]$process.Start()
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()

    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        try {
            $process.Kill()
        } catch {
        }
        throw "Processo excedeu ${TimeoutSeconds}s: $FilePath $($Arguments -join ' ')"
    }
    $process.WaitForExit()

    return [pscustomobject][ordered]@{
        ExitCode = $process.ExitCode
        StdOut = $stdoutTask.GetAwaiter().GetResult()
        StdErr = $stderrTask.GetAwaiter().GetResult()
        CommandLine = ("$FilePath " + ($Arguments -join ' '))
    }
}

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Test-VersionMatches {
    param(
        [string]$Actual,
        [string]$Expected
    )
    if ([string]::IsNullOrWhiteSpace($Expected)) {
        return $true
    }
    $actualText = $Actual.Trim()
    $expectedText = $Expected.Trim()
    if ($actualText -eq $expectedText) {
        return $true
    }
    if ($actualText.StartsWith($expectedText + ".", [System.StringComparison]::Ordinal)) {
        $rest = $actualText.Substring($expectedText.Length + 1)
        return ($rest -match '^0+(\.0+)*$')
    }
    return $false
}

function Wait-ForFileRemoval {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,
        [int]$TimeoutSeconds = 120
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Path -LiteralPath $Path)) {
            return $true
        }
        Start-Sleep -Milliseconds 500
    }
    return (-not (Test-Path -LiteralPath $Path))
}

function Backup-UninstallKey {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $UninstallKeyPath)) {
        return $null
    }
    $result = Invoke-Exe -FilePath "reg.exe" -Arguments @("export", $UninstallKeyRegPath, $Path, "/y") -TimeoutSeconds 60
    if ($result.ExitCode -ne 0) {
        throw "Falha ao exportar a chave de desinstalacao existente (exit $($result.ExitCode)): $(Format-Output ($result.StdOut + "`n" + $result.StdErr))"
    }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "reg export nao criou $Path"
    }
    return $Path
}

function Restore-UninstallKey {
    param(
        [string]$BackupPath,
        [bool]$HadKey,
        [Parameter(Mandatory = $true)][string]$InstallRoot
    )

    # O uninstaller pode concluir a remocao da chave alguns instantes depois
    # do processo principal; espera curta antes de decidir.
    $deadline = (Get-Date).AddSeconds(10)
    while ((Test-Path -LiteralPath $UninstallKeyPath) -and ((Get-Date) -lt $deadline)) {
        Start-Sleep -Milliseconds 250
    }

    $keyExists = Test-Path -LiteralPath $UninstallKeyPath
    $keyLooksLikeSmoke = $false
    if ($keyExists) {
        $keyProps = Get-ItemProperty -LiteralPath $UninstallKeyPath -ErrorAction SilentlyContinue
        $installLocation = ""
        if ($null -ne $keyProps) {
            $locationProperty = $keyProps.PSObject.Properties['InstallLocation']
            if ($null -ne $locationProperty) {
                $installLocation = [string]$locationProperty.Value
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($installLocation)) {
            $keyLooksLikeSmoke = $installLocation.TrimEnd('\').StartsWith(
                [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\'),
                [System.StringComparison]::OrdinalIgnoreCase)
        }
    }

    if ($HadKey) {
        if ($keyLooksLikeSmoke) {
            Remove-Item -LiteralPath $UninstallKeyPath -Recurse -Force
            $keyExists = $false
        }
        if (-not $keyExists) {
            $result = Invoke-Exe -FilePath "reg.exe" -Arguments @("import", $BackupPath) -TimeoutSeconds 60
            if ($result.ExitCode -ne 0) {
                throw "Falha ao restaurar a chave de desinstalacao anterior (exit $($result.ExitCode)): $(Format-Output ($result.StdOut + "`n" + $result.StdErr))"
            }
            if (-not (Test-Path -LiteralPath $UninstallKeyPath)) {
                throw "A chave de desinstalacao anterior nao reapareceu apos reg import"
            }
            Write-Host "  [OK] chave de desinstalacao anterior restaurada" -ForegroundColor Green
        } else {
            Write-Host "  [OK] chave de desinstalacao anterior preservada" -ForegroundColor Green
        }
    } else {
        if ($keyLooksLikeSmoke) {
            Remove-Item -LiteralPath $UninstallKeyPath -Recurse -Force
            $keyExists = Test-Path -LiteralPath $UninstallKeyPath
        }
        if ($keyExists) {
            throw "Desinstalacao deixou a chave HKCU de desinstalacao no registro"
        }
        Write-Host "  [OK] chave de desinstalacao de smoke removida" -ForegroundColor Green
    }
}

function Resolve-SetupPath {
    if (-not [string]::IsNullOrWhiteSpace($SetupPath)) {
        $candidate = $SetupPath
        if (-not [System.IO.Path]::IsPathRooted($candidate)) {
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return (Resolve-Path -LiteralPath $candidate).Path
            }
            $candidate = Join-Path $RepoRoot $SetupPath
        }
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            Stop-Usage "Instalador nao encontrado: $SetupPath"
        }
        return (Resolve-Path -LiteralPath $candidate).Path
    }

    $distPath = Join-Path $RepoRoot "dist"
    $candidates = @()
    switch ($Variant) {
        "Online" { $candidates = @("UltraVision-Setup-Online.exe") }
        "Offline" { $candidates = @("UltraVision-Setup.exe") }
        "CUDA" { $candidates = @("UltraVision-Setup-CUDA.exe") }
        default {
            $candidates = @(
                "UltraVision-Setup-Online.exe",
                "UltraVision-Setup.exe",
                "UltraVision-Setup-CUDA.exe"
            )
        }
    }

    foreach ($name in $candidates) {
        $candidate = Join-Path $distPath $name
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    Stop-Usage "Nenhum instalador encontrado em $distPath para a variante '$Variant'. Rode build-installer.ps1 ou use -SetupPath."
}

try {
    $setup = Resolve-SetupPath
    $setupItem = Get-Item -LiteralPath $setup
    $fileVersion = ""
    try {
        $fileVersion = ([string]$setupItem.VersionInfo.FileVersion).Trim()
    } catch {
        $fileVersion = ""
    }

    $setupSizeMb = [math]::Round($setupItem.Length / 1MB, 2)
    Write-Host "=== UltraVision smoke install ===" -ForegroundColor Cyan
    Write-Host "Instalador: $setup ($setupSizeMb MiB, FileVersion='$fileVersion', variante=$Variant)"

    if (-not [string]::IsNullOrWhiteSpace($ExpectedVersion) -and -not [string]::IsNullOrWhiteSpace($fileVersion)) {
        if (-not (Test-VersionMatches -Actual $fileVersion -Expected $ExpectedVersion)) {
            Stop-Usage "VersionInfo do instalador e '$fileVersion', esperado '$ExpectedVersion'. Recompile com -Version $ExpectedVersion."
        }
    } elseif (-not [string]::IsNullOrWhiteSpace($ExpectedVersion)) {
        Write-Warning "Instalador sem VersionInfo; nao e possivel comparar com $ExpectedVersion."
    }

    $baseDir = if ([string]::IsNullOrWhiteSpace($WorkDir)) { $env:TEMP } else { $WorkDir }
    if (-not (Test-Path -LiteralPath $baseDir)) {
        New-Item -ItemType Directory -Path $baseDir -Force | Out-Null
    }
    if (-not (Test-Path -LiteralPath $baseDir -PathType Container)) {
        Stop-Usage "WorkDir nao e um diretorio: $baseDir"
    }
    $baseDir = (Resolve-Path -LiteralPath $baseDir).Path
    $stamp = [DateTime]::UtcNow.ToString("yyyyMMdd-HHmmss")
    $workRoot = Join-Path $baseDir ("ultravision-smoke-" + $stamp + "-" + $PID)
    if (Test-Path -LiteralPath $workRoot) {
        $workRoot = Join-Path $baseDir ("ultravision-smoke-" + $stamp + "-" + $PID + "-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    }

    $installDir = Join-Path $workRoot "app"
    $libraryDir = Join-Path $workRoot "library"
    $modelsDir = Join-Path $workRoot "models"

    Assert-UnderRoot -Path $installDir -Root $workRoot
    Assert-UnderRoot -Path $libraryDir -Root $workRoot
    Assert-UnderRoot -Path $modelsDir -Root $workRoot

    if ($DryRun) {
        Write-Host ""
        Write-Host "[DRY-RUN] Nenhum arquivo sera instalado ou removido." -ForegroundColor Yellow
        Write-Host "  workRoot:   $workRoot"
        Write-Host "  installDir: $installDir"
        Write-Host "  library:    $libraryDir"
        Write-Host "  models:     $modelsDir"
        Write-Host "  args:       /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP- /NOICONS /MERGETASKS=!desktopicon /DIR=$installDir"
        Write-Host "  env:        ULTRAVISION_SMOKE=1 (pula setup-dependencies/taskkill/icons)"
        Write-Host "  registry:   backup/restore de $UninstallKeyPath"
        exit 0
    }

    $running = @(Get-Process -Name "uv-app", "uv-cli" -ErrorAction SilentlyContinue)
    if ($running.Count -gt 0) {
        $names = ($running | Select-Object -ExpandProperty ProcessName -Unique) -join ", "
        Stop-Usage "$names em execucao. Feche o UltraVision antes do smoke (o script nao mata processos do usuario)."
    }

    $previousSmoke = $env:ULTRAVISION_SMOKE
    $env:ULTRAVISION_SMOKE = "1"
    $script:Success = $false
    $script:InstallStarted = $false
    $script:RegistryRestored = $false
    $script:HadUninstallKey = $false
    $script:UninstallKeyBackup = $null

    try {
        New-Item -ItemType Directory -Path $workRoot -Force | Out-Null
        New-Item -ItemType Directory -Path $libraryDir -Force | Out-Null
        New-Item -ItemType Directory -Path $modelsDir -Force | Out-Null
        Write-Host "WorkDir: $workRoot" -ForegroundColor DarkGray

        # O AppId e o mesmo do produto real: o instalador silencioso sobrescreve
        # a chave de Apps & Features. Salva e restaura para nao perder a entrada
        # de uma instalacao anterior na mesma maquina.
        $script:HadUninstallKey = Test-Path -LiteralPath $UninstallKeyPath
        if ($script:HadUninstallKey) {
            $backupPath = Join-Path $workRoot "uninstall-key-before.reg"
            $script:UninstallKeyBackup = Backup-UninstallKey -Path $backupPath
            Write-Host "  [INFO] chave de desinstalacao anterior salva em $backupPath" -ForegroundColor DarkGray
        }

        $installArgs = @(
            "/VERYSILENT",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            "/SP-",
            "/NOICONS",
            "/MERGETASKS=!desktopicon",
            ("/DIR=" + $installDir),
            ("/LOG=" + (Join-Path $workRoot "install-1.log"))
        )

        Write-Host ""
        Write-Host "[1/8] Instalacao limpa em diretorio temporario..." -ForegroundColor Yellow
        $script:InstallStarted = $true
        $firstInstall = Invoke-Exe -FilePath $setup -Arguments $installArgs -TimeoutSeconds $InstallerTimeoutSeconds
        if ($firstInstall.ExitCode -ne 0) {
            throw "Instalador falhou (exit $($firstInstall.ExitCode)). Log: $(Join-Path $workRoot 'install-1.log')`n$(Format-Output $firstInstall.StdErr)"
        }
        Write-Host "  [OK] instalador exit=0" -ForegroundColor Green

        $appExe = Join-Path $installDir "uv-app.exe"
        $cliExe = Join-Path $installDir "uv-cli.exe"
        $uninstaller = Join-Path $installDir "unins000.exe"

        Write-Host ""
        Write-Host "[2/8] Payload instalado..." -ForegroundColor Yellow
        Assert-File -Path $appExe -Label "uv-app.exe"
        Assert-File -Path $cliExe -Label "uv-cli.exe"
        Assert-File -Path (Join-Path $installDir "setup-dependencies.ps1") -Label "setup-dependencies.ps1"
        Assert-File -Path (Join-Path $installDir "models\manifest.json") -Label "models\manifest.json"
        Assert-File -Path $uninstaller -Label "unins000.exe"

        $installerLeaf = Split-Path -Leaf $setup
        $isOnlineInstaller = $installerLeaf -ieq "UltraVision-Setup-Online.exe"
        if (-not $isOnlineInstaller) {
            $modelFiles = @(Get-ChildItem -LiteralPath (Join-Path $installDir "models") -Filter "*.onnx" -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 10240 })
            if ($modelFiles.Count -eq 0) {
                throw "Instalador Offline sem pesos .onnx reais (>10 KiB) em {app}\models"
            }
            if ($installerLeaf -ieq "UltraVision-Setup-CUDA.exe") {
                $cudaFiles = @(Get-ChildItem -LiteralPath (Join-Path $installDir "models\cuda") -File -Recurse -ErrorAction SilentlyContinue)
                if ($cudaFiles.Count -eq 0) {
                    throw "Instalador CUDA sem arquivos no bundle models\cuda"
                }
            }
            Write-Host ("  [OK] payload offline com {0} peso(s) .onnx real(is)" -f $modelFiles.Count) -ForegroundColor Green
        }
        Write-Host "  [OK] uv-app.exe, uv-cli.exe, setup-dependencies.ps1, models\manifest.json, unins000.exe" -ForegroundColor Green

        Write-Host ""
        Write-Host "[3/8] uv-cli --version..." -ForegroundColor Yellow
        $versionResult = Invoke-Exe -FilePath $cliExe -Arguments @("--version") -TimeoutSeconds $CommandTimeoutSeconds
        $versionText = (($versionResult.StdOut + "`n" + $versionResult.StdErr).Trim())
        if ($versionResult.ExitCode -eq 0) {
            if (-not [string]::IsNullOrWhiteSpace($ExpectedVersion) -and ($versionText -notmatch [regex]::Escape($ExpectedVersion))) {
                throw "uv-cli --version respondeu '$versionText', esperado '$ExpectedVersion'"
            }
            Write-Host "  [OK] uv-cli --version: $versionText" -ForegroundColor Green
        } elseif ($versionText -match "unexpected argument '--version'") {
            if ($RequireCliVersion) {
                throw "uv-cli --version nao e suportado e -RequireCliVersion foi informado. Adicione version= ao clap em crates/uv-cli/src/cli.rs."
            }
            Write-Warning "uv-cli ainda nao expoe --version (gap conhecido). Validando --help como fallback."
            $helpResult = Invoke-Exe -FilePath $cliExe -Arguments @("--help") -TimeoutSeconds $CommandTimeoutSeconds
            $helpText = (($helpResult.StdOut + "`n" + $helpResult.StdErr).Trim())
            if ($helpResult.ExitCode -ne 0) {
                throw "uv-cli --help falhou (exit $($helpResult.ExitCode)): $(Format-Output $helpText)"
            }
            if ($helpText -notmatch "UltraVision") {
                throw "uv-cli --help nao parece ser o binario UltraVision: $(Format-Output $helpText)"
            }
            Write-Host "  [OK] uv-cli --help respondeu (fallback de versao)" -ForegroundColor Green
        } else {
            throw "uv-cli --version falhou (exit $($versionResult.ExitCode)): $(Format-Output $versionText)"
        }

        Write-Host ""
        Write-Host "[4/8] uv-cli setup em biblioteca temporaria..." -ForegroundColor Yellow
        $setupResult = Invoke-Exe -FilePath $cliExe -Arguments @(
            "setup",
            "--library", $libraryDir,
            "--models-dir", $modelsDir,
            "--offline",
            "--json"
        ) -TimeoutSeconds $CommandTimeoutSeconds
        if ($setupResult.ExitCode -ne 0) {
            throw "uv-cli setup falhou (exit $($setupResult.ExitCode)): $(Format-Output ($setupResult.StdOut + "`n" + $setupResult.StdErr))"
        }
        try {
            $setupJson = $setupResult.StdOut | ConvertFrom-Json
        } catch {
            throw "uv-cli setup --json retornou JSON invalido: $(Format-Output $setupResult.StdOut)"
        }
        if ([string](Get-Field -Object $setupJson -Name "library_db") -eq "") {
            throw "uv-cli setup nao reportou library_db"
        }
        if ([bool](Get-Field -Object $setupJson -Name "integrity_ok") -ne $true) {
            throw "uv-cli setup reportou integrity_ok=false"
        }
        if ([bool](Get-Field -Object $setupJson -Name "foreign_keys_ok") -ne $true) {
            throw "uv-cli setup reportou foreign_keys_ok=false"
        }
        $downloads = Get-Field -Object $setupJson -Name "downloaded_count"
        if ($null -ne $downloads -and [int]$downloads -ne 0) {
            throw "uv-cli setup --offline baixou $downloads arquivo(s); esperado 0"
        }
        Assert-File -Path (Join-Path $libraryDir "library.db") -Label "library.db"
        Write-Host "  [OK] setup offline criou a biblioteca sem download" -ForegroundColor Green

        Write-Host ""
        Write-Host "[5/8] uv-cli db check..." -ForegroundColor Yellow
        $dbResult = Invoke-Exe -FilePath $cliExe -Arguments @(
            "db", "check",
            "--library", $libraryDir,
            "--json"
        ) -TimeoutSeconds $CommandTimeoutSeconds
        if ($dbResult.ExitCode -ne 0) {
            throw "uv-cli db check falhou (exit $($dbResult.ExitCode)): $(Format-Output ($dbResult.StdOut + "`n" + $dbResult.StdErr))"
        }
        try {
            $dbJson = $dbResult.StdOut | ConvertFrom-Json
        } catch {
            throw "uv-cli db check --json retornou JSON invalido: $(Format-Output $dbResult.StdOut)"
        }
        if ([bool](Get-Field -Object $dbJson -Name "integrity_ok") -ne $true) {
            throw "db check: integrity_ok=false"
        }
        if ([bool](Get-Field -Object $dbJson -Name "foreign_keys_ok") -ne $true) {
            throw "db check: foreign_keys_ok=false"
        }
        $schemaVersion = Get-Field -Object $dbJson -Name "schema_version"
        if ($null -eq $schemaVersion -or [int]$schemaVersion -lt 10) {
            throw "db check: schema_version inesperada: $schemaVersion"
        }
        Write-Host "  [OK] integrity=ok foreign_keys=ok schema_v=$schemaVersion journal=$((Get-Field -Object $dbJson -Name 'journal_mode'))" -ForegroundColor Green

        $dbPath = Join-Path $libraryDir "library.db"
        $markerPath = Join-Path $libraryDir "smoke-marker.txt"
        $markerValue = [guid]::NewGuid().ToString("N")
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($markerPath, $markerValue, $utf8NoBom)
        $dbHashBefore = Get-Sha256 -Path $dbPath
        $dbBytesBefore = (Get-Item -LiteralPath $dbPath).Length
        Write-Host "  [OK] marcador criado; library.db=$dbBytesBefore bytes sha256=$($dbHashBefore.Substring(0, 12))..." -ForegroundColor Green

        $installedBytes = 0
        $payloadSum = (Get-ChildItem -LiteralPath $installDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
        if ($null -ne $payloadSum) {
            $installedBytes = [long]$payloadSum
        }

        Write-Host ""
        Write-Host "[6/8] Reinstalacao por cima..." -ForegroundColor Yellow
        $reinstallArgs = @(
            "/VERYSILENT",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            "/SP-",
            "/NOICONS",
            "/MERGETASKS=!desktopicon",
            ("/DIR=" + $installDir),
            ("/LOG=" + (Join-Path $workRoot "install-2.log"))
        )
        $secondInstall = Invoke-Exe -FilePath $setup -Arguments $reinstallArgs -TimeoutSeconds $InstallerTimeoutSeconds
        if ($secondInstall.ExitCode -ne 0) {
            throw "Reinstalacao falhou (exit $($secondInstall.ExitCode)). Log: $(Join-Path $workRoot 'install-2.log')`n$(Format-Output $secondInstall.StdErr)"
        }
        Assert-File -Path $appExe -Label "uv-app.exe (reinstall)"
        Assert-File -Path $cliExe -Label "uv-cli.exe (reinstall)"
        Assert-File -Path $uninstaller -Label "unins000.exe (reinstall)"

        $dbHashAfterReinstall = Get-Sha256 -Path $dbPath
        if ($dbHashAfterReinstall -ne $dbHashBefore) {
            throw "Reinstalacao alterou a biblioteca temporaria (sha256 $dbHashBefore -> $dbHashAfterReinstall)"
        }
        $markerAfterReinstall = [System.IO.File]::ReadAllText($markerPath).Trim()
        if ($markerAfterReinstall -ne $markerValue) {
            throw "Reinstalacao removeu/alterou o marcador da biblioteca"
        }
        $dbResult2 = Invoke-Exe -FilePath $cliExe -Arguments @("db", "check", "--library", $libraryDir, "--json") -TimeoutSeconds $CommandTimeoutSeconds
        if ($dbResult2.ExitCode -ne 0) {
            throw "db check apos reinstalacao falhou (exit $($dbResult2.ExitCode)): $(Format-Output ($dbResult2.StdOut + "`n" + $dbResult2.StdErr))"
        }
        # db check reabre o banco em RW e pode fazer checkpoint do WAL; a
        # comparacao da desinstalacao parte deste estado pos-checagem.
        $dbHashBeforeUninstall = Get-Sha256 -Path $dbPath
        Write-Host "  [OK] reinstalacao preservou a biblioteca e o binario respondeu" -ForegroundColor Green

        Write-Host ""
        Write-Host "[7/8] Desinstalacao..." -ForegroundColor Yellow
        $uninstallArgs = @(
            "/VERYSILENT",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            ("/LOG=" + (Join-Path $workRoot "uninstall.log"))
        )
        $uninstallResult = Invoke-Exe -FilePath $uninstaller -Arguments $uninstallArgs -TimeoutSeconds $InstallerTimeoutSeconds
        if ($uninstallResult.ExitCode -ne 0) {
            throw "Desinstalador falhou (exit $($uninstallResult.ExitCode)). Log: $(Join-Path $workRoot 'uninstall.log')`n$(Format-Output $uninstallResult.StdErr)"
        }
        if (-not (Wait-ForFileRemoval -Path $appExe -TimeoutSeconds 120)) {
            throw "uv-app.exe continua instalado apos a desinstalacao: $appExe"
        }
        if (-not (Wait-ForFileRemoval -Path $uninstaller -TimeoutSeconds 60)) {
            Write-Warning "unins000.exe ainda presente apos a desinstalacao: $uninstaller"
        }
        if (Test-Path -LiteralPath $installDir) {
            $leftovers = @(Get-ChildItem -LiteralPath $installDir -Force -ErrorAction SilentlyContinue)
            if ($leftovers.Count -gt 0) {
                $names = ($leftovers | Select-Object -ExpandProperty Name) -join ", "
                throw "Desinstalacao deixou arquivos em ${installDir}: $names"
            }
        }

        Restore-UninstallKey -BackupPath $script:UninstallKeyBackup -HadKey $script:HadUninstallKey -InstallRoot $installDir
        $script:RegistryRestored = $true

        Write-Host ""
        Write-Host "[8/8] Preservacao da biblioteca..." -ForegroundColor Yellow
        Assert-File -Path $dbPath -Label "library.db apos desinstalacao"
        Assert-File -Path $markerPath -Label "smoke-marker.txt apos desinstalacao"
        if (-not (Test-Path -LiteralPath (Join-Path $libraryDir "cache") -PathType Container)) {
            throw "Desinstalacao removeu o cache da biblioteca temporaria"
        }
        $markerAfterUninstall = [System.IO.File]::ReadAllText($markerPath).Trim()
        if ($markerAfterUninstall -ne $markerValue) {
            throw "Desinstalacao alterou o marcador da biblioteca"
        }
        $dbHashAfterUninstall = Get-Sha256 -Path $dbPath
        if ($dbHashAfterUninstall -ne $dbHashBeforeUninstall) {
            throw "Desinstalacao alterou a biblioteca (sha256 $dbHashBeforeUninstall -> $dbHashAfterUninstall)"
        }
        Write-Host "  [OK] biblioteca, cache e marcador preservados fora de {app}" -ForegroundColor Green

        $script:Success = $true
        Write-Host ""
        Write-Host "[PASS] Instalacao, setup, db check, reinstalacao e desinstalacao passaram." -ForegroundColor Green
        Write-Host ("       Payload instalado medido: {0} bytes ({1:N2} MiB)." -f $installedBytes, ($installedBytes / 1MB)) -ForegroundColor DarkGray
        Write-Host ("       Para validar o orcamento Full: installer\verify-artifacts.ps1 -DistDir dist -FullInstalledBytes {0}" -f $installedBytes) -ForegroundColor DarkGray
        if ($KeepWorkDir) {
            Write-Host "       WorkDir preservado: $workRoot" -ForegroundColor DarkGray
        }
    } catch {
        Write-Host ""
        Write-Host "[FAIL] $($_.Exception.Message)" -ForegroundColor Red
        Write-Host "       Diagnostico preservado em: $workRoot" -ForegroundColor Yellow
        Write-Host "       Logs: install-1.log, install-2.log, uninstall.log" -ForegroundColor DarkGray
        exit 1
    } finally {
        if ($null -eq $previousSmoke) {
            Remove-Item Env:\ULTRAVISION_SMOKE -ErrorAction SilentlyContinue
        } else {
            $env:ULTRAVISION_SMOKE = $previousSmoke
        }

        if (-not $script:Success -and $script:InstallStarted -and -not $script:RegistryRestored) {
            try {
                if ($script:HadUninstallKey -and -not [string]::IsNullOrWhiteSpace($script:UninstallKeyBackup)) {
                    if (Test-Path -LiteralPath $UninstallKeyPath) {
                        Remove-Item -LiteralPath $UninstallKeyPath -Recurse -Force
                    }
                    Restore-UninstallKey -BackupPath $script:UninstallKeyBackup -HadKey $true -InstallRoot $installDir
                    $script:RegistryRestored = $true
                } elseif (-not $script:HadUninstallKey -and (Test-Path -LiteralPath $UninstallKeyPath)) {
                    Remove-Item -LiteralPath $UninstallKeyPath -Recurse -Force
                    Write-Warning "Chave de desinstalacao de smoke removida apos falha."
                }
            } catch {
                Write-Warning "Nao foi possivel restaurar a chave de desinstalacao: $($_.Exception.Message). Backup: $($script:UninstallKeyBackup)"
            }
        }

        if ($script:Success -and -not $KeepWorkDir) {
            $leaf = Split-Path -Leaf $workRoot
            if ($leaf -like "ultravision-smoke-*") {
                try {
                    Remove-Item -LiteralPath $workRoot -Recurse -Force
                } catch {
                    Write-Warning "Nao foi possivel remover $workRoot : $($_.Exception.Message)"
                }
            } else {
                Write-Warning "WorkDir nao parece ser temporario; preservado: $workRoot"
            }
        }
    }
} catch {
    Write-Host "[FAIL] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
