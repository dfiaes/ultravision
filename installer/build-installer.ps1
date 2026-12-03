<#
.SYNOPSIS
    Compila os instaladores pessoais Windows do UltraVision (Inno Setup 6).

.DESCRIPTION
    Executa cargo xtask ci-local por padrao, compila uv-app/uv-cli em release e
    produz as variantes Offline/DirectML, CUDA e Online. O padrao -Variant All
    gera as tres. Cada artefato recebe bytes e SHA-256 em build-manifest.json no diretorio de saida.

    A versao padrao vem de workspace.package.version (2.0.0). Use -Version
    apenas para rotular um build diferente; o script nao altera Cargo.toml.

    O escopo ADR-006 e Windows pessoal, sem distribuicao e sem Authenticode.
    O AppId fixo permite upgrade e preserva %LOCALAPPDATA%\UltraVision.

.PARAMETER Version
    Versao do instalador. Se omitida, usa workspace.package.version.

.PARAMETER DistDir
    Diretorio de saida dos instaladores e manifesto. Padrao: dist na raiz do repositorio.

.PARAMETER Variant
    All (padrao), DirectML, Cuda ou Online. OnlineOnly e Mode continuam como
    atalhos de compatibilidade.

.EXAMPLE
    .\installer\build-installer.ps1 -Version 2.0.0
    .\installer\build-installer.ps1 -Version 2.0.0 -Variant All
    .\installer\build-installer.ps1 -Variant Online -SkipTests
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [ValidateSet("Offline", "Online")]
    [string]$Mode = "Offline",
    [ValidateSet("", "DirectML", "Cuda", "Online", "All")]
    [string]$Variant = "All",
    [switch]$OnlineOnly,
    [switch]$LatestHfWeights,
    [string]$DistDir = "dist",
    [switch]$SkipTests,
    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

function Invoke-NativeCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Arguments
    )

    # Windows PowerShell 5.1 pode tratar stderr nativo como erro com Stop.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $FilePath @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }

    if ($exitCode -ne 0) {
        throw "$FilePath $($Arguments -join ' ') failed with exit code $exitCode"
    }
}

function Get-WorkspaceVersion {
    $cargoPath = Join-Path $RepoRoot "Cargo.toml"
    if (-not (Test-Path -LiteralPath $cargoPath -PathType Leaf)) {
        throw "Cargo.toml nao encontrado em $cargoPath"
    }

    $inWorkspacePackage = $false
    foreach ($line in Get-Content -LiteralPath $cargoPath) {
        if ($line -match '^\s*\[([^\]]+)\]\s*$') {
            $inWorkspacePackage = $Matches[1] -eq "workspace.package"
            continue
        }
        if ($inWorkspacePackage -and $line -match '^\s*version\s*=\s*"([^"]+)"') {
            return $Matches[1]
        }
    }

    throw "workspace.package.version nao encontrado em $cargoPath"
}

function Get-GitCommit {
    $git = Get-Command "git" -ErrorAction SilentlyContinue
    if (-not $git) {
        throw "git nao encontrado; o manifesto precisa registrar o commit."
    }

    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = @(& $git.Source rev-parse --verify HEAD)
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($exitCode -ne 0 -or $output.Count -ne 1) {
        throw "Nao foi possivel obter o commit HEAD com git rev-parse."
    }

    $commit = ([string]$output[0]).Trim()
    if ($commit -notmatch '^[0-9a-fA-F]{40}$|^[0-9a-fA-F]{64}$') {
        throw "Commit HEAD invalido: $commit"
    }
    return $commit.ToLowerInvariant()
}

function Get-InstalledPayloadBytes {
    param(
        [Parameter(Mandatory = $true)]
        [string]$AppExe,
        [Parameter(Mandatory = $true)]
        [string]$CliExe,
        [Parameter(Mandatory = $true)]
        [bool]$BundleModels,
        [Parameter(Mandatory = $true)]
        [bool]$BundleCuda
    )

    # Estimativa dos arquivos que o .iss copia para {app}. O smoke real pode
    # medir o diretorio instalado e passar -FullInstalledBytes ao verificador.
    $payload = @(
        $AppExe,
        $CliExe,
        (Join-Path $PSScriptRoot "setup-dependencies.ps1"),
        (Join-Path $RepoRoot "models\manifest.json"),
        (Join-Path $RepoRoot "models\onnxruntime.dll"),
        (Join-Path $RepoRoot "models\onnxruntime_providers_shared.dll")
    )

    $modelsRoot = Join-Path $RepoRoot "models"
    if ($BundleModels -and (Test-Path -LiteralPath $modelsRoot -PathType Container)) {
        $cudaRoot = Join-Path $modelsRoot "cuda"
        foreach ($file in Get-ChildItem -LiteralPath $modelsRoot -Recurse -File) {
            if (-not $BundleCuda -and $file.FullName.StartsWith($cudaRoot + "\", [StringComparison]::OrdinalIgnoreCase)) {
                continue
            }
            $payload += $file.FullName
        }
    }

    $files = @($payload | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Sort-Object -Unique)
    [long]$sum = 0
    foreach ($file in $files) {
        $sum += (Get-Item -LiteralPath $file).Length
    }
    return $sum
}

function Write-Utf8File {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,
        [Parameter(Mandatory = $true)]
        [string]$Content
    )
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8)
}

try {
    $workspaceVersion = Get-WorkspaceVersion
    if ([string]::IsNullOrWhiteSpace($Version)) {
        $Version = $workspaceVersion
    } elseif ($Version -ne $workspaceVersion) {
        Write-Warning "Versao do instalador ($Version) difere de workspace.package.version ($workspaceVersion); os binarios continuam rotulados pelo Cargo."
    }

    if ($Version -notmatch '^\d+\.\d+\.\d+(?:\.\d+)?$') {
        throw "Versao invalida para Inno Setup: '$Version'. Use formato numerico, por exemplo 2.0.0."
    }

    Write-Host "=== UltraVision Installer Build (v$Version) ===" -ForegroundColor Cyan

    $isccCandidates = @()
    $programFilesX86 = ${env:ProgramFiles(x86)}
    if ($programFilesX86) {
        $isccCandidates += Join-Path $programFilesX86 "Inno Setup 6\ISCC.exe"
    }
    if ($env:ProgramFiles) {
        $isccCandidates += Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"
    }
    if ($env:LOCALAPPDATA) {
        $isccCandidates += Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"
    }
    $isccPath = $isccCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (-not $isccPath) {
        $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
        if ($cmd) { $isccPath = $cmd.Source }
    }
    if (-not $isccPath) {
        throw "Inno Setup 6 (ISCC.exe) nao encontrado. Nenhum artefato foi compilado; instale o Inno Setup 6 separadamente e reexecute."
    }
    Write-Host "[1/5] Using ISCC: $isccPath" -ForegroundColor DarkGray

    if (-not $SkipTests) {
        Write-Host "[2/5] Running cargo xtask ci-local..." -ForegroundColor Yellow
        Invoke-NativeCommand -FilePath "cargo" -Arguments @("xtask", "ci-local")
    } else {
        Write-Host "[2/5] Skipping tests (-SkipTests)." -ForegroundColor DarkGray
    }

    if (-not $SkipBuild) {
        Write-Host "[3/5] Building release binaries (uv-app, uv-cli)..." -ForegroundColor Yellow
        Invoke-NativeCommand -FilePath "cargo" -Arguments @("build", "--release", "-p", "uv-app", "-p", "uv-cli")
    } else {
        Write-Host "[3/5] Skipping release build (-SkipBuild)." -ForegroundColor DarkGray
    }

    $appExe = Join-Path $RepoRoot "target\release\uv-app.exe"
    $cliExe = Join-Path $RepoRoot "target\release\uv-cli.exe"
    if (-not (Test-Path -LiteralPath $appExe -PathType Leaf) -or -not (Test-Path -LiteralPath $cliExe -PathType Leaf)) {
        throw "Release binaries missing ($appExe or $cliExe). Run without -SkipBuild."
    }

    if ($SkipBuild) {
        # Cargo.toml pode ter sido atualizado sem rebuild: avisa em vez de
        # rotular binarios antigos com a versao nova.
        $cargoTomlPath = Join-Path $RepoRoot "Cargo.toml"
        if (Test-Path -LiteralPath $cargoTomlPath -PathType Leaf) {
            $cargoTomlTime = (Get-Item -LiteralPath $cargoTomlPath).LastWriteTimeUtc
            foreach ($binary in @($appExe, $cliExe)) {
                if ((Get-Item -LiteralPath $binary).LastWriteTimeUtc -lt $cargoTomlTime) {
                    Write-Warning "Binario $binary e mais antigo que Cargo.toml; -SkipBuild pode empacotar uma versao anterior. Rebuild com: cargo build --release -p uv-app -p uv-cli"
                }
            }
        }
    }

    $targets = @()
    if ($OnlineOnly -or ($Mode -eq "Online") -or ($Variant -eq "Online")) {
        $targets += @{ Name = "Online"; BundleModels = $false; BundleCuda = $false; Output = "UltraVision-Setup-Online" }
    } elseif ($Variant -eq "Cuda") {
        $targets += @{ Name = "Offline-CUDA"; BundleModels = $true; BundleCuda = $true; Output = "UltraVision-Setup-CUDA" }
    } elseif ($Variant -eq "All") {
        $targets += @{ Name = "Offline-DirectML"; BundleModels = $true; BundleCuda = $false; Output = "UltraVision-Setup" }
        $targets += @{ Name = "Offline-CUDA"; BundleModels = $true; BundleCuda = $true; Output = "UltraVision-Setup-CUDA" }
        $targets += @{ Name = "Online"; BundleModels = $false; BundleCuda = $false; Output = "UltraVision-Setup-Online" }
    } else {
        $targets += @{ Name = "Offline-DirectML"; BundleModels = $true; BundleCuda = $false; Output = "UltraVision-Setup" }
    }

    $issPath = Join-Path $PSScriptRoot "ultravision.iss"
    if ([string]::IsNullOrWhiteSpace($DistDir)) { throw "DistDir nao pode ser vazio." }
    if (-not [System.IO.Path]::IsPathRooted($DistDir)) { $DistDir = Join-Path $RepoRoot $DistDir }
    $DistDir = [System.IO.Path]::GetFullPath($DistDir)
    if (-not (Test-Path -LiteralPath $distDir -PathType Container)) {
        New-Item -ItemType Directory -Path $distDir | Out-Null
    }

    # Um build interrompido nao pode deixar manifesto/sums antigos parecendo validos.
    $manifestPath = Join-Path $distDir "build-manifest.json"
    $sumsPath = Join-Path $distDir "SHA256SUMS.txt"
    foreach ($stale in @($manifestPath, $sumsPath)) {
        if (Test-Path -LiteralPath $stale) { Remove-Item -LiteralPath $stale -Force }
    }

    $commit = Get-GitCommit
    $artifacts = @()
    foreach ($target in $targets) {
        $bundleFlag = if ($target.BundleModels) { "1" } else { "0" }
        $cudaFlag = if ($target.BundleCuda) { "1" } else { "0" }
        $latestFlag = if ((-not $target.BundleModels) -and $LatestHfWeights) { "1" } else { "0" }
        $outputBaseName = $target.Output

        if ($target.BundleCuda) {
            Write-Host "[4/5] Verifying standalone CUDA 13 + cuDNN 9 bundle in models\cuda\..." -ForegroundColor Yellow
            Invoke-NativeCommand -FilePath $cliExe -Arguments @(
                "setup", "--models-dir", (Join-Path $RepoRoot "models"), "--bundle-cuda", "--strict"
            )
        }

        Write-Host "[5/5] Compiling installer ($($target.Name): BundleModels=$bundleFlag, BundleCuda=$cudaFlag, UseLatestHf=$latestFlag)..." -ForegroundColor Yellow
        Invoke-NativeCommand -FilePath $isccPath -Arguments @(
            "/O$DistDir",
            "/DMyAppVersion=$Version",
            "/DBundleModels=$bundleFlag",
            "/DBundleCuda=$cudaFlag",
            "/DUseLatestHf=$latestFlag",
            "/DOutputBaseName=$outputBaseName",
            $issPath
        )

        $setupExe = Join-Path $distDir "$outputBaseName.exe"
        if (-not (Test-Path -LiteralPath $setupExe -PathType Leaf)) {
            throw "Expected installer output not found at $setupExe"
        }

        $setupFile = Get-Item -LiteralPath $setupExe
        $hash = (Get-FileHash -LiteralPath $setupExe -Algorithm SHA256).Hash.ToLowerInvariant()
        $installedBytes = Get-InstalledPayloadBytes -AppExe $appExe -CliExe $cliExe -BundleModels $target.BundleModels -BundleCuda $target.BundleCuda
        $artifacts += [pscustomobject][ordered]@{
            variant = $target.Name
            file = $setupFile.Name
            bytes = [long]$setupFile.Length
            sha256 = $hash
            estimatedInstalledBytes = $installedBytes
        }

        $sizeMb = [math]::Round($setupFile.Length / 1MB, 2)
        Write-Host "Installer built successfully: $setupExe ($sizeMb MB)" -ForegroundColor Green
    }

    $manifest = [pscustomobject][ordered]@{
        schemaVersion = 1
        product = "UltraVision"
        version = $Version
        commit = $commit
        timestampUtc = [DateTime]::UtcNow.ToString("o")
        artifacts = @($artifacts)
    }

    $manifestTemp = "$manifestPath.tmp-$PID"
    try {
        $json = $manifest | ConvertTo-Json -Depth 6
        Write-Utf8File -Path $manifestTemp -Content ($json + [Environment]::NewLine)
        Move-Item -LiteralPath $manifestTemp -Destination $manifestPath -Force
    } catch {
        throw "Falha ao escrever build-manifest.json em $manifestPath : $($_.Exception.Message)"
    } finally {
        if (Test-Path -LiteralPath $manifestTemp) { Remove-Item -LiteralPath $manifestTemp -Force -ErrorAction SilentlyContinue }
    }

    Write-Host "Manifest written: $manifestPath" -ForegroundColor Green
    Write-Host "Validate hashes and budgets with: powershell -File installer\verify-artifacts.ps1 -DistDir `"$DistDir`"" -ForegroundColor Cyan
}
finally {
    Pop-Location
}
