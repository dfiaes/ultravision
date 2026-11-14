<#
.SYNOPSIS
    Configura e verifica as dependências locais do UltraVision Max (FFmpeg, OCR Windows PT-BR, banco e modelos de IA).
#>
param(
    [string]$AppDir = $PSScriptRoot,
    [string]$DataDir = $(Join-Path $env:LOCALAPPDATA "UltraVision"),
    [string]$LibraryPath = "",
    [string]$ModelsDir = "",
    [ValidateSet("offline", "online")]
    [string]$InstallMode = "offline",
    [switch]$LatestHf
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($LibraryPath)) {
    $LibraryPath = Join-Path $DataDir "libraries\default"
}
if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $ModelsDir = Join-Path $DataDir "models"
}

$BinDir = Join-Path $DataDir "bin"
$LogsDir = Join-Path $DataDir "logs"

foreach ($dir in @($DataDir, $BinDir, $ModelsDir, $LibraryPath, $LogsDir)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

Write-Host "[UltraVision Setup] Diretório de dados: $DataDir"

# 1. Localizar e provisionar ffmpeg.exe / ffprobe.exe em %LOCALAPPDATA%\UltraVision\bin
function Resolve-And-LinkBinary {
    param([string]$ExeName)

    $dest = Join-Path $BinDir $ExeName
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 0)) {
        Write-Host "[OK] $ExeName já presente em $dest"
        return $true
    }

    $candidates = @(
        (Join-Path $AppDir $ExeName),
        (Join-Path $AppDir "bin\$ExeName"),
        (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\$ExeName")
    )

    $cmd = Get-Command $ExeName -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) {
        $candidates = @($cmd.Source) + $candidates
    }

    $wingetPkgRoot = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path $wingetPkgRoot) {
        $foundInPkg = Get-ChildItem -Path $wingetPkgRoot -Filter $ExeName -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($foundInPkg) {
            $candidates += $foundInPkg.FullName
        }
    }

    foreach ($cand in $candidates) {
        if ($cand -and (Test-Path $cand)) {
            $item = Get-Item $cand -ErrorAction SilentlyContinue
            $sourcePath = if ($item -and $item.Target) {
                $t = @($item.Target)[0]
                if ([System.IO.Path]::IsPathRooted($t)) { $t } else { Join-Path $item.DirectoryName $t }
            } else {
                (Resolve-Path $cand).Path
            }
            if ((Test-Path $sourcePath) -and ((Get-Item $sourcePath).Length -gt 0)) {
                Copy-Item -Path $sourcePath -Destination $dest -Force
                Write-Host "[OK] $ExeName provisionado em $dest (origem: $sourcePath)"
                return $true
            }
        }
    }

    return $false
}

$hasFfmpeg = Resolve-And-LinkBinary -ExeName "ffmpeg.exe"
$hasFfprobe = Resolve-And-LinkBinary -ExeName "ffprobe.exe"

if ((-not $hasFfmpeg) -or (-not $hasFfprobe)) {
    $winget = Get-Command "winget.exe" -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "[UltraVision Setup] FFmpeg ausente; instalando Gyan.FFmpeg via winget..."
        & $winget.Source install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
        $hasFfmpeg = Resolve-And-LinkBinary -ExeName "ffmpeg.exe"
        $hasFfprobe = Resolve-And-LinkBinary -ExeName "ffprobe.exe"
    }
    if ((-not $hasFfmpeg) -or (-not $hasFfprobe)) {
        Write-Warning "ffmpeg/ffprobe não encontrados. Instale via: winget install --id Gyan.FFmpeg -e"
    }
}

# Garantir %LOCALAPPDATA%\UltraVision\bin no PATH do usuário
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$BinDir*") {
    $newPath = if ([string]::IsNullOrWhiteSpace($userPath)) { $BinDir } else { "$userPath;$BinDir" }
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    Write-Host "[OK] Adicionado $BinDir ao PATH do usuário"
}
if ($env:Path -notlike "*$BinDir*") {
    $env:Path = "$BinDir;$env:Path"
}

# 2. Verificar suporte ao Windows OCR (WinRT pt-BR / en-US)
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    [Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    $langs = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag })
    $userEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if ($null -ne $userEngine) {
        Write-Host "[OK] Windows.Media.Ocr ativo (idiomas: $($langs -join ', '))"
    } else {
        Write-Host "[INFO] Windows.Media.Ocr sem idioma no perfil atual (idiomas disponíveis: $($langs -join ', '); fallback nativo ativo)"
    }
} catch {
    Write-Host "[INFO] Windows.Media.Ocr indisponível neste host; fallback nativo em Rust ativo."
}

# 3. Sincronizar models\manifest.json (e pesos locais, se empacotados) e garantir onnxruntime.dll
# Limpa eventuais stubs antigos (< 10 KB) em $ModelsDir para que não bloqueiem os pesos reais
if (Test-Path $ModelsDir) {
    Get-ChildItem -Path $ModelsDir -Filter "*.onnx" -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -lt 10240 } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}
$appModelsDir = Join-Path $AppDir "models"
if (Test-Path $appModelsDir) {
    $appManifest = Join-Path $appModelsDir "manifest.json"
    if (Test-Path $appManifest) {
        Copy-Item -Path $appManifest -Destination (Join-Path $ModelsDir "manifest.json") -Force
    }
    Get-ChildItem -Path $appModelsDir -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.Extension -eq ".onnx" -and $_.Length -lt 10240) {
            return
        }
        $rel = $_.FullName.Substring($appModelsDir.Length).TrimStart('\', '/')
        $destFile = Join-Path $ModelsDir $rel
        $destParent = Split-Path $destFile -Parent
        if (-not (Test-Path $destParent)) {
            New-Item -ItemType Directory -Path $destParent -Force | Out-Null
        }
        Copy-Item -Path $_.FullName -Destination $destFile -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[OK] Manifesto e arquivos de modelos sincronizados em $ModelsDir"
}

$ortTarget = Join-Path $ModelsDir "onnxruntime.dll"
$ortApp = Join-Path $AppDir "onnxruntime.dll"
$ortSharedTarget = Join-Path $ModelsDir "onnxruntime_providers_shared.dll"
$ortSharedApp = Join-Path $AppDir "onnxruntime_providers_shared.dll"
$ortCudaApp = Join-Path $AppDir "onnxruntime_providers_cuda.dll"
$ortCudaTarget = Join-Path $ModelsDir "onnxruntime_providers_cuda.dll"

if (Test-Path $ortApp) {
    $needsSync = (-not (Test-Path $ortTarget)) -or ((Get-Item $ortTarget).Length -ne (Get-Item $ortApp).Length)
    if ($needsSync) {
        Copy-Item -Path $ortApp -Destination $ortTarget -Force
    }
    if ((Test-Path $ortSharedApp) -and ((-not (Test-Path $ortSharedTarget)) -or ((Get-Item $ortSharedTarget).Length -ne (Get-Item $ortSharedApp).Length))) {
        Copy-Item -Path $ortSharedApp -Destination $ortSharedTarget -Force
    }
    if ((Test-Path $ortCudaApp) -and ((-not (Test-Path $ortCudaTarget)) -or ((Get-Item $ortCudaTarget).Length -ne (Get-Item $ortCudaApp).Length))) {
        Copy-Item -Path $ortCudaApp -Destination $ortCudaTarget -Force
    }
}

$needsGpuOrtDownload = (-not (Test-Path $ortTarget)) -or (((Get-Item $ortTarget).Length -lt 17000000) -and (-not (Test-Path $ortCudaTarget)))
if ($needsGpuOrtDownload) {
    Write-Host "[UltraVision Setup] Baixando onnxruntime DirectML GPU (1.24.4 win-x64)..."
    try {
        $tmpZip = Join-Path $env:TEMP "ort-dml-1.24.4.zip"
        $tmpExtract = Join-Path $env:TEMP "ort-dml-1.24.4-extract"
        Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.24.4" -OutFile $tmpZip -UseBasicParsing
        Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force
        $sharedSrc = Join-Path $tmpExtract "runtimes\win-x64\native\onnxruntime_providers_shared.dll"
        if (Test-Path $sharedSrc) {
            Copy-Item -Path $sharedSrc -Destination $ortSharedTarget -Force
        }
        $dllPath = Join-Path $tmpExtract "runtimes\win-x64\native\onnxruntime.dll"
        $sharedPath = Join-Path $tmpExtract "runtimes\win-x64\native\onnxruntime_providers_shared.dll"
        if (Test-Path $dllPath) {
            Copy-Item -Path $dllPath -Destination $ortTarget -Force
            if (Test-Path $sharedPath) {
                Copy-Item -Path $sharedPath -Destination (Join-Path $ModelsDir "onnxruntime_providers_shared.dll") -Force
            }
            Write-Host "[OK] onnxruntime.dll provisionado em $ortTarget"
        }
        Remove-Item -Path $tmpZip, $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Warning "Falha ao baixar onnxruntime.dll automaticamente: $_"
    }
}

# 4. Executar uv-cli.exe setup para inicializar banco, cache e modelos
$uvCliCandidates = @(
    (Join-Path $AppDir "uv-cli.exe"),
    (Join-Path $PSScriptRoot "..\target\release\uv-cli.exe")
)
$uvCli = $uvCliCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($uvCli) {
    $setupArgs = @("setup", "--library", $LibraryPath, "--models-dir", $ModelsDir)
    $hasBundledVision = Test-Path (Join-Path $AppDir "models\vision\model.onnx")
    if ($InstallMode -eq "offline" -and $hasBundledVision -and -not $LatestHf) {
        $setupArgs += "--offline"
    } else {
        $setupArgs += "--strict"
        $setupArgs += "--auto-cuda"
        if ($LatestHf) {
            $setupArgs += "--latest"
        }
        $hasNv = (Test-Path "C:\Windows\System32\nvcuda.dll") -or [bool](Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)
        if ($hasNv) {
            Write-Host "[UltraVision Setup] GPU NVIDIA detectada — provisionamento híbrido ativará CUDA 13 + cuDNN 9 (com fallback DirectML/CPU)."
        } else {
            Write-Host "[UltraVision Setup] Sem GPU NVIDIA detectada — usando aceleração DirectML GPU / CPU."
        }
    }
    Write-Host "[UltraVision Setup] Executando $uvCli $($setupArgs -join ' ')..."
    & $uvCli @setupArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "uv-cli setup retornou código $LASTEXITCODE"
    } else {
        Write-Host "[OK] Biblioteca e modelos inicializados com sucesso."
    }
} else {
    Write-Warning "uv-cli.exe não encontrado em $AppDir; pule esta etapa se estiver rodando antes do build."
}
