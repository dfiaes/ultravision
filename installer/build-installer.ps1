<#
.SYNOPSIS
    Automated build script for the UltraVision Windows installer (Inno Setup 6).

.DESCRIPTION
    Runs workspace tests (unless -SkipTests), compiles uv-app and uv-cli in release mode
    (unless -SkipBuild), and invokes Inno Setup Compiler (ISCC.exe) to produce
    dist\UltraVision-Setup.exe.

    Upgrading older versions:
    The generated installer keeps the fixed AppId ({8D6D4A7E-5D9F-4C4B-9C4E-3A1F0E8B2D01}),
    closes running uv-app.exe/uv-cli.exe instances, removes legacy model files, and
    updates binaries and models in place while preserving user library data in
    %LOCALAPPDATA%\UltraVision.

.EXAMPLE
    .\installer\build-installer.ps1
    .\installer\build-installer.ps1 -Variant Cuda
    .\installer\build-installer.ps1 -Variant All
    .\installer\build-installer.ps1 -Mode Online
    .\installer\build-installer.ps1 -Mode Online -LatestHfWeights
    .\installer\build-installer.ps1 -Version "0.2.0" -SkipTests
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [ValidateSet("Offline", "Online")]
    [string]$Mode = "Offline",
    [ValidateSet("", "DirectML", "Cuda", "Online", "All")]
    [string]$Variant = "",
    [switch]$OnlineOnly,
    [switch]$LatestHfWeights,
    [switch]$SkipTests,
    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

function Invoke-Cargo {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$CargoArgs
    )
    # Windows PowerShell 5.1 turns native stderr into a terminating error when
    # $ErrorActionPreference is Stop; cargo writes progress to stderr.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & cargo @CargoArgs
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($LASTEXITCODE -ne 0) {
        throw "cargo $($CargoArgs -join ' ') failed with exit code $LASTEXITCODE"
    }
}

try {
    if ([string]::IsNullOrWhiteSpace($Version)) {
        $cargoToml = Get-Content -Path (Join-Path $RepoRoot "Cargo.toml") -Raw
        if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
            $Version = $Matches[1]
        } else {
            $Version = "0.1.0"
        }
    }

    Write-Host "=== UltraVision Installer Build (v$Version) ===" -ForegroundColor Cyan

    # 1. Locate Inno Setup 6 compiler (ISCC.exe)
    $isccCandidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    $isccPath = $isccCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $isccPath) {
        $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
        if ($cmd) {
            $isccPath = $cmd.Source
        }
    }
    if (-not $isccPath) {
        throw "Inno Setup 6 (ISCC.exe) not found. Install Inno Setup 6 and re-run this script."
    }
    Write-Host "[1/4] Using ISCC: $isccPath" -ForegroundColor DarkGray

    # 2. Run verification tests
    if (-not $SkipTests) {
        Write-Host "[2/4] Running tests (uv-ml, uv-app)..." -ForegroundColor Yellow
        Invoke-Cargo test -p uv-ml
        Invoke-Cargo test -p uv-app -- --test-threads=1
    } else {
        Write-Host "[2/4] Skipping tests (-SkipTests)." -ForegroundColor DarkGray
    }

    # 3. Build release binaries
    if (-not $SkipBuild) {
        Write-Host "[3/4] Building release binaries (uv-app, uv-cli)..." -ForegroundColor Yellow
        Invoke-Cargo build --release -p uv-app -p uv-cli
    } else {
        Write-Host "[3/4] Skipping release build (-SkipBuild)." -ForegroundColor DarkGray
    }

    $appExe = Join-Path $RepoRoot "target\release\uv-app.exe"
    $cliExe = Join-Path $RepoRoot "target\release\uv-cli.exe"
    if (-not (Test-Path $appExe) -or -not (Test-Path $cliExe)) {
        throw "Release binaries missing ($appExe or $cliExe). Run without -SkipBuild."
    }

    # 4. Resolve targets to compile with Inno Setup
    $targets = @()
    if ($OnlineOnly -or ($Mode -eq "Online") -or ($Variant -eq "Online")) {
        $targets += @{ Name = "Online"; BundleModels = "0"; BundleCuda = "0"; Output = "UltraVision-Setup-Online" }
    } elseif ($Variant -eq "Cuda") {
        $targets += @{ Name = "Offline-CUDA"; BundleModels = "1"; BundleCuda = "1"; Output = "UltraVision-Setup-CUDA" }
    } elseif ($Variant -eq "All") {
        $targets += @{ Name = "Offline-DirectML"; BundleModels = "1"; BundleCuda = "0"; Output = "UltraVision-Setup" }
        $targets += @{ Name = "Offline-CUDA"; BundleModels = "1"; BundleCuda = "1"; Output = "UltraVision-Setup-CUDA" }
        $targets += @{ Name = "Online"; BundleModels = "0"; BundleCuda = "0"; Output = "UltraVision-Setup-Online" }
    } else {
        $targets += @{ Name = "Offline-DirectML"; BundleModels = "1"; BundleCuda = "0"; Output = "UltraVision-Setup" }
    }

    $issPath = Join-Path $PSScriptRoot "ultravision.iss"
    $distDir = Join-Path $RepoRoot "dist"
    if (-not (Test-Path $distDir)) {
        New-Item -ItemType Directory -Path $distDir | Out-Null
    }

    foreach ($t in $targets) {
        $bundleFlag = $t.BundleModels
        $cudaFlag = $t.BundleCuda
        $latestFlag = if ($bundleFlag -eq "0" -and $LatestHfWeights) { "1" } else { "0" }
        $outputBaseName = $t.Output

        if ($cudaFlag -eq "1") {
            Write-Host "[4/4] Verifying standalone CUDA 13 + cuDNN 9 bundle in models\cuda\..." -ForegroundColor Yellow
            & $cliExe setup --models-dir (Join-Path $RepoRoot "models") --bundle-cuda --strict
            if ($LASTEXITCODE -ne 0) { throw "uv-cli setup --bundle-cuda failed with exit code $LASTEXITCODE" }
        }

        Write-Host "[4/4] Compiling installer ($($t.Name): BundleModels=$bundleFlag, BundleCuda=$cudaFlag, UseLatestHf=$latestFlag)..." -ForegroundColor Yellow
        & $isccPath "/DMyAppVersion=$Version" "/DBundleModels=$bundleFlag" "/DBundleCuda=$cudaFlag" "/DUseLatestHf=$latestFlag" "/DOutputBaseName=$outputBaseName" $issPath
        if ($LASTEXITCODE -ne 0) { throw "ISCC.exe failed with exit code $LASTEXITCODE" }

        $setupExe = Join-Path $distDir "$outputBaseName.exe"
        if (-not (Test-Path $setupExe)) {
            throw "Expected installer output not found at $setupExe"
        }

        $sizeMb = [math]::Round((Get-Item $setupExe).Length / 1MB, 2)
        Write-Host "Installer built successfully: $setupExe ($sizeMb MB)" -ForegroundColor Green
    }
}
finally {
    Pop-Location
}
