<#
.SYNOPSIS
    Valida dist\build-manifest.json, recalcula tamanhos/SHA-256 e aplica os
    orcamentos do pacote pessoal Windows (ADR-006).

.DESCRIPTION
    O verificador e o gate local entre "o ISCC terminou" e "o pacote pode ser
    usado". Ele nao compila nada e nao instala nada.

    Checagens obrigatorias:
      - build-manifest.json legivel, schemaVersion 1, product UltraVision,
        version 2.0.0 (configuravel), commit git de 40/64 hex e timestamp UTC;
      - variantes conhecidas (Offline-DirectML, Offline-CUDA, Online), sem
        duplicatas e com o nome de arquivo canonico de cada variante;
      - bytes e sha256 declarados conferem com os arquivos em -DistDir;
      - SHA256SUMS.txt existe, cobre exatamente os artefatos do manifesto e
        tem os mesmos hashes (ou e criado quando ausente);
      - Online <= 35 MB;
      - instalado Full (Offline-DirectML) <= 2,2 GB quando o dado existe no
        manifesto (estimatedInstalledBytes) ou e informado por
        -FullInstalledBytes, medido pelo smoke-install.ps1;
      - Authenticode nao e exigido; com -RequireAuthenticode o status precisa
        ser Valid.

    Codigos de saida:
      0 = todas as checagens passaram;
      1 = manifesto/artefatos/somas/orcamentos invalidos;
      2 = pre-requisito ausente (dist, manifesto ilegivel) ou erro de uso.

.PARAMETER DistDir
    Diretorio dos artefatos. Relativo e resolvido a partir da raiz do repo.

.PARAMETER ExpectedVersion
    Versao exigida no manifesto. Padrao: 2.0.0. Use "" para nao exigir.

.PARAMETER MaxOnlineMb
    Orcamento do instalador Online em MiB. Padrao: 35.

.PARAMETER MaxFullInstalledGb
    Orcamento do payload Full instalado em GiB. Padrao: 2.2.

.PARAMETER FullInstalledBytes
    Medicao real do diretorio {app} feita pelo smoke-install.ps1. Quando > 0,
    substitui estimatedInstalledBytes para a variante Full.

.PARAMETER ExpectVariants
    Variantes adicionais obrigatorias, por exemplo Online. Use
    -RequireAllVariants para exigir as tres.

.PARAMETER CheckGitHead
    Tambem compara o commit do manifesto com `git rev-parse HEAD`.

.PARAMETER UpdateSums
    Reescreve SHA256SUMS.txt a partir do manifesto mesmo que o arquivo atual
    esteja divergente. Sem este switch, divergencia e falha.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File installer\verify-artifacts.ps1 -DistDir dist

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File installer\verify-artifacts.ps1 -DistDir dist -RequireAllVariants -FullInstalledBytes 2100000000

.NOTES
    Escopo pessoal Windows (ADR-006): sem Authenticode, sem distribuicao.
#>
[CmdletBinding()]
param(
    [string]$DistDir = "dist",
    [string]$ExpectedVersion = "2.0.0",
    [string]$ManifestName = "build-manifest.json",
    [string]$SumsName = "SHA256SUMS.txt",
    [double]$MaxOnlineMb = 35,
    [double]$MaxFullInstalledGb = 2.2,
    [long]$FullInstalledBytes = 0,
    [string[]]$ExpectVariants = @(),
    [switch]$RequireAllVariants,
    [switch]$CheckGitHead,
    [switch]$RequireAuthenticode,
    [switch]$UpdateSums,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @'
UltraVision artifact verifier

Usage:
  powershell -NoProfile -ExecutionPolicy Bypass -File installer\verify-artifacts.ps1 -DistDir dist [opcoes]

Opcoes principais:
  -ExpectedVersion 2.0.0       versao exigida no manifesto ("" ignora)
  -MaxOnlineMb 35              orcamento do instalador Online
  -MaxFullInstalledGb 2.2      orcamento do payload Full instalado
  -FullInstalledBytes <n>      medicao real do diretorio {app}
  -ExpectVariants Online       variantes obrigatorias (repetivel)
  -RequireAllVariants          exige Offline-DirectML, Offline-CUDA e Online
  -CheckGitHead                compara commit do manifesto com git HEAD
  -RequireAuthenticode         exige assinatura Authenticode valida
  -UpdateSums                  reescreve SHA256SUMS.txt a partir do manifesto

Saida:
  0 sucesso; 1 validacao falhou; 2 pre-requisito ausente ou erro de uso.
'@
    exit 0
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([System.IO.Path]::IsPathRooted($DistDir)) {
    $distPath = $DistDir
} else {
    $distPath = Join-Path $RepoRoot $DistDir
}

if (-not (Test-Path -LiteralPath $distPath -PathType Container)) {
    Write-Host "[FAIL] Diretorio de artefatos nao encontrado: $distPath" -ForegroundColor Red
    exit 2
}
$distPath = (Resolve-Path -LiteralPath $distPath).Path
$manifestPath = Join-Path $distPath $ManifestName
$sumsPath = Join-Path $distPath $SumsName

if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    Write-Host "[FAIL] Manifesto nao encontrado: $manifestPath" -ForegroundColor Red
    Write-Host "       Gere com installer\build-installer.ps1 antes de verificar." -ForegroundColor DarkGray
    exit 2
}

$script:Failures = New-Object System.Collections.Generic.List[string]

function Add-Ok {
    param([string]$Message)
    Write-Host "  [OK] $Message" -ForegroundColor Green
}

function Add-Failure {
    param([string]$Message)
    $script:Failures.Add($Message)
    Write-Host "  [FAIL] $Message" -ForegroundColor Red
}

function Add-Skip {
    param([string]$Message)
    Write-Host "  [SKIP] $Message" -ForegroundColor DarkGray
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

function ConvertTo-BytesValue {
    param($Value)
    if ($null -eq $Value) {
        return $null
    }
    if ($Value -is [string]) {
        return $null
    }
    if (-not (($Value -is [int]) -or ($Value -is [long]) -or ($Value -is [double]) -or ($Value -is [decimal]))) {
        return $null
    }
    if ([double]$Value -lt 0) {
        return $null
    }
    if ([double]$Value -ne [math]::Truncate([double]$Value)) {
        return $null
    }
    return [long]$Value
}

function Get-CanonicalVariant {
    param([string]$Name)
    foreach ($candidate in @("Offline-DirectML", "Offline-CUDA", "Online")) {
        if ($candidate -ieq $Name) {
            return $candidate
        }
    }
    return $null
}

$canonicalFiles = @{
    "Offline-DirectML" = "UltraVision-Setup.exe"
    "Offline-CUDA" = "UltraVision-Setup-CUDA.exe"
    "Online" = "UltraVision-Setup-Online.exe"
}

try {
    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    } catch {
        Write-Host "[FAIL] build-manifest.json ilegivel: $($_.Exception.Message)" -ForegroundColor Red
        exit 2
    }

    Write-Host "=== UltraVision artifact verification ===" -ForegroundColor Cyan
    Write-Host "Dist:     $distPath"
    Write-Host "Manifest: $manifestPath"
    Write-Host ""

    Write-Host "[1/6] Manifesto" -ForegroundColor Yellow
    $schemaVersion = Get-Field -Object $manifest -Name "schemaVersion"
    if ($null -eq $schemaVersion -or [string]$schemaVersion -ne "1") {
        Add-Failure "schemaVersion deve ser 1 (encontrado: $schemaVersion)"
    } else {
        Add-Ok "schemaVersion=1"
    }

    $product = [string](Get-Field -Object $manifest -Name "product")
    if ($product -cne "UltraVision") {
        Add-Failure "product deve ser 'UltraVision' (encontrado: '$product')"
    } else {
        Add-Ok "product=UltraVision"
    }

    $manifestVersion = [string](Get-Field -Object $manifest -Name "version")
    if (-not [string]::IsNullOrWhiteSpace($ExpectedVersion)) {
        if ($manifestVersion -ne $ExpectedVersion) {
            Add-Failure "version deve ser '$ExpectedVersion' (encontrado: '$manifestVersion')"
        } else {
            Add-Ok "version=$manifestVersion"
        }
    } else {
        Write-Host "  [INFO] version=$manifestVersion (checagem desativada)" -ForegroundColor DarkGray
    }

    $commit = ([string](Get-Field -Object $manifest -Name "commit")).Trim().ToLowerInvariant()
    if (-not ($commit -match '^[0-9a-f]{40}$' -or $commit -match '^[0-9a-f]{64}$')) {
        Add-Failure "commit deve ser SHA git de 40 ou 64 hex (encontrado: '$commit')"
    } else {
        Add-Ok "commit=$($commit.Substring(0, [Math]::Min(12, $commit.Length)))"
    }

    $timestamp = [string](Get-Field -Object $manifest -Name "timestampUtc")
    $timestampOk = $false
    if ($timestamp -match '(Z|[+-][0-9]{2}:[0-9]{2})$') {
        try {
            [void][DateTimeOffset]::Parse($timestamp, [System.Globalization.CultureInfo]::InvariantCulture)
            $timestampOk = $true
        } catch {
            $timestampOk = $false
        }
    }
    if (-not $timestampOk) {
        Add-Failure "timestampUtc deve ser ISO-8601 com fuso (encontrado: '$timestamp')"
    } else {
        Add-Ok "timestampUtc=$timestamp"
    }

    if ($CheckGitHead) {
        $git = Get-Command "git" -ErrorAction SilentlyContinue
        if (-not $git) {
            Add-Failure "git nao encontrado para -CheckGitHead"
        } else {
            $previous = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $headOutput = @(& $git.Source rev-parse --verify HEAD 2>$null)
                $headExit = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $previous
            }
            $head = ""
            if ($headOutput.Count -gt 0) {
                $head = ([string]$headOutput[0]).Trim().ToLowerInvariant()
            }
            if ($headExit -ne 0 -or [string]::IsNullOrWhiteSpace($head)) {
                Add-Failure "nao foi possivel ler git HEAD"
            } elseif ($head -ne $commit) {
                Add-Failure "commit do manifesto ($($commit.Substring(0, [Math]::Min(12, $commit.Length)))) difere de git HEAD ($($head.Substring(0, [Math]::Min(12, $head.Length))))"
            } else {
                Add-Ok "commit confere com git HEAD"
            }
        }
    }

    Write-Host ""
    Write-Host "[2/6] Artefatos (tamanho + SHA-256)" -ForegroundColor Yellow
    $rawArtifacts = Get-Field -Object $manifest -Name "artifacts"
    if ($null -eq $rawArtifacts) {
        Add-Failure "manifesto sem array 'artifacts'"
        $artifacts = @()
    } else {
        $artifacts = @($rawArtifacts)
    }
    if ($artifacts.Count -eq 0) {
        Add-Failure "manifesto sem artefatos"
    }

    $records = @()
    $seenVariants = @{}
    $artifactIndex = 0
    foreach ($artifact in $artifacts) {
        $artifactIndex++
        $label = "artefato[$artifactIndex]"
        if ($null -eq $artifact) {
            Add-Failure "$label e nulo"
            continue
        }

        $variantRaw = [string](Get-Field -Object $artifact -Name "variant")
        $variant = Get-CanonicalVariant -Name $variantRaw
        if ($null -eq $variant) {
            Add-Failure "$label tem variante desconhecida '$variantRaw'"
            continue
        }
        if ($seenVariants.ContainsKey($variant)) {
            Add-Failure "variante duplicada no manifesto: $variant"
            continue
        }
        $seenVariants[$variant] = $true

        $fileName = [string](Get-Field -Object $artifact -Name "file")
        if ([string]::IsNullOrWhiteSpace($fileName) -or
            ([System.IO.Path]::GetFileName($fileName) -ne $fileName) -or
            ($fileName -eq ".") -or ($fileName -eq "..")) {
            Add-Failure "$label ($variant) tem 'file' invalido: '$fileName'"
            continue
        }
        if ($fileName -ine $canonicalFiles[$variant]) {
            Add-Failure "$label ($variant) deveria apontar para '$($canonicalFiles[$variant])' (encontrado: '$fileName')"
        }

        $filePath = Join-Path $distPath $fileName
        if (-not (Test-Path -LiteralPath $filePath -PathType Leaf)) {
            Add-Failure "$label ($variant) ausente em disco: $filePath"
            continue
        }

        $declaredBytes = ConvertTo-BytesValue -Value (Get-Field -Object $artifact -Name "bytes")
        if ($null -eq $declaredBytes -or $declaredBytes -le 0) {
            Add-Failure "$label ($variant) tem 'bytes' invalido"
            continue
        }

        $declaredHash = [string](Get-Field -Object $artifact -Name "sha256")
        if ($declaredHash -notmatch '^[0-9A-Fa-f]{64}$') {
            Add-Failure "$label ($variant) tem 'sha256' invalido"
            continue
        }
        $declaredHash = $declaredHash.ToLowerInvariant()

        $fileItem = Get-Item -LiteralPath $filePath
        $actualBytes = [long]$fileItem.Length
        if ($actualBytes -ne $declaredBytes) {
            Add-Failure "${variant}: bytes declarados=$declaredBytes, medidos=$actualBytes ($fileName)"
        }

        $actualHash = (Get-FileHash -LiteralPath $filePath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $declaredHash) {
            Add-Failure "${variant}: sha256 declarado=$declaredHash, medido=$actualHash ($fileName)"
        }

        $estimated = $null
        $estimatedRaw = Get-Field -Object $artifact -Name "estimatedInstalledBytes"
        if ($null -ne $estimatedRaw) {
            $estimated = ConvertTo-BytesValue -Value $estimatedRaw
            if ($null -eq $estimated -or $estimated -le 0) {
                Add-Failure "${variant}: estimatedInstalledBytes invalido"
            }
        }

        $signatureStatus = "NotChecked"
        if ($RequireAuthenticode) {
            try {
                $signature = Get-AuthenticodeSignature -LiteralPath $filePath
                $signatureStatus = [string]$signature.Status
                if ($signatureStatus -ne "Valid") {
                    Add-Failure "${variant}: Authenticode '$signatureStatus' (exigido Valid)"
                }
            } catch {
                Add-Failure "${variant}: falha ao ler Authenticode: $($_.Exception.Message)"
            }
        } else {
            try {
                $signature = Get-AuthenticodeSignature -LiteralPath $filePath
                $signatureStatus = [string]$signature.Status
            } catch {
                $signatureStatus = "NotSigned"
            }
        }

        $records += [pscustomobject][ordered]@{
            Variant = $variant
            File = $fileName
            Path = $filePath
            Bytes = $actualBytes
            Sha256 = $actualHash
            EstimatedInstalledBytes = $estimated
            SignatureStatus = $signatureStatus
        }

        if (($actualBytes -eq $declaredBytes) -and ($actualHash -eq $declaredHash)) {
            Add-Ok ("{0}: {1} ({2:N2} MiB, sha256={3}...)" -f $variant, $fileName, ($actualBytes / 1MB), $actualHash.Substring(0, 12))
        }
    }

    Write-Host ""
    Write-Host "[3/6] Variantes obrigatorias" -ForegroundColor Yellow
    $requiredVariants = New-Object System.Collections.Generic.List[string]
    if ($RequireAllVariants) {
        foreach ($candidate in @("Offline-DirectML", "Offline-CUDA", "Online")) {
            $requiredVariants.Add($candidate)
        }
    }
    foreach ($expected in $ExpectVariants) {
        $canonical = Get-CanonicalVariant -Name $expected
        if ($null -eq $canonical) {
            Add-Failure "variante desconhecida em -ExpectVariants: '$expected'"
        } elseif (-not $requiredVariants.Contains($canonical)) {
            $requiredVariants.Add($canonical)
        }
    }
    if ($requiredVariants.Count -eq 0) {
        Add-Skip "nenhuma variante extra exigida"
    } else {
        foreach ($required in $requiredVariants) {
            if (-not $seenVariants.ContainsKey($required)) {
                Add-Failure "variante obrigatoria ausente: $required"
            } else {
                Add-Ok "variante presente: $required"
            }
        }
    }

    Write-Host ""
    Write-Host "[4/6] Orcamentos (ADR-006)" -ForegroundColor Yellow
    $onlineRecord = $records | Where-Object { $_.Variant -eq "Online" } | Select-Object -First 1
    if ($null -eq $onlineRecord) {
        Add-Skip "Online ausente nesta build; orcamento de 35 MiB nao se aplica"
    } else {
        $onlineLimit = [long]($MaxOnlineMb * 1MB)
        if ($onlineRecord.Bytes -gt $onlineLimit) {
            Add-Failure ("Online={0:N2} MiB excede o orcamento de {1:N2} MiB" -f ($onlineRecord.Bytes / 1MB), $MaxOnlineMb)
        } else {
            Add-Ok ("Online={0:N2} MiB <= {1:N2} MiB" -f ($onlineRecord.Bytes / 1MB), $MaxOnlineMb)
        }
    }

    $fullRecord = $records | Where-Object { $_.Variant -eq "Offline-DirectML" } | Select-Object -First 1
    $fullBytes = $null
    $fullSource = ""
    if ($FullInstalledBytes -gt 0) {
        $fullBytes = [long]$FullInstalledBytes
        $fullSource = "-FullInstalledBytes"
    } elseif (($null -ne $fullRecord) -and ($null -ne $fullRecord.EstimatedInstalledBytes) -and ($fullRecord.EstimatedInstalledBytes -gt 0)) {
        $fullBytes = [long]$fullRecord.EstimatedInstalledBytes
        $fullSource = "estimatedInstalledBytes"
    }

    if ($null -eq $fullBytes) {
        Add-Skip "payload Full instalado nao declarado; orcamento de 2,2 GiB nao se aplica"
    } else {
        $fullLimit = [long]($MaxFullInstalledGb * 1GB)
        if ($fullBytes -gt $fullLimit) {
            Add-Failure ("Full instalado={0:N2} GiB excede o orcamento de {1:N2} GiB (fonte: {2})" -f ($fullBytes / 1GB), $MaxFullInstalledGb, $fullSource)
        } else {
            Add-Ok ("Full instalado={0:N2} GiB <= {1:N2} GiB (fonte: {2})" -f ($fullBytes / 1GB), $MaxFullInstalledGb, $fullSource)
        }
    }

    if ($RequireAuthenticode) {
        Add-Ok "Authenticode exigido e checado por artefato"
    } else {
        Add-Skip "Authenticode nao exigido (ADR-006); use -RequireAuthenticode para exigir"
    }

    Write-Host ""
    Write-Host "[5/6] SHA256SUMS.txt" -ForegroundColor Yellow
    $recordsByFile = @{}
    foreach ($record in $records) {
        $recordsByFile[$record.File] = $record
    }

    $recordsComplete = ($records.Count -eq $artifacts.Count) -and ($artifacts.Count -gt 0)
    if (-not $recordsComplete) {
        Add-Failure "SHA256SUMS nao pode ser validado/gerado porque nem todos os artefatos passaram na leitura"
    } else {
        $sortedRecords = @($records | Sort-Object -Property File)
        $builder = New-Object System.Text.StringBuilder
        foreach ($record in $sortedRecords) {
            [void]$builder.Append($record.Sha256.ToUpperInvariant())
            [void]$builder.Append("  ")
            [void]$builder.Append($record.File)
            [void]$builder.Append("`n")
        }
        $canonicalSums = $builder.ToString()

        $sumsExists = Test-Path -LiteralPath $sumsPath -PathType Leaf
        $sumsValid = $true
        $existingSums = @{}

        if ($sumsExists -and $UpdateSums) {
            # -UpdateSums e uma reescrita intencional: nao valida o conteudo antigo.
            $sumsValid = $false
        } elseif ($sumsExists) {
            $lineNumber = 0
            foreach ($line in [System.IO.File]::ReadAllLines($sumsPath)) {
                $lineNumber++
                $trimmed = $line.Trim()
                if ($trimmed.Length -eq 0) {
                    continue
                }
                $match = [regex]::Match($trimmed, '^([0-9A-Fa-f]{64})[ \t]+\*?(.+)$')
                if (-not $match.Success) {
                    Add-Failure "SHA256SUMS.txt linha $lineNumber invalida: '$trimmed'"
                    $sumsValid = $false
                    continue
                }
                $hash = $match.Groups[1].Value.ToLowerInvariant()
                $name = $match.Groups[2].Value.Trim()
                if ($existingSums.ContainsKey($name)) {
                    Add-Failure "SHA256SUMS.txt tem entrada duplicada: '$name'"
                    $sumsValid = $false
                    continue
                }
                $existingSums[$name] = $hash
            }

            foreach ($record in $records) {
                if (-not $existingSums.ContainsKey($record.File)) {
                    Add-Failure "SHA256SUMS.txt nao cobre '$($record.File)'"
                    $sumsValid = $false
                } elseif ($existingSums[$record.File] -ne $record.Sha256) {
                    Add-Failure "SHA256SUMS.txt hash divergente para '$($record.File)'"
                    $sumsValid = $false
                }
            }
            foreach ($name in $existingSums.Keys) {
                if (-not $recordsByFile.ContainsKey($name)) {
                    Add-Failure "SHA256SUMS.txt lista arquivo fora do manifesto: '$name'"
                    $sumsValid = $false
                }
            }
        } else {
            $sumsValid = $false
        }

        if ($sumsValid) {
            Add-Ok "SHA256SUMS.txt cobre exatamente os artefatos e hashes"
        } elseif ($UpdateSums -or -not $sumsExists) {
            $tempSums = "$sumsPath.tmp-$PID"
            try {
                $utf8 = New-Object System.Text.UTF8Encoding($false)
                [System.IO.File]::WriteAllText($tempSums, $canonicalSums, $utf8)
                Move-Item -LiteralPath $tempSums -Destination $sumsPath -Force
                if ($sumsExists) {
                    Add-Ok "SHA256SUMS.txt reescrito a partir do manifesto"
                } else {
                    Add-Ok "SHA256SUMS.txt criado a partir do manifesto"
                }
            } finally {
                if (Test-Path -LiteralPath $tempSums) {
                    Remove-Item -LiteralPath $tempSums -Force -ErrorAction SilentlyContinue
                }
            }
        } else {
            Add-Failure "SHA256SUMS.txt divergente; reexecute com -UpdateSums para reescrever"
        }
    }

    Write-Host ""
    Write-Host "[6/6] Resumo" -ForegroundColor Yellow
    if ($records.Count -gt 0) {
        foreach ($record in $records) {
            Write-Host ("  {0,-18} {1,-34} {2,10:N2} MiB  {3}" -f $record.Variant, $record.File, ($record.Bytes / 1MB), $record.SignatureStatus) -ForegroundColor DarkGray
        }
    }
    Write-Host ("  version={0} commit={1}" -f $manifestVersion, $commit) -ForegroundColor DarkGray

    if ($script:Failures.Count -gt 0) {
        Write-Host ""
        Write-Host ("[FAIL] {0} checagem(ns) falharam." -f $script:Failures.Count) -ForegroundColor Red
        exit 1
    }

    Write-Host ""
    Write-Host "[PASS] Manifesto, hashes, soma e orcamentos conferem." -ForegroundColor Green
    exit 0
} catch {
    Write-Host ""
    Write-Host "[FAIL] Erro inesperado: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
