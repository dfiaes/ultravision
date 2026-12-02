[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$RunDir,
    [Parameter(Mandatory = $true)][string]$Frozen,
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Context,
    [string]$Audit,
    [string]$Config,
    [string]$Binary
)
$ErrorActionPreference = 'Stop'

# O contexto é fornecido pelo operador: este script não executa nem inspeciona o run.
$run = (Resolve-Path -LiteralPath $RunDir).ProviderPath
if (-not (Test-Path -LiteralPath $run -PathType Container)) { throw 'RunDir deve ser um diretório existente.' }
function Get-Artifact([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $null }
    $item = Get-Item -LiteralPath $Path -Force
    if ($item.PSIsContainer) { throw "Esperado arquivo: $Path" }
    $hash = Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256
    return [ordered]@{ path_local = $item.FullName; bytes = $item.Length; sha256 = $hash.Hash.ToLowerInvariant() }
}
$contextItem = Get-Item -LiteralPath $Context -Force
if ($contextItem.PSIsContainer) { throw 'Context deve ser um arquivo JSON.' }
$contextData = Get-Content -LiteralPath $contextItem.FullName -Raw | ConvertFrom-Json
if ($null -eq $contextData -or $contextData -is [array] -or $contextData -is [string] -or $contextData -is [ValueType]) { throw 'Context deve conter um objeto JSON.' }
$artifacts = [ordered]@{
    frozen = Get-Artifact $Frozen
    baseline = Get-Artifact $Baseline
    audit = Get-Artifact $Audit
    config = Get-Artifact $Config
    binary = Get-Artifact $Binary
}
$manifest = [ordered]@{
    schema_version = 1
    generated_at_utc = [DateTime]::UtcNow.ToString('o')
    context = $contextData
    artifacts = $artifacts
    limitations = @('Contexto informado pelo operador; não verificado automaticamente.', 'Campos ausentes devem ser registrados com null e motivo no contexto; este helper não valida completude nem autoriza execução ou gate.', 'Paths e hashes são privados; manter manifesto local e fora do Git.')
}
$json = $manifest | ConvertTo-Json -Depth 64
$destination = Join-Path $run 'run-manifest.json'
# CreateNew impede também sobrescrita concorrente, sem janela de teste/escrita.
$stream = [IO.File]::Open($destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
try {
    $writer = New-Object IO.StreamWriter($stream, (New-Object Text.UTF8Encoding($false)))
    try { $writer.Write($json) } finally { $writer.Dispose() }
} finally { $stream.Dispose() }
Write-Output 'Manifesto local criado: run-manifest.json'
