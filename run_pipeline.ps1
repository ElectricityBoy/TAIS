<#
.SYNOPSIS
  Executa o pipeline completo: simulador Zabbix VSAT -> Mock API -> extrator -> ML.

.EXAMPLE
  .\run_pipeline.ps1                 # gera banco novo, extrai e roda o benchmark
  .\run_pipeline.ps1 -SkipGenerate   # reaproveita data\zabbix_sim.db
  .\run_pipeline.ps1 -SkipMl         # para após a extração
#>
param(
    [int]$Hosts = 200,
    [int]$Days = 7,
    [int]$Seed = 42,
    [int]$Port = 8765,
    [switch]$SkipGenerate,
    [switch]$SkipMl
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Invoke-NativeStep {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [Parameter(Mandatory = $true)][string[]]$ArgsList,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @ArgsList
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
    if ($exitCode -ne 0) {
        throw "$FailureMessage (exit code $exitCode)"
    }
}

$venvBin = Join-Path $PSScriptRoot ".venv\Scripts"
$python = Join-Path $venvBin "python.exe"
$sim = Join-Path $venvBin "zabbix-vsat-sim.exe"
if (-not (Test-Path $python)) {
    throw "Ambiente .venv não encontrado. Rode: py -3.13 -m venv .venv; .\.venv\Scripts\pip install -e "".[dev,pipeline]"""
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()

if (-not $SkipGenerate) {
    Write-Host "==> [1/4] Gerando dados sintéticos ($Hosts hosts x $Days dias)" -ForegroundColor Cyan
    Invoke-NativeStep -Exe $sim -ArgsList @("generate", "--hosts", "$Hosts", "--days", "$Days", "--seed", "$Seed") -FailureMessage "Falha na geração"
} else {
    Write-Host "==> [1/4] Reaproveitando data\zabbix_sim.db" -ForegroundColor Cyan
}

Write-Host "==> [2/4] Subindo Mock da Zabbix API na porta $Port" -ForegroundColor Cyan
$server = Start-Process -FilePath $sim -ArgumentList @("serve", "--port", "$Port") -PassThru -WindowStyle Hidden
try {
    $healthy = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($h.db_exists) { $healthy = $true; break }
        } catch { }
    }
    if (-not $healthy) { throw "Mock API não respondeu em http://127.0.0.1:$Port/health" }

    Write-Host "==> [3/4] Extraindo via JSON-RPC (Agente 2)" -ForegroundColor Cyan
    Invoke-NativeStep -Exe $python -ArgsList @("-m", "extractor", "--url", "http://127.0.0.1:$Port/api_jsonrpc.php", "--days", "$Days", "--out", "data") -FailureMessage "Falha na extração"
}
finally {
    if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force }
    Write-Host "    Mock API encerrado."
}

if (-not $SkipMl) {
    Write-Host "==> [4/4] EDA + benchmark de previsão de falhas (Agente 3)" -ForegroundColor Cyan
    Invoke-NativeStep -Exe $python -ArgsList @("-m", "ml", "run", "--data", "data", "--out", "data/reports/ml", "--seed", "$Seed") -FailureMessage "Falha no módulo de ML"
}

$sw.Stop()
Write-Host ("Pipeline concluído em {0:N0}s. Relatórios em data\reports\" -f $sw.Elapsed.TotalSeconds) -ForegroundColor Green
