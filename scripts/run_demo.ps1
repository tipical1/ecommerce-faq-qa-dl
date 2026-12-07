param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
$env:HF_HUB_OFFLINE = '1'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    Write-Host "http://127.0.0.1:$Port"
    & $Python -m uvicorn app.server:app --host 127.0.0.1 --port $Port
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode

