param(
    [ValidateSet('All', 'Data', 'Train', 'Evaluate', 'Report', 'Demo')]
    [string]$Stage = 'All',
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
$env:PYTHONUTF8 = '1'

function Invoke-ProjectPython {
    param([string[]]$PyArgs)
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed ($LASTEXITCODE): $($PyArgs -join ' ')"
    }
}

Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if ($Stage -in @('All', 'Data')) {
        Invoke-ProjectPython @('-m', 'pip', 'install', '-r', 'requirements.txt')
        Invoke-ProjectPython @('-m', 'src.data.prepare_data')
        Invoke-ProjectPython @('scripts/verify_wp0.py')
    }
    if ($Stage -in @('All', 'Train')) {
        Invoke-ProjectPython @('-m', 'src.eval.eval_m0')
        Invoke-ProjectPython @('-u', '-m', 'src.train.train_m1', '--epochs', '16', '--min-epochs', '12', '--batch-size', '64')
        Invoke-ProjectPython @('scripts/verify_wp1.py')
        Invoke-ProjectPython @('-u', '-m', 'src.train.train_bi_encoder', 'm2', '--epochs', '4', '--batch-size', '64', '--trainable-layers', '4')
        Invoke-ProjectPython @('-u', '-m', 'src.train.train_bi_encoder', 'mine', '--batch-size', '64')
        Invoke-ProjectPython @('-u', '-m', 'src.train.train_bi_encoder', 'm3', '--epochs', '5', '--batch-size', '64', '--trainable-layers', '4')
        foreach ($variant in @('m4a', 'm4b')) {
            Invoke-ProjectPython @('-u', '-m', 'src.train.train_cross_encoder', $variant, '--epochs', '4', '--batch-size', '64', '--trainable-layers', '4')
        }
        Invoke-ProjectPython @('scripts/verify_wp2.py')
    }
    if ($Stage -in @('All', 'Evaluate')) {
        Invoke-ProjectPython @('-u', '-m', 'src.eval.export_and_benchmark_onnx', 'export')
        Invoke-ProjectPython @('-u', '-m', 'src.eval.calibrate_ood')
        Invoke-ProjectPython @('-u', '-m', 'src.eval.run_final_benchmark')
        Invoke-ProjectPython @('-u', '-m', 'src.eval.export_and_benchmark_onnx', 'benchmark')
        Invoke-ProjectPython @('scripts/verify_wp3.py')
        Invoke-ProjectPython @('scripts/plot_figures.py')
        Invoke-ProjectPython @('scripts/verify_wp4.py')
    }
    if ($Stage -in @('All', 'Report')) {
        Invoke-ProjectPython @('scripts/build_report.py')
        Invoke-ProjectPython @('scripts/export_pdf.py')
        Invoke-ProjectPython @('scripts/verify_wp5.py')
    }
    if ($Stage -eq 'Demo') {
        & (Join-Path $PSScriptRoot 'run_demo.ps1') -Port $Port -Python $Python
        if ($LASTEXITCODE -ne 0) {
            throw "Demo failed ($LASTEXITCODE)"
        }
    }
}
finally {
    Pop-Location
}

