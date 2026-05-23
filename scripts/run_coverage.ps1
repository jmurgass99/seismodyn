# Ejecuta pytest con coverage. Falla si gate < 50%.
param([switch]$Open, [switch]$IncludeExamples)

$ErrorActionPreference = "Stop"

$markFilter = "not slow and not examples and not gpu"
if ($IncludeExamples) {
    $markFilter = "not gpu"
}

python -m pytest `
    --cov `
    --cov-report=term-missing `
    --cov-report=html `
    --cov-report=xml `
    -q `
    -m "$markFilter"

if ($LASTEXITCODE -ne 0) {
    Write-Host "Coverage gate o tests fallaron (ver htmlcov/index.html)" -ForegroundColor Red
    exit 1
}
Write-Host "Coverage OK" -ForegroundColor Green
if ($Open) { Start-Process "htmlcov/index.html" }
