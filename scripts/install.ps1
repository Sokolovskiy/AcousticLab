param([switch]$SkipModels, [switch]$RunTests)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '2'
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.11 x64 from python.org, then retry.' }
}
& $python -c "import sys; assert sys.version_info[:2] == (3,11), 'Python 3.11 is required'"
if ($LASTEXITCODE -ne 0) { throw 'The existing .venv uses an incompatible Python version.' }
& $python -m pip install --disable-pip-version-check -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
if (-not $SkipModels) {
    & $python scripts\download_models.py
    if ($LASTEXITCODE -ne 0) { throw 'Model download or verified INT8 preparation failed.' }
}
if ($RunTests) {
    & $python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
}
Write-Host 'Ready. Launch with: .\scripts\run.ps1'
