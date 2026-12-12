$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '2'
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run .\scripts\install.ps1 first.' }
& $python main.py
if ($LASTEXITCODE -ne 0) { throw "Acoustic Model Lab exited with code $LASTEXITCODE" }
