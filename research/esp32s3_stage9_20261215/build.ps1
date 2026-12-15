$ErrorActionPreference = 'Stop'
if (Test-Path "$PSScriptRoot/final-device-state.json") { throw 'Completed experiment; use a new research directory' }
$env:PYTHONUTF8 = '1'
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
$stage = $PSScriptRoot.Replace('\','/')
& python "$env:IDF_PATH/tools/idf.py" -C "$stage/firmware" -B "$stage/build" "-DSDKCONFIG=$stage/sdkconfig" "-DSDKCONFIG_DEFAULTS=$stage/sdkconfig.defaults" build *> "$stage/build.txt"
if ($LASTEXITCODE -ne 0) { throw 'Stage 9 build failed; see build.txt' }
