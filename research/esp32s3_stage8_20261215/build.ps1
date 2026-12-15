$ErrorActionPreference = 'Stop'
if (Test-Path "$PSScriptRoot/final-device-state.json") { throw 'Completed experiment; use a new research directory' }
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
$stage = $PSScriptRoot.Replace('\','/')
& python "$env:IDF_PATH/tools/idf.py" -C "$stage/firmware" -B "$stage/build" "-DSDKCONFIG=$stage/sdkconfig" "-DSDKCONFIG_DEFAULTS=$stage/sdkconfig.defaults" build *> "$stage/build.txt"
if ($LASTEXITCODE -ne 0) { throw 'Stage 8 build failed; see build.txt' }
& python -m esp_idf_size --format json2 --output-file "$stage/firmware-size.json" "$stage/build/acousticlab_stage8.map"
if ($LASTEXITCODE -ne 0) { throw 'Firmware size analysis failed' }
