param([ValidateSet('w8a8','w8a16','w16a16')][string]$Scheme)
$ErrorActionPreference = 'Stop'
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
$stage = $PSScriptRoot.Replace('\','/')
$run = "$stage/runs/$Scheme"
New-Item -ItemType Directory -Force $run | Out-Null
if (Test-Path "$run/acousticlab_stage5.bin") { throw 'Completed build exists.' }
& python "$env:IDF_PATH/tools/idf.py" -C "$stage/firmware" -B "$stage/build" "-DSDKCONFIG=$stage/sdkconfig" -DAUDIT_MINIMAL=OFF "-DAUDIT_DATA=$stage/prepared/$Scheme" "-DAUDIT_MODEL=$stage/../esp32s3_stage4_20261215/prepared/espdl-$Scheme/model.data" build *> "$run/build.log"
if ($LASTEXITCODE -ne 0) { throw "Build failed: $run/build.log" }
foreach ($name in @('acousticlab_stage5.bin','acousticlab_stage5.elf','acousticlab_stage5.map','flasher_args.json')) { Copy-Item "$stage/build/$name" "$run/$name" }
Copy-Item "$stage/build/bootloader/bootloader.bin" "$run/bootloader.bin"
Copy-Item "$stage/build/partition_table/partition-table.bin" "$run/partition-table.bin"
Copy-Item "$stage/sdkconfig" "$run/sdkconfig"
