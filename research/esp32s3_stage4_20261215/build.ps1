param([Parameter(Mandatory=$true)][ValidateSet('espdl-w8a8','espdl-w8a16','espdl-w16a16')][string]$Variant)
$ErrorActionPreference = 'Stop'
if (-not $env:IDF_PATH) { throw 'Activate ESP-IDF first.' }
$stage = $PSScriptRoot.Replace('\','/')
$prepared = "$stage/prepared/$Variant"
$run = "$stage/runs/$Variant"
if (Test-Path "$run/build-summary.json") { throw 'Completed build already exists.' }
New-Item -ItemType Directory -Force $run | Out-Null
$runtime = 'espdl'
$build = "$stage/runs/espdl-w8a8/build"
$config = "$stage/runs/espdl-w8a8/sdkconfig"
New-Item -ItemType Directory -Force "$stage/runs/espdl-w8a8" | Out-Null
if (-not (Test-Path $config)) { Copy-Item "$stage/sdkconfig.defaults" $config }
& python "$env:IDF_PATH/tools/idf.py" -C "$stage/firmware" -B $build "-DSDKCONFIG=$config" "-DBENCH_DATA=$prepared" "-DBENCH_RUNTIME=$runtime" build *> "$run/build.log"
if ($LASTEXITCODE -ne 0) { throw "Build failed: $run/build.log" }
foreach ($name in @('acousticlab_stage4.bin','acousticlab_stage4.elf','acousticlab_stage4.map','flasher_args.json')) { Copy-Item "$build/$name" "$run/$name" }
Copy-Item "$build/bootloader/bootloader.bin" "$run/bootloader.bin"
Copy-Item "$build/partition_table/partition-table.bin" "$run/partition-table.bin"
if ($run -ne "$stage/runs/espdl-w8a8") { Copy-Item $config "$run/sdkconfig" }
Copy-Item "$stage/firmware/dependencies.lock" "$run/dependencies.lock"
& python -m esp_idf_size --format json2 --output-file "$run/size.json" "$run/acousticlab_stage4.map"
if ($LASTEXITCODE -ne 0) { throw 'Size analysis failed.' }
[ordered]@{variant=$Variant;runtime=$runtime;app_bytes=(Get-Item "$run/acousticlab_stage4.bin").Length;app_sha256=(Get-FileHash "$run/acousticlab_stage4.bin").Hash.ToLower();build_exit=0} | ConvertTo-Json | Set-Content "$run/build-summary.json"
