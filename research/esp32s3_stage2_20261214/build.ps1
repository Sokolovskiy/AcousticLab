param([string]$Prepared,[string]$Run,[switch]$Flash)
$ErrorActionPreference='Stop'
if (-not $env:IDF_PATH) { throw 'Activate ESP-IDF first.' }
$stage=(Resolve-Path $PSScriptRoot).Path.Replace('\','/')
$Prepared=(Resolve-Path $Prepared).Path.Replace('\','/')
if (Test-Path $Run) { throw 'Use a new run directory.' }
New-Item -ItemType Directory $Run | Out-Null
$Run=(Resolve-Path $Run).Path.Replace('\','/')
$build="$stage/run-01/build"
Copy-Item "$stage/firmware/main/diagnostics.cc" "$Run/diagnostics.cc"
Copy-Item "$Prepared/bench_data.h" "$Run/bench_data.h"
$arguments=@("$env:IDF_PATH/tools/idf.py",'-C',"$stage/firmware",'-B',$build,"-DBENCH_DATA=$Prepared",'build')
& python @arguments *> "$Run/build.log"
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
foreach($name in @('acousticlab_stage2.bin','acousticlab_stage2.elf','acousticlab_stage2.map','flasher_args.json')) { Copy-Item "$build/$name" "$Run/$name" }
Copy-Item "$build/bootloader/bootloader.bin" "$Run/bootloader.bin"
Copy-Item "$build/partition_table/partition-table.bin" "$Run/partition-table.bin"
Copy-Item "$stage/run-01/sdkconfig" "$Run/sdkconfig"
Copy-Item "$stage/firmware/dependencies.lock" "$Run/dependencies.lock"
& python "$stage/verify_elf.py" --elf "$Run/acousticlab_stage2.elf" --reference "$Prepared/reference.json" --out "$Run/embedded-integrity.json"
if ($LASTEXITCODE -ne 0) { throw 'ELF payload mismatch.' }
& python -m esp_idf_size --format json2 --output-file "$Run/size.json" "$Run/acousticlab_stage2.map"
if ($LASTEXITCODE -ne 0) { throw 'Size analysis failed.' }
[ordered]@{command=(@('python')+$arguments);app_bytes=(Get-Item "$Run/acousticlab_stage2.bin").Length;app_sha256=(Get-FileHash "$Run/acousticlab_stage2.bin").Hash.ToLower();build_exit=0} | ConvertTo-Json -Depth 4 | Set-Content "$Run/build-summary.json"
if ($Flash) {
    & python "$env:IDF_PATH/tools/idf.py" -C "$stage/firmware" -B $build -p COM42 -b 921600 flash *> "$Run/flash.log"
    if ($LASTEXITCODE -ne 0) { throw 'Flash failed.' }
}
