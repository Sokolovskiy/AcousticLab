param(
    [string]$Prepared = "$PSScriptRoot/prepared-05",
    [string]$Run = "$PSScriptRoot/run-03",
    [string]$BuildDirectory = ''
)
$ErrorActionPreference = 'Stop'
if (-not $env:IDF_PATH) { throw 'Activate ESP-IDF first.' }
if (Test-Path -LiteralPath $Run) { throw 'Use a new run directory.' }
New-Item -ItemType Directory -Path $Run | Out-Null
$Run = (Resolve-Path -LiteralPath $Run).Path.Replace('\', '/')
if (-not $BuildDirectory) { $BuildDirectory = "$Run/build" }
$BuildDirectory = [IO.Path]::GetFullPath($BuildDirectory).Replace('\', '/')
$Prepared = (Resolve-Path -LiteralPath $Prepared).Path.Replace('\', '/')
$firmware = (Resolve-Path "$PSScriptRoot/../esp32s3_benchmark_20261212/firmware").Path.Replace('\', '/')
$defaults = "$PSScriptRoot/sdkconfig.defaults".Replace('\', '/')
$arguments = @("$env:IDF_PATH/tools/idf.py", '-C', $firmware, '-B', $BuildDirectory,
    '-DIDF_TARGET=esp32s3', "-DSDKCONFIG=$Run/sdkconfig", "-DSDKCONFIG_DEFAULTS=$defaults",
    "-DBENCH_DATA=$Prepared/Extended_INT16x8", '-DBENCH_STAGE1=ON',
    '-DBENCH_ARENA_BYTES=6291456', '-DBENCH_ARENA_INTERNAL=0', 'build')
& python @arguments *> "$Run/build.log"
$buildExit = $LASTEXITCODE
$record = [ordered]@{build_exit=$buildExit; hardware_measured=$false; command=(@('python') + $arguments)}
if ($buildExit -eq 0) {
    Copy-Item "$firmware/dependencies.lock" "$Run/dependencies.lock"
    foreach ($name in @('acousticlab_benchmark.bin', 'acousticlab_benchmark.elf', 'acousticlab_benchmark.map')) {
        Copy-Item "$BuildDirectory/$name" "$Run/$name"
    }
    Copy-Item "$BuildDirectory/bootloader/bootloader.bin" "$Run/bootloader.bin"
    Copy-Item "$BuildDirectory/partition_table/partition-table.bin" "$Run/partition-table.bin"
    & python -m esp_idf_size --format json2 --output-file "$Run/size.json" "$Run/acousticlab_benchmark.map"
    if ($LASTEXITCODE -ne 0) { throw 'Size analysis failed.' }
    & python "$PSScriptRoot/../esp32s3_benchmark_20261212/verify_elf.py" --elf "$Run/acousticlab_benchmark.elf" --manifest "$Prepared/manifest.json" --model Extended_INT16x8 --out "$Run/embedded-integrity.json"
    if ($LASTEXITCODE -ne 0) { throw 'ELF integrity failed.' }
    $record.app_bytes = (Get-Item "$Run/acousticlab_benchmark.bin").Length
    $record.app_sha256 = (Get-FileHash "$Run/acousticlab_benchmark.bin" -Algorithm SHA256).Hash.ToLower()
}
$record | ConvertTo-Json -Depth 8 | Set-Content "$Run/build-summary.json" -Encoding utf8
if ($buildExit -ne 0) { throw "Build failed: $buildExit" }
