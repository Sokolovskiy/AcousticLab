param(
    [string]$Prepared = "$PSScriptRoot/prepared-02",
    [string]$Output = "$PSScriptRoot/build-results",
    [int]$ArenaBytes = 6291456,
    [int]$ArenaInternal = 0
)
$ErrorActionPreference = 'Stop'
if (-not $env:IDF_PATH) { throw 'Activate ESP-IDF before running this script.' }
if (Test-Path -LiteralPath $Output) { throw 'Use a new output directory.' }
$Prepared = (Resolve-Path -LiteralPath $Prepared).Path.Replace('\','/')
$firmware = "$PSScriptRoot/firmware"
$build = "$PSScriptRoot/build"
New-Item -ItemType Directory -Path $Output | Out-Null
$records = @()
$manifest = Get-Content -LiteralPath "$Prepared/manifest.json" -Raw | ConvertFrom-Json
foreach ($candidate in $manifest.models.PSObject.Properties.Name) {
    $destination = Join-Path $Output $candidate
    New-Item -ItemType Directory -Path $destination | Out-Null
    $arguments = @("$env:IDF_PATH/tools/idf.py", '-C', $firmware, '-B', $build,
        '-DIDF_TARGET=esp32s3', "-DBENCH_DATA=$Prepared/$candidate",
        "-DBENCH_ARENA_BYTES=$ArenaBytes", "-DBENCH_ARENA_INTERNAL=$ArenaInternal", 'build')
    & python @arguments *> "$destination/build.log"
    $buildExit = $LASTEXITCODE
    $record = [ordered]@{model=$candidate; build_exit=$buildExit; build_pass=($buildExit -eq 0);
        hardware_measured=$false; arena_capacity=$ArenaBytes; arena_internal=$ArenaInternal;
        command=(@('python') + $arguments)}
    if ($buildExit -eq 0) {
        foreach ($file in @('acousticlab_benchmark.bin','acousticlab_benchmark.elf',
                'acousticlab_benchmark.map','flasher_args.json','project_description.json')) {
            Copy-Item -LiteralPath "$build/$file" -Destination $destination
        }
        Copy-Item -LiteralPath "$firmware/sdkconfig" -Destination $destination
        Copy-Item -LiteralPath "$firmware/dependencies.lock" -Destination $destination
        Copy-Item -LiteralPath "$build/bootloader/bootloader.bin" -Destination "$destination/bootloader.bin"
        Copy-Item -LiteralPath "$build/partition_table/partition-table.bin" -Destination "$destination/partition-table.bin"
        & python -m esp_idf_size --format json2 --output-file "$destination/size.json" "$build/acousticlab_benchmark.map"
        if ($LASTEXITCODE -ne 0) { throw "Size analysis failed: $candidate" }
        & python "$PSScriptRoot/verify_elf.py" --elf "$destination/acousticlab_benchmark.elf" --manifest "$Prepared/manifest.json" --model $candidate --out "$destination/embedded-integrity.json"
        if ($LASTEXITCODE -ne 0) { throw "Embedded payload verification failed: $candidate" }
        $record.app_binary_bytes = (Get-Item -LiteralPath "$destination/acousticlab_benchmark.bin").Length
        $record.app_sha256 = (Get-FileHash -LiteralPath "$destination/acousticlab_benchmark.bin" -Algorithm SHA256).Hash.ToLower()
    }
    $records += $record
    $records | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath "$Output/build-summary.json" -Encoding utf8
    Write-Host "$candidate build=$($record.build_pass) app_bytes=$($record.app_binary_bytes)"
}
