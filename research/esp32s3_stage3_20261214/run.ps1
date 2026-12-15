param([Parameter(Mandatory=$true)][string]$Variant,[string]$Port='COM42')
$ErrorActionPreference = 'Stop'
if (-not $env:IDF_PATH) { throw 'Activate ESP-IDF first.' }
$run = "$PSScriptRoot/runs/$Variant"
if (-not (Test-Path "$run/build-summary.json")) { throw 'Build not complete.' }
if (Test-Path "$run/device-01.txt") { throw 'Use a new capture series.' }
$backup = "$PSScriptRoot/pre-stage3-flash.bin"
if (-not (Test-Path $backup) -or (Get-Item $backup).Length -ne 16777216) { throw 'Complete pre-stage3 flash backup is required.' }
& python -m esptool --chip esp32s3 --port $Port --baud 921600 write-flash --flash-mode dio --flash-size 16MB --flash-freq 80m 0 "$run/bootloader.bin" 0x8000 "$run/partition-table.bin" 0x10000 "$run/acousticlab_stage3.bin" *> "$run/flash.log"
if ($LASTEXITCODE -ne 0) { throw 'Flash failed.' }
foreach ($index in 1..3) {
    $suffix = '{0:d2}' -f $index
    & python "$PSScriptRoot/capture.py" --port $Port --out "$run/device-$suffix.txt" *> "$run/capture-$suffix.log"
    if ($LASTEXITCODE -ne 0) { throw 'Capture failed.' }
}
