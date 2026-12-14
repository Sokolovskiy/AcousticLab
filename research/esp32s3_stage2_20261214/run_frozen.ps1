param([Parameter(Mandatory=$true)][string]$Run,[int]$Timeout=1500)
$ErrorActionPreference='Stop'
if(-not $env:IDF_PATH) { throw 'Activate ESP-IDF first.' }
$Run=(Resolve-Path $Run).Path
if(Test-Path -LiteralPath "$Run/device.txt") { throw 'Capture already exists.' }
& python -m esptool --chip esp32s3 --port COM42 --baud 921600 write-flash --flash-mode dio --flash-size 16MB --flash-freq 80m 0 "$Run/bootloader.bin" 0x8000 "$Run/partition-table.bin" 0x10000 "$Run/acousticlab_stage2.bin" *> "$Run/flash.log"
if($LASTEXITCODE -ne 0) { throw 'Flash failed.' }
& python "$PSScriptRoot/../esp32s3_stage1_20261214/capture.py" --port COM42 --timeout $Timeout --out "$Run/device.txt" *> "$Run/capture.log"
if($LASTEXITCODE -ne 0) { throw 'Capture failed.' }
