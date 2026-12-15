param([string]$Port='COM42')
$ErrorActionPreference = 'Stop'
$stage = $PSScriptRoot
$backup = "$stage/pre-stage4-flash.bin"
if ((Get-Item -LiteralPath $backup).Length -ne 16777216) { throw 'Full Flash backup required.' }
$before = (Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash.ToLower()
if (Test-Path "$stage/final-device-state.json") { throw 'Restore already finalized.' }
& python -m esptool --chip esp32s3 --port $Port --baud 921600 write-flash --flash-mode dio --flash-size 16MB --flash-freq 80m 0 $backup *> "$stage/restore.log"
if ($LASTEXITCODE -ne 0) { throw 'Restore failed.' }
& python -m esptool --chip esp32s3 --port $Port --baud 921600 verify-flash 0 $backup *> "$stage/restore-verify.log"
if ($LASTEXITCODE -ne 0) { throw 'Flash verification failed.' }
& python -m esptool --chip esp32s3 --port $Port --baud 921600 read-flash 0 0x1000000 "$stage/post-restore-flash.bin" *> "$stage/restore-read.log"
if ($LASTEXITCODE -ne 0) { throw 'Read-back failed.' }
$after = (Get-FileHash -LiteralPath "$stage/post-restore-flash.bin" -Algorithm SHA256).Hash.ToLower()
if ($before -ne $after) { throw 'Full Flash SHA256 mismatch.' }
[ordered]@{restored=$true;bytes=16777216;before_sha256=$before;after_sha256=$after;verify_flash_exit=0;full_readback_match=$true} | ConvertTo-Json | Set-Content "$stage/final-device-state.json"
