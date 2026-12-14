$ErrorActionPreference='Stop'
$stage='C:/Projects/AcousticLab/research/esp32s3_stage2_20261214'
$desktopPython='C:/Projects/AcousticLab/.venv/Scripts/python.exe'
foreach($experiment in @(@{run='run-09';prepared='no-reload-02';timeout=500},@{run='run-08';prepared='controls-02';timeout=600},@{run='run-10';prepared='internal-ptq-01';timeout=300},@{run='run-11';prepared='internal-qat-01';timeout=300})) {
    & "$stage/run_frozen.ps1" -Run "$stage/$($experiment.run)" -Timeout $experiment.timeout
    & $desktopPython "$stage/analyze_runs.py" --run "$stage/$($experiment.run)" --prepared "$stage/$($experiment.prepared)"
    if($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
}
& python -m esptool --chip esp32s3 --port COM42 --baud 921600 write-flash --flash-mode dio --flash-size 16MB --flash-freq 80m 0 "$stage/run-07/bootloader.bin" 0x8000 "$stage/run-07/partition-table.bin" 0x10000 "$stage/run-07/acousticlab_stage2.bin" *> "$stage/run-07/final-restore-flash.log"
if($LASTEXITCODE -ne 0) { throw 'Final restore flash verification failed.' }
[ordered]@{model='Unchanged Extended INT16x8';arena_bytes=524288;refill_each_invoke=$true;firmware_source_run='run-07';app_sha256=(Get-FileHash "$stage/run-07/acousticlab_stage2.bin").Hash.ToLower();flash_verification_exit=0;flash_log_sha256=(Get-FileHash "$stage/run-07/final-restore-flash.log").Hash.ToLower();new_measurement_claim=$false} | ConvertTo-Json | Set-Content "$stage/final-device-state.json"
