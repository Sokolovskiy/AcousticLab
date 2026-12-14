$ErrorActionPreference='Stop'
$desktopPython='C:/Projects/AcousticLab/.venv/Scripts/python.exe'
$stage='C:/Projects/AcousticLab/research/esp32s3_stage2_20261214'
$experiments=@(
    @{run='run-04';prepared='no-reload-01';timeout=400},
    @{run='run-03';prepared='controls-01';timeout=600},
    @{run='run-05';prepared='formats-02/extended_int8';timeout=900},
    @{run='run-06';prepared='formats-02/extended_qat_int8';timeout=900},
    @{run='run-07';prepared='small-arena-01';timeout=300}
)
foreach($experiment in $experiments) {
    & "$stage/run_frozen.ps1" -Run "$stage/$($experiment.run)" -Timeout $experiment.timeout
    & $desktopPython "$stage/analyze_runs.py" --run "$stage/$($experiment.run)" --prepared "$stage/$($experiment.prepared)"
    if($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
}
