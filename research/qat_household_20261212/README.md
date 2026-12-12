# Isolated household YAMNet QAT pilot

Ukrainian report: [REPORT.uk.md](REPORT.uk.md).

Only the original 521-output YAMNet is studied. No production model, Extended
model, frontend, threshold, application setting or prior experiment is changed.
The training and export dependencies are reused read-only from the previous
quantization study (Python 3.11, TensorFlow 2.15.1, TF-MOT 0.7.5).

From `C:/Projects/AcousticLab`, use a fresh run name:

```powershell
.venv/Scripts/python.exe research/qat_household_20261212/audit_data.py
.venv/Scripts/python.exe research/qat_household_20261212/run_experiment.py --run-name pilot-04
.venv/Scripts/python.exe research/qat_household_20261212/verify_experiment.py --run-name pilot-04
.venv/Scripts/python.exe research/qat_household_20261212/write_report.py --run-name pilot-04 --output REPORT-pilot-04.uk.md
```

The run refuses an existing directory. Verification and report generation refuse
overwriting their outputs. The frozen plan precedes training and test inference.
Scores, source records, audio hashes, training order, validation history, all three
epoch checkpoints, graph signatures, latency samples and file integrity evidence
are preserved. Checkpoints contain model weights; the script reproduces the full
run from its fixed seed rather than resuming Adam from an intermediate epoch.
Deterministic CPU operations are enabled; exact cross-version or cross-hardware
bitwise reproduction is not asserted.

Training uses weak positive clip labels and FP32 soft-target regularization.
Unlabeled classes are not asserted absent. Test and forgetting guard are used only
after validation selects the checkpoint. The untrained QAT control uses the same
training-only initial range pass, without an optimizer step.

ESC-50 collection license is CC BY-NC 3.0; recording attribution remains in the
existing dataset LICENSE files. FSD50K has per-clip Freesound licenses, recorded
for guard samples in the plan. No audio is copied or redistributed.

`pilot-01` and `pilot-02` are preserved failed diagnostics for TF-MOT wrapper
trainability. The first was rejected after training by the BN integrity gate;
the second failed preflight before training. Neither evaluated test/guard or
produced a final trained INT8 export. `pilot-03` explicitly excludes BN variables
from the optimizer while keeping frozen BN statistics and checks all BN tensors
after training. Original failed scripts and failure records remain in their runs.
