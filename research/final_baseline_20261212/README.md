# Final existing-artifact baseline comparison

Ukrainian report: [REPORT.uk.md](REPORT.uk.md).

This study evaluates five existing 521-output artifacts. It contains no training,
conversion, threshold optimization, frontend changes or model promotion.
`run-01/plan.json` was frozen before model inference. All earlier artifacts are
read-only. Source-disjoint ESC-50 supplements a broad FSD50K eval subset.
FSD50K was previously evaluated in this project; original AudioSet pretraining
overlap cannot be ruled out. Do not call the entire corpus a pristine blind test.

The fixed selection contains 400 FSD clips (one per uploader, 40 per group) and
100 ESC clips (five per household category, unseen known source IDs).
All full live windows are retained, with the existing 0.975 s window / 0.5 s hop.
No predictions are reused from previous studies.

Use the existing Python 3.11 environment:

```powershell
.venv/Scripts/python.exe research/final_baseline_20261212/evaluate.py prepare
.venv/Scripts/python.exe research/final_baseline_20261212/verify.py audit-audio
.venv/Scripts/python.exe research/final_baseline_20261212/evaluate.py run
.venv/Scripts/python.exe research/final_baseline_20261212/analyze.py
.venv/Scripts/python.exe research/final_baseline_20261212/verify.py
```

`prepare`, the audit, analysis and verification refuse existing final JSON outputs.
The preserved run already exists. Do not rerun preparation over it. Inference can
resume missing per-source NPZ files while the frozen source/model hashes match;
once benchmark and integrity outputs exist, it is complete and should not be rerun.
For another complete experiment, copy the scripts to a new study directory first
and explicitly update HERE-relative prior paths as appropriate. Never remove the
preserved evidence to force a rerun.

Scores and latency are measured on the host CPU. There is no hardware-board
benchmark, peak RAM measurement or automatic change to application settings.
Original audio attribution and license restrictions continue to apply.
