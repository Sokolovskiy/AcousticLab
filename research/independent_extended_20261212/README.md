# Existing-artifact YAMNet Extended quality study

Report: [REPORT.uk.md](REPORT.uk.md). Frozen experiment: `run-01`.

This study performs inference only. It never trains, converts, quantizes, tunes,
promotes or replaces models. Comments and docstrings are in English; the report
is Ukrainian. No application code or settings are changed.

The corpus has 520 FSD50K eval sources (13 groups, one uploader per clip),
60 initially selected ESC-50 sources, and 30 AudioSet Strong sources for temporal
diagnostics. An expanded audit of legacy `fname` fields found five ESC sources
used previously as FSD validation excerpts; they were quarantined before their
predictions, leaving 55 ESC sources and 605 eligible sources overall. The frozen
plan and all raw evidence remain preserved; see `eligibility-amendment.json`.
FSD50K eval and the Strong shard were already
evaluated in the project. This is not a wholly untouched blind benchmark.
Original AudioSet pretraining overlap, reuploads and shared recording sessions
cannot be excluded.

All ten models receive the same native Extended float mel tensors, with only
their existing integer input quantization applied. Complete native integer
outputs and dequantized scores are both retained. The live 0.975 s / 0.5 s
window/hop protocol and 96x64 frontend remain fixed. Threshold 0.3 is the existing
Extended threshold for original categories; control pairs use that same
analytical threshold, not their separate deployment calibration profiles.

Use the existing Python 3.11 environment from the project root:

```powershell
.venv/Scripts/python.exe research/independent_extended_20261212/study.py prepare
.venv/Scripts/python.exe research/independent_extended_20261212/study.py run
.venv/Scripts/python.exe research/independent_extended_20261212/audit.py
.venv/Scripts/python.exe research/independent_extended_20261212/analyze.py
.venv/Scripts/python.exe research/independent_extended_20261212/verify.py
```

The preserved run began serially. `parallel_run.py` resumed the missing sources
with independent model invocations in five threads, preserving the original
per-interpreter settings. The first two sources were rechecked for bitwise
agreement, including native integer outputs; see `execution-amendment.json`.
Neither the frozen plan nor the serial results were overwritten.

Preparation, analysis, verification and audits reject existing final outputs.
Inference may resume missing source NPZ files before its completion marker.
To perform a new study, copy the scripts into a new directory, change OUT and
review the selection protocol before inference. Do not remove existing evidence.

Plotting-only packages are isolated in this research directory's `deps`, without
upgrading the application environment. See `plot-requirements.txt`. NumPy,
TensorFlow, scikit-learn, soundfile and pyarrow use the existing project environment.

Raw results are in CSV, NPZ and JSON. `windows/NNNN.npz` is indexed by
`plan.json` / `sources.csv`, and contains every per-window output and common mel
input. `truth-mask.npz` explicitly identifies the known-label FSD vocabulary;
unknown labels must not be converted to negatives.

Individual source audio licenses and attribution requirements remain in effect.

