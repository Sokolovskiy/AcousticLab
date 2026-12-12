# YAMNet quantization format study

Main report: [REPORT.uk.md](REPORT.uk.md) (Ukrainian).

All artifacts are experimental. No production/Extended model promotion is implemented.
New run directories must not exist. The desktop application and its dependencies remain unchanged.

The main experiment uses the project's existing Python 3.11 / TensorFlow 2.15.1 environment.
Optional QAT dependencies are isolated in two target directories:

```powershell
.venv/Scripts/python.exe -m pip install --target research/quantization_formats_20261212/deps --no-deps tensorflow-model-optimization==0.8.0 dm-tree==0.1.8 tf-keras==2.15.1
.venv/Scripts/python.exe -m pip install --target research/quantization_formats_20261212/deps-qat075 --no-deps tensorflow-model-optimization==0.7.5
```

The main script records the initial TF-MOT 0.8.0 attempt; `qat_probe.py` uses the compatible
TF-MOT 0.7.5 path. Original failed attempts and their tracebacks are preserved separately.
No training or optimizer step is performed by the QAT probe. Its exported model is untrained.

```powershell
.venv/Scripts/python.exe research/quantization_formats_20261212/run_study.py --run-name household-fold5-02
.venv/Scripts/python.exe research/quantization_formats_20261212/qat_probe.py --run-name qat-probe-04
```

`analyze.py` intentionally binds to preserved `runs/household-fold5-01`; it independently
checks scores and applies the semantic mapping amendment recorded before results.
It then benchmarks the deployment graphs. Use a new output directory:

```powershell
.venv/Scripts/python.exe research/quantization_formats_20261212/analyze.py --output-name analysis-02
```

Stop other experiments before running latency benchmarks. No MCU performance is inferred.
`audit_micro.py` downloads a pinned source snapshot and refuses to overwrite its existing directory.
`verify_study.py` validates preserved evidence and protected-file hashes.

The audio collection remains subject to ESC-50 CC BY-NC 3.0 and the original recording attribution
linked in the report. Source URLs and pinned hashes are in the run plan. No audio is redistributed
outside this workspace.
