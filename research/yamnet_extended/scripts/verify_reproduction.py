"""Repeat frozen transfer learning without changing the exported experiment."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import csv
import json
import numpy as np
from research.yamnet_extended.scripts import run_experiment as experiment


def main():
    source_models = experiment.MODELS
    original_column = np.load(source_models / "drone_column.npz")
    with (experiment.DATA / "datasets_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if experiment.sha256(experiment.DATA / "original" / row["original_filename"]) != row["checksum"]:
            raise ValueError("Source checksum changed")
    target = experiment.OUT / "reproduction"
    target.mkdir(exist_ok=True)
    experiment.MODELS = target
    experiment.OUT = target
    original, extractor = experiment.build_reference()
    extended, features, selection, threshold = experiment.train(rows, original, extractor)
    repeat_column = np.load(target / "drone_column.npz")
    for name in ("kernel", "bias"):
        np.testing.assert_array_equal(original_column[name], repeat_column[name])
    original_training = json.loads((target.parent / "training.json").read_text())
    repeated_training = json.loads((target / "training.json").read_text())
    assert original_training == repeated_training
    experiment.save(target / "results.json", dict(repeated_training_equal=True,
        kernel_and_bias_bitwise_equal=True, configuration_equal=True, threshold=threshold,
        source_model_sha256=experiment.sha256(ROOT / "models/yamnet-reference.h5")))
    print("Repeated training: exact kernel, bias, regularization and validation threshold match", flush=True)


if __name__ == "__main__":
    main()
