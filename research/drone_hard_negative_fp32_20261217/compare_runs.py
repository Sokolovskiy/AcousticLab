"""Check exact validation parity and summarize scores for the selected FP32 export."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.drone_review_intake_20261213.intake import read, save, sha

PRIOR = ROOT / "output/drone-speech-fp32-pilot-20261217-v2"
KEY = ("recording_id", "group_id", "family", "split", "interval_id", "label",
       "interval_start", "start", "end", "rate", "patch_count", "baseline")


def validation_scores(run):
    with (run / "window-scores.csv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == "validation"]


def distribution(rows, columns):
    output = {}
    for name, predicate in (
        ("all_negative", lambda row: row["label"] == "0"),
        ("speech_negative", lambda row: row["label"] == "0" and row["family"] == "speech"),
        ("all_positive", lambda row: row["label"] == "1"),
    ):
        subset = [row for row in rows if predicate(row)]
        output[name] = dict(windows=len(subset), recordings=len({row["recording_id"] for row in subset}))
        for label, column in columns.items():
            scores = np.array([float(row[column]) for row in subset])
            output[name][label] = dict(
                q05=float(np.quantile(scores, 0.05)), median=float(np.median(scores)),
                p95=float(np.quantile(scores, 0.95)), max=float(scores.max()),
                windows_at_least_0_5=int((scores >= 0.5).sum()),
                fraction_at_least_0_5=float((scores >= 0.5).mean()),
            )
    return output


def run(data, model_run, output):
    old_rows, rows = validation_scores(PRIOR), validation_scores(model_run)
    if not rows or [tuple(row[k] for k in KEY) for row in rows] != [tuple(row[k] for k in KEY) for row in old_rows]:
        raise ValueError("Validation windows, truth, or baseline scores differ from the previous experiment")
    summary = read(model_run / "summary.json")
    previous_summary = read(PRIOR / "summary.json")
    if summary["baseline"] != previous_summary["baseline"] or summary["baseline_threshold"] != previous_summary["baseline_threshold"]:
        raise ValueError("Baseline event metrics or its operating threshold changed")
    point = summary["selection"] or summary["diagnostic"]["point"]
    candidate = point["model"]
    if candidate == "baseline":
        raise ValueError("Expected an exported candidate")
    model_path = model_run / f"{candidate}.tflite"
    if sha(model_path) != summary["candidates"][candidate]["model_sha256"]:
        raise ValueError("Selected candidate checksum mismatch")
    sweep = read(model_run / "threshold-sweep.json")
    baseline, current = [
        next(row for row in sweep if row["model"] == name and row["rule"] == "single"
             and row["threshold"] == summary["baseline_threshold"])
        for name in ("baseline", candidate)
    ]
    artifacts = [data / "development-manifest.json", model_run / "window-scores.csv",
                 model_run / "threshold-sweep.json", *sorted(model_run.glob("C*.tflite"))]
    save(output, dict(
        validation_identity=dict(windows=len(rows), per_window_baseline_scores_equal=True,
                                 per_event_baseline_metrics_equal=True),
        selected_candidate=candidate, criteria_passed=summary["selection"] is not None,
        baseline_at_current_rule=baseline, candidate_at_current_rule=current,
        candidate_validation_point=point, previous_pilot_diagnostic=previous_summary["diagnostic"]["point"],
        window_scores=distribution(rows, {"baseline": "baseline", "candidate": candidate}),
        excluded_artifacts=[
            dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path),
                 purpose=("training and fixed-validation inputs" if path.parent == data
                          else "FP32 model export" if path.suffix == ".tflite" else "evaluation evidence"),
                 recovery=("concatenate the frozen parent manifest and training-delta records"
                           if path.parent == data else "rerun the FP32 pilot with the frozen manifest and input lock"),
                 backup_status="independent backup not confirmed")
            for path in artifacts
        ],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--run", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.run, args.output)
