"""Compare fixed FP32 Drone heads with independently scaled new negatives."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "research/drone_speech_fp32_pilot_20261217"
sys.path[:0] = [str(PILOT), str(ROOT)]

import train as pilot
from evaluate import rank, scan
from fit_head import export, fit, head_layout, window_scores
import numpy as np
from threadpoolctl import threadpool_limits

from research.drone_hard_negative_fp32_20261217.compare_runs import KEY, distribution, validation_scores
from research.drone_hard_negative_review_20261217.prepare import PILOT as PARENT

LAST = ROOT / "research/drone_hard_negative_fp32_20261217"
REFERENCE = ROOT / "output/drone-hard-negative-fp32-20261217/run-01"
FACTORS = (0., .05, .1, .25, .5, 1.)
REGULARIZATION = (.01, 1.)


def apply_factors(rows, new):
    """Give original groups their previous mass and new groups that same base mass."""
    original = [row for row, added in zip(rows, new, strict=True) if not added]
    all_weights = pilot.weights(rows)
    old_weights = pilot.weights(original)
    all_weights *= old_weights.sum() / all_weights[~new].sum()
    np.testing.assert_allclose(all_weights[~new], old_weights, rtol=1e-12, atol=0)
    return all_weights


def best_at_recall(points, count):
    eligible = [p for p in points if p["detected_events"] == count]
    return min(eligible, key=rank) if eligible else None


def run(output):
    import tensorflow as tf

    previous = pilot.read(PARENT)
    delta = pilot.read(LAST / "training-delta.json")
    if pilot.sha(PARENT) != delta["parent_sha256"] or any(
        row["split"] != "train" or any(i["label"] != 0 or not i["verified"] for i in row["intervals"])
        for row in delta["records"]
    ):
        raise ValueError("The frozen delta must contain only verified train negatives")
    records = previous + delta["records"]
    pilot.validate(records)
    output.mkdir(parents=True, exist_ok=False)
    config = pilot.read(pilot.PROTOCOL)
    threshold = pilot.read(LAST / "summary.json")["baseline_threshold"]
    embedding_index, old_weights, old_bias = head_layout(pilot.MODEL.read_bytes())
    initial = np.r_[old_weights[521], old_bias[521]].astype(np.float64)
    prep = pilot.ExtendedYamnetAdapter(pilot.MODEL_DIR, "fp32", 2)
    rows, mel, embed, baseline = pilot.extract(records, prep, embedding_index, config)
    counts = np.array([row["patch_count"] for row in rows])
    is_train = np.array([row["split"] == "train" for row in rows])
    train_rows = [row for row, take in zip(rows, is_train) if take]
    val_rows = [row for row, take in zip(rows, is_train) if not take]
    ref = validation_scores(REFERENCE)
    exact_rows = [dict(row, baseline=float(score)) for row, score in zip(val_rows, baseline[~is_train, 521], strict=True)]
    exact_rows = [{key: str(row[key]) for key in KEY} for row in exact_rows]
    if [tuple(row[k] for k in KEY) for row in exact_rows] != [tuple(row[k] for k in KEY) for row in ref]:
        raise ValueError("Validation rows or baseline scores changed")
    new_ids = {row["id"] for row in delta["records"]}
    new = np.array([row["recording_id"] in new_ids for row in train_rows])
    weights = apply_factors(train_rows, new)
    train_features = embed[np.repeat(is_train, counts)].astype(np.float64)
    val_features = embed[np.repeat(~is_train, counts)].astype(np.float64)
    val_mel = mel[np.repeat(~is_train, counts)]
    val_counts, val_baseline = counts[~is_train], baseline[~is_train]
    labels = np.array([row["label"] for row in train_rows], dtype=float)
    scores = {"baseline": val_baseline[:, 521]}
    fits = {}
    with threadpool_limits(limits=2, user_api="blas"):
        for c in REGULARIZATION:
            start = initial
            for factor in FACTORS:
                name = f"C{c:g}-w{factor:g}"
                scaled = weights.copy()
                scaled[new] *= factor
                learned, optimizer = fit(train_features, counts[is_train], labels, scaled, c, start)
                start = learned
                stored = learned.astype(np.float32).astype(np.float64)
                path = output / f"{name}.tflite"
                export(pilot.MODEL, path, stored)
                invariants = pilot.verify_weights(pilot.MODEL, path)
                values = window_scores(val_features, val_counts, stored).astype(np.float32)
                near = pilot.near_grid(values, threshold, config["output_tolerance"])
                if near.any():
                    actual, _ = pilot.verify_runtime(path, val_mel[np.repeat(near, val_counts)], val_counts[near],
                                                     val_baseline[near], values[near], config["output_tolerance"])
                    values[near] = actual
                scores[name] = values
                fits[name] = dict(c=c, factor=factor, optimizer=optimizer,
                                  new_weight_fraction=float(scaled[new].sum() / scaled.sum()),
                                  exact_grid_checks=int(near.sum()), verification=invariants)
                print(f"Fitted {name}, {near.sum()} threshold-adjacent runtime checks", flush=True)
    metrics, sweep = scan(val_rows, scores, threshold)
    if metrics["baseline"] != pilot.read(LAST / "summary.json")["baseline"]:
        raise ValueError("Baseline event metrics changed")
    reference_count = metrics["baseline"]["detected_events"]
    distributions = {}
    comparisons = {}
    for name, values in scores.items():
        rows_with_scores = [dict(row, candidate=score) for row, score in zip(exact_rows, values, strict=True)]
        distributions[name] = {label: stats["candidate"] for label, stats in
                               distribution(rows_with_scores, {"candidate": "candidate"}).items()}
        points = [p for p in sweep if p["model"] == name]
        comparisons[name] = dict(
            fixed=next(p for p in points if p["rule"] == "single" and p["threshold"] == threshold),
            matched_recall=best_at_recall(points, reference_count),
            recall_90=metrics["reports"][name]["lowest_fa_with_required_recall"],
            passing=metrics["reports"][name]["passing"],
        )
    smaller = [name for name, f in fits.items() if 0 < f["factor"] < 1]
    baseline_neg = distributions["baseline"]["all_negative"]["fraction_at_least_0_5"]
    fixed = comparisons["baseline"]["fixed"]
    preserving = [
        name for name in smaller if not comparisons[name]["fixed"]["new_misses"]
        and comparisons[name]["fixed"]["fa_per_hour"] <= fixed["fa_per_hour"]
        and distributions[name]["all_negative"]["fraction_at_least_0_5"] < baseline_neg
    ]
    diagnostic_pool = preserving or smaller
    finalist = min(diagnostic_pool, key=lambda name: (
        bool(comparisons[name]["fixed"]["new_misses"]),
        -comparisons[name]["fixed"]["detected_events"],
        comparisons[name]["fixed"]["fa_per_hour"],
        distributions[name]["all_negative"]["fraction_at_least_0_5"],
    ))
    tuned = min(smaller, key=lambda name: rank(comparisons[name]["recall_90"])
                if comparisons[name]["recall_90"] else (float("inf"),))
    for name in dict.fromkeys((finalist, tuned)):
        actual, runtime = pilot.verify_runtime(output / f"{name}.tflite", val_mel, val_counts, val_baseline,
                                               scores[name], config["output_tolerance"])
        for value in sorted({float(np.float32(i / 100)) for i in range(1, 100)} | {threshold}):
            if not np.array_equal(scores[name] >= value, actual >= value):
                raise ValueError(f"Runtime changed decisions at {value} for {name}")
        fits[name]["full_validation_runtime"] = runtime
        rows_with_scores = [dict(row, candidate=score) for row, score in zip(exact_rows, actual, strict=True)]
        distributions[name] = {label: stats["candidate"] for label, stats in
                               distribution(rows_with_scores, {"candidate": "candidate"}).items()}
    with (output / "validation-scores.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*KEY, *(name for name in scores if name != "baseline")])
        for i, row in enumerate(exact_rows):
            writer.writerow([*(row[key] for key in KEY), *(values[i] for name, values in scores.items() if name != "baseline")])
    pilot.save(output / "threshold-sweep.json", sweep)
    inputs = (PARENT, LAST / "training-delta.json", LAST / "summary.json", REFERENCE / "window-scores.csv",
              pilot.MODEL, pilot.MAP, pilot.REGISTRY, pilot.PROTOCOL, PILOT / "train.py",
              PILOT / "fit_head.py", PILOT / "evaluate.py", Path(__file__))
    pilot.save(output / "summary.json", dict(
        factors=FACTORS, regularization=REGULARIZATION, baseline_threshold=threshold,
        validation_windows=len(val_rows), new_train_windows=int(new.sum()),
        preserving_at_current_threshold=preserving, fixed_finalist=finalist, recall_90_finalist=tuned,
        comparisons=comparisons, score_distributions=distributions, fits=fits,
        input_sha256={p.relative_to(ROOT).as_posix(): pilot.sha(p) for p in inputs},
        versions=dict(python=sys.version, tensorflow=tf.__version__, **{
            name: pilot.importlib.metadata.version(name) for name in ("numpy", "scipy", "soundfile", "threadpoolctl")
        }),
        excluded_artifacts=[
            dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=pilot.sha(p),
                 purpose="Weighted FP32 evaluation", recovery="Rerun the weighted FP32 experiment with the locked inputs",
                 backup_status="independent backup not confirmed")
            for p in sorted(output.iterdir()) if p.is_file()
        ],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    run(parser.parse_args().output)
