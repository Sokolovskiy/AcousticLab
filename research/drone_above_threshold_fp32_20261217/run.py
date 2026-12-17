"""Retrain FP32 using only reviewed new recordings above the live Drone threshold."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_negative_weight_fp32_20261217.run import (
    LAST, PARENT, PILOT, REFERENCE, apply_factors, distribution, export, fit, head_layout,
    np, pilot, rank, scan, threadpool_limits, validation_scores, window_scores, KEY,
)
from research.drone_hard_negative_review_20261217.prepare import LOCK as SELECTION

PREVIOUS = ROOT / "research/drone_negative_weight_fp32_20261217/summary.json"
FACTORS = (0., .1, .25, .5, 1.)
REGULARIZATION = (.01, 1.)


def prepare(threshold):
    parent = pilot.read(PARENT)
    delta = pilot.read(LAST / "training-delta.json")
    selection = pilot.read(SELECTION)
    model_key = pilot.MODEL.relative_to(ROOT).as_posix()
    if pilot.sha(PARENT) != delta["parent_sha256"] or pilot.sha(pilot.MODEL) != selection["input_sha256"][model_key]:
        raise ValueError("Frozen source data or scoring model checksum mismatch")
    peaks = {row["record_id"]: row["score"] for row in selection["selected"]}
    incoming = []
    for row in delta["records"]:
        if (row["split"] != "train" or not row["full_clip_listened"] or not row["intervals"]
                or any(i["label"] != 0 or not i["verified"] for i in row["intervals"])):
            raise ValueError(f"Expected reviewed training negative: {row['id']}")
        if peaks[row["id"]] > threshold:
            incoming.append(row)
    if not incoming:
        raise ValueError("No verified recordings exceeded the active threshold")
    return parent, incoming, {row["id"]: peaks[row["id"]] for row in incoming}


def choose(points, fixed_threshold, baseline_events):
    fixed = next(p for p in points if p["rule"] == "single" and p["threshold"] == fixed_threshold)
    kept = [p for p in points if not p["new_misses"] and p["detected_events"] >= baseline_events]
    timely = [p for p in kept if p["delay"] is not None and p["delay"] <= 1.]
    return dict(fixed=fixed, preserving=min(kept, key=rank) if kept else None,
                preserving_timely=min(timely, key=rank) if timely else None,
                passing=sum(p["passes"] and not p["new_misses"] for p in points))


def run(output):
    import tensorflow as tf

    prior_summary = pilot.read(LAST / "summary.json")
    threshold = prior_summary["baseline_threshold"]
    parent, incoming, peaks = prepare(threshold)
    records = parent + incoming
    pilot.validate(records)
    output.mkdir(parents=True, exist_ok=False)
    pilot.save(output / "training-delta.json", dict(parent_sha256=pilot.sha(PARENT), threshold=threshold,
                                                   strict_comparison=">", peaks=peaks, records=incoming))
    config = pilot.read(pilot.PROTOCOL)
    embedding_index, kernel, bias = head_layout(pilot.MODEL.read_bytes())
    initial = np.r_[kernel[521], bias[521]].astype(np.float64)
    prep = pilot.ExtendedYamnetAdapter(pilot.MODEL_DIR, "fp32", 2)
    rows, mel, embeddings, baseline = pilot.extract(records, prep, embedding_index, config)
    counts = np.array([row["patch_count"] for row in rows])
    training = np.array([row["split"] == "train" for row in rows])
    train_rows = [row for row, is_train in zip(rows, training, strict=True) if is_train]
    val_rows = [row for row, is_train in zip(rows, training, strict=True) if not is_train]
    val_baseline, val_counts = baseline[~training], counts[~training]
    exact_rows = [dict(row, baseline=float(score)) for row, score in
                  zip(val_rows, val_baseline[:, 521], strict=True)]
    exact_rows = [{key: str(row[key]) for key in KEY} for row in exact_rows]
    if exact_rows != [{key: row[key] for key in KEY} for row in validation_scores(REFERENCE)]:
        raise ValueError("Validation windows, labels, or baseline scores changed")
    patch_train = np.repeat(training, counts)
    train_features, val_features = embeddings[patch_train].astype(float), embeddings[~patch_train].astype(float)
    val_mel = mel[~patch_train]
    added = np.array([row["recording_id"] in peaks for row in train_rows])
    weight = apply_factors(train_rows, added)
    truth = np.array([row["label"] for row in train_rows], dtype=float)
    scores = {"baseline": val_baseline[:, 521]}
    fits = {}
    with threadpool_limits(limits=2, user_api="blas"):
        for c in REGULARIZATION:
            start = initial
            for factor in FACTORS:
                name = f"C{c:g}-w{factor:g}"
                scaled = weight.copy()
                scaled[added] *= factor
                learned, optimizer = fit(train_features, counts[training], truth, scaled, c, start)
                start = learned
                stored = learned.astype(np.float32).astype(float)
                path = output / f"{name}.tflite"
                export(pilot.MODEL, path, stored)
                invariants = pilot.verify_weights(pilot.MODEL, path)
                values = window_scores(val_features, val_counts, stored).astype(np.float32)
                tolerance = config["output_tolerance"]
                near = pilot.near_grid(values, threshold, tolerance)
                if near.any():
                    actual, _ = pilot.verify_runtime(path, val_mel[np.repeat(near, val_counts)], val_counts[near],
                                                     val_baseline[near], values[near], tolerance)
                    values[near] = actual
                scores[name] = values
                fits[name] = dict(c=c, factor=factor, optimizer=optimizer,
                                  added_weight_fraction=float(scaled[added].sum() / scaled.sum()),
                                  verification=invariants, threshold_adjacent_checked=int(near.sum()))
                print(f"Fitted {name}, runtime-checked {near.sum()} threshold-adjacent windows", flush=True)
    metrics, sweep = scan(val_rows, scores, threshold)
    if metrics["baseline"] != prior_summary["baseline"]:
        raise ValueError("Baseline event metrics changed")
    count = metrics["baseline"]["detected_events"]
    comparisons = {name: choose([p for p in sweep if p["model"] == name], threshold, count) for name in scores}
    candidates = [name for name, fit_info in fits.items() if fit_info["factor"] > 0]
    fixed = min(candidates, key=lambda name: (
        len(comparisons[name]["fixed"]["new_misses"]), *rank(comparisons[name]["fixed"]),
    ))
    finalists = [fixed]
    selected = dict(fixed=fixed)
    for key in ("preserving", "preserving_timely"):
        eligible = [name for name in candidates if comparisons[name][key] is not None]
        selected[key] = min(eligible, key=lambda name: rank(comparisons[name][key])) if eligible else None
        if selected[key] is not None:
            finalists.append(selected[key])
    for name in dict.fromkeys(finalists):
        actual, runtime = pilot.verify_runtime(output / f"{name}.tflite", val_mel, val_counts, val_baseline,
                                               scores[name], config["output_tolerance"])
        for value in {p["threshold"] for p in sweep}:
            if not np.array_equal(scores[name] >= value, actual >= value):
                raise ValueError(f"Runtime changed decisions at {value} for {name}")
        scores[name] = actual
        fits[name]["full_validation_runtime"] = runtime
        print(f"Validated every window and all threshold decisions for {name}", flush=True)
    with (output / "validation-scores.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*KEY, *(name for name in scores if name != "baseline")])
        for index, row in enumerate(exact_rows):
            writer.writerow([*(row[key] for key in KEY), *(s[index] for name, s in scores.items() if name != "baseline")])
    per_window = [dict(row, **{name: score[index] for name, score in scores.items()})
                  for index, row in enumerate(exact_rows)]
    pilot.save(output / "threshold-sweep.json", sweep)
    inputs = (PARENT, SELECTION, LAST / "training-delta.json", LAST / "summary.json", PREVIOUS,
              REFERENCE / "window-scores.csv", pilot.MODEL, pilot.MAP, pilot.REGISTRY, pilot.PROTOCOL,
              PILOT / "train.py", PILOT / "fit_head.py", PILOT / "evaluate.py", Path(__file__))
    pilot.save(output / "summary.json", dict(
        threshold=threshold, above_threshold_recordings=len(incoming),
        above_threshold_groups=len({row["group_id"] for row in incoming}),
        above_threshold_seconds=sum(row["duration"] for row in incoming), new_train_windows=int(added.sum()),
        validation_windows=len(val_rows), validation_recordings=sum(row["split"] == "validation" for row in parent),
        selected=selected, comparisons=comparisons, fits=fits,
        distributions=distribution(per_window, dict(zip(scores, scores))),
        input_sha256={p.relative_to(ROOT).as_posix(): pilot.sha(p) for p in inputs},
        versions=dict(python=sys.version, tensorflow=tf.__version__, **{
            name: pilot.importlib.metadata.version(name) for name in ("numpy", "scipy", "soundfile", "threadpoolctl")
        }),
        excluded_artifacts=[
            dict(path=p.relative_to(ROOT).as_posix(), sha256=pilot.sha(p), bytes=p.stat().st_size,
                 purpose="Above-threshold FP32 evaluation", recovery="Rerun with frozen inputs",
                 backup_status="independent backup not confirmed")
            for p in sorted(output.iterdir()) if p.suffix == ".tflite" or p.name in
            ("threshold-sweep.json", "validation-scores.csv")
        ],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=lambda p: Path(p).resolve())
    run(parser.parse_args().output)
