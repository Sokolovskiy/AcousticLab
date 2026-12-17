"""Compare frozen Drone alarm rules on four source-labeled negative contexts."""

import argparse
from collections import Counter, defaultdict
import importlib.metadata
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_fixed_rules_test_20261217.run import (
    Evaluation, ExtendedYamnetAdapter, INDEX, MODELS, MODEL, RULES, Settings, decisions, replay,
)
from research.drone_review_intake_20261213.intake import read, save, sha

HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "research/drone_fixed_rules_test_20261217/frozen-protocol.json"
FAMILIES = ("speech", "wind", "transport", "domestic")


def freeze(sources, output):
    prior = read(PREVIOUS)
    if prior["rules"] != RULES or prior["files"][MODEL.relative_to(ROOT).as_posix()] != sha(MODEL):
        raise ValueError("Rules or registered FP32 model changed since the independent comparison")
    environmental, speech, fsd = [read(sources / name) for name in ("environmental.json", "speech.json", "fsd50k.json")]
    records = environmental["records"] + speech["records"] + fsd["records"]
    counts = Counter(row["family"] for row in records)
    if set(counts) != set(FAMILIES) or min(counts.values()) < 10:
        raise ValueError("Expected independent coverage in all four source contexts")
    for field in ("id", "sha256", "pcm_sha256"):
        if len({row[field] for row in records}) != len(records):
            raise ValueError(f"Source inventory contains duplicate {field}")
    if any("holdout" in row["path"].lower() for row in records):
        raise ValueError("Final Holdout audio cannot enter this comparison")
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "source-manifest.json"
    save(manifest, dict(records=records, counts=counts,
                        selection="Fixed metadata categories and source exclusions before model inference",
                        speech_source={key: value for key, value in speech.items() if key != "records"},
                        fsd50k_source={key: value for key, value in fsd.items() if key != "records"},
                        prior_source_inventory=environmental["exclusion_inventory"],
                        exact_matches_excluded=environmental["excluded_exact"]))
    inputs = [manifest, Path(__file__), HERE / "prepare.py", PREVIOUS,
              *(ROOT / name for name in prior["files"] if name.startswith(("src/", "models/", "research/drone_false_alarms_"))
                or name.startswith("research/yamnet_extended/models/")),
              PREVIOUS.with_name("run.py"), ROOT / "models/validation/esc50/esc50.csv",
              ROOT / "models/validation/esc50/LICENSE", ROOT / "models/validation/esc50/source-tree.json"]
    save(output / "frozen-protocol.json", dict(rules=RULES, negative_labels="Read speech protocol and ESC-50/FSD50K environmental labels",
        initial_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        versions={name: importlib.metadata.version(name) for name in ("tensorflow-intel", "numpy", "soundfile", "scipy")}))


def summarize(records, rows, scores):
    by_record = defaultdict(list)
    for index, row in enumerate(rows):
        by_record[row["recording_id"]].append(index)
    per_source = defaultdict(lambda: np.zeros(5))
    cases = {}
    for record in records:
        indexes = by_record[record["id"]]
        subset = [rows[i] for i in indexes]
        context = Evaluation(subset)
        metrics = [context.metric(decisions(subset, [scores[i] for i in indexes], **rule))
                   for rule in RULES.values()]
        before, after = metrics
        per_source[(record["family"], record["group_id"])] += [
            before["negative_seconds"], before["false_events"], after["false_events"], before["fp"], after["fp"],
        ]
        if before["false_events"] or after["false_events"]:
            cases[record["id"]] = dict(family=record["family"], current=before["false_events"],
                                       proposed=after["false_events"])
    rng = np.random.default_rng(20261217)
    summaries, sampled = {}, []
    for family in FAMILIES:
        groups = np.array([values for (name, _), values in per_source.items() if name == family])
        draws = groups[rng.integers(0, len(groups), (2000, len(groups)))].sum(axis=1)
        sampled.append(draws)
        summaries[family] = statistics(groups.sum(axis=0), draws, len(groups),
                                       sum(row["family"] == family for row in records))
    totals = np.array(list(per_source.values())).sum(axis=0)
    summaries["overall"] = statistics(totals, sum(sampled), len(per_source), len(records))
    return summaries, cases


def statistics(values, draws, groups, recordings):
    exposure, old, new, old_windows, new_windows = values
    delta_draws = 3600 * (draws[:, 2] - draws[:, 1]) / draws[:, 0]
    return dict(recordings=recordings, groups=groups, exposure_seconds=float(exposure),
                current_events=int(old), proposed_events=int(new), current_windows=int(old_windows),
                proposed_windows=int(new_windows), current_per_hour=float(old * 3600 / exposure),
                proposed_per_hour=float(new * 3600 / exposure),
                difference_per_hour=float((new - old) * 3600 / exposure),
                paired_source_bootstrap_difference_ci95=np.percentile(delta_draws, [2.5, 97.5]).tolist())


def evaluate(output):
    protocol = read(output / "frozen-protocol.json")
    if protocol["rules"] != RULES or any(sha(ROOT / name) != digest for name, digest in protocol["files"].items()):
        raise ValueError("Frozen inputs changed")
    records = read(output / "source-manifest.json")["records"]
    for row in records:
        if sha(ROOT / row["path"]) != row["sha256"]:
            raise ValueError(f"Selected audio changed: {row['id']}")
    adapter = ExtendedYamnetAdapter(MODELS, "fp32", Settings().tflite_threads)
    if adapter.metadata["model_id"] != "extended_fp32" or len(adapter.labels) != 522 or adapter.labels[INDEX].mid != "custom:drone":
        raise ValueError("Unexpected model or label map")
    if (output / "results.json").exists():
        raise FileExistsError("Completed evaluation already exists")
    rows, scores = [], []
    for family in FAMILIES:
        group = [dict(row, label=0) for row in records if row["family"] == family]
        family_rows, family_scores = replay(group, adapter)
        rows.extend(family_rows)
        scores.extend(family_scores)
        print(f"{family}: {len(group)} clips, {len(family_rows)} windows scored", flush=True)
    summaries, cases = summarize(records, rows, scores)
    save(output / "results.json", dict(rules=RULES, summaries=summaries, source_labeled_alarm_records=cases,
         windows=len(rows), source_manifest_sha256=sha(output / "source-manifest.json"),
         protocol_sha256=sha(output / "frozen-protocol.json"), final_holdout_audio_opened=False,
         group_bootstrap="Paired, resampled within the four contexts; 2,000 draws; ignores label and source-distribution uncertainty"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--sources", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.sources, args.output)
    else:
        evaluate(args.output)
