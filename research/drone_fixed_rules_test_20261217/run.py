"""Run one frozen paired comparison on the separate five-recording Drone test."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_false_alarms_20261214.analysis import Evaluation, paired
from research.drone_false_alarms_20261214.temporal import decisions
from research.drone_fpv_development_import_20261217.import_fpv import compare, fingerprint
from research.drone_review_intake_20261213.intake import read, save, sha
from src.audio import AudioBlock, WindowBuffer
from src.config import Settings
from src.live_thresholds import LiveThresholdPolicy
from src.models.yamnet_extended import ExtendedYamnetAdapter

HERE = Path(__file__).resolve().parent
TEST = ROOT / "research/drone_source_expansion_20261214"
MANIFEST = TEST / "closed-test-v2.manifest.json"
SEAL = TEST / "closed-test-v2.lock.json"
PARENT = ROOT / "research/drone_speech_fp32_pilot_20261217/data-01/development-manifest.json"
DELTA = ROOT / "research/drone_hard_negative_fp32_20261217/training-delta.json"
OBSERVED = ROOT / "research/drone_above_threshold_fp32_20261217/summary.json"
MODELS = ROOT / "research/yamnet_extended/models"
MODEL = MODELS / "yamnet_extended_fp32.tflite"
MAP = MODELS / "yamnet_extended_class_map.csv"
RULES = {"current": {"threshold": float(np.float32(.781)), "rule": "single"},
         "proposed": {"threshold": float(np.float32(.70)), "rule": "2_consecutive"}}
WINDOW, HOP, INDEX = .975, .5, 521


def freeze(output):
    seen = read(OBSERVED)
    validation_pick = seen["comparisons"]["baseline"]["preserving_timely"]
    if (validation_pick["rule"] != RULES["proposed"]["rule"]
            or validation_pick["threshold"] != RULES["proposed"]["threshold"]
            or seen["threshold"] != RULES["current"]["threshold"]):
        raise ValueError("Fixed comparison must match the preexisting validation result")
    inputs = (Path(__file__), MANIFEST, SEAL, PARENT, DELTA, OBSERVED, MODEL, MAP,
              MODELS / "model_metadata.json", ROOT / "models/registry.json",
              ROOT / "src/audio.py", ROOT / "src/dsp.py", ROOT / "src/config.py",
              ROOT / "src/live_thresholds.py", ROOT / "src/models/base.py",
              ROOT / "src/models/yamnet.py", ROOT / "src/models/yamnet_extended.py",
              ROOT / "research/drone_false_alarms_20261214/analysis.py",
              ROOT / "research/drone_false_alarms_20261214/temporal.py",
              ROOT / "research/drone_fpv_development_import_20261217/import_fpv.py")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "frozen-protocol.json", dict(
        initial_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        rules=RULES, window_seconds=WINDOW, hop_seconds=HOP, index=INDEX, mid="custom:drone",
        model_id="extended_fp32", threshold_selection="frozen development validation only",
        metrics="Consecutive alarm episodes, positive interval hits, latency from clip start and paired delay",
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        python=sys.version, versions={name: importlib.metadata.version(name)
                                     for name in ("tensorflow-intel", "numpy", "scipy", "soundfile")},
    ))


def verify_sources():
    seal = read(SEAL)
    for name, expected in seal["inputs"].items():
        if sha(TEST / name) != expected:
            raise ValueError(f"Reserved input changed: {name}")
    records = read(MANIFEST)["records"]
    if (seal["test_evaluations"] != 0 or {row["path"]: row["sha256"] for row in records} != seal["audio_sha256"]
            or Counter(row["label"] for row in records) != {1: 4, 0: 1}
            or len({row["group_id"] for row in records}) != 3):
        raise ValueError("Unexpected reserved test inventory")
    for row in records:
        interval, = row["intervals"]
        path = (ROOT / row["path"]).resolve()
        if (not path.is_relative_to(TEST / "data") or row["split"] != "test" or not row["sealed"]
                or not row["independent_session"] or not row["window_metrics_eligible"]
                or not interval["verified"] or interval["label"] != row["label"]
                or interval["start"] != 0 or interval["end"] != row["duration"]
                or sha(path) != row["sha256"]):
            raise ValueError(f"Reserved record failed validation: {row['id']}")
        info = sf.info(path)
        if (info.duration, info.samplerate, info.channels) != (row["duration"], row["sample_rate"], row["channels"]):
            raise ValueError("Reserved audio properties changed")
        pcm, _ = sf.read(path, dtype="float32", always_2d=True)
        row["pcm_sha256"] = hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest()
    return records


def overlap_audit(records, output):
    delta = read(DELTA)
    if delta["parent_sha256"] != sha(PARENT):
        raise ValueError("Development parent checksum disagrees with the audited delta")
    development = read(PARENT) + delta["records"]
    if {row["split"] for row in development} != {"train", "validation"}:
        raise ValueError("Audit permits development records only")
    if len({row["id"] for row in records + development}) != len(records) + len(development):
        raise ValueError("Reserved and development IDs overlap")
    low = {row["id"]: fingerprint(row) for row in records + development}
    normalized = {rid: hashlib.sha256(signal.astype("<f4").tobytes()).hexdigest()
                  for rid, signal in low.items()}
    high = {}
    matches = []
    for record in records:
        matches.extend(hit for row in development if (hit := compare(record, row, low, normalized, high)))
    save(output / "independence-audit.json", dict(
        test_records=len(records), development_records=len(development), pairs=len(records) * len(development),
        matches=matches, method="Source identities, file and PCM hashes, and 1 kHz/8 kHz approximate waveform checks",
        limitation="Heavy edits, time stretching and unmatched portions can evade waveform matching",
    ))
    if matches:
        raise ValueError("Suspected overlap with development prevents evaluation")


def replay(records, adapter):
    policy = LiveThresholdPolicy(Settings(window_seconds=WINDOW, hop_seconds=HOP))
    scores, rows = [], []
    for record in records:
        pcm, rate = sf.read(ROOT / record["path"], dtype="float32", always_2d=True)
        buf = WindowBuffer(WINDOW, HOP)
        for offset in range(0, len(pcm), rate):
            windows, gap = buf.push(AudioBlock(pcm[offset:offset + rate], rate, offset))
            if gap and offset:
                raise ValueError("Unexpected discontinuity within a recording")
            for window in windows:
                effective = policy.decide(adapter, window).thresholds[INDEX]
                if effective != RULES["current"]["threshold"]:
                    raise ValueError("Live threshold disagrees with the frozen current rule")
                result = adapter.predict(window)
                scores.append(result.scores[INDEX])
                rows.append(dict(recording_id=record["id"], group_id=record["group_id"],
                                 interval_id=0, interval_start=0., start=window.start, end=window.end,
                                 label=record["label"]))
        if not rows or rows[-1]["recording_id"] != record["id"] or rows[-1]["end"] > record["duration"] + 1e-8:
            raise ValueError("Missing or invalid complete windows in reserved recording")
    return rows, scores


def evaluate(output):
    frozen = read(output / "frozen-protocol.json")
    for path, expected in frozen["files"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Frozen evaluation input changed: {path}")
    if frozen["rules"] != RULES:
        raise ValueError("Frozen rules changed")
    results_path = output / "results.json"
    marker = output / "evaluation-started.json"
    if results_path.exists() or marker.exists() or (HERE / "results.json").exists():
        raise FileExistsError("This one-time model evaluation has already started")
    records = verify_sources()
    overlap_audit(records, output)
    adapter = ExtendedYamnetAdapter(MODELS, "fp32", Settings().tflite_threads)
    if adapter.metadata["model_id"] != frozen["model_id"] or len(adapter.labels) != 522 or adapter.labels[INDEX].mid != frozen["mid"]:
        raise ValueError("Unexpected registered model or label map")
    save(marker, {"frozen_protocol_sha256": sha(output / "frozen-protocol.json")})
    rows, scores = replay(records, adapter)
    evaluator = Evaluation(rows)
    metrics = {name: evaluator.metric(decisions(rows, scores, **rule)) for name, rule in RULES.items()}
    save(results_path, dict(
        frozen_protocol_sha256=sha(output / "frozen-protocol.json"),
        independence_audit_sha256=sha(output / "independence-audit.json"),
        evaluated_records=len(records), source_groups=len({r["group_id"] for r in records}),
        rules=RULES, metrics=metrics, paired=paired(metrics["current"], metrics["proposed"]),
        latency_reference="End of first accepted window relative to recording start; physical onset unavailable",
        final_holdout_used=False, threshold_adjustment_after_test=False,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("--output", required=True, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate}[args.phase](args.output)
