"""Audit frozen production INT8 against original Google FP32 on public real recordings."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import soundfile as sf

from src.audio import AudioWindow
from src.config import Settings
from src.dsp import resample
from src.models.manager import sha256, verify_asset
from src.models.yamnet import YamnetAdapter, patches

ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC_ROOT = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REV}"
GATES = {"top1_agreement_min": 0.90, "top5_overlap_min": 0.80,
         "top5_union_mae_max": 0.05, "max_abs_error_max": 0.10}


def get_bytes(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "AcousticModelLab-validation/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))


def git_blob_hash(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def download_subset(directory, fold=1, per_category=1):
    """Choose one file per category before running either model; verify pinned git blobs."""
    directory.mkdir(parents=True, exist_ok=True)
    tree_path = directory / "source-tree.json"
    if not tree_path.exists():
        tree_path.write_bytes(get_bytes(f"https://api.github.com/repos/karolpiczak/ESC-50/git/trees/{ESC_REV}?recursive=1"))
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    if tree.get("truncated"):
        raise ValueError("Incomplete ESC-50 source tree")
    expected = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}

    def fetch(relative, destination):
        if not destination.exists() or git_blob_hash(destination.read_bytes()) != expected[relative]:
            data = get_bytes(f"{ESC_ROOT}/{relative}")
            if git_blob_hash(data) != expected[relative]:
                raise ValueError(f"Pinned source hash mismatch: {relative}")
            temporary = destination.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(destination)
        return destination

    fetch("meta/esc50.csv", directory / "esc50.csv")
    fetch("LICENSE", directory / "LICENSE")
    rows = list(csv.DictReader(io.StringIO((directory / "esc50.csv").read_text(encoding="utf-8"))))
    selected = []
    for category in range(50):
        choices = [row for row in rows if int(row["target"]) == category and row["fold"] == str(fold)]
        selected.extend(sorted(choices, key=lambda row: row["filename"])[:per_category])
    print(f"Downloading/verifying {len(selected)} ESC-50 recordings (fold {fold})", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = [pool.submit(fetch, f'audio/{row["filename"]}', directory / row["filename"]) for row in selected]
        for count, future in enumerate(as_completed(pending), 1):
            future.result()
            if count % 10 == 0:
                print(f"Audio files ready: {count}/{len(selected)}", flush=True)
    for row in selected:
        row.update({"path": str(directory / row["filename"]), "dataset": "ESC-50",
                    "url": f'{ESC_ROOT}/audio/{row["filename"]}',
                    "sha256": sha256(directory / row["filename"]),
                    "git_blob_sha1": expected[f'audio/{row["filename"]}']})
    manifest = {"repository": "https://github.com/karolpiczak/ESC-50", "revision": ESC_REV,
                "selection": f"First {per_category} filenames per target 0..49 in fold {fold}; no result-based selection",
                "license": "CC BY-NC 3.0 collection; individual clip attribution in LICENSE",
                "metadata_sha256": sha256(directory / "esc50.csv"),
                "license_sha256": sha256(directory / "LICENSE"), "recordings": selected}
    (directory / "subset-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return selected


def top_indices(scores, k):
    return np.argsort(-np.asarray(scores), kind="stable")[:k]


def row_metrics(fp, quantized):
    fp, quantized = np.asarray(fp), np.asarray(quantized)
    if fp.shape != quantized.shape or fp.shape != (521,):
        raise ValueError("Expected aligned 521-class score vectors")
    absolute = np.abs(fp - quantized)
    ftop, qtop = top_indices(fp, 5), top_indices(quantized, 5)
    union = np.union1d(ftop, qtop)
    return {"mae": float(absolute.mean()), "rmse": float(np.sqrt(np.mean(absolute ** 2))),
            "max_abs_error": float(absolute.max()), "max_error_index": int(absolute.argmax()),
            "top1_agreement": bool(ftop[0] == qtop[0]),
            "fp_top1_tied_for_int8_max": bool(quantized[ftop[0]] == quantized.max()),
            "top5_overlap": len(set(ftop) & set(qtop)) / 5,
            "top5_union_mae": float(absolute[union].mean()),
            "fp_top1": int(ftop[0]), "int8_top1": int(qtop[0]),
            "fp_top1_score": float(fp[ftop[0]]), "int8_score_for_fp_top1": float(quantized[ftop[0]]),
            "int8_top1_score": float(quantized[qtop[0]]), "fp_score_for_int8_top1": float(fp[qtop[0]])}


def summarize(fp_rows, quantized_rows):
    fp, quantized = np.asarray(fp_rows), np.asarray(quantized_rows)
    if fp.ndim != 2 or fp.shape != quantized.shape or fp.shape[1] != 521 or not len(fp):
        raise ValueError("Expected nonempty, aligned samples × 521 scores")
    metrics = [row_metrics(f, q) for f, q in zip(fp, quantized)]
    errors = np.abs(fp - quantized)
    active = [m for m in metrics if m["fp_top1_score"] >= 0.2]
    output = {"samples": len(fp), "score_pairs": int(fp.size),
              "top1_matches": sum(m["top1_agreement"] for m in metrics),
              "top1_agreement": float(np.mean([m["top1_agreement"] for m in metrics])),
              "top1_agreement_fp_score_ge_0_2": float(np.mean([m["top1_agreement"] for m in active])) if active else None,
              "active_samples_fp_score_ge_0_2": len(active),
              "top5_mean_overlap": float(np.mean([m["top5_overlap"] for m in metrics])),
              "top5_union_mae": float(np.mean([m["top5_union_mae"] for m in metrics])),
              "all_classes_mae": float(errors.mean()), "all_classes_rmse": float(np.sqrt(np.mean(errors ** 2))),
              "p95_abs_error": float(np.percentile(errors, 95)),
              "p99_abs_error": float(np.percentile(errors, 99)), "max_abs_error": float(errors.max()),
              "score_pairs_error_gt_0_05": int(np.count_nonzero(errors > 0.05)),
              "score_pairs_error_gt_0_1": int(np.count_nonzero(errors > 0.1)),
              "samples_max_error_gt_0_1": sum(m["max_abs_error"] > 0.1 for m in metrics)}
    output["diagnostic_checks"] = {
        "top1_agreement_ge_0_90": output["top1_agreement"] >= GATES["top1_agreement_min"],
        "top5_overlap_ge_0_80": output["top5_mean_overlap"] >= GATES["top5_overlap_min"],
        "top5_union_mae_le_0_05": output["top5_union_mae"] <= GATES["top5_union_mae_max"],
        "max_abs_error_le_0_10": output["max_abs_error"] <= GATES["max_abs_error_max"],
    }
    output["close_to_fp32_under_declared_checks"] = all(output["diagnostic_checks"].values())
    return output


def validate(directory, output, hop):
    import tensorflow as tf
    from vendor.yamnet import features, params, yamnet

    output.mkdir(parents=True, exist_ok=True)
    selected = download_subset(directory)
    cache = ROOT / "models"
    int8_path = verify_asset(cache, "yamnet-google-verified-int8.tflite")
    fp_path = verify_asset(cache, "yamnet-reference.h5")
    before_hash = sha256(int8_path)
    plan = {"started_utc": datetime.now(timezone.utc).isoformat(), "int8_sha256": before_hash,
            "fp32_sha256": sha256(fp_path), "esc50_revision": ESC_REV,
            "live_window_seconds": 0.975, "live_hop_seconds": hop,
            "diagnostic_thresholds_declared_before_inference": GATES,
            "meaning": "Numerical agreement with FP32, not ground-truth classification accuracy",
            "model_changes_permitted": False, "calibration_or_training": False}
    (output / "validation-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print("Loading frozen production INT8 and original Google FP32 weights", flush=True)
    adapter = YamnetAdapter(cache)
    p = params.Params()
    reference = yamnet.yamnet_frames_model(p)
    reference.load_weights(str(fp_path))
    mel_input = tf.keras.Input(batch_size=None, shape=(96, 64), dtype=tf.float32)
    head_predictions, _ = yamnet.yamnet(mel_input, p)
    fp_head = tf.keras.Model(mel_input, head_predictions)
    fp_head.set_weights(reference.get_weights())
    for a, b in zip(fp_head.get_weights(), reference.get_weights()):
        np.testing.assert_array_equal(a, b)

    records = list(selected)
    for filename in ("metro_station-paris.wav", "speech_whistling2.wav"):
        records.append({"dataset": "Reference clip", "category": filename, "filename": filename,
                        "path": str(cache / filename), "sha256": sha256(cache / filename)})
    clip_rows, live_rows = [], []
    fp_clip, q_clip, fp_live, q_live, fp_front, q_tf_front = [], [], [], [], [], []
    for file_index, row in enumerate(records):
        samples, rate = sf.read(row["path"], dtype="float32", always_2d=True)
        waveform16 = resample(samples, rate, 16000)
        native_patches, padding = patches(samples, rate)
        padded = features.pad_waveform(waveform16, p)
        official_mel, official_patches = features.waveform_to_log_mel_spectrogram_patches(padded, p)
        official_patch_array = official_patches.numpy()
        fp_patch_scores = reference(waveform16, training=False)[0].numpy()
        head_official = fp_head(official_patch_array, training=False).numpy()
        np.testing.assert_allclose(head_official, fp_patch_scores, atol=2e-5, rtol=2e-5)
        fp_scores = fp_patch_scores.mean(0)
        q_scores = adapter.predict(AudioWindow(samples, rate, 0, len(samples) / rate, file_index)).scores
        head_native = fp_head(native_patches, training=False).numpy().mean(0)
        int8_google_frontend = adapter.infer(official_patch_array)
        metrics = row_metrics(fp_scores, q_scores)
        metrics.update({"file": row["filename"], "dataset": row["dataset"], "category": row["category"],
                        "seconds": len(samples) / rate, "source_rate": rate, "channels": samples.shape[1],
                        "patches": len(native_patches), "padding_seconds": padding,
                        "mel_max_abs_error": float(np.max(np.abs(native_patches - official_patch_array))),
                        "fp32_scores_frontend_max_abs_error": float(np.max(np.abs(head_native - fp_scores))),
                        "int8_scores_frontend_max_abs_error": float(np.max(np.abs(int8_google_frontend - q_scores))),
                        "fp_top5": top_indices(fp_scores, 5).tolist(), "int8_top5": top_indices(q_scores, 5).tolist()})
        clip_rows.append(metrics)
        fp_clip.append(fp_scores)
        q_clip.append(q_scores)
        fp_front.append(head_native)
        q_tf_front.append(int8_google_frontend)
        length, step = 15600, round(hop * 16000)
        for start in range(0, len(waveform16) - length + 1, step):
            chunk = waveform16[start:start + length]
            expected = reference(chunk, training=False)[0].numpy().mean(0)
            prediction = adapter.predict(AudioWindow(chunk, 16000, start / 16000,
                                                     (start + length) / 16000, file_index))
            values = row_metrics(expected, prediction.scores)
            values.update({"file": row["filename"], "dataset": row["dataset"], "category": row["category"],
                           "start": start / 16000, "end": (start + length) / 16000})
            live_rows.append(values)
            fp_live.append(expected)
            q_live.append(prediction.scores)
        if (file_index + 1) % 5 == 0 or file_index + 1 == len(records):
            print(f"Compared {file_index + 1}/{len(records)} recordings; {len(live_rows)} live windows", flush=True)

    def annotate(row):
        result = dict(row)
        for key in ("fp_top1", "int8_top1", "max_error_index"):
            result[key + "_name"] = adapter.labels[row[key]].name
            result[key + "_mid"] = adapter.labels[row[key]].mid
        return result

    clip_rows = [annotate(row) for row in clip_rows]
    live_rows = [annotate(row) for row in live_rows]
    after_hash = sha256(int8_path)
    if before_hash != after_hash:
        raise ValueError("Production model changed during validation")
    report = {"plan": plan, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "model_unchanged_sha256": after_hash, "model_metadata": adapter.metadata,
              "class_map_sha256": sha256(cache / "yamnet_class_map.csv"),
              "summary_esc50_full_clips": summarize(fp_clip[:50], q_clip[:50]),
              "summary_all_full_clips": summarize(fp_clip, q_clip),
              "summary_all_live_windows": summarize(fp_live, q_live),
              "summary_esc50_live_windows": summarize(
                  [v for v, r in zip(fp_live, live_rows) if r["dataset"] == "ESC-50"],
                  [v for v, r in zip(q_live, live_rows) if r["dataset"] == "ESC-50"]),
              "frontend_diagnostic": {
                  "fp32_scores_numpy_vs_google_frontend_max_abs": float(np.max(np.abs(np.array(fp_front) - fp_clip))),
                  "int8_scores_numpy_vs_google_frontend_max_abs": float(np.max(np.abs(np.array(q_tf_front) - q_clip))),
                  "mel_max_abs": max(row["mel_max_abs_error"] for row in clip_rows)},
              "correlation_note": "Overlapping windows from one recording are correlated; counts are not independent trials.",
              "dataset_note": "ESC-50 categories were used only for stratified selection; no AudioSet accuracy inferred.",
              "recordings": records, "full_clips": clip_rows, "live_windows": live_rows}
    np.savez_compressed(output / "all-class-scores.npz", fp32_clips=np.array(fp_clip), int8_clips=np.array(q_clip),
                        fp32_live=np.array(fp_live), int8_live=np.array(q_live),
                        fp32_numpy_frontend_clips=np.array(fp_front), int8_google_frontend_clips=np.array(q_tf_front))
    (output / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for name, rows in (("full-clips.csv", clip_rows), ("live-windows.csv", live_rows)):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (output / "full-clip-class-scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "category", "index", "mid", "class", "fp32", "int8", "delta_int8_minus_fp32"])
        for row, f, q in zip(clip_rows, fp_clip, q_clip):
            for label in adapter.labels:
                writer.writerow([row["file"], row["category"], label.index, label.mid, label.name,
                                 float(f[label.index]), float(q[label.index]), float(q[label.index] - f[label.index])])
    print(json.dumps({k: v for k, v in report.items() if k.startswith("summary_") or k == "frontend_diagnostic"}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "models/validation/esc50")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/yamnet-real-audio")
    parser.add_argument("--hop", type=float, default=Settings().hop_seconds)
    args = parser.parse_args()
    validate(args.data, args.output, args.hop)
