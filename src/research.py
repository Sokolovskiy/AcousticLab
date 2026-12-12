from __future__ import annotations

import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from src.audio import AudioWindow


def compare_predictions(left, right, left_labels, right_labels, k=5):
    if left.window.key != right.window.key:
        return {"synchronized": False, "reason": "Source intervals or timeline epochs differ"}
    left_top = {left_labels[i].mid for i in left.top(k)}
    right_top = {right_labels[i].mid for i in right.top(k)}
    lmap, rmap = {c.mid: c.name for c in left_labels}, {c.mid: c.name for c in right_labels}
    return {
        "synchronized": True, "interval": list(left.window.key),
        "top1_agreement": left_labels[left.top(1)[0]].mid == right_labels[right.top(1)[0]].mid,
        "shared_top_k": sorted(left_top & right_top),
        "only_yamnet": sorted(lmap.keys() - rmap.keys()),
        "only_efficientat": sorted(rmap.keys() - lmap.keys()),
        "yamnet_padding_seconds": left.padding_seconds,
        "efficientat_padding_seconds": right.padding_seconds,
    }


def latency_statistics(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {}
    return {"mean_ms": float(x.mean()), "min_ms": float(x.min()), "max_ms": float(x.max()),
            "p50_ms": float(np.percentile(x, 50)), "p95_ms": float(np.percentile(x, 95)),
            "p99_ms": float(np.percentile(x, 99))}


def benchmark(adapters, window, repeats=10, warmup=3, progress=lambda text: None, cancel=None):
    """Warm each adapter, then measure one common window per iteration concurrently."""
    cancel = cancel or threading.Event()
    for adapter in adapters:
        for i in range(warmup):
            if cancel.is_set():
                raise InterruptedError("Benchmark cancelled")
            progress(f"Warmup {adapter.name}: {i + 1}/{warmup}")
            adapter.predict(window)
    process = psutil.Process()
    start_cpu = process.cpu_times()
    started = time.perf_counter()
    rows = {a.name: [] for a in adapters}
    ram = []
    with ThreadPoolExecutor(max_workers=len(adapters)) as executor:
        for i in range(repeats):
            if cancel.is_set():
                raise InterruptedError("Benchmark cancelled")
            futures = [executor.submit(a.predict, window) for a in adapters]
            for adapter, future in zip(adapters, futures):
                rows[adapter.name].append(future.result())
            ram.append(process.memory_info().rss)
            progress(f"Measured iteration {i + 1}/{repeats}")
    elapsed = time.perf_counter() - started
    end_cpu = process.cpu_times()
    cpu = 100 * (end_cpu.user + end_cpu.system - start_cpu.user - start_cpu.system) / elapsed
    result = {"mode": [a.name for a in adapters], "warmup": warmup, "repeats": repeats,
              "input_seconds": window.end - window.start, "wall_seconds": elapsed,
              "process_cpu_percent_one_core_100": cpu, "process_peak_sampled_rss_bytes": max(ram),
              "memory_note": "Process RSS includes Python and loaded inference runtimes; execution arena is not measured.",
              "dropped_audio_frames": 0, "queue_depth": 0, "models": {}}
    for a in adapters:
        results = rows[a.name]
        result["models"][a.name] = dict(a.metadata, **latency_statistics([r.total_ms for r in results]),
            preprocessing=latency_statistics([r.preprocessing_ms for r in results]),
            inference=latency_statistics([r.inference_ms for r in results]),
            rtf=float(np.mean([r.total_ms for r in results])) / 1000 / (window.end - window.start))
    return result


def load_dataset(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        records = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset must contain at least one record")
    output = []
    for row in records:
        mids = row["mids"]
        if isinstance(mids, str):
            mids = [s.strip() for s in mids.split(";") if s.strip()]
        if not isinstance(mids, list) or any(not isinstance(mid, str) for mid in mids):
            raise ValueError("mids must be a list of AudioSet MID strings or a semicolon-separated CSV field")
        audio_path = (path.parent / row["file"]).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        output.append((audio_path, set(mids)))
    return output


def multilabel_metrics(truth, scores, labels, threshold=0.3, known_mask=None):
    truth, scores = np.asarray(truth, dtype=int), np.asarray(scores, dtype=float)
    if truth.shape != scores.shape or truth.ndim != 2 or truth.shape[1] != len(labels):
        raise ValueError("Truth and scores must have matching samples × classes dimensions")
    known = np.ones_like(truth, dtype=bool) if known_mask is None else np.asarray(known_mask, dtype=bool)
    if known.shape != truth.shape:
        raise ValueError("Known-label mask must match truth dimensions")
    truth = np.where(known, truth, 0)
    predictions = (scores >= threshold) & known
    p, r, f, support = precision_recall_fscore_support(truth, predictions, average=None, zero_division=0)
    micro = precision_recall_fscore_support(truth, predictions, average="micro", zero_division=0)
    ap = [float(average_precision_score(truth[known[:, i], i], scores[known[:, i], i])) if support[i] else None
          for i in range(len(labels))]
    defined = [value for value in ap if value is not None]
    return {"threshold": threshold, "precision_micro": float(micro[0]), "recall_micro": float(micro[1]),
            "f1_micro": float(micro[2]), "f1_macro_all_classes": float(np.mean(f)),
            "f1_macro_observed_classes": float(np.mean(f[known.any(axis=0)])) if known.any() else None,
            "annotation_semantics": "Only explicitly known labels scored" if known_mask is not None else "Exhaustive annotations",
            "mAP_supported_classes": float(np.mean(defined)) if defined else None,
            "classes_with_positive_support": len(defined),
            "per_class": [{"mid": c.mid, "name": c.name, "index": c.index, "precision": float(p[i]),
                           "recall": float(r[i]), "f1": float(f[i]), "ap": ap[i], "support": int(support[i]),
                           "known_samples": int(known[:, i].sum())}
                          for i, c in enumerate(labels)]}


def evaluate(adapters, dataset_path, threshold=0.3, progress=lambda text: None, cancel=None):
    cancel = cancel or threading.Event()
    dataset = load_dataset(dataset_path)
    annotation_path = Path(dataset_path)
    if annotation_path.suffix.lower() == ".json":
        annotation_rows = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    else:
        with annotation_path.open(encoding="utf-8-sig", newline="") as handle:
            annotation_rows = list(csv.DictReader(handle))
    known_labels = []
    for row, (_, gold) in zip(annotation_rows, dataset):
        value = row.get("known_mids")
        if isinstance(value, str):
            value = [mid.strip() for mid in value.split(";") if mid.strip()]
        if value is not None and (not isinstance(value, list) or any(not isinstance(mid, str) for mid in value)):
            raise ValueError("known_mids must be a list or semicolon-separated field")
        known = None if value is None else set(value)
        if known is not None and not gold <= known:
            raise ValueError("Positive labels must be included in known_mids")
        known_labels.append(known)
    union = set().union(*[{c.mid for c in a.labels} for a in adapters])
    unknown = set().union(*[mids for _, mids in dataset]) - union
    unknown |= set().union(*(known for known in known_labels if known is not None)) - union
    if unknown:
        raise ValueError(f"Unknown AudioSet MIDs: {sorted(unknown)}")
    truths = {a.name: [] for a in adapters}
    scores = {a.name: [] for a in adapters}
    masks = {a.name: [] for a in adapters}
    records = []
    common = set.intersection(*[{c.mid for c in a.labels} for a in adapters])
    for index, (path, gold) in enumerate(dataset):
        if cancel.is_set():
            raise InterruptedError("Evaluation cancelled")
        progress(f"File {index + 1}/{len(dataset)}: {path.name}")
        record = {"file": str(path), "gold_mids": sorted(gold), "models": {}}
        with sf.SoundFile(path) as audio:
            if len(audio) == 0:
                raise ValueError(f"Empty audio file: {path}")
            rate, frames = audio.samplerate, len(audio)
            for a in adapters:
                audio.seek(0)
                outputs, weights = [], []
                while audio.tell() < frames:
                    if cancel.is_set():
                        raise InterruptedError("Evaluation cancelled")
                    start = audio.tell()
                    data = audio.read(rate * 10, dtype="float32", always_2d=True)
                    window = AudioWindow(data, rate, start / rate, audio.tell() / rate, index)
                    result = a.predict(window)
                    outputs.append(result.scores)
                    weights.append(len(data))
                clip_scores = np.average(outputs, axis=0, weights=weights)
                truths[a.name].append([int(c.mid in gold) for c in a.labels])
                scores[a.name].append(clip_scores)
                observed = known_labels[index]
                masks[a.name].append([observed is None or c.mid in observed for c in a.labels])
                predicted = {a.labels[i].mid for i in np.flatnonzero(clip_scores >= threshold)
                             if observed is None or a.labels[i].mid in observed}
                record["models"][a.name] = {"scores": clip_scores.tolist(),
                    "predicted_mids": sorted(predicted), "false_positives": sorted(predicted - gold),
                    "false_negatives": sorted((gold & {c.mid for c in a.labels}) - predicted),
                    "unsupported_gold": sorted(gold - {c.mid for c in a.labels})}
        records.append(record)
    output = {"dataset": str(dataset_path), "files": len(dataset), "threshold": threshold,
              "aggregation": "Duration-weighted mean of non-overlapping <=10 second clip windows",
              "annotation_semantics": "known_mids masks unreviewed labels; missing known_mids declares exhaustive annotations",
              "records": records, "models": {}}
    for a in adapters:
        shared_indices = [i for i, c in enumerate(a.labels) if c.mid in common]
        output["models"][a.name] = {
            "native_classes": multilabel_metrics(truths[a.name], scores[a.name], a.labels, threshold, masks[a.name]),
            "common_classes": multilabel_metrics(np.array(truths[a.name])[:, shared_indices],
                np.array(scores[a.name])[:, shared_indices], [a.labels[i] for i in shared_indices], threshold,
                np.array(masks[a.name])[:, shared_indices]),
        }
    return output
