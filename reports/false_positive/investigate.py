"""Audit frozen outputs on local audio without training or exporting models."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import csv
import json
import numpy as np
import soundfile as sf
from sklearn.metrics import average_precision_score, confusion_matrix
from src.audio import AudioWindow
from src.models.base import load_labels
from src.models.catalog import EXTENDED_DIRECTORY
from src.models.manager import sha256
from src.models.yamnet import quantize, dequantize
from src.models.yamnet_extended import ExtendedYamnetAdapter

OUT = Path(__file__).resolve().parent


def snapshot():
    paths = []
    for folder in ("models", "research/yamnet_extended/models", "vendor", "scripts"):
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and "validation" not in p.parts)
    paths.extend(ROOT / p for p in ("src/models/yamnet.py", "src/dsp.py",
                 "research/yamnet_extended/scripts/run_experiment.py"))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def main():
    before = snapshot()
    (OUT / "integrity_before.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    adapters = {p: ExtendedYamnetAdapter(EXTENDED_DIRECTORY, p) for p in ("fp32", "int8")}
    original = load_labels(ROOT / "models/yamnet_class_map.csv")
    assert all(a.labels[:521] == original and a.labels[521].mid == "custom:drone"
               for a in adapters.values())
    contracts = {}
    for precision, adapter in adapters.items():
        ops = adapter.interpreter._get_ops_details()
        producer = next(op for op in ops if adapter.output["index"] in op["outputs"])
        assert producer["op_name"] == "LOGISTIC"
        contracts[precision] = dict(output_shape=adapter.output["shape"].tolist(),
            output_quantization=list(adapter.output["quantization"]),
            output_producer=producer["op_name"], model_sha256=adapter.metadata["sha256"],
            drone_index=adapter.labels[521].index, original_map_equal=True)
    a = adapters["int8"]
    q = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    np.testing.assert_array_equal(dequantize(q, a.output), np.arange(256) / 256)
    records, raw, output_errors = [], {}, []

    def measure(path, group, labels, split=None, windows=False):
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        record = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha256(path),
                      group=group, source_labels=labels, split=split,
                      drone_ground_truth="source category" if group == "pilot" else "unknown",
                      duration=len(x) / rate, rate=rate, models={})
        for precision, adapter in adapters.items():
            features, _ = adapter.preprocess(x, rate)
            scores = []
            for patch in features:
                value = patch[None].astype(np.float32)
                if precision == "int8":
                    value = quantize(value, adapter.input)
                adapter.interpreter.set_tensor(adapter.input["index"], value)
                adapter.interpreter.invoke()
                tensor = adapter.interpreter.get_tensor(adapter.output["index"])[0]
                if precision == "int8":
                    independent = (tensor.astype(np.int32) + 128) / 256.0
                    decoded = dequantize(tensor, adapter.output)
                    output_errors.append(float(np.max(np.abs(independent - decoded))))
                    scores.append(decoded)
                else:
                    scores.append(tensor)
            scores = np.stack(scores)
            mean = scores.mean(axis=0)
            actual = adapter.predict(AudioWindow(x, rate, 0, len(x)/rate)).scores
            np.testing.assert_array_equal(actual, mean)
            key = f"{len(records)}_{precision}"
            raw[key] = scores
            threshold = adapter.metadata["drone_threshold"]
            d = scores[:, 521]
            item = dict(clip_score=float(mean[521]), patch_min=float(d.min()),
                        patch_max=float(d.max()), patches=len(d),
                        patches_ge_05=int(sum(d >= .5)), threshold=threshold,
                        patches_ge_threshold=int(sum(d >= threshold)),
                        predict_max_abs_error=float(np.max(np.abs(actual-mean))))
            if windows:
                ws = []
                for start in np.arange(0, len(x)/rate - .975 + 1e-8, .5):
                    segment = x[round(start*rate):round((start+.975)*rate)]
                    prediction = adapter.predict(AudioWindow(segment, rate, float(start), float(start+.975)))
                    ws.append(dict(start=float(start), end=float(start+.975), score=float(prediction.scores[521])))
                item["app_windows"] = ws
                item["app_max"] = max(w["score"] for w in ws)
                item["app_ge_05"] = sum(w["score"] >= .5 for w in ws)
                item["app_ge_threshold"] = sum(w["score"] >= threshold for w in ws)
            record["models"][precision] = item
        records.append(record)
        if len(records) % 10 == 0:
            (OUT / "records.partial.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
            np.savez_compressed(OUT / "patch_scores.partial.npz", **raw)
            print(f"Measured {len(records)} files", flush=True)

    manifest = list(csv.DictReader((ROOT / "research/yamnet_extended/datasets/datasets_manifest.csv").open(encoding="utf-8")))
    for row in manifest:
        measure(ROOT / "research/yamnet_extended/datasets/processed" / row["original_filename"],
                "pilot", [row["labels"]], row["split"], windows=True)

    esc = ROOT / "models/validation/esc50"
    for row in csv.DictReader((esc / "esc50.csv").open(encoding="utf-8")):
        path = esc / row["filename"]
        if path.exists():
            measure(path, "esc50", [row["category"]], windows=True)

    strong = ROOT / "models/validation/audioset-strong-live"
    events = {}
    for row in csv.DictReader((strong / "audioset_eval_strong.tsv").open(encoding="utf-8"), delimiter="\t"):
        events.setdefault(row["segment_id"], []).append(row)
    ontology = {r["id"]: r["name"] for r in json.loads((strong / "ontology.json").read_text())}
    dataset = json.loads((ROOT / "reports/live-thresholds/dataset.json").read_text())["test"]
    for group, target in (("speech", "/m/09x0r"), ("engine", "/m/02mk9")):
        candidates = []
        for row in sorted(dataset, key=lambda r: r["segment_id"]):
            ev = events.get(row["segment_id"], [])
            if any(e["label"] == target and float(e["end_time_seconds"])-float(e["start_time_seconds"]) >= 8 for e in ev):
                candidates.append((row, ev))
        for row, ev in candidates[:6]:
            measure(Path(row["path"]), group,
                    sorted({ontology.get(e["label"], e["label"]) for e in ev}), windows=True)

    cache = np.load(ROOT / "reports/yamnet_extended/drone_scores.npz")
    summary = dict(contracts=contracts, dequantization_max_abs_error=max(output_errors),
                   predict_all_outputs_exact=True, pilot={}, group_counts={}, protected_files=len(before))
    for precision in adapters:
        pilot = records[:len(manifest)]
        means = np.array([raw[f"{i}_{precision}"].mean(0) for i in range(len(manifest))])
        error = float(np.max(np.abs(means-cache[precision])))
        assert error == 0
        metrics = {}
        for split in ("validation", "test"):
            subset = [r for r in pilot if r["split"] == split]
            y = np.array([r["source_labels"] == ["Drone"] for r in subset])
            score = np.array([r["models"][precision]["clip_score"] for r in subset])
            metrics[split] = dict(confusion_tn_fp_fn_tp=confusion_matrix(y, score >= adapters[precision].metadata["drone_threshold"]).ravel().tolist(),
                                 ap=float(average_precision_score(y, score)))
        summary["pilot"][precision] = dict(cache_all_outputs_max_abs_error=error, metrics=metrics)
    for group in sorted({r["group"] for r in records}):
        summary["group_counts"][group] = sum(r["group"] == group for r in records)
    changed = [p for p, h in before.items() if sha256(ROOT / p) != h]
    summary["protected_files_changed"] = changed
    assert not changed
    np.savez_compressed(OUT / "patch_scores.npz", **raw)
    (OUT / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
