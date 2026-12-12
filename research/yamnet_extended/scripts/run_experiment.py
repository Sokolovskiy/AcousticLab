"""Reproduce real-audio preparation, frozen transfer learning, export and evaluation."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import csv
import json
import time
import platform
import hashlib
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from vendor.yamnet import yamnet, params
from src.dsp import resample
from src.audio import AudioBlock, WindowBuffer
from src.models.base import load_labels
from src.models.manager import sha256, verify_asset
from src.models.yamnet import patches
from src.models.yamnet_extended import ExtendedYamnetAdapter
from scripts.yamnet_equalization import equalized_head
from scripts.prepare_yamnet import stabilize_logistic_input
from scripts.evaluate_fsd50k_thresholds import independent_binary_metrics

LAB = ROOT / "research/yamnet_extended"
OUT = ROOT / "reports/yamnet_extended"
DATA = LAB / "datasets"
MODELS = LAB / "models"
CONFIG = json.loads((LAB / "configs/experiment.json").read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def split_assignments():
    rng = np.random.default_rng(CONFIG["seed"])
    result = {}
    for label in ("BACKGROUND", "DRONE", "HELICOPTER"):
        ids = rng.permutation(np.arange(1, 31))
        for split, numbers in zip(("train", "validation", "test"), (ids[:18], ids[18:24], ids[24:])):
            for number in numbers:
                result[f"{label}_{number:03d}.wav"] = split
    return result


def validate_manifest(rows):
    seen_ids, seen_hashes = set(), set()
    for row in rows:
        key = (row["dataset_name"], row["recording_id"])
        if key in seen_ids or row["checksum"] in seen_hashes:
            raise ValueError("Duplicate recording or cross-split checksum")
        if row["split"] not in ("train", "validation", "test") or row["license"] != "CC0-1.0":
            raise ValueError("Invalid split or unapproved license")
        seen_ids.add(key)
        seen_hashes.add(row["checksum"])


def prepare():
    revision = CONFIG["dataset_revision"]
    base = f"https://raw.githubusercontent.com/DroneDetectionThesis/Drone-detection-dataset/{revision}"
    raw, processed = DATA / "original", DATA / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(exist_ok=True)
    license_response = requests.get(base + "/LICENSE", timeout=60)
    license_response.raise_for_status()
    if "CC0 1.0 Universal" not in license_response.text:
        raise ValueError("Source license changed")
    (DATA / "source_LICENSE.txt").write_text(license_response.text, encoding="utf-8")
    assignments = split_assignments()
    existing_manifest = DATA / "datasets_manifest.csv"
    expected = {}
    if existing_manifest.exists():
        with existing_manifest.open(encoding="utf-8", newline="") as handle:
            expected = {r["original_filename"]: r["checksum"] for r in csv.DictReader(handle)}

    def fetch(item):
        name, split = item
        path = raw / name
        url = base + "/Data/Audio/" + name
        if not path.exists():
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            temp = path.with_suffix(".part")
            temp.write_bytes(response.content)
            temp.replace(path)
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        if name in expected and sha256(path) != expected[name]:
            raise ValueError("Previously recorded source checksum changed")
        if not len(x) or not np.isfinite(x).all() or np.max(np.abs(x)) > 1.001:
            raise ValueError("Invalid PCM")
        mono16 = resample(x, rate, 16000)
        sf.write(processed / name, mono16, 16000, subtype="FLOAT")
        return dict(dataset_name="Svanstrom-multisensor-audio", source_url=url,
            recording_id=Path(name).stem, original_filename=name, labels=name.split("_")[0].title(),
            license="CC0-1.0", duration=len(x)/rate, sample_rate=rate, channels=x.shape[1],
            checksum=sha256(path), split=split)

    rows, excluded = [], []
    decoded_hashes = {}
    def safe_fetch(item):
        try:
            return fetch(item), None
        except Exception as exc:
            return None, dict(filename=item[0], reason=f"{type(exc).__name__}: {exc}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, exclusion in pool.map(safe_fetch, sorted(assignments.items())):
            if exclusion:
                excluded.append(exclusion)
            else:
                pcm, _ = sf.read(raw / row["original_filename"], dtype="float32", always_2d=True)
                checksum = hashlib.sha256(pcm.tobytes()).hexdigest()
                if checksum in decoded_hashes:
                    excluded.append(dict(filename=row["original_filename"],
                        reason="Duplicate decoded PCM", duplicate_of=decoded_hashes[checksum]))
                else:
                    decoded_hashes[checksum] = row["original_filename"]
                    rows.append(row)
    save(DATA / "exclusions.json", excluded)
    validate_manifest(rows)
    if len(rows) + len(excluded) != 90 or any("duplicate_of" not in e for e in excluded):
        raise ValueError(f"Incomplete dataset: {len(rows)}; see exclusions.json")
    with (DATA / "datasets_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(DATA / "preparation.json", dict(records=len(rows), seconds=sum(r["duration"] for r in rows),
        processed_format="mono 16000 Hz FLOAT WAV", exact_duplicates_excluded=len(excluded),
        manifest_sha256=sha256(DATA / "datasets_manifest.csv"),
        counts={s: {l: sum(r["split"] == s and r["labels"] == l for r in rows)
            for l in ("Background", "Drone", "Helicopter")} for s in ("train", "validation", "test")},
        limitation="Source provides clip IDs, not parent session IDs. Clip-disjoint pilot; parent-session independence cannot be certified.",
        labels="Drone-vs-explicit Background/Helicopter source categories only; no negatives inferred for original 521 classes."))
    print(f"Prepared {len(rows)} unique real recordings; excluded {len(excluded)} duplicates", flush=True)
    return rows


def build_reference():
    p = params.Params()
    reference = yamnet.yamnet_frames_model(p)
    reference.load_weights(str(verify_asset(ROOT / "models", "yamnet-reference.h5")))
    inp = tf.keras.Input(batch_size=1, shape=(96, 64), name="mel_patch")
    score, embedding = yamnet.yamnet(inp, p)
    original = tf.keras.Model(inp, score)
    original.set_weights(reference.get_weights())
    return original, tf.keras.Model(inp, embedding)


def binary_metrics(truth, scores, threshold):
    p, r, f, _ = precision_recall_fscore_support(truth, scores >= threshold, average="binary", zero_division=0)
    return dict(precision=float(p), recall=float(r), f1=float(f), ap=float(average_precision_score(truth, scores)))


def select_threshold(truth, scores):
    values = np.arange(1, CONFIG["threshold_grid_steps"]) / CONFIG["threshold_grid_steps"]
    ranked = [(binary_metrics(truth, scores, t)["f1"], t) for t in values]
    return float(max(ranked)[1])


def train(rows, original, extractor):
    features, embeddings = [], []
    for row in rows:
        x, rate = sf.read(DATA / "processed" / row["original_filename"], dtype="float32")
        mel, _ = patches(x, rate)
        features.append(mel)
        embeddings.append(extractor(mel, training=False).numpy())
    selection = {}
    for split in ("train", "validation", "test"):
        selection[split] = [i for i, r in enumerate(rows) if r["split"] == split]
    ti, vi = selection["train"], selection["validation"]
    x = np.concatenate([embeddings[i] for i in ti])
    y = np.concatenate([np.full(len(embeddings[i]), rows[i]["labels"] == "Drone") for i in ti])
    val_y = np.array([rows[i]["labels"] == "Drone" for i in vi])
    candidates = []
    for regularization in CONFIG["regularization_candidates"]:
        classifier = LogisticRegression(C=regularization, class_weight="balanced", max_iter=2000,
            solver="lbfgs", random_state=CONFIG["seed"], tol=1e-8).fit(x, y)
        scores = np.array([classifier.predict_proba(embeddings[i])[:, 1].mean() for i in vi])
        threshold = select_threshold(val_y, scores)
        candidates.append((binary_metrics(val_y, scores, threshold)["f1"], -regularization, classifier, threshold))
    _, _, classifier, threshold = max(candidates, key=lambda c: c[:2])
    dense = next(l for l in original.layers if isinstance(l, tf.keras.layers.Dense))
    kernel, bias = dense.get_weights()
    layer = tf.keras.layers.Dense(522, activation="sigmoid", name="extended_classifier")
    extended = tf.keras.Model(original.input, layer(dense.input))
    merged_kernel = np.column_stack((kernel, classifier.coef_[0].astype(np.float32)))
    merged_bias = np.r_[bias, classifier.intercept_.astype(np.float32)]
    layer.set_weights([merged_kernel, merged_bias])
    np.testing.assert_array_equal(layer.get_weights()[0][:, :521], kernel)
    np.testing.assert_array_equal(layer.get_weights()[1][:521], bias)
    for previous in original.layers:
        previous.trainable = False
    np.savez(MODELS / "drone_column.npz", kernel=merged_kernel[:, 521], bias=merged_bias[521])
    with (ROOT / "models/yamnet_class_map.csv").open(encoding="utf-8-sig", newline="") as handle:
        classes = list(csv.DictReader(handle))
    classes.append(dict(index="521", mid=CONFIG["new_class_id"], display_name="Drone"))
    with (MODELS / "yamnet_extended_class_map.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "mid", "display_name"])
        writer.writeheader()
        writer.writerows(classes)
    save(OUT / "training.json", dict(selected_C=classifier.C, drone_threshold=threshold,
        validation_candidates=[dict(C=-c[1], f1=c[0], threshold=c[3]) for c in candidates],
        train_patches=len(x), seed=CONFIG["seed"], trainable_added_parameters=1025,
        original_weights_equal=True, training="L2 logistic regression on frozen 1024-D patch embeddings; source clip labels are weak labels",
        selection="Validation clip F1; strongest regularization on ties; highest threshold on ties"))
    return extended, features, selection, threshold


def export(extended, features, selection, threshold):
    metadata = dict(parameters=extended.count_params(), original_weights_sha256=sha256(ROOT / "models/yamnet-reference.h5"),
        class_map_sha256=sha256(MODELS / "yamnet_extended_class_map.csv"),
        config_sha256=sha256(LAB / "configs/experiment.json"),
        manifest_sha256=sha256(DATA / "datasets_manifest.csv"),
        frontend="src.models.yamnet.patches: mono16k magnitude log-mel, 96x64, patch hop48",
        architecture="One MobileNetV1 backbone, 1024-D embedding, Dense(522), independent sigmoid",
        original_classes=521, drone_index=521, drone_id=CONFIG["new_class_id"],
        python=platform.python_version(), tensorflow=tf.__version__, exports={}, hardware_validated=False,
        status="Experimental offline pilot; no certified parent-session-independent Drone evaluation")
    calibration = np.concatenate([features[i] for i in selection["train"]])
    for precision in ("fp32", "int8"):
        try:
            head = extended
            if precision == "int8":
                relus = [l.output for l in extended.layers if isinstance(l, tf.keras.layers.ReLU)]
                observer = tf.keras.Model(extended.input, relus)
                maxima = [None] * len(relus)
                for j in np.unique(np.linspace(0, len(calibration)-1, 200).astype(int)):
                    for k, value in enumerate(observer(calibration[j:j+1], training=False)):
                        high = np.max(np.abs(value.numpy()), axis=(0, 1, 2))
                        maxima[k] = high if maxima[k] is None else np.maximum(maxima[k], high)
                head = equalized_head(extended, maxima)
                errors = [float(np.max(np.abs(head(calibration[j:j+1]).numpy()-extended(calibration[j:j+1]).numpy())))
                    for j in np.linspace(0, len(calibration)-1, 12).astype(int)]
                if max(errors) > 1e-4:
                    raise ValueError(f"Equalization changed FP32 function: {max(errors)}")
                metadata["equalization_max_abs_error"] = max(errors)
            converter = tf.lite.TFLiteConverter.from_keras_model(head)
            if precision == "int8":
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.representative_dataset = lambda: ([m[None].astype(np.float32)] for m in calibration)
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
            raw = converter.convert()
            if precision == "int8":
                raw = stabilize_logistic_input(raw, class_count=522)
            dest = MODELS / f"yamnet_extended_{precision}.tflite"
            dest.write_bytes(raw)
            metadata["exports"][precision] = dict(filename=dest.name, sha256=sha256(dest), bytes=len(raw),
                drone_threshold=threshold if precision == "fp32" else None,
                calibration_patches=len(calibration) if precision == "int8" else 0)
            print(f"Exported {precision}: {len(raw)} bytes", flush=True)
        except Exception as exc:
            metadata[f"{precision}_export_failure"] = f"{type(exc).__name__}: {exc}"
            if precision == "fp32":
                raise
    save(MODELS / "model_metadata.json", metadata)
    return metadata


def evaluate_drone(rows, features, selection, original, extended, metadata):
    result = {}
    arrays = {}
    for precision in metadata["exports"]:
        adapter = ExtendedYamnetAdapter(MODELS, precision)
        score = np.stack([adapter.infer(m) for m in features])
        arrays[precision] = score
        vi, ti = selection["validation"], selection["test"]
        truth = np.array([r["labels"] == "Drone" for r in rows])
        threshold = select_threshold(truth[vi], score[vi, 521])
        metadata["exports"][precision]["drone_threshold"] = threshold
        result[precision] = dict(threshold=threshold,
            validation=binary_metrics(truth[vi], score[vi, 521], threshold),
            test=binary_metrics(truth[ti], score[ti, 521], threshold),
            test_files=[rows[i]["recording_id"] for i in ti],
            test_scores=score[ti, 521].tolist(), test_truth=truth[ti].tolist())
        interpreter = adapter.interpreter
        metadata["exports"][precision].update(operators=sorted({op["op_name"] for op in interpreter._get_ops_details()}),
            input_dtype=str(adapter.input["dtype"]), output_dtype=str(adapter.output["dtype"]),
            input_shape=adapter.input["shape"].tolist(), output_shape=adapter.output["shape"].tolist(),
            input_quantization=list(adapter.input["quantization"]), output_quantization=list(adapter.output["quantization"]),
            float_tensors=sum(t["dtype"] in (np.float32, np.float16) for t in interpreter.get_tensor_details()))
        timings = []
        for _ in range(3):
            adapter.infer(features[ti[0]][:1])
        for _ in range(30):
            start = time.perf_counter()
            adapter.infer(features[ti[0]][:1])
            timings.append(1000*(time.perf_counter()-start))
        metadata["exports"][precision]["pc_patch_inference_ms"] = dict(mean=float(np.mean(timings)), p95=float(np.percentile(timings, 95)))
    a = np.concatenate([original(m).numpy() for m in features])
    b = np.concatenate([extended(m).numpy()[:, :521] for m in features])
    result["keras_original_outputs_max_abs_error"] = float(np.max(np.abs(a-b)))
    if result["keras_original_outputs_max_abs_error"] > CONFIG["original_score_tolerance_fp32"]:
        raise ValueError("Original category regression exceeds FP32 tolerance")
    if "int8" in arrays:
        difference = np.abs(arrays["fp32"]-arrays["int8"])
        result["fp32_int8_all_outputs"] = dict(mae=float(difference.mean()), max_abs_error=float(difference.max()))
    np.savez_compressed(OUT / "drone_scores.npz", **arrays)
    save(OUT / "drone_results.json", result)
    save(MODELS / "model_metadata.json", metadata)
    # Freeze artifacts and validation choices before reading original test data.
    save(OUT / "frozen.json", dict(metadata_sha256=sha256(MODELS / "model_metadata.json"),
        exports=metadata["exports"], original_thresholds=dict(fp32=CONFIG["original_threshold_fp32"], int8=CONFIG["original_threshold_int8"])))
    return result


def evaluate_original(original, metadata):
    forward = tf.function(lambda x: original(x, training=False),
        input_signature=[tf.TensorSpec([None, 96, 64], tf.float32)])
    source = ROOT / "reports/live-thresholds"
    protocol = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    dataset = json.loads((source / "dataset.json").read_text())["test"]
    with (DATA / "datasets_manifest.csv").open(encoding="utf-8", newline="") as handle:
        training_hashes = {r["checksum"] for r in csv.DictReader(handle) if r["split"] == "train"}
    if training_hashes & {r["sha256"] for r in dataset}:
        raise ValueError("New training data overlap with the original category test")
    truth = np.load(source / "test-truth.npy")[:, protocol["calibrated_indices"]].astype(bool)
    labels = load_labels(ROOT / "models/yamnet_class_map.csv")
    native = {c.mid: c.index for c in labels}
    ix = [native[protocol["classes"][j]["mid"]] for j in protocol["calibrated_indices"]]
    adapters = {p: ExtendedYamnetAdapter(MODELS, p) for p in metadata["exports"]}
    arrays = {p: [] for p in adapters}
    reference = []
    for number, row in enumerate(dataset, 1):
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError("Original test audio changed")
        pcm, rate = sf.read(row["path"], dtype="float32", always_2d=True)
        pcm = resample(pcm, rate, protocol["capture_rate"])
        windows, _ = WindowBuffer(protocol["window_seconds"], protocol["hop_seconds"]).push(AudioBlock(pcm, protocol["capture_rate"], 0))
        if len(windows) != len(row["intervals"]):
            raise ValueError("Test window count changed")
        for window, interval in zip(windows, row["intervals"]):
            np.testing.assert_allclose([window.start, window.end], interval, atol=1e-9)
            mel, _ = patches(window.samples, window.rate)
            reference.append(forward(mel).numpy().mean(0))
            for precision, adapter in adapters.items():
                arrays[precision].append(adapter.infer(mel)[:521])
        if number % 30 == 0:
            print(f"Original test {number}/{len(dataset)} recordings", flush=True)
    reference = np.asarray(reference)
    np.testing.assert_equal(reference.shape, (len(truth), 521))
    cached = np.load(source / "test-scores-0.npy")
    improved = np.load(ROOT / "reports/yamnet-int8-improved/final-test/test-int8-scores.npy")
    result = dict(recordings=len(dataset), windows=len(truth), annotated_classes=len(ix),
        source_plan_sha256=sha256(source / "plan.json"),
        reference_vs_cached_max_abs_error=float(np.max(np.abs(reference-cached))), models={})
    all_scores = dict(original_fp32=reference, improved_int8=improved, **{p: np.asarray(s) for p, s in arrays.items()})
    per_class = []
    for name, scores in all_scores.items():
        threshold = CONFIG["original_threshold_int8"] if "int8" in name else CONFIG["original_threshold_fp32"]
        metrics = independent_binary_metrics(truth, scores[:, ix], threshold)
        error = np.abs(scores-reference)
        p, r, f, support = precision_recall_fscore_support(truth, scores[:, ix] >= threshold, average=None, zero_division=0)
        for j, index in enumerate(ix):
            per_class.append(dict(model=name, index=index, mid=labels[index].mid, name=labels[index].name,
                precision=float(p[j]), recall=float(r[j]), f1=float(f[j]), support=int(support[j])))
        result["models"][name] = dict(threshold=threshold, **metrics,
            original_outputs_mae=float(error.mean()), original_outputs_max_abs_error=float(error.max()),
            top1_agreement=float(np.mean(scores.argmax(1)==reference.argmax(1))))
    with (OUT / "original_per_class.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)
    baseline = {r["index"]: r for r in per_class if r["model"] == "original_fp32"}
    regressions = [dict(row, baseline_f1=baseline[row["index"]]["f1"], delta_f1=row["f1"]-baseline[row["index"]]["f1"])
        for row in per_class if row["model"] != "original_fp32" and row["f1"] < baseline[row["index"]]["f1"]]
    save(OUT / "regressions.json", regressions)
    np.savez_compressed(OUT / "original_scores.npz", **all_scores)
    save(OUT / "original_results.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    for path in (OUT, MODELS):
        path.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(CONFIG["seed"])
    before = {str(p.relative_to(ROOT)): sha256(p) for p in (ROOT / "models/yamnet-reference.h5",
        ROOT / "models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite", ROOT / "models/mn04_as_mAP_432.pt")}
    rows = prepare()
    original, extractor = build_reference()
    extended, features, selection, threshold = train(rows, original, extractor)
    metadata = export(extended, features, selection, threshold)
    evaluate_drone(rows, features, selection, original, extended, metadata)
    evaluate_original(original, metadata)
    after = {name: sha256(ROOT / name) for name in before}
    if before != after:
        raise ValueError("Control model changed")
    save(OUT / "control_integrity.json", dict(before=before, after=after, unchanged=True))
    print("Experiment complete", flush=True)


if __name__ == "__main__":
    main()
