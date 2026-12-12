"""Train only Drone, export isolated candidates, and fail closed on preservation or evidence gaps."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter
import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from src.models.yamnet import patches
from src.models.yamnet_extended import ExtendedYamnetAdapter
from research.drone_only_v3.protocol import (LAB, CONFIG, digest, write_json, validate_annotations,
    assign_splits, labeled_windows, recording_weights, metrics, select_candidate, acceptance)
from research.drone_only_v3.preservation import integer_graph_audit

BASE = ROOT / CONFIG["baseline_directory"]


def protected_snapshot():
    paths = []
    for folder in ("src", "scripts", "vendor", "models", "research/yamnet_extended"):
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and "validation" not in p.parts)
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def build_reference():
    import tensorflow as tf
    from vendor.yamnet import yamnet, params
    p = params.Params()
    reference = yamnet.yamnet_frames_model(p)
    reference.load_weights(str(ROOT / "models/yamnet-reference.h5"))
    inp = tf.keras.Input(batch_size=1, shape=(96, 64), name="mel_patch")
    score, embedding = yamnet.yamnet(inp, p)
    original = tf.keras.Model(inp, score)
    original.set_weights(reference.get_weights())
    for layer in original.layers:
        layer.trainable = False
    extractor = tf.keras.Model(inp, embedding)
    return original, extractor


def feature_data(records, allowed_splits):
    mel, windows = [], []
    for row in records:
        if row["split"] not in allowed_splits:
            continue
        pcm, rate = sf.read(ROOT / row["path"], dtype="float32", always_2d=True)
        for window in labeled_windows(row):
            segment = pcm[round(window["start"]*rate):round(window["end"]*rate)]
            features, _ = patches(segment, rate)
            if len(features) != 1:
                raise ValueError("A complete application window must have one patch")
            mel.append(features[0])
            windows.append(window)
    return np.asarray(mel, dtype=np.float32).reshape(-1, 96, 64), windows


def control_features(excluded_checksums=()):
    paths = sorted((ROOT / "models/validation/esc50").glob("*.wav"))
    paths += sorted((ROOT / "research/yamnet_extended/datasets/processed").glob("*.wav"))
    paths += sorted((ROOT / "models").glob("*.wav"))
    paths += sorted((ROOT / "reports/yamnet_extended/offline_comparison").glob("*.wav"))
    records_path = ROOT / "reports/false_positive/records.json"
    if records_path.exists():
        paths += [ROOT / r["path"] for r in json.loads(records_path.read_text(encoding="utf-8"))
                  if r["group"] in ("speech", "engine")]
    features, provenance = [], []
    for path in dict.fromkeys(paths):
        checksum = digest(path)
        if checksum in excluded_checksums:
            continue
        pcm, rate = sf.read(path, dtype="float32", always_2d=True)
        # All patches are controls only; no old evaluation label is used for training.
        mel, _ = patches(pcm, rate)
        features.extend(mel)
        provenance.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=checksum, patches=len(mel)))
    return np.asarray(features), provenance


def predict_patches(adapter, features):
    result = []
    for patch in features:
        result.append(adapter.infer(patch[None]))
    return np.asarray(result, dtype=np.float32).reshape(-1, 522)


def score_summary(windows, scores):
    result, families = {}, {}
    for precision, values in scores.items():
        result[precision] = {}
        families[precision] = {}
        for split in ("train", "validation", "test"):
            mask = np.array([w["split"] == split for w in windows])
            if mask.any():
                truth = np.array([w["label"] for w in windows])[mask]
                result[precision][split] = metrics(truth, values[mask, 521], CONFIG["thresholds"][precision])
                families[precision][split] = {}
                for family in sorted({w["family"] for w, keep in zip(windows, mask) if keep and w["label"] == 0}):
                    selected = np.array([keep and w["family"] == family for w, keep in zip(windows, mask)])
                    families[precision][split][family] = metrics(np.array([w["label"] for w in windows])[selected],
                        values[selected, 521], CONFIG["thresholds"][precision])
    return result, families


def new_head(original, classifier):
    import tensorflow as tf
    dense = next(layer for layer in original.layers if isinstance(layer, tf.keras.layers.Dense))
    kernel, bias = dense.get_weights()
    head = tf.keras.layers.Dense(522, activation="sigmoid", name="extended_classifier")
    model = tf.keras.Model(original.input, head(dense.input))
    head.set_weights([np.column_stack((kernel, classifier.coef_[0].astype(np.float32))),
                      np.r_[bias, classifier.intercept_.astype(np.float32)]])
    head.trainable = False
    for before, after in zip(original.get_weights()[:-2], model.get_weights()[:-2]):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(kernel, head.get_weights()[0][:, :521])
    np.testing.assert_array_equal(bias, head.get_weights()[1][:521])
    return model


def export_bundle(model, calibration, directory, c_value):
    """Run the unchanged V1 equalization, PTQ and bounded-logit recipe into a new directory."""
    import tensorflow as tf
    from scripts.yamnet_equalization import equalized_head
    from scripts.prepare_yamnet import stabilize_logistic_input
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copy2(BASE / "yamnet_extended_class_map.csv", directory)
    metadata = json.loads((BASE / "model_metadata.json").read_text(encoding="utf-8"))
    metadata.update(exports={}, experiment="drone_only_v3", status="Unaccepted isolated research candidate",
                    C=c_value, automatic_promotion=False, original_weights_bitwise_equal=True,
                    config_sha256=digest(LAB / "config.json"), annotations_sha256=digest(LAB / "annotations.json"),
                    calibration_source="Verified training windows only", class_map_sha256=digest(directory / "yamnet_extended_class_map.csv"))
    kernel, bias = model.layers[-1].get_weights()
    np.savez(directory / "drone_column.npz", kernel=kernel[:, 521], bias=bias[521])
    for precision in ("fp32", "int8"):
        export_model = model
        if precision == "int8":
            relus = [layer.output for layer in model.layers if isinstance(layer, tf.keras.layers.ReLU)]
            observer = tf.keras.Model(model.input, relus)
            maxima = [None] * len(relus)
            for index in np.unique(np.linspace(0, len(calibration)-1, 200).astype(int)):
                for k, value in enumerate(observer(calibration[index:index+1], training=False)):
                    high = np.max(np.abs(value.numpy()), axis=(0, 1, 2))
                    maxima[k] = high if maxima[k] is None else np.maximum(maxima[k], high)
            export_model = equalized_head(model, maxima)
            errors = [float(np.max(np.abs(export_model(calibration[j:j+1]).numpy()-model(calibration[j:j+1]).numpy())))
                      for j in np.linspace(0, len(calibration)-1, 12).astype(int)]
            if max(errors) > 1e-4:
                raise ValueError("Equalization exceeded existing functional-equivalence tolerance")
            metadata["equalization_max_abs_error"] = max(errors)
        converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
        if precision == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = lambda: ([m[None].astype(np.float32)] for m in calibration)
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        raw = converter.convert()
        if precision == "int8":
            raw = stabilize_logistic_input(raw, class_count=522)
        path = directory / f"yamnet_extended_{precision}.tflite"
        path.write_bytes(raw)
        metadata["exports"][precision] = dict(filename=path.name, sha256=digest(path), bytes=len(raw),
            drone_threshold=CONFIG["thresholds"][precision], calibration_patches=len(calibration) if precision == "int8" else 0)
        write_json(directory / "model_metadata.json", metadata)
        print("Exported", directory.name, precision, flush=True)
    write_json(directory / "model_metadata.json", metadata)
    return metadata


def run(run_name):
    output = LAB / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    before = protected_snapshot()
    write_json(output / "integrity_before.json", before)
    records = json.loads((LAB / "annotations.json").read_text(encoding="utf-8"))
    validate_annotations(records)
    split = assign_splits(records, CONFIG["seed"])
    # Persist the actual split before any feature extraction or model selection.
    write_json(output / "manifest.json", records)
    write_json(output / "protocol.json", dict(config=CONFIG, split=split, config_sha256=digest(LAB / "config.json"),
        baseline_metadata_sha256=digest(BASE / "model_metadata.json"), heldout_touched=False))
    features, windows = feature_data(records, {"train", "validation"})
    train_mask = np.array([w["split"] == "train" for w in windows])
    truth = np.array([w["label"] for w in windows])
    if set(truth[train_mask]) != {0, 1}:
        raise ValueError("Training requires verified positive and negative windows")
    original, extractor = build_reference()
    embeddings = np.concatenate([extractor(features[j:j+32], training=False).numpy() for j in range(0, len(features), 32)])
    if embeddings.shape != (len(windows), 1024):
        raise ValueError("Unexpected frozen embedding shape")
    np.savez_compressed(output / "features.npz", embeddings=embeddings, mel=features, labels=truth, train_mask=train_mask)
    write_json(output / "windows.json", windows)
    weights = recording_weights([w for w in windows if w["split"] == "train"])
    np.save(output / "training_sample_weights.npy", weights)
    controls, control_provenance = control_features({r["sha256"] for r in records if r["split"] == "test"})
    write_json(output / "controls.json", control_provenance)
    baselines = {p: ExtendedYamnetAdapter(BASE, p) for p in ("fp32", "int8")}
    base_scores = {p: predict_patches(a, features) for p, a in baselines.items()}
    base_controls = {p: predict_patches(a, controls) for p, a in baselines.items()}
    base_stats, base_families = score_summary(windows, base_scores)
    np.savez_compressed(output / "baseline_scores.npz", **base_scores)
    write_json(output / "baseline_metrics.json", dict(metrics=base_stats, families=base_families))
    print("Frozen embeddings and baseline ready", len(windows), "windows", len(controls), "control patches", flush=True)
    candidates = []
    for c_value in CONFIG["regularization_candidates"]:
        classifier = LogisticRegression(C=c_value, class_weight="balanced", solver="lbfgs",
            max_iter=CONFIG["max_iter"], tol=CONFIG["tol"], random_state=CONFIG["seed"])
        classifier.fit(embeddings[train_mask], truth[train_mask], sample_weight=weights)
        directory = output / "candidates" / f"C-{c_value:g}"
        model = new_head(original, classifier)
        try:
            metadata = export_bundle(model, features[train_mask], directory, c_value)
        except Exception as exc:
            item = dict(C=c_value, directory=directory.relative_to(ROOT).as_posix(),
                        preservation_passed=False, validation={},
                        export_failure=dict(type=type(exc).__name__, message=str(exc)))
            write_json(directory / "export_failure.json", item)
            candidates.append(item)
            write_json(output / "candidates.json", candidates)
            print("Rejected export", c_value, type(exc).__name__, str(exc), flush=True)
            continue
        adapters = {p: ExtendedYamnetAdapter(directory, p) for p in ("fp32", "int8")}
        scores = {p: predict_patches(a, features) for p, a in adapters.items()}
        candidate_controls = {p: predict_patches(a, controls) for p, a in adapters.items()}
        stats, families = score_summary(windows, scores)
        integer_audit = integer_graph_audit(BASE / "yamnet_extended_int8.tflite", directory / "yamnet_extended_int8.tflite")
        fp_error = float(max(np.max(np.abs(scores["fp32"][:, :521]-base_scores["fp32"][:, :521])),
                             np.max(np.abs(candidate_controls["fp32"][:, :521]-base_controls["fp32"][:, :521]))))
        integer_errors = int(np.count_nonzero(scores["int8"][:, :521] != base_scores["int8"][:, :521])
                          + np.count_nonzero(candidate_controls["int8"][:, :521] != base_controls["int8"][:, :521]))
        preservation = dict(frozen_fp32_weights_bitwise_equal=True, fp32_old_outputs_max_abs_error=fp_error,
                            int8_old_output_mismatches=integer_errors, integer_graph=integer_audit)
        item = dict(C=c_value, directory=directory.relative_to(ROOT).as_posix(), iterations=int(classifier.n_iter_[0]),
                    metrics=stats, families=families, preservation=preservation,
                    preservation_passed=fp_error <= CONFIG["fp32_original_output_tolerance"] and integer_errors == 0 and integer_audit["passed"],
                    validation={p: stats[p]["validation"] for p in stats if "validation" in stats[p]})
        write_json(directory / "evaluation.json", item)
        np.savez_compressed(directory / "scores.npz", **scores)
        candidates.append(item)
        write_json(output / "candidates.json", candidates)
        print("Evaluated", directory.name, "FP32 old error", fp_error, "INT8 old mismatches", integer_errors, flush=True)
    baseline_validation = {p: base_stats[p].get("validation", {}) for p in ("fp32", "int8")}
    selected = select_candidate(candidates, baseline_validation)
    reasons = []
    missing = sorted(set(CONFIG["required_negative_families"])-{r["family"] for r in records})
    if selected is None:
        reasons.append("No candidate passed both old-class preservation and validation eligibility")
    test_records = [r for r in records if r["split"] == "test"]
    has_independent_test = (bool(test_records) and all(r["independent_session"] and not r["previously_reviewed"] for r in test_records)
        and {w["label"] for r in test_records for w in labeled_windows(r)} == {0, 1})
    test_result = None
    if selected is not None:
        write_json(output / "frozen.json", dict(C=selected["C"], directory=selected["directory"],
            candidate_metadata_sha256=digest(ROOT / selected["directory"] / "model_metadata.json"),
            manifest_sha256=digest(output / "manifest.json"), thresholds=CONFIG["thresholds"], test_accessed=False))
        if has_independent_test:
            test_features, test_windows = feature_data(records, {"test"})
            selected_adapters = {p: ExtendedYamnetAdapter(ROOT / selected["directory"], p) for p in baselines}
            new_test = {p: predict_patches(a, test_features) for p, a in selected_adapters.items()}
            old_test = {p: predict_patches(a, test_features) for p, a in baselines.items()}
            ns, nf = score_summary(test_windows, new_test)
            bs, bf = score_summary(test_windows, old_test)
            test_result = dict(candidate=ns, baseline=bs, families=nf, baseline_families=bf)
            reasons.extend(acceptance({p: ns[p]["test"] for p in ns}, {p: bs[p]["test"] for p in bs},
                {p: nf[p]["test"] for p in nf}, {p: bf[p]["test"] for p in bf}))
            for p in baselines:
                old_error = np.abs(new_test[p][:, :521]-old_test[p][:, :521])
                if (p == "fp32" and old_error.max() > 1e-5) or (p == "int8" and old_error.any()):
                    reasons.append(f"{p}: old-class output regression on final test")
            np.savez_compressed(output / "test_scores.npz", **{f"{prefix}_{p}": values
                for prefix, data in (("candidate", new_test), ("baseline", old_test)) for p, values in data.items()})
            write_json(output / "test_windows.json", test_windows)
    if not has_independent_test:
        reasons.append("No verified session-independent final test with both labels is available")
    if missing:
        reasons.append("Required negative families not independently annotated: " + ", ".join(missing))
    with (output / "regression-tests.log").open("w", encoding="utf-8") as log:
        tests = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q",
                                f"--junitxml={output / 'regression-tests.xml'}"],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    if tests.returncode != 0:
        reasons.append("Application regression test suite failed")
    changed = [p for p, checksum in before.items() if digest(ROOT / p) != checksum]
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    result = dict(status="accepted" if not reasons else "not_accepted", accepted=not reasons,
        selected_C=selected["C"] if selected else None, reasons=reasons, split=split,
        candidates=candidates, baseline_metrics=base_stats, independent_test=has_independent_test,
        final_test=test_result, missing_negative_families=missing, production_changed=False,
        regression_tests_passed=tests.returncode == 0, protected_files=len(before), protected_files_changed=changed)
    write_json(output / "results.json", result)
    if result["accepted"]:
        shutil.copytree(ROOT / selected["directory"], output / "accepted_bundle")
    print(json.dumps({k:v for k,v in result.items() if k not in ("candidates", "baseline_metrics")}, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True, help="A new directory name; existing runs are never overwritten")
    arguments = parser.parse_args()
    if Path(arguments.run_name).name != arguments.run_name or arguments.run_name in (".", ".."):
        parser.error("Run name must be one safe directory component")
    run(arguments.run_name)
