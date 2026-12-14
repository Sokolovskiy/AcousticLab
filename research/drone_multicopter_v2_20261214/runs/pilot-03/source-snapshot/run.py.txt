"""Train the isolated Drone column and freeze selection before optional test access."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import (
    CONFIG, LAB, breakdown, choose_threshold, digest, evaluate, paired_bootstrap,
    pr_curve, save, validate, weights, windows,
)
from research.drone_multicopter_v2_20261214.preservation import verify_weights

BASE = ROOT / CONFIG["baseline_directory"]


class ResearchInterpreter:
    """Direct offline evaluator; never changes the desktop registry or admits candidates to it."""
    def __init__(self, path, expected_sha):
        import tensorflow as tf
        if digest(path) != expected_sha:
            raise ValueError("Model checksum mismatch")
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=2,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if list(self.input["shape"]) != [1, 96, 64] or list(self.output["shape"]) != [1, 522]:
            raise ValueError("Research model contract changed")

    def predict(self, patches):
        from src.models.yamnet import quantize, dequantize
        scores = []
        for patch in patches:
            value = patch[None].astype(np.float32)
            if np.issubdtype(self.input["dtype"], np.integer):
                value = quantize(value, self.input)
            self.interpreter.set_tensor(self.input["index"], value)
            self.interpreter.invoke()
            result = self.interpreter.get_tensor(self.output["index"])[0]
            if np.issubdtype(self.output["dtype"], np.integer):
                result = dequantize(result, self.output)
            scores.append(result)
        return np.mean(scores, axis=0)


def feature_data(records, splits, extractor, baseline, output):
    """Cache by exact model, source and protocol; preserve production multi-patch averaging."""
    from src.models.yamnet import patches
    rows, embeddings, base_scores, mel = [], [], [], []
    for record in records:
        if record["split"] not in splits:
            continue
        if digest(ROOT / record["path"]) != record["sha256"]:
            raise ValueError("Source audio changed")
        current = list(windows(record))
        if not current:
            continue
        import hashlib
        key = hashlib.sha256(json.dumps(dict(
            protocol=digest(LAB / 'protocol.json'), audio=record['sha256'], intervals=record['intervals'],
            frontend=digest(ROOT / 'src/models/yamnet.py'), reference=digest(ROOT / 'models/yamnet-reference.h5'),
            baseline=digest(BASE / json.loads((BASE / 'model_metadata.json').read_text())['exports']['fp32']['filename'])
        ), sort_keys=True).encode()).hexdigest()[:24]
        filename = f"{quote(record['id'], safe='')}-{key}.npz"
        cache = output / 'cache' / filename
        for prior_name in ('pilot-02', 'pilot-01'):
            prepared = LAB / 'runs' / prior_name / 'cache' / filename
            if not cache.exists() and prepared.exists():
                # Content-addressed development features prepared by this same package.
                cache = prepared
        if cache.exists():
            data = np.load(cache)
            current_embeddings, current_base, current_mel, counts = [data[k] for k in ("embeddings", "baseline", "mel", "patch_counts")]
        else:
            pcm, rate = sf.read(ROOT / record["path"], dtype="float32", always_2d=True)
            current_mel, counts = [], []
            for row in current:
                features, _ = patches(pcm[round(row["start"]*rate):round(row["end"]*rate)], rate)
                current_mel.extend(features)
                counts.append(len(features))
            current_mel = np.array(current_mel, dtype=np.float32)
            embedded = np.concatenate([extractor(current_mel[i:i+32], training=False).numpy()
                                       for i in range(0, len(current_mel), 32)])
            current_embeddings, current_base = [], []
            position = 0
            for count in counts:
                current_embeddings.append(embedded[position:position+count].mean(axis=0))
                current_base.append(baseline.predict(current_mel[position:position+count]))
                position += count
            current_embeddings, current_base = np.array(current_embeddings), np.array(current_base)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, embeddings=current_embeddings, baseline=current_base,
                                mel=current_mel, patch_counts=np.array(counts))
        if len(current) != len(current_embeddings):
            raise ValueError("Cached window count mismatch")
        position = 0
        for count in counts:
            mel.append(current_mel[position:position+count])
            position += count
        rows.extend(current)
        embeddings.extend(current_embeddings)
        base_scores.extend(current_base)
        print("Features", record["id"], record["split"], len(current), flush=True)
    return rows, np.asarray(embeddings), np.asarray(base_scores), mel


def export_fp32(model, directory, c_value, manifest):
    import tensorflow as tf
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "yamnet_extended_fp32.tflite"
    path.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    shutil.copy2(BASE / "yamnet_extended_class_map.csv", directory)
    metadata = json.loads((BASE / "model_metadata.json").read_text(encoding="utf-8"))
    class_map = BASE / "yamnet_extended_class_map.csv"
    if digest(class_map) != metadata["class_map_sha256"]:
        raise ValueError("Canonical class map checksum mismatch")
    with class_map.open(encoding="utf-8") as stream:
        labels = list(csv.DictReader(stream))
    with (ROOT / "models/yamnet_class_map.csv").open(encoding="utf-8") as stream:
        original_labels = list(csv.DictReader(stream))
    if (labels[:521] != original_labels or len(labels) != 522
            or labels[521] != dict(index="521", mid="custom:drone", display_name="Drone")):
        raise ValueError("Canonical 522-class contract changed")
    metadata.update(experiment="electric_multicopter", status="ISOLATED_RESEARCH_CANDIDATE",
                    automatic_promotion=False, C=c_value, manifest_sha256=digest(manifest),
                    config_sha256=digest(LAB / "protocol.json"), exports={"fp32": dict(
                        filename=path.name, sha256=digest(path), bytes=path.stat().st_size,
                        drone_threshold=CONFIG["baseline_threshold"])})
    save(directory / "model_metadata.json", metadata)
    return path


def candidate_scores(model, mel):
    return np.asarray([model.predict(features) for features in mel])


def summarize(rows, old, new, threshold):
    baseline = evaluate(rows, old, CONFIG["baseline_threshold"])
    return dict(baseline=baseline, candidate=evaluate(rows, new, threshold),
                candidate_old_threshold=evaluate(rows, new, CONFIG["baseline_threshold"]),
                baseline_groups=breakdown(rows, old, CONFIG["baseline_threshold"], "group_id"),
                candidate_groups=breakdown(rows, new, threshold, "group_id"),
                baseline_families=breakdown(rows, old, CONFIG["baseline_threshold"], "family"),
                candidate_families=breakdown(rows, new, threshold, "family"),
                paired_group_uncertainty=paired_bootstrap(rows, old, new, CONFIG["baseline_threshold"], threshold))


def run(name):
    import tensorflow as tf
    from research.drone_only_v3.train import build_reference, new_head
    manifest = LAB / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))
    validate(records)
    output = LAB / "runs" / name
    if (output / "frozen.json").exists() or (output / "results.json").exists():
        raise FileExistsError("Completed/frozen runs cannot be overwritten")
    output.mkdir(parents=True, exist_ok=True)
    lock = dict(manifest_sha256=digest(manifest), protocol_sha256=digest(LAB / "protocol.json"),
                code_sha256={p.name: digest(p) for p in LAB.glob("*.py")},
                baseline_metadata_sha256=digest(BASE / "model_metadata.json"),
                reference_weights_sha256=digest(ROOT / 'models/yamnet-reference.h5'),
                dependencies_sha256={p.relative_to(ROOT).as_posix():digest(p)
                    for folder in ('src', 'vendor', 'scripts', 'research/drone_only_v3')
                    for p in (ROOT/folder).rglob('*.py')})
    lock_path = output / "input-lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
        raise ValueError("Inputs changed since run started")
    save(lock_path, lock)
    snapshot = output / 'source-snapshot'
    snapshot.mkdir(exist_ok=True)
    for path in LAB.glob('*.py'):
        target = snapshot / (path.name + '.txt')
        if target.exists() and digest(target) != lock['code_sha256'][path.name]:
            raise ValueError('Source snapshot changed')
        if not target.exists():
            target.write_bytes(path.read_bytes())
    metadata = json.loads((BASE / "model_metadata.json").read_text(encoding="utf-8"))
    entry = metadata["exports"]["fp32"]
    baseline = ResearchInterpreter(BASE / entry["filename"], entry["sha256"])
    original, extractor = build_reference()
    rows, embedded, old, mel = feature_data(records, {"train", "validation"}, extractor, baseline, output)
    save(output / "windows.json", rows)
    train = np.array([r["split"] == "train" for r in rows])
    validation = np.array([r["split"] == "validation" for r in rows])
    labels = np.array([r["label"] for r in rows])
    if set(labels[train]) != {0, 1} or set(labels[validation]) != {0, 1}:
        raise ValueError("Train and validation require both labels")
    validation_rows = [r for r in rows if r["split"] == "validation"]
    base_validation = evaluate(validation_rows, old[validation, 521], CONFIG["baseline_threshold"])
    save(output / "baseline.json", dict(validation=base_validation,
        pr_curve=pr_curve(validation_rows, old[validation, 521]),
        groups=breakdown(validation_rows, old[validation, 521], CONFIG["baseline_threshold"], "group_id"),
        families=breakdown(validation_rows, old[validation, 521], CONFIG["baseline_threshold"], "family")))
    sample_weights = weights([r for r in rows if r["split"] == "train"])
    np.save(output / "training-weights.npy", sample_weights)
    train_rows = [r for r in rows if r['split'] == 'train']
    group_totals = {g:float(sum(w for r,w in zip(train_rows,sample_weights) if r['group_id']==g))
                    for g in sorted({r['group_id'] for r in train_rows})}
    if not np.allclose(list(group_totals.values()), list(group_totals.values())[0], rtol=1e-12):
        raise ValueError('Unequal effective group contributions')
    save(output/'weight-audit.json', dict(group_totals=group_totals, class_weight=None,
         policy='Equal groups, equal recordings within each group; no additional class multiplier'))
    previous_run = ROOT / 'research/drone_multicopter_20261213/runs/pilot-01'
    previous_frozen = json.loads((previous_run / 'frozen.json').read_text())
    previous_path = previous_run / f"candidates/C-{previous_frozen['C']:g}/yamnet_extended_fp32.tflite"
    previous = ResearchInterpreter(previous_path, previous_frozen['model_sha256'])
    previous_scores = candidate_scores(previous, [m for m, keep in zip(mel, validation) if keep])
    previous_threshold = previous_frozen['threshold']
    save(output / 'previous-pilot-validation.json', dict(
        model_sha256=digest(previous_path), frozen_sha256=digest(previous_run/'frozen.json'),
        unchanged_threshold=previous_threshold,
        validation=evaluate(validation_rows, previous_scores[:, 521], previous_threshold),
        groups=breakdown(validation_rows, previous_scores[:, 521], previous_threshold, 'group_id'),
        families=breakdown(validation_rows, previous_scores[:, 521], previous_threshold, 'family'),
        paired_group_uncertainty=paired_bootstrap(validation_rows, old[validation,521], previous_scores[:,521],
                                                  CONFIG['baseline_threshold'], previous_threshold)))
    np.savez_compressed(output/'previous-pilot-scores.npz', scores=previous_scores)
    candidates, predictions = [], {}
    for c_value in CONFIG["regularization_candidates"]:
        classifier = LogisticRegression(C=c_value, class_weight=None, solver="lbfgs", max_iter=2000,
                                        tol=1e-8, random_state=CONFIG["seed"])
        classifier.fit(embedded[train], labels[train], sample_weight=sample_weights)
        model = new_head(original, classifier)
        directory = output / "candidates" / f"C-{c_value:g}"
        path = export_fp32(model, directory, c_value, manifest)
        preservation = verify_weights(BASE / entry['filename'], path)
        save(directory / 'weight-preservation.json', preservation)
        adapter = ResearchInterpreter(path, digest(path))
        scores = candidate_scores(adapter, mel)
        error = float(np.max(np.abs(scores[:, :521] - old[:, :521])))
        chosen, sweep = choose_threshold(validation_rows, scores[validation, 521], base_validation)
        save(directory / "threshold-sweep.json", sweep)
        np.savez_compressed(directory / "scores.npz", candidate=scores, baseline=old,
                            coefficient=classifier.coef_, intercept=classifier.intercept_)
        item = dict(C=c_value, directory=directory.relative_to(ROOT).as_posix(),
                    frozen_weights_bitwise_equal=preservation['initial_521_columns_bitwise_equal'], old_outputs_max_abs_error=error,
                    preservation_passed=error <= CONFIG["fp32_old_output_tolerance"],
                    iterations=int(classifier.n_iter_[0]), validation=chosen,
                    old_threshold_validation=evaluate(validation_rows, scores[validation, 521], CONFIG["baseline_threshold"]))
        if chosen:
            save(directory / "validation-breakdown.json", dict(
                groups=breakdown(validation_rows, scores[validation, 521], chosen["threshold"], "group_id"),
                families=breakdown(validation_rows, scores[validation, 521], chosen["threshold"], "family"),
                pr_curve=pr_curve(validation_rows, scores[validation, 521])))
        save(directory / "evaluation.json", item)
        candidates.append(item)
        predictions[c_value] = scores
        save(output / "candidates.json", candidates)
        print("Candidate", c_value, "old error", error, "validation", chosen, flush=True)
    eligible = [c for c in candidates if c["preservation_passed"] and c["validation"]
                and c["validation"]["recall"] > base_validation["recall"]]
    selected = min(eligible, key=lambda c: (-c["validation"]["recall"], c["validation"]["false_alarms"], c["C"])) if eligible else None
    result = dict(status="not_accepted", production_changed=False, existing_final_holdout_accessed=False,
                  selected_C=selected["C"] if selected else None, test_accessed=False,
                  reasons=[], format_evaluation="Deferred until FP32 passes independent test and evidence gates")
    audit = json.loads((LAB / "data-audit.json").read_text(encoding="utf-8"))
    if selected:
        directory = ROOT / selected["directory"]
        threshold = selected["validation"]["threshold"]
        selected_metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
        selected_metadata["exports"]["fp32"]["drone_threshold"] = threshold
        save(directory / "model_metadata.json", selected_metadata)
        frozen = dict(C=selected["C"], threshold=threshold, input_lock=lock,
                      model_sha256=digest(directory / "yamnet_extended_fp32.tflite"),
                      metadata_sha256=digest(directory / "model_metadata.json"), test_accessed=False)
        save(output / "frozen.json", frozen)
        scores = predictions[selected["C"]]
        save(output / "validation.json", summarize(validation_rows, old[validation, 521], scores[validation, 521], threshold))
        save(output / "selected-pr-curve.json", pr_curve(validation_rows, scores[validation, 521]))
        test_records = [r for r in records if r["split"] == "test"]
        test_labels = {w["label"] for r in test_records for w in windows(r)}
        if test_labels == {0, 1}:
            # Exclusive creation records the attempt before reading any test audio.
            with (output / "test-access.json").open("x", encoding="utf-8") as stream:
                json.dump(dict(frozen_sha256=digest(output / "frozen.json"), purpose="One-time final evaluation; no counterexample mining"), stream)
            test_rows, _, old_test, test_mel = feature_data(test_records, {"test"}, extractor, baseline, output)
            adapter = ResearchInterpreter(directory / "yamnet_extended_fp32.tflite", frozen["model_sha256"])
            new_test = candidate_scores(adapter, test_mel)
            test_summary = summarize(test_rows, old_test[:, 521], new_test[:, 521], threshold)
            test_error = float(np.max(np.abs(old_test[:, :521] - new_test[:, :521])))
            test_summary["old_outputs_max_abs_error"] = test_error
            save(output / "test.json", test_summary)
            np.savez_compressed(output / "test-scores.npz", baseline=old_test, candidate=new_test)
            result["test_accessed"] = True
            b, c = test_summary["baseline"], test_summary["candidate"]
            if c["recall"] <= b["recall"]:
                result["reasons"].append("No strict recall improvement on closed test")
            if c["false_alarms_per_hour"] > b["false_alarms_per_hour"] or c["negative_window_rate"] > b["negative_window_rate"]:
                result["reasons"].append("False-alarm or negative-window regression on closed test")
            if test_error > CONFIG["fp32_old_output_tolerance"]:
                result["reasons"].append("Old-class output preservation failed on test")
        else:
            result["reasons"].append("No new independent closed test with both labels; pilot only")
    else:
        result["reasons"].append("No FP32 candidate improved validation recall under the false-alarm constraints")
    if audit["missing_negative_families"]:
        result["reasons"].append("Verified negative-family coverage missing: " + ", ".join(audit["missing_negative_families"]))
    if not audit["fpv_verified"]:
        result["reasons"].append("FPV coverage is not verified")
    if not result["reasons"]:
        result["status"] = "fp32_quality_passed_pending_format_checks"
    save(output / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    arguments = parser.parse_args()
    if Path(arguments.run_name).name != arguments.run_name or arguments.run_name in (".", ".."):
        parser.error("Run name must be one path component")
    run(arguments.run_name)
