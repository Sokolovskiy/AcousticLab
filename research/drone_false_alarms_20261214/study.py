"""Reproducible Drone false-event study, isolated from production and reserved data."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, save, validate, windows, weights
from research.drone_false_alarms_20261214.temporal import decisions

BASE = ROOT / "research/yamnet_extended/models"
PARENT = ROOT / "research/drone_multicopter_v2_20261214"
INTAKE = ROOT / "research/drone_v2_review_intake_20261214"
CONFIG = json.loads((LAB / "protocol.json").read_text(encoding="utf-8"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def protected():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    result = {p: digest(ROOT / p) for p in paths if p and not p.startswith(LAB.relative_to(ROOT).as_posix())}
    for folder in (BASE, ROOT / "models"):
        for path in folder.glob("*.tflite"):
            result[path.relative_to(ROOT).as_posix()] = digest(path)
    result["models/yamnet-reference.h5"] = digest(ROOT / "models/yamnet-reference.h5")
    return result


def prepare():
    if (LAB / "manifest.json").exists():
        raise FileExistsError("Use a new study directory; inputs are frozen")
    save(LAB / "initial-state.json", dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        status=subprocess.check_output(["git", "status", "--short"]).decode(), protected_sha256=protected()))
    dependencies = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode()
    (LAB / "requirements-lock.txt").write_text(dependencies, encoding="utf-8")
    records = read(PARENT / "manifest.json")
    assert {r['split'] for r in records} == {'train', 'validation'}
    for row in read(INTAKE / "development-delta.json")["records"]:
        row.update(split="train", license_status="inherited_research_restrictions")
        records.append(row)
    validate(records)
    for row in records:
        pcm, _ = sf.read(ROOT / row["path"], dtype="float32", always_2d=True)
        row['inherited_pcm_sha256'] = row['pcm_sha256']
        row['pcm_sha256'] = hashlib.sha256(pcm.tobytes()).hexdigest()
    original_splits = {r['id']: r['split'] for r in records}
    from research.drone_multicopter_v2_20261214.prepare import unify
    audit = unify(records)
    if any(r['split'] != original_splits[r['id']] for r in records):
        raise ValueError("Duplicate union changes a frozen split; stop before experiments")
    validate(records)
    save(LAB / "duplicate-audit.json", audit)
    save(LAB / "manifest.json", records)
    paths = [LAB / "protocol.json", LAB / "manifest.json", PARENT / "manifest.json", INTAKE / "development-delta.json",
             BASE / "model_metadata.json", BASE / "yamnet_extended_class_map.csv", ROOT / "models/yamnet-reference.h5"]
    paths += list(LAB.glob("*.py"))
    for folder in ("src", "vendor/yamnet", "research/drone_only_v3", "research/drone_multicopter_v2_20261214"):
        paths += list((ROOT / folder).rglob("*.py"))
    metadata = read(BASE / "model_metadata.json")
    paths.append(BASE / metadata['exports']['fp32']['filename'])
    save(LAB / "input-lock.json", {p.relative_to(ROOT).as_posix(): digest(p) for p in paths})
    print("Prepared", len(records), "records", audit, flush=True)


def check_lock():
    for path, expected in read(LAB / "input-lock.json").items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Locked input changed: {path}")


def extract(records, adapter, extractor, output):
    """Recompute audio features and call the production Adapter.predict for every window."""
    from src.audio import AudioBlock, WindowBuffer
    from src.models.yamnet import patches
    rows, embedded, scores, mel, counts = [], [], [], [], []
    replay = []
    for record in records:
        pcm, rate = sf.read(ROOT / record['path'], dtype='float32', always_2d=True)
        if digest(ROOT / record['path']) != record['sha256']:
            raise ValueError('Changed source')
        current, _ = WindowBuffer(.975, .5).push(AudioBlock(pcm, rate, 0))
        admitted = 0
        for window in current:
            intervals = [(i, interval) for i,interval in enumerate(record['intervals'])
                         if interval.get('verified') and interval['label'] in (0,1)
                         and window.start >= interval['start']-1e-9 and window.end <= interval['end']+1e-9]
            if not intervals:
                continue
            interval_id, interval = intervals[0]
            row = dict(recording_id=record['id'],group_id=record['group_id'],interval_id=interval_id,
                       interval_start=interval['start'],start=window.start,end=window.end,
                       label=interval['label'],family=record['family'],split=record['split'])
            prediction = adapter.predict(window)
            features, _ = patches(window.samples, rate)
            mel.extend(features)
            counts.append(len(features))
            scores.append(prediction.scores)
            rows.append(row)
            admitted += 1
        print('Inferred', record['id'], admitted, flush=True)
    mel = np.asarray(mel, dtype=np.float32)
    patch_embeddings = np.concatenate([extractor(mel[i:i+32], training=False).numpy() for i in range(0, len(mel), 32)])
    position = 0
    for count in counts:
        embedded.append(patch_embeddings[position:position+count].mean(axis=0))
        position += count
    save(output / 'windows.json', rows)
    np.savez_compressed(output / 'features.npz', mel=mel, counts=counts, embeddings=embedded, baseline=scores)
    return rows, np.asarray(embedded), np.asarray(scores), mel, counts


def run(name):
    check_lock()
    output = LAB / 'runs' / name
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(LAB / 'input-lock.json', output / 'input-lock.json')
    from src.config import Settings
    from src.live_thresholds import LiveThresholdPolicy
    from src.models.yamnet_extended import ExtendedYamnetAdapter
    from research.drone_only_v3.train import build_reference, new_head
    from research.drone_multicopter_v2_20261214.run import ResearchInterpreter
    from research.drone_multicopter_v2_20261214.preservation import verify_weights
    from sklearn.linear_model import LogisticRegression
    import tensorflow as tf
    adapter = ExtendedYamnetAdapter(BASE, 'fp32', 2)
    original, extractor = build_reference()
    records = read(LAB / 'manifest.json')
    validate(records)
    rows, embedded, old, mel, counts = extract(records, adapter, extractor, output)
    from types import SimpleNamespace
    threshold = float(LiveThresholdPolicy(Settings()).decide(adapter,
        SimpleNamespace(rate=16000, start=0, end=.975)).thresholds[521])
    assert threshold == float(np.float32(CONFIG['baseline_threshold']))
    labels = [dict(index=l.index, mid=l.mid, display_name=l.name) for l in adapter.labels]
    with (ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8-sig') as stream:
        initial_labels = list(csv.DictReader(stream))
    assert len(labels) == 522 and labels[521] == dict(index=521, mid='custom:drone', display_name='Drone')
    assert [dict(index=str(l['index']), mid=l['mid'], display_name=l['display_name']) for l in labels[:521]] == initial_labels
    save(output / 'runtime-baseline.json', dict(threshold=threshold, labels=labels,
         full_production_adapter_predict_calls=len(rows), patch_counts=dict(Counter(map(str, counts)))))
    train = np.array([r['split'] == 'train' for r in rows])
    targets = np.array([r['label'] for r in rows])
    sample_weights = weights([r for r in rows if r['split'] == 'train'])
    np.save(output / 'training-weights.npy', sample_weights)
    baseline_path = BASE / read(BASE / 'model_metadata.json')['exports']['fp32']['filename']
    for value in CONFIG['C']:
        classifier = LogisticRegression(C=value, class_weight=None, solver='lbfgs', max_iter=2000, tol=1e-8,
                                        random_state=CONFIG['seed'])
        classifier.fit(embedded[train], targets[train], sample_weight=sample_weights)
        if classifier.n_iter_[0] >= 2000:
            raise ValueError('Classifier did not converge')
        model = new_head(original, classifier)
        directory = output / f'C-{value:g}'
        directory.mkdir()
        path = directory / 'candidate.tflite'
        path.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
        preservation = verify_weights(baseline_path, path)
        research_adapter = ResearchInterpreter(path, digest(path))
        predictions, position = [], 0
        for count in counts:
            predictions.append(research_adapter.predict(mel[position:position+count]))
            position += count
        predictions = np.asarray(predictions)
        error = float(np.max(np.abs(predictions[:,:521]-old[:,:521])))
        if error > 1e-5:
            raise ValueError('Initial output regression')
        save(directory / 'preservation.json', dict(**preservation, outputs_max_abs_error=error,
             class_map_sha256=digest(BASE / 'yamnet_extended_class_map.csv'), iterations=int(classifier.n_iter_[0])))
        np.savez_compressed(directory / 'scores.npz', scores=predictions, coefficient=classifier.coef_, intercept=classifier.intercept_)
        print('Candidate complete', value, error, flush=True)
    save(output / 'inference-complete.json', dict(records=len(records), windows=len(rows), test_accessed=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    parser.add_argument('--run-name', default='run-01')
    args = parser.parse_args()
    prepare() if args.command == 'prepare' else run(args.run_name)
