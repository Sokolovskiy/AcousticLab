"""Train and evaluate isolated FP32 Drone columns using Live Analysis features."""
import argparse
from collections import Counter, defaultdict
import csv
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
for key, value in {'TF_CPP_MIN_LOG_LEVEL': '2', 'TF_ENABLE_ONEDNN_OPTS': '0',
                   'TF_NUM_INTRAOP_THREADS': '2', 'TF_NUM_INTEROP_THREADS': '2'}.items():
    os.environ.setdefault(key, value)

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from evaluate import scan
from fit_head import export, fit, head_layout, window_scores
from research.drone_multicopter_v2_20261214.core import validate, weights
from research.drone_multicopter_v2_20261214.preservation import verify_weights
from research.drone_review_intake_20261213.intake import read, save, sha
from src.audio import AudioBlock, WindowBuffer
from src.config import Settings
from src.live_thresholds import LiveThresholdPolicy
from src.models.yamnet_extended import ExtendedYamnetAdapter

MODEL_DIR = ROOT/'research/yamnet_extended/models'
MODEL = MODEL_DIR/'yamnet_extended_fp32.tflite'
MAP = MODEL_DIR/'yamnet_extended_class_map.csv'
REGISTRY = ROOT/'models/registry.json'
PROTOCOL = HERE/'protocol.json'


def interpreter(path, preserve=False):
    import tensorflow as tf

    runner = tf.lite.Interpreter(model_path=str(path), num_threads=2,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        experimental_preserve_all_tensors=preserve)
    runner.allocate_tensors()
    source, output = runner.get_input_details()[0], runner.get_output_details()[0]
    if (list(source['shape']) != [1, 96, 64] or list(output['shape']) != [1, 522]
            or source['dtype'] != np.float32 or output['dtype'] != np.float32):
        raise ValueError('Unexpected FP32 tensor contract')
    return runner, source['index'], output['index']


def extract(records, prep, embedding_index, config):
    runner, source, output = interpreter(MODEL, preserve=True)
    rows, features, embeddings, predictions = [], [], [], []
    for i, record in enumerate(records, 1):
        pcm, rate = sf.read(ROOT/record['path'], dtype='float32', always_2d=True)
        window_buffer = WindowBuffer(config['window_seconds'], config['hop_seconds'])
        annotated = [(j, r) for j, r in enumerate(record['intervals']) if r['verified'] and r['label'] in (0, 1)]
        evaluated_positives = set()
        for start in range(0, len(pcm), rate):
            windows, _ = window_buffer.push(AudioBlock(pcm[start:start+rate], rate, start))
            for window in windows:
                matching = next(((j, r) for j, r in annotated if window.start >= r['start']-1e-9
                                  and window.end <= r['end']+1e-9), None)
                if matching is None:
                    continue
                interval_id, interval = matching
                if interval['label'] == 1:
                    evaluated_positives.add(interval_id)
                mel, _ = prep.preprocess(window.samples, window.rate)
                per_patch = []
                for patch in mel:
                    runner.set_tensor(source, patch[None])
                    runner.invoke()
                    embeddings.append(runner.get_tensor(embedding_index)[0])
                    per_patch.append(runner.get_tensor(output)[0])
                features.extend(mel)
                predictions.append(np.mean(per_patch, axis=0))
                rows.append(dict(recording_id=record['id'], group_id=record['group_id'], family=record['family'],
                                 split=record['split'], interval_id=interval_id, label=interval['label'],
                                 interval_start=interval['start'], start=window.start, end=window.end,
                                 rate=window.rate, patch_count=len(mel)))
        if record['split']=='validation' and {j for j,r in annotated if r['label']==1} != evaluated_positives:
            raise ValueError(f'Unevaluable positive validation interval: {record["id"]}')
        if i % 50 == 0 or i == len(records):
            print(f'Features: {i}/{len(records)} recordings, {len(rows)} windows', flush=True)
    return rows, np.asarray(features, dtype=np.float32), np.asarray(embeddings), np.asarray(predictions)


def mine(rows, scores, w):
    records = defaultdict(list)
    for i, row in enumerate(rows):
        records[row['recording_id']].append(i)
    adjusted = w.copy()
    hard = []
    for indices in records.values():
        negatives = [i for i in indices if rows[i]['label'] == 0]
        chosen = sorted(negatives, key=lambda i: (-scores[i], i))[:(len(negatives)+9)//10]
        hard.extend(chosen)
        adjusted[chosen] *= 2
        adjusted[indices] *= w[indices].sum() / adjusted[indices].sum()
    return adjusted, hard


def verify_runtime(path, mel, counts, baseline, predicted, tolerance):
    runner, source, output = interpreter(path)
    offsets = np.r_[0, np.cumsum(counts)]
    actual, max_other = [], 0.
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        scores = []
        for patch in mel[start:end]:
            runner.set_tensor(source, patch[None])
            runner.invoke()
            scores.append(runner.get_tensor(output)[0])
        mean = np.mean(scores, axis=0)
        max_other = max(max_other, float(np.max(np.abs(mean[:521]-baseline[i, :521]))))
        actual.append(mean[521])
    actual = np.asarray(actual)
    delta = np.abs(actual - predicted)
    multi = counts > 1
    if not np.isfinite(delta).all() or max_other > tolerance or delta.max() > tolerance:
        raise ValueError(f'Export parity failed: original={max_other}, Drone={delta.max()}')
    return actual, dict(windows=len(counts), multi_patch_windows=int(multi.sum()),
                        first_521_max_abs_error=max_other, drone_max_abs_error=float(delta.max()),
                        multi_patch_max_abs_error=float(delta[multi].max()) if multi.any() else None)


def reuse_candidates(previous, input_paths, output):
    """Reuse only converged, verified exports with the same data and runtime inputs."""
    lock = read(previous/'input-lock.json')
    for path in input_paths:
        key = path.resolve().relative_to(ROOT).as_posix()
        if path.name not in ('train.py', 'fit_head.py') and lock['files'].get(key) != sha(path):
            raise ValueError(f'Resume input changed: {key}')
    results = {}
    for report in sorted(previous.glob('C*.json')):
        result = read(report)
        model = report.with_suffix('.tflite')
        if sha(model) != result['model_sha256'] or result['optimizer']['iterations'] >= 1200:
            raise ValueError(f'Unverified or unconverged resume artifact: {model.name}')
        shutil.copy2(model, output/model.name)
        results[report.stem] = result
    return results


def near_grid(scores, threshold, tolerance):
    """Locate decisions whose reconstructed scores could straddle the threshold grid."""
    grid = np.r_[np.arange(1, 100, dtype=np.float32)/100, threshold]
    return np.min(np.abs(scores[:, None] - grid[None, :]), axis=1) <= tolerance


def main(manifest, output, previous=None):
    import tensorflow as tf

    config = read(PROTOCOL)
    records = read(manifest)
    if {r['split'] for r in records} != {'train', 'validation'}:
        raise ValueError('Pilot allows only train and validation')
    validate(records)
    model_hash, map_hash, registry_hash = sha(MODEL), sha(MAP), sha(REGISTRY)
    prep = ExtendedYamnetAdapter(MODEL_DIR, 'fp32', 2)
    if len(prep.labels) != 522 or prep.labels[521].mid != 'custom:drone':
        raise ValueError('Unexpected canonical map')
    embedding_index, old_weights, old_bias = head_layout(MODEL.read_bytes())
    initial = np.r_[old_weights[521], old_bias[521]].astype(np.float64)
    output.mkdir(parents=True, exist_ok=False)
    settings = Settings(window_seconds=config['window_seconds'], hop_seconds=config['hop_seconds'])
    threshold = float(LiveThresholdPolicy(settings).decide(prep, type('SourceWindow', (), {
        'rate': settings.sample_rate, 'start': 0, 'end': settings.window_seconds})()).thresholds[521])
    inputs = [manifest, PROTOCOL, MODEL, MAP, REGISTRY, Path(__file__), HERE/'fit_head.py', HERE/'evaluate.py',
              ROOT/'src/audio.py', ROOT/'src/models/yamnet.py', ROOT/'src/models/yamnet_extended.py']
    save(output/'input-lock.json', dict(files={p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in inputs},
         head=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
         resumed_input_lock_sha256=sha(previous/'input-lock.json') if previous else None,
         python=sys.version, tensorflow=tf.__version__, versions={key: importlib.metadata.version(key)
             for key in ('numpy', 'scipy', 'soundfile', 'threadpoolctl')}))
    shutil.copy2(MAP, output/MAP.name)
    reused = reuse_candidates(previous, inputs, output) if previous else {}
    rows, mel, embed, baseline = extract(records, prep, embedding_index, config)
    counts = np.array([r['patch_count'] for r in rows])
    train = np.array([r['split']=='train' for r in rows])
    patch_train = np.repeat(train, counts)
    feat = embed[patch_train].astype(np.float64)
    train_rows = [row for row, take in zip(rows, train) if take]
    validation_rows = [row for row, take in zip(rows, train) if not take]
    truth = np.array([row['label'] for row in train_rows], dtype=np.float64)
    w = weights(train_rows)
    baseline_error = float(np.max(np.abs(window_scores(embed, counts, initial)-baseline[:, 521])))
    if baseline_error > config['output_tolerance'] or not np.isfinite(baseline_error):
        raise ValueError(f'Baseline embedding reconstruction mismatch: {baseline_error}')
    # Include every multi-patch window, all validation windows, and a deterministic sample of train.
    probe = ~train | (counts > 1)
    probe[np.flatnonzero(train)[::17]] = True
    patch_probe = np.repeat(probe, counts)
    predictions = {'baseline': baseline[~train, 521]}
    all_scores = {'baseline': baseline[:, 521]}
    checks = {}
    with threadpool_limits(limits=2, user_api='blas'):
        for c in config['C']:
            if all(f'C{c:g}-{tag}' in reused for tag in ('base', 'hard')):
                for tag in ('base', 'hard'):
                    key = f'C{c:g}-{tag}'
                    path = output/f'{key}.tflite'
                    verify_weights(MODEL, path)
                    _, kernel, bias = head_layout(path.read_bytes())
                    reconstructed = window_scores(embed, counts, np.r_[kernel[521], bias[521]].astype(np.float64))
                    tolerance = config['output_tolerance']
                    near = ~train & near_grid(reconstructed, threshold, tolerance)
                    if near.any():
                        actual, _ = verify_runtime(path, mel[np.repeat(near, counts)], counts[near], baseline[near],
                                                   reconstructed[near], tolerance)
                        reconstructed[near] = actual
                    predictions[key] = reconstructed[~train]
                    all_scores[key] = reconstructed
                    checks[key] = dict(**reused[key], reused_verified_export=True, rechecked_grid_windows=int(near.sum()))
                    save(output/f'{key}.json', checks[key])
                    print(f'Reused {key}, rechecked {near.sum()} validation windows near thresholds', flush=True)
                continue
            original, original_info = fit(feat, counts[train], truth, w, c, initial)
            mined_weights, hard = mine(train_rows, window_scores(feat, counts[train], original), w)
            mined, mined_info = fit(feat, counts[train], truth, mined_weights, c, original)
            for tag, value, info in (('base', original, original_info), ('hard', mined, mined_info)):
                key = f'C{c:g}-{tag}'
                path = output/f'{key}.tflite'
                export(MODEL, path, value)
                invariants = verify_weights(MODEL, path)
                _, kernel, bias = head_layout(path.read_bytes())
                from_export = window_scores(embed, counts, np.r_[kernel[521], bias[521]].astype(np.float64))
                model_scores = window_scores(embed, counts, value)
                error = float(np.max(np.abs(from_export-model_scores)))
                if not np.isfinite(error) or error > config['output_tolerance']:
                    raise ValueError('Stored FP32 head differs from learned head')
                actual, runtime = verify_runtime(path, mel[patch_probe], counts[probe], baseline[probe],
                                                 model_scores[probe], config['output_tolerance'])
                predictions[key] = actual[~train[probe]]
                from_export[probe] = actual
                all_scores[key] = from_export
                checks[key] = dict(C=c, round=tag, model_sha256=sha(path), model_bytes=path.stat().st_size,
                                   stored_scores_max_error_all_windows=error, verification=invariants,
                                   runtime=runtime, optimizer=info, mined_train_windows=len(hard) if tag=='hard' else 0)
                print(f'Exported {key}: {len(actual)} runtime comparisons, max Drone error {runtime["drone_max_abs_error"]:.2g}', flush=True)
                save(output/f'{key}.json', checks[key])
    summary, sweep = scan(validation_rows, predictions, threshold)
    save(output/'summary.json', dict(**summary, baseline_threshold=threshold, candidates=checks,
         window_counts=Counter(row['split'] for row in rows), patch_counts=Counter(str(n) for n in counts),
         baseline_embedding_max_error=baseline_error, test_opened=False, independent_confirmation=False,
         automatic_promotion=False))
    save(output/'threshold-sweep.json', sweep)
    with (output/'window-scores.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(list(rows[0]) + list(all_scores))
        for i, row in enumerate(rows):
            writer.writerow(list(row.values()) + [float(series[i]) for series in all_scores.values()])
    if (model_hash, map_hash, registry_hash) != (sha(MODEL), sha(MAP), sha(REGISTRY)):
        raise RuntimeError('Protected model registry or baseline changed')
    print(f'Validation complete, passing operating point: {summary["selection"] is not None}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reuse-verified', type=Path)
    args = parser.parse_args()
    main(args.manifest, args.output, args.reuse_verified)
