"""Isolated, source-disjoint 521-class YAMNet QAT pilot."""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / 'research/quantization_formats_20261212'
sys.path[:0] = [str(PRIOR / 'deps-qat075'), str(PRIOR / 'deps'), str(PRIOR), str(ROOT)]
os.environ['TF_USE_LEGACY_KERAS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import argparse
import csv
import hashlib
import json
import platform
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import soundfile as sf
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from run_study import MAPPING, protected, write, official, interpreter, invoke, graph_stats
from src.dsp import resample
from src.models.manager import sha256
from vendor.yamnet import yamnet, params
from scripts.validate_yamnet_real_audio import summarize

SEED = 20261212


def snapshot():
    result = protected()
    # Preserve every previous quantization experiment, including its scripts.
    for p in PRIOR.rglob('*'):
        if p.is_file() and not any(x in p.parts for x in ('deps', 'deps-qat075', '__pycache__')):
            result[str(p)] = sha256(p)
    return result


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def records(folder):
    manifest = ROOT / 'models/validation' / folder / 'subset-manifest.json'
    data = read_json(manifest)
    assert data['revision'] == '33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
    return data['recordings']


def mel_windows(record):
    x, rate = sf.read(record['path'], dtype='float32', always_2d=True)
    assert np.isfinite(x).all()
    x = resample(x, rate, 48000)
    # The unchanged live window is used; FSD guard clips are sampled uniformly.
    last = max(0, len(x) - 46800)
    starts = list(range(0, last + 1, 24000)) if record['dataset'] == 'ESC-50' else np.linspace(0, last, min(9, last // 24000 + 1), dtype=int).tolist()
    return np.concatenate([official(x[s:s + 46800], 48000) for s in starts], axis=0)


def prepare(out):
    labels = list(csv.DictReader((ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8')))
    mapping = dict(MAPPING, **read_json(PRIOR / 'mapping-amendment-before-results.json')['mapping_overrides'])
    train = [r for f in ('development-fold1', 'calibration-fold2') for r in records(f) if r['category'] in mapping]
    val = [r for r in records('holdout-fold3') if r['category'] in mapping]
    test = [r for r in records('holdout-fold4') if r['category'] in mapping]
    for group in (train, val, test):
        for r in group:
            r['expected'] = mapping[r['category']]
            assert sha256(r['path']) == r['sha256']
    fsd = ROOT / 'models/validation/fsd50k'
    with zipfile.ZipFile(fsd / 'FSD50K.ground_truth.zip') as archive:
        assert archive.read('FSD50K.ground_truth/dev.csv') == (fsd / 'FSD50K.ground_truth/dev.csv').read_bytes()
    rows = list(csv.DictReader((fsd / 'FSD50K.ground_truth/dev.csv').open(encoding='utf-8')))
    info = read_json(fsd / 'FSD50K.metadata/dev_clips_info_FSD50K.json')
    mid_to_index = {r['mid']: int(r['index']) for r in labels}
    household = {i for values in mapping.values() for i in values}
    esc_ids = {r['src_file'] for group in (train, val, test) for r in group}
    guard = []
    seen_users = set()
    seen_mids = set()
    # One source per uploader and prefer new non-household classes, without scores.
    for row in sorted(rows, key=lambda r: int(r['fname'])):
        expected = [mid_to_index[m] for m in row['mids'].split(',') if m in mid_to_index and mid_to_index[m] not in household]
        path = fsd / 'val_audio' / (row['fname'] + '.wav')
        if row['split'] != 'val' or not path.exists() or row['fname'] in esc_ids or not expected:
            continue
        uploader = info[row['fname']]['uploader']
        if uploader in seen_users or not (set(expected) - seen_mids):
            continue
        seen_users.add(uploader)
        seen_mids.update(expected)
        guard.append(dict(dataset='FSD50K', src_file=row['fname'], filename=path.name,
                          path=str(path), sha256=sha256(path), expected=expected,
                          category=row['labels'], uploader=uploader,
                          license=info[row['fname']]['license'], original_split='val'))
        if len(guard) == 60:
            break
    groups = dict(train=train, validation=val, test=test, forgetting_guard=guard)
    overlaps = {}
    for a, ga in groups.items():
        for b, gb in groups.items():
            if a >= b:
                continue
            overlap = dict(source_ids=sorted({r['src_file'] for r in ga} & {r['src_file'] for r in gb}),
                           sha256=sorted({r['sha256'] for r in ga} & {r['sha256'] for r in gb}))
            assert not overlap['source_ids'] and not overlap['sha256'], (a, b, overlap)
            overlaps[f'{a}/{b}'] = overlap
    # Decode hashes catch identical PCM encoded in different containers.
    decoded = {}
    for name, group in groups.items():
        decoded[name] = set()
        for r in group:
            pcm, rate = sf.read(r['path'], dtype='float32', always_2d=True)
            r['decoded_pcm_sha256'] = hashlib.sha256(str(rate).encode() + pcm.tobytes()).hexdigest()
            decoded[name].add(r['decoded_pcm_sha256'])
    assert all(not (decoded[a] & decoded[b]) for a in groups for b in groups if a < b)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
                groups=groups, source_and_file_overlaps=overlaps, decoded_pcm_cross_split_overlap=0,
                mapping={k: [labels[i] for i in ix] for k, ix in mapping.items()},
                protocol=dict(epochs=3, learning_rate=1e-5, optimizer='Adam', clipnorm=1.,
                              batch='One source clip, all its live-window patches',
                              loss='10 * mean BCE(FP32 soft targets, QAT scores) + 0.1 * -log(mean(max allowed positive scores per window))',
                              missing_labels='Unlabeled classes are NOT assigned negative ground truth',
                              bn='Frozen original moving statistics and affine parameters',
                              selection='Lowest validation objective among epochs 1..3; ties choose earlier epoch',
                              quantizer_warmup='One training-only pass, no optimizer, before epoch 0 control export',
                              calibration='QAT training clips only; never validation, test or guard',
                              test='Read for inference only after checkpoint selection and export',
                              windows_seconds=.975, hop_seconds=.5, frontend='Unchanged official vendor YAMNet frontend',
                              guard='FSD50K official val used only as held-out guard in this experiment; at most 60 sources, distinct uploaders, new non-household MID coverage',
                              promotion=False, classes=521),
                limitations=['ESC-50 weak clip positives are not exhaustive multilabel or temporal annotations.',
                             'Small household pilot cannot establish quality across 521 classes.',
                             'All local sets were used in earlier evaluations; this is not a pristine external test.',
                             'Source IDs, byte and decoded-PCM hashes exclude known duplicates, not acoustic near-duplicates or shared recording sessions.',
                             'ESC uploader/session identities and overlap with original YAMNet AudioSet pretraining cannot be established.',
                             'FSD guard is a repurposed official validation subset; never used for this experiment selection.',
                             'No full replay of 521 original categories; distillation on household audio does not prove absence of forgetting.'],
                environment=dict(python=sys.version, tensorflow=tf.__version__, tfmot=tfmot.__version__,
                                 platform=platform.platform(), threads=2, delegates=False),
                script_sha256=sha256(Path(__file__)))
    write(out / 'plan.json', plan)
    return groups, labels


def make_models():
    keras = tf.keras
    p = params.Params()
    original = yamnet.yamnet_frames_model(p)
    original.load_weights(str(ROOT / 'models/yamnet-reference.h5'))
    yamnet.layers, yamnet.Model = keras.layers, keras.Model
    inp = keras.Input(shape=(96, 64))
    scores, _ = yamnet.yamnet(inp, p)
    head = keras.Model(inp, scores)
    head.set_weights(original.get_weights())
    for a, b in zip(head.get_weights(), original.get_weights()):
        np.testing.assert_array_equal(a, b)
    qat = tfmot.quantization.keras.quantize_model(head)
    bn = []
    # TF-MOT wrappers track a separate trainable weight list; freeze both levels.
    for layer in qat.layers:
        if isinstance(getattr(layer, 'layer', None), keras.layers.BatchNormalization):
            layer.trainable = False
            layer.layer.trainable = False
    for layer in qat.submodules:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
            bn.extend(layer.weights)
    assert bn
    return head, qat, bn


def export(qat, path, training_x):
    converter = tf.lite.TFLiteConverter.from_keras_model(qat)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter.representative_dataset = lambda: ([patch[None].astype(np.float32)] for x in training_x for patch in x)
    path.write_bytes(converter.convert())
    audit = graph_stats(path)
    assert not any(t['dtype'].startswith('FLOAT') for t in audit['tensors'])
    assert not set(audit['operator_counts']) & {'DEQUANTIZE', 'CUSTOM', 'QUANTIZE'}
    obj = interpreter(path)
    assert obj.get_input_details()[0]['dtype'] == np.int8
    assert obj.get_output_details()[0]['dtype'] == np.int8
    assert np.isfinite(invoke(obj, training_x[0][:1])).all()
    return audit


def objective(target, predicted, positive_mask):
    distill = tf.reduce_mean(tf.keras.backend.binary_crossentropy(target, predicted))
    positive = -tf.math.log(tf.maximum(tf.reduce_mean(tf.reduce_max(predicted * positive_mask, axis=1)), 1e-7))
    return 10 * distill + .1 * positive, distill, positive


def fit(out, groups, head, qat, bn):
    # QuantizeWrapperV2 exposes tracked BN beta even when its trainable flag is false.
    # Explicit optimizer filtering freezes affine parameters without patching TF-MOT.
    bn_ids = {id(w) for w in bn}
    train_weights = [w for w in qat.trainable_weights if id(w) not in bn_ids]
    assert train_weights and not ({id(w) for w in train_weights} & bn_ids)
    xs = {name: [mel_windows(r) for r in groups[name]] for name in ('train', 'validation')}
    teachers = {name: [head(x, training=False).numpy() for x in xs[name]] for name in xs}
    masks = {}
    for name in xs:
        masks[name] = []
        for r in groups[name]:
            m = np.zeros(521, np.float32)
            m[r['expected']] = 1
            masks[name].append(m)
    initial = [w.numpy().copy() for w in train_weights]
    bn_before = [w.numpy().copy() for w in bn]
    for x in xs['train']:
        qat(x, training=True)
    audits = {'QAT_untrained_control': export(qat, out / 'QAT-untrained-control.tflite', xs['train'])}
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.)

    @tf.function(input_signature=[tf.TensorSpec([None, 96, 64], tf.float32),
                                 tf.TensorSpec([None, 521], tf.float32), tf.TensorSpec([521], tf.float32)])
    def step(x, teacher, mask):
        with tf.GradientTape() as tape:
            pred = qat(x, training=True)
            loss, distill, positive = objective(teacher, pred, mask)
        gradients = tape.gradient(loss, train_weights)
        for g in gradients:
            tf.debugging.assert_all_finite(g, 'Non-finite QAT gradient')
        optimizer.apply_gradients(zip(gradients, train_weights))
        return loss, distill, positive, tf.linalg.global_norm(gradients)

    def validation():
        values = [float(objective(t, qat(x, training=False), m)[0])
                  for x, t, m in zip(xs['validation'], teachers['validation'], masks['validation'])]
        return float(np.mean(values))

    history = [dict(epoch=0, optimizer_steps=0, validation_objective=validation())]
    best = float('inf')
    rng = np.random.default_rng(SEED)
    for epoch in range(1, 4):
        values = []
        order = rng.permutation(len(xs['train'])).tolist()
        for i in order:
            values.append([float(v) for v in step(xs['train'][i], teachers['train'][i], masks['train'][i])])
        current = validation()
        record = dict(epoch=epoch, optimizer_steps=int(optimizer.iterations),
                      train_objective=float(np.mean(np.asarray(values)[:, 0])),
                      distillation_bce=float(np.mean(np.asarray(values)[:, 1])),
                      positive_bag_nll=float(np.mean(np.asarray(values)[:, 2])),
                      max_gradient_norm=float(np.max(np.asarray(values)[:, 3])),
                      validation_objective=current, source_order=order)
        history.append(record)
        qat.save_weights(str(out / f'epoch-{epoch}.weights.h5'))
        if current < best:
            best, selected = current, epoch
        write(out / 'training-history.json', history)
        print(f'Epoch {epoch}/3: {record}', flush=True)
    bn_unchanged = all(np.array_equal(a, w.numpy()) for a, w in zip(bn_before, bn))
    assert bn_unchanged
    changed = sum(not np.array_equal(a, w.numpy()) for a, w in zip(initial, train_weights))
    assert changed > 0
    qat.load_weights(str(out / f'epoch-{selected}.weights.h5'))
    audits['QAT_INT8'] = export(qat, out / 'QAT-trained-INT8.tflite', xs['train'])
    write(out / 'training-result.json', dict(training_performed=True, optimizer_steps=int(optimizer.iterations),
          selected_epoch=selected, selected_checkpoint_sha256=sha256(out / f'epoch-{selected}.weights.h5'),
          trainable_tensors_changed=changed, trainable_tensors=len(initial), bn_tensors=len(bn),
          bn_unchanged=bn_unchanged, train_patches=sum(len(x) for x in xs['train']),
          validation_patches=sum(len(x) for x in xs['validation']), best_validation_objective=best))
    return audits, xs['train'][0][:1]


def metrics(scores, reference, rows):
    rank = np.argsort(-scores, axis=1, kind='stable')
    top1 = np.array([rank[i, 0] in r['expected'] for i, r in enumerate(rows)])
    top5 = np.array([bool(set(rank[i, :5]) & set(r['expected'])) for i, r in enumerate(rows)])
    per_class = {}
    for cat in sorted({r['category'] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r['category'] == cat]
        per_class[cat] = dict(n=len(ix), top1=int(top1[ix].sum()), top5=int(top5[ix].sum()))
    return dict(clips=len(rows), top1=int(top1.sum()), top5=int(top5.sum()),
                top1_rate=float(top1.mean()), top5_rate=float(top5.mean()),
                per_class=per_class, numerical=summarize(reference, scores)), top1


def evaluate(out, groups, head, qat, audits, warm):
    base = PRIOR / 'runs/household-fold5-01'
    paths = dict(Improved_INT8=ROOT / 'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite',
                 FP32_TFLite=base / 'FP32_TFLite.tflite', FP16=base / 'FP16.tflite', INT16x8=base / 'INT16x8.tflite',
                 QAT_untrained_control=out / 'QAT-untrained-control.tflite', QAT_INT8=out / 'QAT-trained-INT8.tflite')
    objects = {name: interpreter(path) for name, path in paths.items()}
    for name, path in paths.items():
        if name not in audits:
            audits[name] = graph_stats(path)
    write(out / 'graph-audit.json', audits)
    results = {}
    for split in ('validation', 'test', 'forgetting_guard'):
        rows = groups[split]
        scores = {name: [] for name in ['Original_FP32', 'QAT_fake_quant'] + list(paths)}
        windows = {name: [] for name in scores}
        for j, r in enumerate(rows):
            x = mel_windows(r)
            fp = head(x, training=False).numpy()
            fake = qat(x, training=False).numpy()
            values = dict(Original_FP32=fp, QAT_fake_quant=fake)
            for name, obj in objects.items():
                values[name] = np.array([invoke(obj, patch[None]) for patch in x])
            for name, v in values.items():
                scores[name].append(v.mean(0))
                windows[name].extend(v)
            if (j + 1) % 10 == 0:
                print(f'Evaluate {split}: {j + 1}/{len(rows)}', flush=True)
        scores = {name: np.asarray(values) for name, values in scores.items()}
        np.savez_compressed(out / f'{split}-clip-scores.npz', **scores)
        np.savez_compressed(out / f'{split}-window-scores.npz', **windows)
        per_model, correct = {}, {}
        for name, values in scores.items():
            per_model[name], correct[name] = metrics(values, scores['Original_FP32'], rows)
            per_model[name]['numerical_window'] = summarize(windows['Original_FP32'], windows[name])
        # Bootstrap sources, keeping every fragment and every window together.
        ids = sorted({r['src_file'] for r in rows})
        source_ix = [[i for i, r in enumerate(rows) if r['src_file'] == source] for source in ids]
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, len(ids), size=(10000, len(ids)))
        for name in scores:
            per_model[name]['paired_top1_delta'] = {}
            for ref in ('Original_FP32', 'Improved_INT8', 'QAT_untrained_control'):
                delta = correct[name].astype(float) - correct[ref].astype(float)
                sums = np.array([delta[ix].sum() for ix in source_ix])
                counts = np.array([len(ix) for ix in source_ix])
                boot = sums[draws].sum(1) / counts[draws].sum(1)
                per_model[name]['paired_top1_delta'][ref] = dict(delta=float(delta.mean()),
                     ci95=np.percentile(boot, [2.5, 97.5]).tolist(), units='source', repeats=10000, seed=SEED)
        results[split] = dict(models=per_model, sources=len(ids), known_label_indices=sorted({i for r in rows for i in r['expected']}))
        write(out / 'evaluation.json', results)
    # Run comparable latency after all training and scoring have finished.
    benchmark = {}
    for name, obj in objects.items():
        for _ in range(10):
            invoke(obj, warm)
        times = []
        for _ in range(100):
            start = time.perf_counter()
            invoke(obj, warm)
            times.append((time.perf_counter() - start) * 1000)
        benchmark[name] = dict(bytes=paths[name].stat().st_size, median_ms=float(np.median(times)),
                               p95_ms=float(np.percentile(times, 95)), raw_ms=times)
    write(out / 'benchmark.json', dict(models=benchmark, warmup=10, repeats=100, threads=2,
          delegates=False, includes='I/O quantization, set/invoke/get, output dequantization; excludes frontend and allocation',
          platform=platform.platform(), processor=platform.processor(), host_only=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    assert Path(args.run_name).name == args.run_name
    out = HERE / 'runs' / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    before = snapshot()
    write(out / 'integrity-before.json', before)
    try:
        tf.keras.utils.set_random_seed(SEED)
        tf.config.experimental.enable_op_determinism()
        groups, _ = prepare(out)
        print('Frozen data plan: ' + str({k: len(v) for k, v in groups.items()}), flush=True)
        head, qat, bn = make_models()
        audits, warm = fit(out, groups, head, qat, bn)
        evaluate(out, groups, head, qat, audits, warm)
        write(out / 'completion.json', dict(completed=True, script_sha256=sha256(Path(__file__))))
    finally:
        after = snapshot()
        changes = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        write(out / 'integrity-after.json', after)
        write(out / 'integrity-result.json', dict(unchanged=not changes, files=len(before), changed_paths=changes))
        assert not changes, changes


if __name__ == '__main__':
    main()
