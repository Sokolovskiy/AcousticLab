"""Isolated 522-output format conversion, genuine QAT, and matched-input evaluation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / 'research/quantization_formats_20261212'
PILOT = ROOT / 'research/qat_household_20261212'
EXT = ROOT / 'research/yamnet_extended/models'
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
import traceback
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import soundfile as sf
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from run_study import protected, write, interpreter, invoke
from src.dsp import resample
from src.models.manager import sha256
from src.models.yamnet import patches
from vendor.yamnet import yamnet, params

SEED = 20261212


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def graph_stats(path):
    from tensorflow.lite.python import schema_py_generated as s
    model = s.Model.GetRootAsModel(Path(path).read_bytes(), 0)
    assert model.SubgraphsLength() == 1
    g = model.Subgraphs(0)
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if isinstance(v, int)}
    types = {v: k for k, v in vars(s.TensorType).items() if isinstance(v, int)}
    sizes = dict(FLOAT32=4, FLOAT16=2, INT8=1, INT16=2, INT32=4, INT64=8)
    tensors = []
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        # FlatBuffers returns integer 0 for an absent scalar shape vector.
        shape = [t.Shape(j) for j in range(t.ShapeLength())]
        quant = t.Quantization()
        tensors.append(dict(index=i, name=t.Name().decode(), shape=shape, dtype=types[t.Type()],
            bytes=int(np.prod(shape)) * sizes[types[t.Type()]],
            constant_bytes=model.Buffers(t.Buffer()).DataLength(),
            quantization=dict(scales=[quant.Scale(j) for j in range(quant.ScaleLength())],
                zero_points=[quant.ZeroPoint(j) for j in range(quant.ZeroPointLength())],
                dimension=quant.QuantizedDimension()) if quant else None))
    ops, macs = [], 0
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        ins = [tensors[int(j)] for j in op.InputsAsNumpy() if j >= 0]
        outs = [tensors[int(j)] for j in op.OutputsAsNumpy() if j >= 0]
        name = names[code.BuiltinCode()]
        ops.append(dict(name=name, version=code.Version(), inputs=[t['dtype'] for t in ins],
            outputs=[t['dtype'] for t in outs]))
        if name in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED'):
            shape = ins[1]['shape']
            kernel = np.prod(shape[1:3] if name == 'DEPTHWISE_CONV_2D' else shape[1:])
            macs += int(np.prod(outs[0]['shape']) * kernel)
    unique = {json.dumps(op, sort_keys=True): op for op in ops}
    return dict(bytes=Path(path).stat().st_size, sha256=sha256(path),
        operator_counts=dict(Counter(op['name'] for op in ops)), operator_signatures=list(unique.values()),
        tensor_type_counts=dict(Counter(t['dtype'] for t in tensors)),
        constant_bytes=sum(t['constant_bytes'] for t in tensors),
        largest_nonconstant_tensor_bytes=max(t['bytes'] for t in tensors if not t['constant_bytes']),
        sum_nonconstant_tensor_bytes=sum(t['bytes'] for t in tensors if not t['constant_bytes']),
        conv_dense_macs_per_patch=macs, tensors=tensors,
        memory_note='Logical tensor storage, not measured peak RAM or TFLM arena; excludes scratch, allocator, frontend, firmware.')


def snapshot():
    result = protected()
    for folder in (PRIOR, PILOT):
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                result[str(p)] = sha256(p)
    return result


def mel_windows(record):
    pcm, rate = sf.read(record['path'], dtype='float32', always_2d=True)
    assert np.isfinite(pcm).all()
    pcm = resample(pcm, rate, 48000)
    last = max(0, len(pcm) - 46800)
    starts = (np.linspace(0, last, min(9, last // 24000 + 1), dtype=int).tolist()
              if record['dataset'] == 'FSD50K' else list(range(0, last + 1, 24000)))
    return np.concatenate([patches(pcm[s:s + 46800], 48000)[0] for s in starts])


def prepare(out):
    source = PILOT / 'runs/pilot-03/plan.json'
    inherited = read(source)
    groups = inherited['groups']
    # Reuse source-disjoint splits, never the previous pilot's learned weights.
    for split, rows in groups.items():
        for r in rows:
            assert sha256(r['path']) == r['sha256']
            pcm, rate = sf.read(r['path'], dtype='float32', always_2d=True)
            assert hashlib.sha256(str(rate).encode() + pcm.tobytes()).hexdigest() == r['decoded_pcm_sha256']
            assert 521 not in r['expected']
    for a in groups:
        for b in groups:
            if a >= b:
                continue
            for field in ('src_file', 'sha256', 'decoded_pcm_sha256'):
                assert not ({r[field] for r in groups[a]} & {r[field] for r in groups[b]})
    labels = list(csv.DictReader((EXT / 'yamnet_extended_class_map.csv').open(encoding='utf-8')))
    original = list(csv.DictReader((ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8-sig')))
    assert labels[:521] == original and labels[521] == dict(index='521', mid='custom:drone', display_name='Drone')
    assert [int(r['index']) for r in labels] == list(range(522))
    (out / 'yamnet_extended_class_map.csv').write_bytes((EXT / 'yamnet_extended_class_map.csv').read_bytes())
    settings = Path(os.environ['LOCALAPPDATA']) / 'AcousticModelLab/settings.json'
    protocol = dict(epochs=3, optimizer='Adam', learning_rate=1e-5, clipnorm=1.,
        batch='One source clip, all unchanged live-window patches', seed=SEED,
        loss='10 * mean BCE(522 Extended FP32 soft targets, QAT) + 0.1 * positive-bag NLL for known original classes',
        missing_labels='Unknown labels never assigned negative ground truth',
        drone='No Drone audio or targeted Drone loss; equal distillation for all 522 outputs',
        bn='Frozen affine parameters and moving statistics; explicitly excluded from optimizer',
        selection='Lowest validation objective across epochs 1..3, earlier wins ties',
        range_warmup='Train only, zero optimizer steps for untrained control',
        calibration='Train only for INT16x8 and QAT', frontend='src.models.yamnet.patches, unchanged',
        window_seconds=.975, hop_seconds=.5, patch_hop_frames=48,
        thresholds='Existing values preserved; no selection or recalibration', promotion=False)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), groups=groups,
        source_plan=str(source), source_plan_sha256=sha256(source), mapping=inherited['mapping'],
        protocol=protocol, limitations=inherited['limitations'] + [
            'No independent exhaustive 522-class evaluation or new unseen external test.',
            'Drone head is real, but preservation under shared-backbone QAT requires separate diagnostics.',
            'Existing Extended Drone data were used for its original training/selection; not independent evidence.'],
        settings_snapshot=read(settings), extended_metadata=read(EXT / 'model_metadata.json'),
        environment=dict(python=sys.version, tensorflow=tf.__version__, tfmot=tfmot.__version__,
            platform=platform.platform(), processor=platform.processor(), threads=2, delegates=False),
        script_sha256=sha256(Path(__file__)))
    write(out / 'plan.json', plan)
    return groups


def make_head():
    p = params.Params()
    ref = yamnet.yamnet_frames_model(p)
    ref.load_weights(str(ROOT / 'models/yamnet-reference.h5'))
    inp = tf.keras.Input(shape=(96, 64), name='mel_patch')
    score, _ = yamnet.yamnet(inp, p)
    original = tf.keras.Model(inp, score)
    original.set_weights(ref.get_weights())
    dense = next(l for l in original.layers if isinstance(l, tf.keras.layers.Dense))
    kernel, bias = dense.get_weights()
    column = np.load(EXT / 'drone_column.npz')
    layer = tf.keras.layers.Dense(522, activation='sigmoid', name='extended_classifier')
    head = tf.keras.Model(inp, layer(dense.input))
    layer.set_weights([np.column_stack((kernel, column['kernel'])), np.r_[bias, column['bias']]])
    np.testing.assert_array_equal(layer.get_weights()[0][:, :521], kernel)
    np.testing.assert_array_equal(layer.get_weights()[1][:521], bias)
    np.testing.assert_array_equal(layer.get_weights()[0][:, 521], column['kernel'])
    assert np.count_nonzero(column['kernel']) > 0
    return head


def export(model, path, kind, train):
    assert not path.exists()
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if kind == 'FP16':
        converter.target_spec.supported_types = [tf.float16]
    else:
        converter.representative_dataset = lambda: ([p[None].astype(np.float32)] for x in train for p in x)
        sixteen = kind == 'INT16x8'
        converter.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
                                               if sixteen else tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int16 if sixteen else tf.int8
        converter.inference_output_type = tf.int16 if sixteen else tf.int8
    path.write_bytes(converter.convert())
    obj = interpreter(path)
    expected = np.float32 if kind == 'FP16' else np.int16 if kind == 'INT16x8' else np.int8
    assert obj.get_input_details()[0]['dtype'] == expected
    assert obj.get_output_details()[0]['dtype'] == expected
    assert list(obj.get_input_details()[0]['shape']) == [1, 96, 64]
    assert list(obj.get_output_details()[0]['shape']) == [1, 522]
    audit = graph_stats(path)
    assert not set(audit['operator_counts']) & {'CUSTOM', 'DELEGATE'}
    if kind != 'FP16':
        assert not any(t['dtype'].startswith('FLOAT') for t in audit['tensors'])
    assert np.isfinite(invoke(obj, train[0][:1])).all()
    print(f'Exported {kind}: {path.name}, {path.stat().st_size} bytes', flush=True)


def objective(teacher, pred, mask):
    distill = tf.reduce_mean(tf.keras.backend.binary_crossentropy(teacher, pred))
    positive = -tf.math.log(tf.maximum(tf.reduce_mean(tf.reduce_max(pred * mask, axis=1)), 1e-7))
    return 10 * distill + .1 * positive


def fit(out, head, groups, xs):
    qat = tfmot.quantization.keras.quantize_model(head)
    bn = []
    for layer in qat.layers:
        if isinstance(getattr(layer, 'layer', None), tf.keras.layers.BatchNormalization):
            layer.trainable = False
            layer.layer.trainable = False
    for layer in qat.submodules:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            bn.extend(layer.weights)
    bn_ids = {id(w) for w in bn}
    weights = [w for w in qat.trainable_weights if id(w) not in bn_ids]
    assert len(bn) == 81 and len(weights) == 29
    before = [w.numpy().copy() for w in weights]
    bn_before = [w.numpy().copy() for w in bn]
    np.savez_compressed(out / 'initial-trainable-weights.npz', **{f'w{i}': a for i, a in enumerate(before)})
    teachers = {s: [head(x, training=False).numpy() for x in xs[s]] for s in xs}
    masks = {s: [np.eye(522, dtype=np.float32)[r['expected']].sum(0) for r in groups[s]] for s in xs}
    for x in xs['train']:
        qat(x, training=True)
    assert all(np.array_equal(a, w.numpy()) for a, w in zip(before, weights))
    export(qat, out / 'Extended-QAT-untrained-control.tflite', 'INT8', xs['train'])
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.)

    @tf.function(input_signature=[tf.TensorSpec([None, 96, 64], tf.float32),
                                 tf.TensorSpec([None, 522], tf.float32), tf.TensorSpec([522], tf.float32)])
    def step(x, target, mask):
        with tf.GradientTape() as tape:
            loss = objective(target, qat(x, training=True), mask)
        gradients = tape.gradient(loss, weights)
        for g in gradients:
            tf.debugging.assert_all_finite(g, 'Non-finite gradient')
        optimizer.apply_gradients(zip(gradients, weights))
        return loss

    def validation():
        return float(np.mean([float(objective(t, qat(x, training=False), m))
            for x, t, m in zip(xs['validation'], teachers['validation'], masks['validation'])]))

    history = [dict(epoch=0, optimizer_steps=0, validation_objective=validation())]
    best, selected = float('inf'), None
    rng = np.random.default_rng(SEED)
    for epoch in range(1, 4):
        order = rng.permutation(len(xs['train'])).tolist()
        values = [float(step(xs['train'][i], teachers['train'][i], masks['train'][i])) for i in order]
        val = validation()
        qat.save_weights(str(out / f'epoch-{epoch}.weights.h5'))
        if val < best:
            best, selected = val, epoch
        history.append(dict(epoch=epoch, optimizer_steps=int(optimizer.iterations),
            train_objective=float(np.mean(values)), validation_objective=val, source_order=order))
        write(out / 'training-history.json', history)
        print(f'Epoch {epoch}/3: train={np.mean(values):.7f}, validation={val:.7f}', flush=True)
    qat.load_weights(str(out / f'epoch-{selected}.weights.h5'))
    assert all(np.array_equal(a, w.numpy()) for a, w in zip(bn_before, bn))
    changes = []
    for i, (a, w) in enumerate(zip(before, weights)):
        b = w.numpy()
        changes.append(dict(index=i, name=w.name, shape=list(a.shape),
            before_sha256=hashlib.sha256(a.tobytes()).hexdigest(), after_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
            changed_elements=int(np.count_nonzero(a != b)), elements=a.size,
            max_abs_delta=float(np.max(np.abs(b - a))), l2_delta=float(np.linalg.norm(b - a))))
    assert sum(r['changed_elements'] for r in changes) > 0
    np.savez_compressed(out / 'selected-trainable-weights.npz', **{f'w{i}': w.numpy() for i, w in enumerate(weights)})
    export(qat, out / 'Extended-QAT-trained-INT8.tflite', 'INT8', xs['train'])
    # TF-MOT may replace layer.kernel with a symbolic fake-quant expression.
    # Read the optimizer-tracked variable instead of the wrapped layer attribute.
    drone_kernel = next(w.numpy() for w in weights if tuple(w.shape) == (1024, 522))
    drone_bias = next(w.numpy() for w in weights if tuple(w.shape) == (522,))
    original_dense = next(l for l in head.layers if isinstance(l, tf.keras.layers.Dense))
    write(out / 'training-result.json', dict(training_performed=True, total_optimizer_steps=int(optimizer.iterations),
        selected_epoch=selected, selected_optimizer_steps=selected * len(xs['train']),
        selected_checkpoint_sha256=sha256(out / f'epoch-{selected}.weights.h5'),
        bn_unchanged=True, bn_tensors=len(bn), trainable_tensors=len(weights), weight_changes=changes,
        drone_kernel_max_delta=float(np.max(np.abs(drone_kernel[:, 521] - original_dense.kernel.numpy()[:, 521]))),
        drone_bias_delta=float(drone_bias[521] - original_dense.bias.numpy()[521]),
        note='General QAT changes shared backbone and head, including Drone via uniform teacher loss; no targeted Drone training.'))
    return qat


def numerical(reference, scores):
    def summary(a, b):
        assert a.ndim == 2 and a.shape == b.shape and a.shape[1] in (521, 522)
        error = np.abs(a - b)
        ra = np.argsort(-a, axis=1, kind='stable')
        rb = np.argsort(-b, axis=1, kind='stable')
        overlap, active_error = [], []
        for i in range(len(a)):
            union = sorted(set(ra[i, :5]) | set(rb[i, :5]))
            overlap.append(len(set(ra[i, :5]) & set(rb[i, :5])) / 5)
            active_error.append(float(error[i, union].mean()))
        return dict(samples=len(a), all_classes_mae=float(error.mean()),
            all_classes_rmse=float(np.sqrt(np.mean(error ** 2))), max_abs_error=float(error.max()),
            p95_abs_error=float(np.percentile(error, 95)),
            top1_agreement=float(np.mean(ra[:, 0] == rb[:, 0])),
            top5_mean_overlap=float(np.mean(overlap)), top5_union_mae=float(np.mean(active_error)))
    return dict(all_522=summary(reference, scores), original_521=summary(reference[:, :521], scores[:, :521]),
        drone=dict(mae=float(np.mean(np.abs(reference[:, 521] - scores[:, 521]))),
                   max_abs=float(np.max(np.abs(reference[:, 521] - scores[:, 521])))))


def evaluate(out, paths, groups, head, qat):
    objects = {n: interpreter(p) for n, p in paths.items()}
    audits = {}
    for n, p in paths.items():
        obj = objects[n]
        assert list(obj.get_output_details()[0]['shape']) == [1, 522]
        audits[n] = graph_stats(p)
        audits[n]['io'] = {which: dict(shape=d['shape'].tolist(), dtype=np.dtype(d['dtype']).name,
            quantization=list(d['quantization'])) for which, d in (
                ('input', obj.get_input_details()[0]), ('output', obj.get_output_details()[0]))}
    write(out / 'graph-audit.json', audits)
    results = {}
    for split in ('validation', 'test', 'forgetting_guard', 'drone_diagnostic'):
        rows = groups[split]
        scores = {n: [] for n in list(paths) + ['Reconstructed_Keras', 'QAT_fake_quant']}
        windows = {n: [] for n in scores}
        window_meta = []
        for i, row in enumerate(rows):
            x = mel_windows(row)
            values = {n: np.array([invoke(obj, patch[None]) for patch in x]) for n, obj in objects.items()}
            values['Reconstructed_Keras'] = head(x, training=False).numpy()
            values['QAT_fake_quant'] = qat(x, training=False).numpy()
            for n, v in values.items():
                assert v.shape == (len(x), 522) and np.isfinite(v).all()
                assert np.min(v) >= 0 and np.max(v) <= 1
                scores[n].append(v.mean(0))
                windows[n].extend(v)
            window_meta.extend(dict(record=i, patch=j) for j in range(len(x)))
            if (i + 1) % 10 == 0:
                print(f'Evaluate {split}: {i + 1}/{len(rows)}', flush=True)
        scores = {n: np.asarray(v) for n, v in scores.items()}
        windows = {n: np.asarray(v) for n, v in windows.items()}
        np.savez_compressed(out / f'{split}-clip-scores.npz', **scores)
        np.savez_compressed(out / f'{split}-window-scores.npz', **windows)
        write(out / f'{split}-windows.json', window_meta)
        assert np.max(np.abs(windows['Reconstructed_Keras'] - windows['Extended_FP32'])) < 1e-4
        per_model = {}
        correctness = {}
        for n, values in scores.items():
            rank = np.argsort(-values, axis=1, kind='stable')
            entry = dict(numerical_clip=numerical(scores['Extended_FP32'], values),
                         numerical_window=numerical(windows['Extended_FP32'], windows[n]))
            if split == 'drone_diagnostic':
                truth = np.array([r['category'] == 'Drone' for r in rows])
                # Preserve both existing Drone thresholds, without selecting a new one.
                entry['drone_fixed_thresholds'] = {}
                for threshold in (.781, .768):
                    pred = values[:, 521] >= threshold
                    entry['drone_fixed_thresholds'][str(threshold)] = dict(tp=int(np.sum(pred & truth)),
                        fp=int(np.sum(pred & ~truth)), fn=int(np.sum(~pred & truth)), tn=int(np.sum(~pred & ~truth)))
            else:
                top1 = np.array([rank[i, 0] in r['expected'] for i, r in enumerate(rows)])
                top5 = np.array([bool(set(rank[i, :5]) & set(r['expected'])) for i, r in enumerate(rows)])
                entry.update(clips=len(rows), top1=int(top1.sum()), top5=int(top5.sum()),
                    top1_rate=float(top1.mean()), top5_rate=float(top5.mean()),
                    per_class={cat: dict(n=sum(r['category'] == cat for r in rows),
                        top1=sum(int(top1[i]) for i, r in enumerate(rows) if r['category'] == cat),
                        top5=sum(int(top5[i]) for i, r in enumerate(rows) if r['category'] == cat))
                        for cat in sorted({r['category'] for r in rows})})
                correctness[n] = top1
            per_model[n] = entry
        if correctness:
            ids = sorted({r['src_file'] for r in rows})
            source_ix = [[i for i, r in enumerate(rows) if r['src_file'] == source] for source in ids]
            draws = np.random.default_rng(SEED).integers(0, len(ids), size=(10000, len(ids)))
            for n in correctness:
                per_model[n]['paired_top1_delta'] = {}
                for ref in ('Extended_FP32', 'Extended_PTQ_INT8', 'QAT_untrained_control'):
                    delta = correctness[n].astype(float) - correctness[ref].astype(float)
                    sums = np.array([delta[ix].sum() for ix in source_ix])
                    counts = np.array([len(ix) for ix in source_ix])
                    boot = sums[draws].sum(1) / counts[draws].sum(1)
                    per_model[n]['paired_top1_delta'][ref] = dict(delta=float(delta.mean()),
                        ci95=np.percentile(boot, [2.5, 97.5]).tolist(), unit='source', repeats=10000, seed=SEED)
        results[split] = dict(models=per_model, clips=len(rows), windows=len(window_meta),
            known_label_indices=sorted({i for r in rows for i in r['expected']}))
        write(out / 'evaluation.json', results)
    # Benchmark sequentially after all conversions, training, and evaluation.
    warm = mel_windows(groups['test'][0])[:1]
    np.save(out / 'benchmark-input.npy', warm)
    benchmark = {}
    for n, obj in objects.items():
        for _ in range(10):
            invoke(obj, warm)
        samples = []
        for _ in range(100):
            start = time.perf_counter()
            invoke(obj, warm)
            samples.append((time.perf_counter() - start) * 1000)
        benchmark[n] = dict(median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), raw_ms=samples)
    write(out / 'benchmark.json', dict(models=benchmark, warmup=10, repeats=100, threads=2, delegates=False,
        includes='I/O quantization, copies, invoke, output dequantization; excludes frontend/allocation', host_only=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    assert args.run_name not in ('.', '..') and Path(args.run_name).name == args.run_name
    out = HERE / 'runs' / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    before = snapshot()
    write(out / 'integrity-before.json', before)
    try:
        tf.keras.utils.set_random_seed(SEED)
        tf.config.experimental.enable_op_determinism()
        groups = prepare(out)
        print('Frozen data plan: ' + str({s: len(v) for s, v in groups.items()}), flush=True)
        head = make_head()
        xs = {s: [mel_windows(r) for r in groups[s]] for s in ('train', 'validation')}
        # Check reconstruction before training on every training patch against the actual baseline.
        baseline = interpreter(EXT / 'yamnet_extended_fp32.tflite')
        errors = [float(np.max(np.abs(head(x, training=False).numpy() -
                  np.array([invoke(baseline, patch[None]) for patch in x])))) for x in xs['train']]
        assert max(errors) < 1e-4
        write(out / 'reconstruction.json', dict(max_abs=max(errors), patches=sum(map(len, xs['train'])),
            real_drone_column=True, original_521_weights_exact=True))
        export(head, out / 'Extended-FP16.tflite', 'FP16', xs['train'])
        export(head, out / 'Extended-INT16x8.tflite', 'INT16x8', xs['train'])
        qat = fit(out, head, groups, xs)
        # Attach original Extended test clips only after checkpoint selection.
        manifest = ROOT / 'research/yamnet_extended/datasets/datasets_manifest.csv'
        drone_rows = []
        for r in csv.DictReader(manifest.open(encoding='utf-8')):
            if r['split'] != 'test':
                continue
            path = manifest.parent / 'original' / r['original_filename']
            assert sha256(path) == r['checksum']
            drone_rows.append(dict(dataset='Extended-original-test', category=r['labels'],
                path=str(path), sha256=r['checksum'], src_file=r['recording_id'],
                expected=[521] if r['labels'] == 'Drone' else []))
        groups['drone_diagnostic'] = drone_rows
        write(out / 'drone-diagnostic-plan.json', dict(records=drone_rows, manifest_sha256=sha256(manifest),
            purpose='Post-selection preservation diagnostic; not independent Drone validation or selection'))
        paths = dict(Extended_FP32=EXT / 'yamnet_extended_fp32.tflite',
            Extended_PTQ_INT8=EXT / 'yamnet_extended_int8.tflite', Extended_FP16=out / 'Extended-FP16.tflite',
            Extended_INT16x8=out / 'Extended-INT16x8.tflite',
            QAT_untrained_control=out / 'Extended-QAT-untrained-control.tflite',
            Extended_QAT_INT8=out / 'Extended-QAT-trained-INT8.tflite')
        write(out / 'model-paths.json', {n: str(p) for n, p in paths.items()})
        evaluate(out, paths, groups, head, qat)
        write(out / 'completion.json', dict(completed=True, hardware_validated=False,
            script_sha256=sha256(Path(__file__))))
    except Exception:
        write(out / 'failure.json', dict(traceback=traceback.format_exc()))
        raise
    finally:
        after = snapshot()
        changes = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        write(out / 'integrity-result.json', dict(unchanged=not changes, files=len(before), changed_paths=changes))
        assert not changes, changes


if __name__ == '__main__':
    main()
