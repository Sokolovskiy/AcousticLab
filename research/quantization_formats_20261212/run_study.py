"""Isolated YAMNet format study; never writes to production or prior experiments."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / 'deps'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import numpy as np
import soundfile as sf
import tensorflow as tf
from src.dsp import resample
from src.models.yamnet import patches, quantize, dequantize
from src.models.manager import sha256
from vendor.yamnet import yamnet, params, features

REV = '33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
BASE = f'https://raw.githubusercontent.com/karolpiczak/ESC-50/{REV}'
# These mappings are frozen before any inference and allow specific synonymous labels.
MAPPING = {
    'dog': [69, 70], 'cat': [76, 77], 'brushing_teeth': [369, 370],
    'toilet_flush': [368], 'vacuum_cleaner': [371],
    'pouring_water': [443, 444], 'water_drops': [442],
    'breathing': [36], 'coughing': [42],
    'sneezing': [44], 'laughing': [13], 'crying_baby': [20],
    'footsteps': [48], 'door_wood_knock': [353], 'door_wood_creaks': [355],
    'keyboard_typing': [378, 380],
    'clock_alarm': [389], 'clock_tick': [400, 401, 402], 'glass_breaking': [437],
    'clapping': [58],
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AcousticLab-research'}), timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def protected():
    paths = []
    for folder in ('models', 'src', 'vendor', 'profiles', 'reports', 'research/yamnet_extended', 'research/drone_only_v3'):
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix not in ('.pyc',) and '__pycache__' not in p.parts)
    paths += [ROOT / 'assets.lock.json', ROOT / 'main.py']
    settings = Path(os.environ['LOCALAPPDATA']) / 'AcousticModelLab/settings.json'
    if settings.exists():
        paths.append(settings)
    return {str(p): sha256(p) for p in paths}


def official(x, rate):
    wave = resample(x, rate, 16000)
    p = params.Params()
    _, mel = features.waveform_to_log_mel_spectrogram_patches(features.pad_waveform(wave, p), p)
    return mel.numpy()


def interpreter(path):
    obj = tf.lite.Interpreter(model_path=str(path), num_threads=2,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    obj.allocate_tensors()
    return obj


def invoke(obj, mel):
    inp, out = obj.get_input_details()[0], obj.get_output_details()[0]
    rows = []
    for patch in mel:
        values = patch[None].astype(np.float32)
        if np.issubdtype(inp['dtype'], np.integer):
            values = quantize(values, inp)
        obj.set_tensor(inp['index'], values)
        obj.invoke()
        y = obj.get_tensor(out['index'])[0]
        if np.issubdtype(out['dtype'], np.integer):
            y = dequantize(y, out)
        rows.append(y)
    return np.mean(rows, axis=0)


def graph_stats(path):
    from tensorflow.lite.python import schema_py_generated as s
    model = s.Model.GetRootAsModel(path.read_bytes(), 0)
    g = model.Subgraphs(0)
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if isinstance(v, int)}
    types = {v: k for k, v in vars(s.TensorType).items() if isinstance(v, int)}
    item_sizes = {'FLOAT32': 4, 'FLOAT16': 2, 'INT8': 1, 'INT16': 2, 'INT32': 4, 'INT64': 8}
    tensors = []
    for j in range(g.TensorsLength()):
        t = g.Tensors(j)
        shape = t.ShapeAsNumpy().tolist()
        tensors.append(dict(index=j, name=t.Name().decode(), shape=shape, dtype=types[t.Type()],
            bytes=int(np.prod(shape)) * item_sizes.get(types[t.Type()], 0),
            constant_bytes=model.Buffers(t.Buffer()).DataLength()))
    ops = []
    macs = 0
    for j in range(g.OperatorsLength()):
        op = g.Operators(j)
        code = model.OperatorCodes(op.OpcodeIndex())
        inputs = [tensors[int(i)] for i in op.InputsAsNumpy() if i >= 0]
        outputs = [tensors[int(i)] for i in op.OutputsAsNumpy() if i >= 0]
        name = names[code.BuiltinCode()]
        ops.append(dict(name=name, version=code.Version(), inputs=[x['dtype'] for x in inputs], outputs=[x['dtype'] for x in outputs]))
        if name in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED'):
            weight_shape = inputs[1]['shape']
            kernel = np.prod(weight_shape[1:]) if name != 'DEPTHWISE_CONV_2D' else np.prod(weight_shape[1:3])
            macs += int(np.prod(outputs[0]['shape']) * kernel)
    unique = {json.dumps(x, sort_keys=True): x for x in ops}
    return dict(bytes=path.stat().st_size, sha256=sha256(path),
        operator_counts=dict(Counter(x['name'] for x in ops)), operator_signatures=list(unique.values()),
        tensor_type_counts=dict(Counter(x['dtype'] for x in tensors)),
        constant_bytes=sum(x['constant_bytes'] for x in tensors),
        largest_nonconstant_tensor_bytes=max(x['bytes'] for x in tensors if not x['constant_bytes']),
        sum_nonconstant_tensor_bytes=sum(x['bytes'] for x in tensors if not x['constant_bytes']),
        conv_dense_macs_per_patch=macs, tensors=tensors,
        memory_note='Static tensor accounting, not measured peak RAM or TFLM arena. Excludes scratch, allocator, frontend and firmware.')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    out = HERE / 'runs' / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    before = protected()
    write(out / 'integrity-before.json', before)
    print(f'Protected {len(before)} files', flush=True)
    try:
        study(out)
    finally:
        after = protected()
        write(out / 'integrity-after.json', after)
        changes = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        write(out / 'integrity-result.json', dict(unchanged=not changes, changed_paths=changes, files=len(before)))
        assert not changes, changes


def study(out):
    labels = list(csv.DictReader((ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8')))
    write(out / 'label-mapping.json', {k: [labels[i] for i in v] for k, v in MAPPING.items()})
    metadata = (ROOT / 'models/validation/holdout-fold4/esc50.csv').read_bytes()
    tree = json.loads((ROOT / 'models/validation/holdout-fold4/source-tree.json').read_text())
    blobs = {e['path']: e['sha'] for e in tree['tree'] if e['type'] == 'blob'}
    assert hashlib.sha1(f'blob {len(metadata)}\0'.encode() + metadata).hexdigest() == blobs['meta/esc50.csv']
    all_rows = list(csv.DictReader(io.StringIO(metadata.decode())))
    test = []
    for cat in sorted(MAPPING):
        choices = sorted((r for r in all_rows if r['category'] == cat and r['fold'] == '5'), key=lambda r: r['filename'])
        distinct = []
        for r in choices:
            if r['src_file'] not in {x['src_file'] for x in distinct}:
                distinct.append(r)
            if len(distinct) == 2:
                break
        assert len(distinct) == 2
        test.extend(distinct)
    audio = out / 'audio'
    audio.mkdir()
    def download(r):
        data = fetch(f"{BASE}/audio/{r['filename']}")
        assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == blobs[f"audio/{r['filename']}"]
        p = audio / r['filename']
        p.write_bytes(data)
        return dict(r, path=str(p), sha256=sha256(p), url=f"{BASE}/audio/{r['filename']}")
    print(f'Downloading {len(test)} household clips', flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        test = list(pool.map(download, test))
    calibration = json.loads((ROOT / 'models/validation/calibration-fold2/subset-manifest.json').read_text())['recordings']
    assert not ({r['src_file'] for r in calibration} & {r['src_file'] for r in test})
    settings_path = Path(os.environ['LOCALAPPDATA']) / 'AcousticModelLab/settings.json'
    settings = json.loads(settings_path.read_text())
    threshold = settings['yamnet_live_threshold']
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), esc50_revision=REV,
        test=test, calibration=calibration, class_mapping=MAPPING,
        selection='First two distinct source IDs per chosen category in fold 5; sorted filenames; fixed before inference',
        calibration_policy='Existing ESC-50 fold2, all patches, no test audio, labels unused',
        threshold=threshold, settings_snapshot=settings, windows_seconds=.975, hop_seconds=.5,
        sample_rate=48000, numerical_reference='Original Google FP32, not ground truth',
        truth='ESC-50 clip labels with prespecified YAMNet mapping; no temporal annotations',
        software=dict(python=sys.version, tensorflow=tf.__version__, platform=platform.platform(), processor=platform.processor()),
        delegates=False, tflite_threads=2, script_sha256=sha256(Path(__file__)),
        promotion=False, qat_training=False)
    write(out / 'plan.json', plan)
    print('Loading original FP32 checkpoint', flush=True)
    p = params.Params()
    ref = yamnet.yamnet_frames_model(p)
    ref.load_weights(str(ROOT / 'models/yamnet-reference.h5'))
    inp = tf.keras.Input(batch_size=1, shape=(96,64))
    y, _ = yamnet.yamnet(inp, p)
    head = tf.keras.Model(inp, y)
    head.set_weights(ref.get_weights())
    for a, b in zip(head.get_weights(), ref.get_weights()):
        np.testing.assert_array_equal(a,b)
    cal = []
    for r in calibration:
        assert sha256(r['path']) == r['sha256']
        x, rate = sf.read(r['path'], dtype='float32', always_2d=True)
        cal.extend(official(x, rate))
    print(f'Calibration: {len(cal)} patches', flush=True)
    def representative():
        for patch in cal:
            yield [patch[None].astype(np.float32)]
    models = {'Improved_INT8': ROOT / 'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite'}
    failures = {}
    for name in ('FP32_TFLite', 'FP16', 'INT16x8'):
        try:
            conv = tf.lite.TFLiteConverter.from_keras_model(head)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            if name == 'FP16':
                conv.optimizations = [tf.lite.Optimize.DEFAULT]
                conv.target_spec.supported_types = [tf.float16]
            elif name == 'INT16x8':
                conv.optimizations = [tf.lite.Optimize.DEFAULT]
                conv.representative_dataset = representative
                conv.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
                conv.inference_input_type = tf.int16
                conv.inference_output_type = tf.int16
            path = out / f'{name}.tflite'
            path.write_bytes(conv.convert())
            interpreter(path)
            models[name] = path
            print(f'{name}: conversion and allocation passed', flush=True)
        except Exception:
            failures[name] = traceback.format_exc()
            print(f'{name} failed: {failures[name]}', flush=True)
    qat = {}
    try:
        import tensorflow_model_optimization as tfmot
        qat['tfmot'] = tfmot.__version__
        qat_model = tfmot.quantization.keras.quantize_model(head)
        qat['wrapping'] = 'passed'
        qat['parameters'] = qat_model.count_params()
        qat['finite_forward'] = bool(np.isfinite(qat_model(cal[0][None], training=False).numpy()).all())
        qat['note'] = 'Feasibility only; no training, no accuracy claims, no QAT model promotion.'
    except Exception:
        qat['error'] = traceback.format_exc()
    write(out / 'qat-feasibility.json', qat)
    write(out / 'conversion-failures.json', failures)
    objects = {n: interpreter(path) for n,path in models.items()}
    audits = {n: graph_stats(path) for n,path in models.items()}
    write(out / 'graph-audit.json', audits)
    raw = {n: [] for n in ['Original_FP32'] + list(models)}
    controlled = {n: [] for n in models}
    window_rows = {n: [] for n in raw}
    timings = {n: [] for n in raw}
    front_errors = []
    window_metadata = []
    warm = cal[0][None]
    head(warm, training=False)
    for obj in objects.values():
        invoke(obj, warm)
    for j,r in enumerate(test):
        x,rate = sf.read(r['path'], dtype='float32', always_2d=True)
        x48 = resample(x, rate, 48000)
        clip = {n: [] for n in raw}
        clip_controlled = {n: [] for n in controlled}
        for start in range(0, len(x48)-46800+1, 24000):
            w = x48[start:start+46800]
            t = time.perf_counter()
            mel = official(w,48000)
            fp = head(mel, training=False).numpy().mean(0)
            timings['Original_FP32'].append((time.perf_counter()-t)*1000)
            native,_ = patches(w,48000)
            front_errors.append(float(np.max(np.abs(native-mel))))
            clip['Original_FP32'].append(fp)
            for name,obj in objects.items():
                t = time.perf_counter()
                used = patches(w,48000)[0] if name == 'Improved_INT8' else official(w,48000)
                result = invoke(obj,used)
                timings[name].append((time.perf_counter()-t)*1000)
                clip[name].append(result)
                clip_controlled[name].append(invoke(obj,mel))
            window_metadata.append(dict(filename=r['filename'], category=r['category'], start=start/48000))
        for name in raw:
            window_rows[name].extend(clip[name])
            raw[name].append(np.mean(clip[name],axis=0))
        for name in controlled:
            controlled[name].extend(clip_controlled[name])
        print(f"Inference {j+1}/{len(test)} {r['category']}",flush=True)
    np.savez_compressed(out/'clip-scores.npz', **raw)
    np.savez_compressed(out/'window-scores.npz', **window_rows)
    np.savez_compressed(out/'controlled-window-scores.npz', **controlled)
    write(out/'windows.json',window_metadata)
    from scripts.validate_yamnet_real_audio import summarize
    results = {}
    expected = [MAPPING[r['category']] for r in test]
    for name in raw:
        scores = np.asarray(raw[name])
        ranks = np.argsort(-scores, axis=1, kind='stable')
        top1 = [int(ranks[i,0]) in ix for i,ix in enumerate(expected)]
        top5 = [bool(set(ranks[i,:5]) & set(ix)) for i,ix in enumerate(expected)]
        # Clip labels are weak: report target hit rate, not full multilabel precision/F1.
        hits = [bool((scores[i,ix] >= threshold).any()) for i,ix in enumerate(expected)]
        benchmark = []
        for k in range(65):
            t = time.perf_counter()
            if name == 'Original_FP32':
                head(warm,training=False).numpy()
            else:
                invoke(objects[name],warm)
            if k >= 5:
                benchmark.append((time.perf_counter()-t)*1000)
        per_class = {}
        for cat in sorted(MAPPING):
            ix = [i for i,r in enumerate(test) if r['category']==cat]
            per_class[cat] = dict(n=len(ix), top1=sum(top1[i] for i in ix), top5=sum(top5[i] for i in ix), threshold_hits=sum(hits[i] for i in ix))
        results[name] = dict(clips=len(test), windows=len(window_metadata),
            top1_correct=sum(top1), top5_correct=sum(top5), target_threshold_hits=sum(hits),
            per_class=per_class, numerical_clip=summarize(raw['Original_FP32'],scores),
            numerical_window=summarize(window_rows['Original_FP32'],window_rows[name]),
            inference_ms=dict(median=float(np.median(benchmark)),p95=float(np.percentile(benchmark,95)),repeats=len(benchmark)),
            frontend_plus_inference_ms=dict(median=float(np.median(timings[name])), p95=float(np.percentile(timings[name],95))),
            controlled_numerical_window=summarize(window_rows['Original_FP32'],controlled[name]) if name in controlled else None)
    write(out/'results.json', dict(models=results, frontend_max_abs=max(front_errors), parameters=head.count_params(), calibration_patches=len(cal)))
    rows = []
    for i,r in enumerate(test):
        for name,values in raw.items():
            rank = np.argsort(-np.asarray(values[i]),kind='stable')[:5]
            rows.append(dict(filename=r['filename'],category=r['category'],model=name,
                top1=labels[int(rank[0])]['display_name'], top5=' | '.join(labels[int(k)]['display_name'] for k in rank),
                expected_score=max(float(values[i][k]) for k in MAPPING[r['category']])))
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Study completed',flush=True)


if __name__ == '__main__':
    main()
