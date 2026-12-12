"""Freeze existing models and household tensors; never convert or train models."""
from pathlib import Path
import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import hashlib
import json
import shutil
import platform
from collections import Counter
import numpy as np
import soundfile as sf
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as s
from src.dsp import resample
from src.models.yamnet import patches, quantize
from vendor.yamnet import features, params

PRIOR = ROOT / 'research/quantization_formats_20261212/runs/household-fold5-01'
MODELS = {
    'Original_FP32': PRIOR / 'FP32_TFLite.tflite',
    'FP16': PRIOR / 'FP16.tflite',
    'Improved_PTQ_INT8': ROOT / 'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite',
    'INT16x8': PRIOR / 'INT16x8.tflite',
    'QAT_trained_INT8': ROOT / 'research/qat_household_20261212/runs/pilot-03/QAT-trained-INT8.tflite',
}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def protected():
    paths = list(MODELS.values()) + [ROOT / 'assets.lock.json', ROOT / 'main.py']
    paths += list((ROOT / 'src').rglob('*.py')) + list((ROOT / 'vendor/yamnet').glob('*.py'))
    paths += list((ROOT / 'models').rglob('*.tflite')) + list((ROOT / 'models').glob('*.h5'))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}

def graph(path):
    m = s.Model.GetRootAsModel(path.read_bytes(), 0)
    names = {v:k for k,v in vars(s.BuiltinOperator).items() if isinstance(v,int)}
    types = {v:k for k,v in vars(s.TensorType).items() if isinstance(v,int)}
    signatures, counts = [], Counter()
    for gi in range(m.SubgraphsLength()):
        g = m.Subgraphs(gi)
        for i in range(g.OperatorsLength()):
            op = g.Operators(i)
            code = m.OperatorCodes(op.OpcodeIndex())
            name = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
            counts[name] += 1
            signature = dict(subgraph=gi, name=name, version=code.Version(),
                inputs=[types[g.Tensors(int(t)).Type()] if t >= 0 else 'OPTIONAL' for t in op.InputsAsNumpy()],
                outputs=[types[g.Tensors(int(t)).Type()] for t in op.OutputsAsNumpy()])
            if signature not in signatures:
                signatures.append(signature)
    return dict(subgraphs=m.SubgraphsLength(), counts=dict(counts), signatures=signatures)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE / 'prepared')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    before = protected()
    write(args.out / 'integrity-before.json', before)
    plan = json.loads((PRIOR / 'plan.json').read_text(encoding='utf-8'))
    selected = []
    official, native = [], []
    for category in ('door_wood_knock', 'keyboard_typing', 'vacuum_cleaner', 'pouring_water', 'coughing'):
        row = next(r for r in plan['test'] if r['category'] == category)
        audio = PRIOR / 'audio' / row['filename']
        assert digest(audio) == row['sha256']
        x, rate = sf.read(audio, dtype='float32')
        # Use the existing live window and existing per-model frontend implementations.
        wave = resample(x, rate, 48000)[:46800]
        p = params.Params()
        _, mel = features.waveform_to_log_mel_spectrogram_patches(
            features.pad_waveform(resample(wave, 48000, 16000), p), p)
        official.append(mel.numpy()[0])
        native.append(patches(wave, 48000)[0][0])
        selected.append(dict(category=category, source=row, start_seconds=0,
                             window_samples_48khz=len(wave), patch_index=0))
    np.savez(args.out / 'frontend-tensors.npz', official=np.array(official), native=np.array(native))
    manifest = dict(python=platform.python_version(), tensorflow=tf.__version__, numpy=np.__version__,
                    samples=selected, models={}, hardware_measured=False,
                    tensor_archive_sha256=digest(args.out / 'frontend-tensors.npz'))
    for name, source in MODELS.items():
        out = args.out / name
        out.mkdir()
        shutil.copyfile(source, out / 'model.tflite')
        obj = tf.lite.Interpreter(model_path=str(source), num_threads=1,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        obj.allocate_tensors()
        inp, output = obj.get_input_details()[0], obj.get_output_details()[0]
        assert list(inp['shape']) == [1,96,64] and list(output['shape']) == [1,521]
        batch = native if name == 'Improved_PTQ_INT8' else official
        inputs, outputs = [], []
        for mel in batch:
            value = mel[None].astype(inp['dtype']) if inp['dtype'] == np.float32 else quantize(mel[None], inp)
            obj.set_tensor(inp['index'], value)
            obj.invoke()
            inputs.append(value)
            outputs.append(obj.get_tensor(output['index']))
        np.array(inputs).tofile(out / 'inputs.bin')
        np.save(out / 'desktop-outputs.npy', np.array(outputs))
        def detail(d):
            return dict(shape=d['shape'].tolist(), dtype=np.dtype(d['dtype']).name,
                        scale=float(d['quantization'][0]), zero=int(d['quantization'][1]))
        record = dict(source=str(source.relative_to(ROOT)), sha256=digest(source),
            model_bytes=source.stat().st_size, graph=graph(source), input=detail(inp), output=detail(output),
            frontend='native_existing' if name == 'Improved_PTQ_INT8' else 'official_existing',
            inputs_sha256=digest(out / 'inputs.bin'), desktop_outputs_sha256=digest(out / 'desktop-outputs.npy'),
            desktop_allocate='pass', desktop_invoke='pass', device_allocate='not_measured', device_invoke='not_measured')
        manifest['models'][name] = record
        header = ('#pragma once\n' + f'#define BENCH_NAME "{name}"\n#define BENCH_MODEL_SHA "{record["sha256"]}"\n'
                  + f'#define BENCH_INPUT_SHA "{record["inputs_sha256"]}"\n#define BENCH_SAMPLES {len(inputs)}\n'
                  + f'#define BENCH_INPUT_BYTES {inputs[0].nbytes}\n#define BENCH_OUTPUT_BYTES {outputs[0].nbytes}\n')
        (out / 'bench_data.h').write_text(header, encoding='ascii')
        print(name, record['model_bytes'], record['graph']['counts'], flush=True)
    write(args.out / 'manifest.json', manifest)
    after = protected()
    assert before == after, 'Protected artifact changed'
    write(args.out / 'integrity-after.json', after)

if __name__ == '__main__':
    main()
