"""Freeze diagnostic inputs and desktop intermediate references without changing models."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fnv(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value

def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'research/esp32s3_stage1_20261214/prepared-05/Extended_INT16x8'
    shutil.copyfile(source / 'model.tflite', out / 'model.tflite')
    raw = np.fromfile(source / 'inputs.bin', dtype='<i2').reshape(6, 1, 96, 64)
    rng = np.random.default_rng(20261214)
    synthetic = [np.zeros((1, 96, 64), np.int16), np.linspace(-16000, 16000, 6144).astype(np.int16).reshape(1,96,64), rng.integers(-16000,16001,(1,96,64),dtype=np.int16)]
    values = np.concatenate([raw, np.array(synthetic)])
    values.tofile(out / 'inputs.bin')
    options = dict(num_threads=1, experimental_preserve_all_tensors=True, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    runtime = tf.lite.Interpreter(model_path=str(out/'model.tflite'), **options)
    runtime.allocate_tensors()
    nodes = runtime._get_ops_details()
    details = {d['index']:d for d in runtime.get_tensor_details()}
    names = ['door_wood_knock','keyboard_typing','vacuum_cleaner','pouring_water','coughing','water_drops','synthetic_zero','synthetic_ramp','synthetic_random']
    references = []
    for sample, value in enumerate(values):
        repeats = []
        for repeat in range(2):
            runtime.set_tensor(runtime.get_input_details()[0]['index'], value)
            runtime.invoke()
            record = []
            for node in nodes:
                idx = int(node['outputs'][0])
                tensor = runtime.get_tensor(idx)
                record.append(dict(node=int(node['index']), op=node['op_name'], tensor=idx, shape=list(tensor.shape), dtype=str(tensor.dtype), hash=fnv(tensor.tobytes()), head=np.frombuffer(tensor.tobytes()[:16], dtype='<i2').tolist()))
                if repeat == 0:
                    np.save(out/f's{sample}-n{int(node["index"])}.npy', tensor)
            repeats.append(record)
        assert repeats[0] == repeats[1]
        references.append(dict(sample=sample, name=names[sample], nodes=repeats[0]))
    model_hash = digest(out/'model.tflite')
    assert model_hash == '07e9925e43217215a64ef629431ad0e87b5ae86a834b4d2251b77b8ffc442c80'
    header = f'''#pragma once
#define BENCH_MODEL_SHA "{model_hash}"
#define BENCH_INPUT_SHA "{digest(out/'inputs.bin')}"
#define BENCH_SAMPLES {len(values)}
#define BENCH_ITERATIONS 2
#define BENCH_INPUT_BYTES 12288
#define BENCH_OUTPUT_BYTES 1044
#define BENCH_ARENA_BYTES 6291456
#define BENCH_SNAPSHOT_NODE -1
'''
    (out/'bench_data.h').write_text(header, encoding='ascii')
    result = dict(model_sha256=model_hash, inputs_sha256=digest(out/'inputs.bin'), desktop_repeats=2, samples=references, tensorflow=tf.__version__, numpy=np.__version__, python=sys.version, source_inputs_sha256=digest(source/'inputs.bin'))
    (out/'reference.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
