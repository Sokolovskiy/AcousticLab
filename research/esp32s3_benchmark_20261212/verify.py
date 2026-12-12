"""Independently verify frozen input bytes, outputs and protected artifacts."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import tensorflow as tf
from prepare import protected

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepared', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads((args.prepared/'manifest.json').read_text(encoding='utf-8'))
    before = json.loads((args.prepared/'integrity-before.json').read_text(encoding='utf-8'))
    assert protected() == before
    archive = args.prepared/'frontend-tensors.npz'
    assert sha(archive) == manifest['tensor_archive_sha256']
    features = np.load(archive)
    checks = {}
    for name,spec in manifest['models'].items():
        folder = args.prepared/name
        assert sha(folder/'model.tflite') == spec['sha256']
        assert sha(folder/'inputs.bin') == spec['inputs_sha256']
        assert sha(folder/'desktop-outputs.npy') == spec['desktop_outputs_sha256']
        detail = spec['input']
        shape = [len(manifest['samples'])] + detail['shape']
        inputs = np.fromfile(folder/'inputs.bin', dtype=detail['dtype']).reshape(shape)
        frontend = features['native' if spec['frontend']=='native_existing' else 'official'][:,None]
        if np.issubdtype(inputs.dtype, np.integer):
            limits = np.iinfo(inputs.dtype)
            expected = np.clip(np.rint(frontend/detail['scale']+detail['zero']), limits.min, limits.max).astype(inputs.dtype)
        else:
            expected = frontend.astype(inputs.dtype)
        assert np.array_equal(inputs, expected)
        obj = tf.lite.Interpreter(model_path=str(folder/'model.tflite'), num_threads=1,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        obj.allocate_tensors()
        output = []
        for value in inputs:
            obj.set_tensor(obj.get_input_details()[0]['index'], value)
            obj.invoke()
            output.append(obj.get_tensor(obj.get_output_details()[0]['index']))
        assert np.array_equal(np.array(output), np.load(folder/'desktop-outputs.npy'))
        checks[name] = dict(model_hash=True, input_hash=True, output_hash=True,
                            input_matches_frontend=True, desktop_repeat_bit_exact=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(dict(protected_unchanged=True, models=checks), f, indent=2)
    print('PASS: five frozen models, inputs, repeated desktop outputs and protected artifacts')

if __name__ == '__main__':
    main()
