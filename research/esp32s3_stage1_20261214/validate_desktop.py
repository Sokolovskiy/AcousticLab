"""Independently replay frozen device input bytes through desktop TFLite."""
import argparse
from prepare import HERE, ROOT, prior, np, tf

parser = argparse.ArgumentParser()
parser.add_argument('--prepared', type=prior.Path, default=HERE / 'prepared-05')
parser.add_argument('--out', type=prior.Path, default=HERE / 'desktop-revalidation.json')
parser.add_argument('--resolver', choices=('builtin', 'reference'), default='builtin')
args = parser.parse_args()
manifest = prior.json.loads((args.prepared / 'manifest.json').read_text(encoding='utf-8'))
model = manifest['models']['Extended_INT16x8']
folder = args.prepared / 'Extended_INT16x8'
for name, expected in [('model.tflite', model['sha256']), ('inputs.bin', model['inputs_sha256']),
                       ('desktop-outputs.npy', model['desktop_outputs_sha256'])]:
    assert prior.digest(folder / name) == expected
assert prior.digest(ROOT / model['source']) == model['sha256']
resolver = (tf.lite.experimental.OpResolverType.BUILTIN_REF if args.resolver == 'reference'
            else tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
runtime = tf.lite.Interpreter(model_path=str(folder / 'model.tflite'), num_threads=1,
    experimental_op_resolver_type=resolver)
runtime.allocate_tensors()
input_detail, output_detail = runtime.get_input_details()[0], runtime.get_output_details()[0]
inputs = np.fromfile(folder / 'inputs.bin', dtype='<i2').reshape(len(manifest['samples']), 1, 96, 64)
reference = np.load(folder / 'desktop-outputs.npy')
assert reference.shape == (len(inputs), 1, 522)
checks = []
for index, value in enumerate(inputs):
    runtime.set_tensor(input_detail['index'], value)
    for iteration in range(1 + manifest['iterations']):
        runtime.invoke()
        actual = runtime.get_tensor(output_detail['index'])
        assert np.array_equal(actual, reference[index])
        checks.append(dict(sample=index, iteration=iteration, bit_exact_to_frozen_reference=True))
result = dict(status='PASS', tensorflow=tf.__version__, num_threads=1, default_delegates=False, resolver=args.resolver,
              model_sha256=model['sha256'], inputs_sha256=model['inputs_sha256'], invocations=checks,
              hardware_claim=False)
with args.out.open('x', encoding='utf-8') as stream:
    prior.json.dump(result, stream, indent=2)
print('PASS:', len(checks), 'desktop replays match the frozen reference exactly')
