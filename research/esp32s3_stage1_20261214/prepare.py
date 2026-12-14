"""Prepare immutable Extended INT16x8 payloads using the existing desktop frontend."""
from pathlib import Path
import csv
import importlib.util
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / 'research/esp32s3_benchmark_20261212'
spec = importlib.util.spec_from_file_location('prior_prepare', PRIOR / 'prepare.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
np, tf = prior.np, prior.tf


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'prepared'
    out.mkdir(parents=True, exist_ok=False)
    registry = json.loads((ROOT / 'models/registry.json').read_text(encoding='utf-8'))
    entries = {row['model_id']: row for row in registry['models']}
    entry = entries['extended_int16x8']
    source = ROOT / entry['model_path']
    assert prior.digest(source) == entry['sha256']
    assert prior.digest(ROOT / entry['manifest_path']) == entry['manifest_sha256']
    artifact = json.loads((ROOT / entry['manifest_path']).read_text(encoding='utf-8'))
    class_map = ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv'
    assert prior.digest(class_map) == artifact['class_map_sha256']
    classes = list(csv.DictReader(class_map.open(encoding='utf-8-sig')))
    assert len(classes) == 522
    plan = json.loads((prior.PRIOR / 'plan.json').read_text(encoding='utf-8'))
    samples, patches = [], []
    for category in ('door_wood_knock', 'keyboard_typing', 'vacuum_cleaner', 'pouring_water', 'coughing', 'water_drops'):
        row = next(row for row in plan['test'] if row['category'] == category)
        audio = prior.PRIOR / 'audio' / row['filename']
        assert prior.digest(audio) == row['sha256']
        wave, rate = prior.sf.read(audio, dtype='float32')
        wave = prior.resample(wave, rate, 48000)[:46800]
        patches.append(prior.patches(wave, 48000)[0][0])
        samples.append(dict(category=category, source=row, path=str(audio.relative_to(ROOT)),
                            window_seconds=0.975, patch_index=0))
    name = 'Extended_INT16x8'
    payload = out / name
    payload.mkdir()
    shutil.copyfile(source, payload / 'model.tflite')
    shutil.copyfile(class_map, out / class_map.name)
    options = dict(num_threads=1, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    runtime = tf.lite.Interpreter(model_path=str(source), **options)
    runtime.allocate_tensors()
    inp, output = runtime.get_input_details()[0], runtime.get_output_details()[0]
    assert inp['shape'].tolist() == [1, 96, 64] and inp['dtype'] == np.int16
    assert output['shape'].tolist() == [1, 522] and output['dtype'] == np.int16
    inputs, outputs = [], []
    for patch in patches:
        value = prior.quantize(patch[None], inp)
        runtime.set_tensor(inp['index'], value)
        runtime.invoke()
        inputs.append(value)
        outputs.append(runtime.get_tensor(output['index']))
    np.array(inputs).tofile(payload / 'inputs.bin')
    np.save(payload / 'desktop-outputs.npy', outputs)
    def detail(tensor):
        return dict(shape=tensor['shape'].tolist(), dtype=np.dtype(tensor['dtype']).name,
                    scale=float(tensor['quantization'][0]), zero=int(tensor['quantization'][1]))
    record = dict(source=entry['model_path'], version=entry['version'], sha256=prior.digest(source),
                  model_bytes=source.stat().st_size, graph=prior.graph(source), input=detail(inp), output=detail(output),
                  inputs_sha256=prior.digest(payload / 'inputs.bin'),
                  desktop_outputs_sha256=prior.digest(payload / 'desktop-outputs.npy'))
    assert record['graph']['counts'].keys() <= {'SHAPE', 'STRIDED_SLICE', 'PACK', 'RESHAPE', 'CONV_2D', 'DEPTHWISE_CONV_2D', 'MEAN', 'FULLY_CONNECTED', 'LOGISTIC'}
    header = f'#pragma once\n#define BENCH_NAME "{name}"\n#define BENCH_MODEL_SHA "{record["sha256"]}"\n'
    header += f'#define BENCH_INPUT_SHA "{record["inputs_sha256"]}"\n#define BENCH_SAMPLES {len(samples)}\n#define BENCH_ITERATIONS 3\n'
    header += f'#define BENCH_INPUT_BYTES {inputs[0].nbytes}\n#define BENCH_OUTPUT_BYTES {outputs[0].nbytes}\n'
    for label in ('input', 'output'):
        header += f'#define BENCH_{label.upper()}_SCALE {record[label]["scale"]:.17g}f\n'
        header += f'#define BENCH_{label.upper()}_ZERO {record[label]["zero"]}\n'
    (payload / 'bench_data.h').write_text(header, encoding='ascii')
    fp_entry = entries['extended_fp32']
    fp_source = ROOT / fp_entry['model_path']
    assert prior.digest(fp_source) == fp_entry['sha256']
    fp = tf.lite.Interpreter(model_path=str(fp_source), **options)
    fp.allocate_tensors()
    fp_input, fp_output = fp.get_input_details()[0], fp.get_output_details()[0]
    reference = []
    for patch in patches:
        fp.set_tensor(fp_input['index'], patch[None].astype(np.float32))
        fp.invoke()
        reference.append(fp.get_tensor(fp_output['index']))
    expected = np.array(reference)
    actual = (np.array(outputs).astype(np.float64) - record['output']['zero']) * record['output']['scale']
    comparison = dict(max_abs=float(np.abs(actual-expected).max()), mean_abs=float(np.abs(actual-expected).mean()),
                      top1_agreement=float(np.mean(actual.argmax(-1) == expected.argmax(-1))),
                      fp32_source=fp_entry['model_path'], fp32_sha256=fp_entry['sha256'],
                      interpretation='Desktop format comparison only; no label accuracy or device claim')
    for sample, scores in zip(samples, actual):
        sample['desktop_top5'] = [dict(**classes[i], score=float(scores.reshape(-1)[i]))
                                  for i in np.argsort(scores.reshape(-1))[-5:][::-1]]
    prior.write(out / 'manifest.json', dict(models={name: record}, samples=samples, iterations=3, hardware_measured=False,
                frontend='src.models.yamnet.patches (unchanged)', python=prior.platform.python_version(),
                tensorflow=tf.__version__, numpy=np.__version__, class_map_sha256=prior.digest(class_map),
                attribution='ESC-50, CC BY-NC 3.0; see source rows and original dataset attribution',
                final_holdout_used=False, fp32_comparison=comparison))
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
