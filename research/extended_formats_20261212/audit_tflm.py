"""Bind the actual graphs to pinned reference-kernel evidence, without board claims."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'quantization_formats_20261212/upstream-tflm'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    assert args.run_name not in ('.', '..') and Path(args.run_name).name == args.run_name
    run = HERE / 'runs' / args.run_name
    assert json.loads((run / 'completion.json').read_text())['completed']
    target = run / 'micro-audit.json'
    assert not target.exists()
    manifest = json.loads((PRIOR / 'manifest.json').read_text())
    revision = manifest['revision']
    assert revision == 'dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1'
    evidence = []
    for r in manifest['files']:
        if 'sha256' in r:
            assert sha(PRIOR / r['file']) == r['sha256']
            evidence.append(dict(path=str(PRIOR / r['file']), sha256=r['sha256'], url=r['url']))
    folder = run / 'micro-sources'
    folder.mkdir(exist_ok=False)
    for name in ('shape.cc', 'pack.cc', 'strided_slice.cc', 'strided_slice_common.cc'):
        url = f'https://raw.githubusercontent.com/tensorflow/tflite-micro/{revision}/tensorflow/lite/micro/kernels/{name}'
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read()
        p = folder / name
        p.write_bytes(data)
        evidence.append(dict(path=str(p), sha256=sha(p), url=url))
    graphs = json.loads((run / 'graph-audit.json').read_text())
    known = {'CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'MEAN', 'LOGISTIC', 'RESHAPE',
             'DEQUANTIZE', 'SHAPE', 'PACK', 'STRIDED_SLICE'}
    models = {}
    for n, graph in graphs.items():
        unknown = sorted(set(graph['operator_counts']) - known)
        assert not unknown, (n, unknown)
        blocked = any(op['name'] == 'DEQUANTIZE' and op['inputs'] == ['FLOAT16']
                      for op in graph['operator_signatures'])
        models[n] = dict(operator_signatures=graph['operator_signatures'],
            float16_dequantize_blocker=blocked, compiled_tflm_test=False, esp32_test=False,
            status='Known reference-kernel FLOAT16 DEQUANTIZE blocker' if blocked else
                   'Reference type branches reviewed; target resolver/version/parameters/allocation unverified')
    result = dict(revision=revision, source_evidence=evidence, models=models,
        shape_ops_review=dict(SHAPE='Reads input dimensions, requires INT32 output',
            PACK='INT32 branch present; shape metadata tensors only in observed graphs',
            STRIDED_SLICE='INT32 branch present; shape metadata tensors only in observed graphs'),
        limitations=['Manual static reference source/type review only; no compiled MicroInterpreter.',
            'Operator version resolution, quantization parameters, scratch and arena require target testing.',
            'Source Keras batch is unspecified; host allocation/evaluation uses batch 1. No dynamic resize tested on TFLM.',
            'No ESP-IDF/esp-tflite-micro/ESP-NN or ESP32-S3 N16R8 hardware validation.'],
        script_sha256=sha(Path(__file__)))
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
