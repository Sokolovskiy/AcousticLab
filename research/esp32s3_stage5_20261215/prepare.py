"""Restore frozen PPQ graph from Stage 4 audit; never recalibrate or export models."""
import ast
import numpy as np
import onnx
import torch
from esp_ppq.IR import BaseGraph, GraphReplacer, QuantableGraph
from esp_ppq.IR.base.opdef import Opset
from esp_ppq.core import (OperationQuantizationConfig, TensorQuantizationConfig,
    QuantizationPolicy, QuantizationProperty as QP, QuantizationStates, RoundingPolicy, TargetPlatform)
from esp_ppq.executor import TorchExecutor
from esp_ppq.executor.op.torch.espdl_lut import register_lut_op_handler
from common import BASE, HERE, ROOT, read, sha, write


def restore(scheme):
    audit = read(BASE / f'audit-{scheme}.json')
    params = {t.name: torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
              for t in onnx.load(BASE / 'prepared/yamnet.onnx').graph.initializer}
    graph = BaseGraph('frozen_stage4')
    for row in audit:
        for tensor in row['tensors']:
            name = tensor['name']
            if name not in graph.variables:
                graph.create_variable(name=name, value=params.get(name), is_parameter=tensor['parameter'], shape=tensor['shape'])
        op = graph.create_operation(row['type'], name=row['name'], attributes=ast.literal_eval(row['attributes']),
            inputs=[graph.variables[t['name']] for t in row['tensors'][:-1]],
            outputs=[graph.variables[row['tensors'][-1]['name']]])
        op.opset = Opset('ai.onnx', 13)
    graph.mark_variable_as_graph_input(graph.variables['mel'])
    graph.mark_variable_as_graph_output(graph.variables['scores'])
    processor = QuantableGraph(GraphReplacer(graph))
    for row in audit:
        configs = []
        for t in row['tensors']:
            config = TensorQuantizationConfig(
                policy=QuantizationPolicy(QP.SYMMETRICAL | QP.LINEAR | QP.PER_TENSOR | QP.POWER_OF_2),
                rounding=RoundingPolicy[t['rounding'].split('.')[-1]], num_of_bits=t['bits'],
                quant_min=t['minimum'], quant_max=t['maximum'], scale=torch.tensor(t['scale']),
                offset=torch.tensor(t['offset']), state=QuantizationStates[t['state'].split('.')[-1]])
            configs.append(config)
        processor.quantize_operation(row['name'], TargetPlatform[row['platform'].split('.')[-1]],
            OperationQuantizationConfig(configs[:-1], configs[-1:]))
    register_lut_op_handler()
    return graph, TorchExecutor(graph, device='cpu'), audit


def integer(value, scale, dtype):
    limits = np.iinfo(dtype)
    return np.clip(np.floor(value.detach().numpy() / scale + .5), limits.min, limits.max).astype(dtype)


def main():
    torch.set_num_threads(1)
    integrity = {}
    for manifest in ['evidence-manifest.json', 'excluded-artifacts.json']:
        rows = read(BASE / manifest)
        entries = [(BASE / name, meta) for name, meta in rows.items()] if isinstance(rows, dict) else [(ROOT / meta['path'], meta) for meta in rows]
        for path, meta in entries:
            assert path.is_file(), path
            assert path.stat().st_size == meta['bytes'] and sha(path) == meta['sha256'], path
        integrity[manifest] = len(rows)
    if not (HERE / 'stage4-integrity.json').exists():
        write(HERE / 'stage4-integrity.json', integrity)
    for scheme in ['w8a8', 'w8a16', 'w16a16']:
        graph, executor, audit = restore(scheme)
        ref = read(BASE / f'references/espdl-{scheme}.json')
        dtype = np.int8 if scheme == 'w8a8' else np.int16
        frozen = np.fromfile(BASE / f'prepared/espdl-{scheme}/inputs.bin', dtype=dtype).reshape(8,96,64,1)
        baseline = []
        for x in frozen:
            y = executor.forward(torch.from_numpy(x.transpose(2,0,1)[None].astype(np.float32) * ref['input_scale']))[0]
            baseline.append(integer(y, ref['output_scale'], dtype)[0])
        assert np.array_equal(baseline, ref['expected']), scheme
        out = HERE / 'prepared' / scheme
        out.mkdir(parents=True, exist_ok=False)
        size = 96 * 64
        rng = np.random.default_rng(20261215)
        controls = np.stack([np.zeros(size), -np.ones(size), np.linspace(-1,1,size), rng.uniform(-1,1,size)]).reshape(4,1,96,64)
        controls = np.floor(controls / ref['input_scale'] + .5).astype(dtype)
        inputs = controls.transpose(0,2,3,1).copy()
        (out / 'inputs.bin').write_bytes(inputs.tobytes())
        nodes = read(BASE / f'binary-audit-{scheme}.json')['nodes']
        records = {r['name']: r for r in audit}
        layers = []
        for node in nodes:
            r = records[node['name']]
            if node['type'] == 'Conv':
                conv_index = audit.index(r)
                r = audit[conv_index + 1]  # Serialized Conv fuses the following ReLU.
                assert r['type'] == 'Relu'
            t = r['tensors'][-1]
            layers.append(dict(name=node['name'], type=node['type'], output=t['name'], shape=t['shape'], scale=t['scale']))
        blob = bytearray()
        for sample in controls:
            ys = executor.forward(torch.from_numpy(sample[None].astype(np.float32) * ref['input_scale']), output_names=[r['output'] for r in layers])
            for layer, y in zip(layers, ys):
                arr = integer(y, layer['scale'], dtype)
                if arr.ndim == 4:
                    arr = arr.transpose(0,2,3,1).copy()
                blob.extend(arr.tobytes())
        (out / 'expected.bin').write_bytes(blob)
        offsets = [0]
        for layer in layers:
            offsets.append(offsets[-1] + int(np.prod(layer['shape'])) * np.dtype(dtype).itemsize)
        assert len(blob) == 4 * offsets[-1]
        (out / 'audit_data.h').write_text('#pragma once\n' +
            f'#define AUDIT_WIDTH {np.dtype(dtype).itemsize}\n#define AUDIT_INPUT_BYTES {inputs[0].nbytes}\n#define AUDIT_SAMPLE_BYTES {offsets[-1]}\n' +
            f'#define AUDIT_MODEL_SHA "{ref["model_sha256"]}"\n#define AUDIT_INPUT_SHA "{sha(out / "inputs.bin")}"\n#define AUDIT_EXPECTED_SHA "{sha(out / "expected.bin")}"\n' +
            'static const char* tensor_names[] = {' + ','.join('"'+r['output']+'"' for r in layers) + '};\n' +
            'static const int offsets[] = {' + ','.join(map(str, offsets)) + '};\n', newline='\n')
        write(HERE / f'desktop-{scheme}.json', dict(stage4_desktop_exact=True, samples=4,
            controls=['zero','constant_minus_one','linear_ramp','seeded_uniform_noise'], seed=20261215,
            model_sha256=ref['model_sha256'], inputs_sha256=sha(out / 'inputs.bin'), expected_sha256=sha(out / 'expected.bin'), layers=layers))


if __name__ == '__main__':
    main()
