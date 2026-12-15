"""Verify FP32 transfer, export all three ESP-DL formats and desktop references."""
import argparse
from collections import Counter
import shutil

import numpy as np
import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor
from common import HERE, sha, write
from model import YAMNet


def main(scheme):
    torch.set_num_threads(1)
    prepared = HERE / 'prepared'
    model = YAMNet().eval()
    calibration = np.load(prepared / 'calibration.npy')
    evaluation = np.load(prepared / 'evaluation.npy')
    with torch.no_grad():
        predicted = np.concatenate([model(torch.from_numpy(row[None])).numpy() for row in np.concatenate([calibration, evaluation])])
    expected = np.concatenate([np.load(prepared / 'cal-fp32.npy'), np.load(prepared / 'fp32.npy')])
    error = np.abs(predicted - expected)
    assert np.allclose(predicted, expected, atol=2e-5, rtol=2e-4), error.max()
    if not (HERE / 'fp32-equivalence.json').exists():
        write(HERE / 'fp32-equivalence.json', dict(samples=len(expected), max_absolute_error=float(error.max()),
              rmse=float(np.sqrt(np.mean(error ** 2))), atol=2e-5, rtol=2e-4, passed=True,
              keras_to_torch='All 27 Conv, 27 BatchNorm, 27 ReLU, global mean, Dense 1024x521, Sigmoid; TensorFlow SAME padding retained'))
    onnx = prepared / 'yamnet.onnx'
    if not onnx.exists():
        torch.onnx.export(model, torch.from_numpy(calibration[:1]), str(onnx), opset_version=13,
                          input_names=['mel'], output_names=['scores'], do_constant_folding=True)
    output = prepared / f'espdl-{scheme}'
    output.mkdir(exist_ok=False)
    graph = espdl_quantize_onnx(str(onnx), str(output / 'model.espdl'),
        [torch.from_numpy(x[None]) for x in calibration], calib_steps=len(calibration),
        input_shape=[1, 1, 96, 64], target='esp32s3', quant_type=scheme,
        device='cpu', error_report=False, export_test_values=False, export_config=False)
    operations = []
    for op in graph.topological_sort():
        record = dict(name=op.name, type=op.type, platform=str(op.platform), attributes=str(op.attributes))
        configs = []
        for var, config in zip(op.inputs + op.outputs, op.input_quant_config + op.output_quant_config):
            configs.append(dict(name=var.name, parameter=var.is_parameter, shape=var.shape,
                 bits=config.num_of_bits, scale=None if config.scale is None else config.scale.tolist(),
                 offset=None if config.offset is None else config.offset.tolist(),
                 minimum=config.quant_min, maximum=config.quant_max, state=str(config.state),
                 rounding=str(config.rounding), policy=str(config.policy)))
        record['tensors'] = configs
        operations.append(record)
    write(HERE / f'audit-{scheme}.json', operations)
    source = next(iter(graph.inputs.values()))
    target = next(iter(graph.outputs.values()))
    source_config = source.dest_ops[0].input_quant_config[0]
    target_config = target.source_op.output_quant_config[0]
    scale, out_scale = float(source_config.scale), float(target_config.scale)
    dtype = np.int8 if scheme == 'w8a8' else np.int16
    limits = np.iinfo(dtype)
    rounded = np.floor(evaluation / scale + .5)
    quantized = np.clip(rounded, limits.min, limits.max).astype(dtype)
    executor = TorchExecutor(graph, device='cpu')
    # Collect all quantized layer outputs, including boundary occupancy. Boundary
    # occupancy alone is not proof of clipping (e.g. exact zero after ReLU).
    activations = [v for op in graph.topological_sort() for v in op.outputs]
    stats = {v.name: dict(elements=0, boundary=0) for v in activations}
    results = []
    for row in quantized:
        values = executor.forward(torch.from_numpy(row[None].astype(np.float32) * scale), output_names=[v.name for v in activations])
        by_name = dict(zip([v.name for v in activations], values))
        result = by_name[target.name].detach().numpy()[0]
        results.append(np.clip(np.floor(result / out_scale + .5), limits.min, limits.max).astype(dtype))
        for var, value in zip(activations, values):
            config = var.source_op.output_quant_config[var.source_op.outputs.index(var)]
            if config.scale is None:
                continue
            integer = torch.floor(value / config.scale + .5)
            stats[var.name]['elements'] += integer.numel()
            stats[var.name]['boundary'] += int(((integer <= config.quant_min) | (integer >= config.quant_max)).sum())
    results = np.array(results)
    np.save(output / 'outputs.npy', results)
    np.save(output / 'inputs.npy', quantized)
    np.save(output / 'dequantized.npy', results.astype(np.float32) * out_scale)
    write(HERE / f'saturation-{scheme}.json', dict(input_clipped_fraction=float(np.mean((rounded < limits.min) | (rounded > limits.max))),
          input_boundary_fraction=float(np.mean((quantized == limits.min) | (quantized == limits.max))), layer_output_boundary=stats,
          intermediate_prequant_clipping='not measured; boundary counts are not clipping estimates'))
    # Eight fixed evaluation patches spanning the ordered evaluation records.
    indices = np.linspace(0, len(evaluation) - 1, 8).astype(int)
    inputs = quantized[indices].transpose(0, 2, 3, 1).copy()
    (output / 'inputs.bin').write_bytes(inputs.tobytes())
    shutil.copyfile(output / 'model.espdl', output / 'model.data')
    ref = dict(name=f'espdl-{scheme}', model_bytes=(output / 'model.data').stat().st_size, model_sha256=sha(output / 'model.data'),
        inputs_sha256=sha(output / 'inputs.bin'), samples=8, iterations=5, warmups=1, evaluation_indices=indices.tolist(),
        input_shape=list(inputs.shape[1:]), input_dtype=str(inputs.dtype), output_dtype=str(results.dtype),
        input_scale=scale, output_scale=out_scale, input_zero=0, output_zero=0,
        input_bytes=inputs[0].nbytes, output_bytes=results[0].nbytes, expected=results[indices].tolist(),
        operators=dict(Counter(op.type for op in graph.topological_sort())))
    write(HERE / 'references' / f'espdl-{scheme}.json', ref)
    (output / 'bench_data.h').write_text('#pragma once\n' +
        f'#define BENCH_NAME "espdl-{scheme}"\n#define BENCH_MODEL_SHA "{ref["model_sha256"]}"\n' +
        f'#define BENCH_INPUT_SHA "{ref["inputs_sha256"]}"\n#define BENCH_INPUT_BYTES {ref["input_bytes"]}\n' +
        f'#define BENCH_OUTPUT_BYTES {ref["output_bytes"]}\n#define BENCH_OUTPUT_WIDTH {results.dtype.itemsize}\n' +
        '#define BENCH_SAMPLES 8\n#define BENCH_ITERATIONS 5\n#define BENCH_WARMUPS 1\n', newline='\n')
    descriptions = HERE / 'export-descriptions'
    descriptions.mkdir(exist_ok=True)
    for file in output.glob('*.info'):
        (descriptions / f'{scheme}-{file.name}').write_text(file.read_text().rstrip() + '\n', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scheme', choices=['w8a8', 'w8a16', 'w16a16'])
    main(parser.parse_args().scheme)
