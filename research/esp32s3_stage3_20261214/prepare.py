"""Generate a shared, untrained neutral CNN and runtime-specific references on PC."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


class NeutralCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, stride=2, padding=0)
        self.depthwise = nn.Conv2d(8, 8, 3, stride=2, padding=0, groups=8)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = torch.relu(self.depthwise(x))
        return self.fc(x.mean((2, 3)))


def data(seed, count):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (count, 1, 96, 64)).astype(np.float32)


def save_variant(name, model_bytes, inputs, outputs, floating, input_scale, output_scale,
                 input_zero=0, output_zero=0, operators=None):
    directory = ROOT / 'prepared' / name
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'model.data').write_bytes(model_bytes)
    raw = inputs.tobytes()
    (directory / 'inputs.bin').write_bytes(raw)
    ref = dict(name=name, model_bytes=len(model_bytes), model_sha256=sha(model_bytes),
               inputs_sha256=sha(raw), samples=len(inputs), iterations=20, warmups=2,
               input_shape=list(inputs.shape[1:]), input_dtype=str(inputs.dtype),
               output_dtype=str(outputs.dtype), input_scale=float(input_scale),
               output_scale=float(output_scale), input_zero=int(input_zero), output_zero=int(output_zero),
               input_bytes=inputs[0].nbytes, output_bytes=outputs[0].nbytes,
               expected=outputs.tolist(), fp32=floating.tolist(), operators=operators)
    (directory / 'reference.json').write_text(json.dumps(ref, indent=2) + '\n', newline='\n')
    (directory / 'bench_data.h').write_text(
        '#pragma once\n' +
        f'#define BENCH_NAME "{name}"\n#define BENCH_MODEL_SHA "{ref["model_sha256"]}"\n' +
        f'#define BENCH_INPUT_SHA "{ref["inputs_sha256"]}"\n' +
        f'#define BENCH_INPUT_BYTES {ref["input_bytes"]}\n#define BENCH_OUTPUT_BYTES {ref["output_bytes"]}\n' +
        f'#define BENCH_INPUT_WIDTH {inputs.dtype.itemsize}\n#define BENCH_OUTPUT_WIDTH {outputs.dtype.itemsize}\n' +
        '#define BENCH_SAMPLES 8\n#define BENCH_ITERATIONS 20\n#define BENCH_WARMUPS 2\n', newline='\n')
    # Compact references are deliberately retained in Git separately from binary payloads.
    refs = ROOT / 'references'
    refs.mkdir(exist_ok=True)
    (refs / f'{name}.json').write_text(json.dumps(ref, indent=2) + '\n', newline='\n')


def main(mode):
    torch.set_num_threads(1)
    torch.manual_seed(314159)
    model = NeutralCNN().eval()
    # Use fixed random weights without optimization or training.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.rand_like(parameter) * 0.5 - 0.25)
    calibration = data(271828, 32)
    evaluation = data(161803, 8)
    evaluation[0] = 0
    evaluation[1] = 1
    evaluation[2] = -1
    evaluation[3] = np.linspace(-1, 1, 96 * 64).reshape(1, 96, 64)
    floating = model(torch.from_numpy(evaluation)).detach().numpy()
    if mode == 'tflm':
        import tensorflow as tf
        inputs = tf.keras.Input(shape=(96, 64, 1), batch_size=1)
        conv = tf.keras.layers.Conv2D(8, 3, strides=2, padding='valid', activation='relu')
        depthwise = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='valid', activation='relu')
        fc = tf.keras.layers.Dense(4)
        output = fc(tf.keras.layers.GlobalAveragePooling2D()(depthwise(conv(inputs))))
        keras = tf.keras.Model(inputs, output)
        conv.set_weights([model.conv.weight.detach().numpy().transpose(2, 3, 1, 0), model.conv.bias.detach().numpy()])
        depthwise.set_weights([model.depthwise.weight.detach().numpy().transpose(2, 3, 0, 1), model.depthwise.bias.detach().numpy()])
        fc.set_weights([model.fc.weight.detach().numpy().T, model.fc.bias.detach().numpy()])
        nhwc = evaluation.transpose(0, 2, 3, 1)
        error = float(np.max(np.abs(keras(nhwc).numpy() - floating)))
        assert error < 1e-6, error
        (ROOT / 'fp32-equivalence.json').write_text(json.dumps(dict(max_absolute_error=error, samples=8, trained=False), indent=2) + '\n', newline='\n')
        for name, op, dtype in [('tflm-w8a8', tf.lite.OpsSet.TFLITE_BUILTINS_INT8, np.int8),
                                ('tflm-w8a16', tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8, np.int16)]:
            converter = tf.lite.TFLiteConverter.from_keras_model(keras)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = lambda: ([row[None].transpose(0, 2, 3, 1)] for row in calibration)
            converter.target_spec.supported_ops = [op]
            converter.inference_input_type = tf.int8 if dtype == np.int8 else tf.int16
            converter.inference_output_type = converter.inference_input_type
            binary = converter.convert()
            interpreter = tf.lite.Interpreter(model_content=binary, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
            interpreter.allocate_tensors()
            source, target = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
            scale, zero = source['quantization']
            quantized = np.clip(np.rint(nhwc / scale) + zero, np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
            results = []
            for row in quantized:
                interpreter.set_tensor(source['index'], row[None])
                interpreter.invoke()
                results.append(interpreter.get_tensor(target['index'])[0])
            save_variant(name, binary, quantized, np.array(results), floating, scale, target['quantization'][0],
                         zero, target['quantization'][1], [x['op_name'] for x in interpreter._get_ops_details()])
    else:
        from esp_ppq.api import espdl_quantize_onnx
        from esp_ppq.executor import TorchExecutor
        prepared = ROOT / 'prepared'
        prepared.mkdir(exist_ok=True)
        onnx_path = prepared / 'neutral.onnx'
        torch.onnx.export(model, torch.from_numpy(calibration[:1]), str(onnx_path), opset_version=13,
                          input_names=['input'], output_names=['output'])
        for scheme in ['w8a8', 'w8a16', 'w16a16']:
            exported = prepared / f'{scheme}.espdl'
            graph = espdl_quantize_onnx(str(onnx_path), str(exported),
                [torch.from_numpy(row[None]) for row in calibration], calib_steps=32,
                input_shape=[1, 1, 96, 64], target='esp32s3', quant_type=scheme,
                device='cpu', error_report=False, export_test_values=True)
            source = next(iter(graph.inputs.values()))
            target = next(iter(graph.outputs.values()))
            source_config = source.dest_ops[0].input_quant_config[0]
            target_config = target.source_op.output_quant_config[0]
            scale = float(source_config.scale)
            out_scale = float(target_config.scale)
            dtype = np.int8 if scheme == 'w8a8' else np.int16
            # ESP32-S3 uses round-half-up, including negative ties.
            quantized = np.clip(np.floor(evaluation / scale + 0.5), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
            executor = TorchExecutor(graph, device='cpu')
            results = []
            for row in quantized:
                actual = executor.forward(torch.from_numpy(row[None].astype(np.float32) * scale))[0].detach().numpy()[0]
                results.append(np.floor(actual / out_scale + 0.5).astype(dtype))
            save_variant(f'espdl-{scheme}', exported.read_bytes(), quantized.transpose(0, 2, 3, 1).copy(),
                         np.array(results), floating, scale, out_scale,
                         operators=[x.type for x in graph.topological_sort()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['tflm', 'espdl'])
    main(parser.parse_args().mode)
