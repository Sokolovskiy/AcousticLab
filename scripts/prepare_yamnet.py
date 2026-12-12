"""Convert verified Google pretrained weights to a mel-input INT8 TFLite model."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONVERSION_VERSION = 2
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def stabilize_logistic_input(model_bytes, class_count=521):
    """Bound the final INT8 logit range to preserve useful sigmoid resolution."""
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(model_bytes, 0))
    graph = model.subgraphs[0]
    found = 0
    for operator in graph.operators:
        if model.operatorCodes[operator.opcodeIndex].builtinCode != schema.BuiltinOperator.LOGISTIC:
            continue
        tensor = graph.tensors[operator.inputs[0]]
        if list(tensor.shape) != [1, class_count] or tensor.type != schema.TensorType.INT8:
            raise ValueError("Unexpected YAMNet logistic input")
        # sigmoid(-8) and 1-sigmoid(7.9375) are below one output quantization step.
        # The FC kernel requantizes directly to this bounded range before sigmoid.
        tensor.quantization.scale = np.array([1 / 16], dtype=np.float32)
        tensor.quantization.zeroPoint = np.array([0], dtype=np.int64)
        tensor.quantization.min = np.array([-8], dtype=np.float32)
        tensor.quantization.max = np.array([127 / 16], dtype=np.float32)
        found += 1
    if found != 1:
        raise ValueError("Expected exactly one YAMNet sigmoid head")
    builder = flatbuffers.Builder(0)
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    return bytes(builder.Output())


def write_verified_model(destination, model_bytes, manifest):
    output = stabilize_logistic_input(model_bytes)
    temporary = destination.with_suffix(".part")
    temporary.write_bytes(output)
    temporary.replace(destination)
    manifest.update({
        "name": "Google YAMNet Mel INT8 · verified local PTQ v2",
        "conversion_version": CONVERSION_VERSION,
        "sha256": hashlib.sha256(output).hexdigest(), "bytes": len(output),
        "logit_quantization": {"scale": 0.0625, "zero_point": 0, "range": [-8, 7.9375]},
        "head_note": "Final FC output is requantized to bounded logits before INT8 sigmoid; constant weights unchanged.",
        "runtime": "TFLite builtin integer kernels; XNNPACK disabled after backend parity failure",
    })
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare(cache, progress=lambda text: None):
    import tensorflow as tf
    from src.models.yamnet import patches
    from src.models.manager import verify_asset, sha256
    from vendor.yamnet import yamnet, params

    cache = Path(cache)
    original = verify_asset(cache, "yamnet-reference.h5")
    destination = cache / "yamnet-google-verified-int8.tflite"
    manifest_path = destination.with_suffix(".json")
    if destination.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("sha256") == sha256(destination) and manifest.get("source_sha256") == sha256(original):
            if manifest.get("conversion_version", 1) >= CONVERSION_VERSION:
                return manifest
            progress("Updating verified INT8 logit quantization; original weight buffers are preserved…")
            return write_verified_model(destination, destination.read_bytes(), manifest)
    progress("Loading and verifying original Google YAMNet weights…")
    p = params.Params()
    reference = yamnet.yamnet_frames_model(p)
    reference.load_weights(str(original))
    mel_input = tf.keras.Input(batch_size=1, shape=(96, 64), dtype=tf.float32, name="mel_patch")
    predictions, _ = yamnet.yamnet(mel_input, p)
    model = tf.keras.Model(mel_input, predictions, name="yamnet_google_verified_mel")
    model.set_weights(reference.get_weights())
    if len(model.get_weights()) != len(reference.get_weights()):
        raise ValueError("Pretrained weight structure mismatch")
    for a, b in zip(model.get_weights(), reference.get_weights()):
        np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(20261210)
    calibration = []
    times = np.arange(15600, dtype=np.float32) / 16000
    for i in range(160):
        amplitude = 10 ** rng.uniform(-4, -0.15)
        noise = rng.standard_normal(15600).astype(np.float32)
        frequency = rng.uniform(80, 7000)
        if i % 4 == 0:
            waveform = amplitude * np.sin(2 * np.pi * frequency * times)
        elif i % 4 == 1:
            waveform = amplitude * noise
        elif i % 4 == 2:
            waveform = amplitude * (noise * 0.3 + np.sin(2 * np.pi * frequency * times))
        else:
            colored = np.cumsum(noise)
            waveform = amplitude * colored / max(np.max(np.abs(colored)), 1e-6)
        calibration.append(patches(np.clip(waveform, -1, 1), 16000)[0][0][None])
    calibration.append(patches(np.zeros(15600, dtype=np.float32), 16000)[0][0][None])

    def representative():
        for patch in calibration:
            yield [patch.astype(np.float32)]

    progress("Converting Google weights to full INT8 (161 deterministic calibration patches)…")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    output = converter.convert()
    manifest = {
        "name": "Google YAMNet Mel INT8 · verified local PTQ v2",
        "sha256": hashlib.sha256(output).hexdigest(), "bytes": len(output),
        "source": "https://storage.googleapis.com/audioset/yamnet.h5",
        "source_sha256": sha256(original), "parameters": model.count_params(),
        "calibration": "161 deterministic synthetic PCM patches (seed 20261210), Google magnitude front end",
        "weight_transfer": "Exact array equality before conversion; topology-based load into official frames model",
        "tensorflow": tf.__version__, "license": "Apache-2.0",
        "limitations": "Synthetic PTQ calibration is not a quality evaluation. Assess on labeled real recordings.",
    }
    return write_verified_model(destination, output, manifest)


if __name__ == "__main__":
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    print(json.dumps(prepare(sys.argv[1] if len(sys.argv) > 1 else ROOT / "models", print), indent=2))
