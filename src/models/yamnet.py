from __future__ import annotations

from pathlib import Path
import json
import numpy as np
from scipy.signal.windows import hann

from src.dsp import resample
from src.models.base import Adapter, load_labels
from src.models.manager import verify_asset


def quantize(values, detail):
    scale, zero = detail["quantization"]
    dtype = np.dtype(detail["dtype"])
    if not np.issubdtype(dtype, np.integer) or scale <= 0:
        raise ValueError("Expected quantized integer tensor with positive per-tensor scale")
    limits = np.iinfo(dtype)
    return np.clip(np.rint(np.asarray(values) / scale + zero), limits.min, limits.max).astype(dtype)


def dequantize(values, detail):
    scale, zero = detail["quantization"]
    if scale <= 0:
        raise ValueError("Invalid output quantization scale")
    return (values.astype(np.float32) - zero) * scale


def mel_matrix():
    frequencies = np.linspace(0, 8000, 257, dtype=np.float64)
    mel = 1127.0 * np.log1p(frequencies / 700.0)
    edges = np.linspace(1127 * np.log1p(125 / 700), 1127 * np.log1p(7500 / 700), 66)
    lower = (mel[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    upper = (edges[2:] - mel[:, None]) / (edges[2:] - edges[1:-1])
    matrix = np.maximum(0, np.minimum(lower, upper))
    matrix[0] = 0
    return matrix.astype(np.float32)


MEL_MATRIX = mel_matrix()


def log_mel(samples):
    """Google YAMNet magnitude STFT: periodic Hann, no centering, log offset .001."""
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) < 15600:
        samples = np.pad(samples, (0, 15600 - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    magnitude = np.abs(np.fft.rfft(frames * hann(400, sym=False).astype(np.float32), n=512))
    return np.log(magnitude.astype(np.float32) @ MEL_MATRIX + 0.001).astype(np.float32)


def patches(samples, rate):
    x = resample(samples, rate, 16000)
    count = max(1, int(np.ceil(max(0, len(x) - 15600) / 7680)) + 1)
    target = 15600 + (count - 1) * 7680
    padding = max(0, target - len(x)) / 16000
    x = np.pad(x, (0, max(0, target - len(x))))
    mel = log_mel(x)
    return np.stack([mel[i * 48:i * 48 + 96] for i in range(count)]), padding


class YamnetAdapter(Adapter):
    name = "YAMNet Mel INT8"

    def __init__(self, cache, threads=2, variant="verified"):
        import tensorflow as tf
        self.variant = variant
        filename = "yamnet-google-verified-int8.tflite" if variant == "verified" else "yamnet.tflite"
        path = verify_asset(cache, filename)
        local_manifest = {}
        if variant == "verified":
            from src.models.manager import sha256
            local_manifest = json.loads(path.with_suffix(".json").read_text())
            if sha256(path) != local_manifest["sha256"]:
                raise ValueError("Verified local model checksum mismatch. Prepare it again.")
        self.labels = load_labels(verify_asset(cache, "yamnet_class_map.csv"))
        self.interpreter = tf.lite.Interpreter(
            model_path=str(path), num_threads=threads,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if list(self.input["shape"]) != [1, 96, 64] or self.input["dtype"] != np.int8:
            raise ValueError("This is not the required INT8 mel-input YAMNet")
        if list(self.output["shape"]) != [1, len(self.labels)] or self.output["dtype"] != np.int8:
            raise ValueError("Expected INT8 sigmoid outputs matching the class map")
        self.metadata = {
            "checkpoint": (local_manifest.get("name", "Google original weights → verified local mel INT8") if variant == "verified" else
                           "UNVERIFIED WEIGHTS: chayuto/yamnet-mel-int8-tflm@43178fa4e1adb03a3a108bf5453061e89f8de89c"),
            "precision": "INT8", "bytes": path.stat().st_size,
            "input": "[1, 96, 64] int8", "output": f"[1, {len(self.labels)}] int8",
            "input_quantization": tuple(self.input["quantization"]),
            "output_quantization": tuple(self.output["quantization"]),
            "parameters": local_manifest.get("parameters"), "sample_rate": 16000,
            "variant": variant, "provenance_verified": variant == "verified",
            "backend": "TFLite builtin integer kernels (XNNPACK disabled)",
            "conversion_version": local_manifest.get("conversion_version", 1),
        }
        try:
            from tensorflow.lite.python import schema_py_generated as schema
            model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
            graph = model.Subgraphs(0)
            total = 0
            for i in range(graph.TensorsLength()):
                tensor = graph.Tensors(i)
                if tensor.Type() == schema.TensorType.INT8 and model.Buffers(tensor.Buffer()).DataLength():
                    total += int(np.prod(tensor.ShapeAsNumpy()))
            self.metadata["int8_constant_elements"] = total
        except (ImportError, AttributeError):
            pass

    def preprocess(self, samples, rate):
        return patches(samples, rate)

    def infer(self, features):
        outputs = []
        for patch in features:
            self.interpreter.set_tensor(self.input["index"], quantize(patch[None], self.input))
            self.interpreter.invoke()
            outputs.append(dequantize(self.interpreter.get_tensor(self.output["index"])[0], self.output))
        return np.mean(outputs, axis=0)

    def mel_image(self, features):
        return features[-1].T.copy()
