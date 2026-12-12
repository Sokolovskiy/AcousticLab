"""Correct late-layer INT8 activation bias from calibration-only mean errors."""
import json
from pathlib import Path
import flatbuffers
import numpy as np
import soundfile as sf
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema
from src.dsp import resample
from src.models.yamnet import patches, quantize


def pack(model):
    b = flatbuffers.Builder(0)
    offset = model.Pack(b)
    b.Finish(offset, file_identifier=b"TFL3")
    return bytes(b.Output())


def correct(raw, float_path, records):
    data = []
    for row in records:
        x, sr = sf.read(row["path"], dtype="float32")
        mel, _ = patches(x, sr)
        data.extend([mel[2:3], mel[6:7]])
    ref = tf.lite.Interpreter(model_path=str(float_path), experimental_preserve_all_tensors=True)
    ref.allocate_tensors()
    fops = ref._get_ops_details()
    targets = {}
    layers = [25, 26, 27, 29]
    for mel in data:
        ref.set_tensor(ref.get_input_details()[0]["index"], mel)
        ref.invoke()
        for index in layers:
            v = ref.get_tensor(fops[index]["outputs"][0]).copy()
            if index == 29:
                v = np.clip(v, -8, 7.9375)
            targets.setdefault(index, []).append(v)
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    logs = []
    for iteration in range(3):
        for layer in layers:
            current = tf.lite.Interpreter(model_content=pack(model), experimental_preserve_all_tensors=True)
            current.allocate_tensors()
            inp = current.get_input_details()[0]
            op = current._get_ops_details()[layer]
            details = {v["index"]: v for v in current.get_tensor_details()}
            out = details[op["outputs"][0]]
            scale, zero = out["quantization"]
            errors, active = [], []
            for mel, target in zip(data, targets[layer]):
                current.set_tensor(inp["index"], quantize(mel, inp))
                current.invoke()
                value = (current.get_tensor(out["index"]).astype(float) - zero) * scale
                axes = tuple(range(value.ndim - 1))
                errors.append(np.mean(value - target, axis=axes))
                active.append(np.mean(value > scale * 0.5, axis=axes))
            delta = np.mean(errors, axis=0)
            if layer != 29:
                delta /= np.maximum(np.mean(active, axis=0), 0.1)
            delta = np.clip(delta * 0.5, -4, 4)
            bias_tensor = model.subgraphs[0].tensors[op["inputs"][2]]
            buf = model.buffers[bias_tensor.buffer]
            bias = np.frombuffer(buf.data.tobytes(), dtype="<i4").astype(np.int64)
            quantum = np.asarray(bias_tensor.quantization.scale)
            bias -= np.rint(delta / quantum).astype(np.int64)
            buf.data = np.frombuffer(np.clip(bias, -(2**31), 2**31-1).astype("<i4").tobytes(), dtype=np.uint8)
            logs.append({"iteration": iteration, "layer": layer, "mean_abs_correction": float(np.mean(abs(delta)))})
            print(logs[-1], flush=True)
    return pack(model), logs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    records = json.loads((root / "reports/yamnet-real-ptq/plan.json").read_text())["calibration"]
    raw, logs = correct((root / "reports/yamnet-real-ptq/rejected-candidate.tflite").read_bytes(),
                        root / "reports/yamnet-float-debug.tflite", records)
    out = root / "models/candidate-real-ptq-bias"
    out.mkdir(exist_ok=True)
    import shutil, hashlib
    shutil.copy2(root / "models/yamnet_class_map.csv", out / "yamnet_class_map.csv")
    manifest = json.loads((root / "reports/yamnet-real-ptq/rejected-candidate.json").read_text())
    manifest.update(sha256=hashlib.sha256(raw).hexdigest(), name="YAMNet real-audio INT8 with empirical bias correction")
    (out / "yamnet-google-verified-int8.tflite").write_bytes(raw)
    (out / "yamnet-google-verified-int8.json").write_text(json.dumps(manifest, indent=2))
    (root / "reports/yamnet-real-ptq/bias-corrections.json").write_text(json.dumps(logs, indent=2))
