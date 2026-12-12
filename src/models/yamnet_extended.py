"""Load a self-contained experimental mel-input YAMNet bundle."""
import json
from pathlib import Path
import numpy as np
from src.models.base import Adapter, load_labels
from src.models.manager import sha256
from src.models.yamnet import patches, quantize, dequantize


class ExtendedYamnetAdapter(Adapter):
    def __init__(self, directory, precision="fp32", threads=2):
        from src.models.registry import verify_registered
        directory = Path(directory)
        manifest = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
        self.labels = load_labels(directory / "yamnet_extended_class_map.csv")
        entry = manifest["exports"][precision]
        path = directory / entry["filename"]
        if sha256(path) != entry["sha256"] or sha256(directory / "yamnet_extended_class_map.csv") != manifest["class_map_sha256"]:
            raise ValueError("Experimental bundle checksum mismatch")
        identity = verify_registered(path)
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=threads,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        dtype = np.int8 if precision == "int8" else np.float32
        if list(self.input["shape"]) != [1, 96, 64] or self.input["dtype"] != dtype:
            raise ValueError("Invalid mel input contract")
        if list(self.output["shape"]) != [1, len(self.labels)] or self.output["dtype"] != dtype:
            raise ValueError("Class map and output tensor disagree")
        self.name = "YAMNet Extended " + precision.upper()
        self.metadata = dict(entry, parameters=manifest["parameters"], bytes=path.stat().st_size,
            precision=precision.upper(), input=str(self.input["shape"]), output=str(self.output["shape"]),
            checkpoint="Frozen Google YAMNet + trained Drone column", sample_rate=16000,
            backend="TFLite builtin CPU", experimental=True, offline_only=False,
            drone_threshold=entry.get("drone_threshold"))
        self.metadata.update(identity)

    def preprocess(self, samples, rate):
        return patches(samples, rate)

    def infer(self, features):
        scores = []
        for patch in features:
            value = patch[None].astype(np.float32)
            if np.issubdtype(self.input["dtype"], np.integer):
                value = quantize(value, self.input)
            self.interpreter.set_tensor(self.input["index"], value)
            self.interpreter.invoke()
            result = self.interpreter.get_tensor(self.output["index"])[0]
            if np.issubdtype(self.output["dtype"], np.integer):
                result = dequantize(result, self.output)
            scores.append(result)
        return np.mean(scores, axis=0)

    def mel_image(self, features):
        return features[-1].T.copy()


class ExperimentalExtendedYamnetAdapter(ExtendedYamnetAdapter):
    """Load verified format-study artifacts only after an explicit selection."""

    def __init__(self, directory, export_key, threads=2, *, manual_selection=False):
        from src.config import ROOT
        from src.models.registry import entries, verify_registered
        directory = Path(directory)
        formats = {
            "Extended_FP16": ("Extended-FP16.tflite", np.float32, "FP16", .781),
            "Extended_INT16x8": ("Extended-INT16x8.tflite", np.int16, "INT16×8", .781),
            "Extended_QAT_INT8": ("Extended-QAT-trained-INT8.tflite", np.int8, "QAT-trained INT8", .768),
        }
        filename, dtype, title, threshold = formats[export_key]
        path = directory / filename
        identity = verify_registered(path, manual_selection=manual_selection)
        registered = next(r for r in entries() if r["model_id"] == identity["model_id"])
        manifest_path = directory / "artifact_manifest.json"
        if sha256(manifest_path) != registered["manifest_sha256"]:
            raise ValueError("Experimental manifest checksum mismatch")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest["exports"][export_key]
        if entry["sha256"] != identity["sha256"]:
            raise ValueError("Experimental export and registry disagree")
        label_path = directory / manifest["class_map"]
        if sha256(label_path) != manifest["class_map_sha256"]:
            raise ValueError("Experimental class map checksum mismatch")
        self.labels = load_labels(label_path, 522)
        if (self.labels[:521] != load_labels(ROOT / "models/yamnet_class_map.csv", 521)
                or (self.labels[521].mid, self.labels[521].name) != ("custom:drone", "Drone")):
            raise ValueError("Experimental class order differs from Extended")
        if export_key == "Extended_QAT_INT8" and not (
                entry["training_performed"] and entry["selected_optimizer_steps"] > 0):
            raise ValueError("An untrained QAT export cannot be loaded as trained")
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=threads,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if (list(self.input["shape"]) != [1, 96, 64] or self.input["dtype"] != dtype
                or list(self.output["shape"]) != [1, 522] or self.output["dtype"] != dtype):
            raise ValueError("Invalid experimental Extended tensor contract")
        for detail in (self.input, self.output):
            if np.issubdtype(dtype, np.integer) and detail["quantization"][0] <= 0:
                raise ValueError("Invalid experimental quantization scale")
        self.name = "YAMNet Extended " + title
        # Retain existing format-family thresholds; no new calibration is implied.
        self.metadata = dict(identity, precision=title, bytes=path.stat().st_size,
            parameters=3752394, input=str(self.input["shape"]), output=str(self.output["shape"]),
            input_dtype=np.dtype(dtype).name, output_dtype=np.dtype(dtype).name,
            checkpoint="Extended FP32 + general QAT" if entry["training_performed"] else "Extended FP32",
            sample_rate=16000, backend="TFLite builtin CPU", experimental=True, offline_only=False,
            manual_selection_only=True, hardware_validated=False, drone_threshold=threshold,
            threshold_note="Inherited existing thresholds; new-format live quality unvalidated",
            training_performed=entry["training_performed"], selected_optimizer_steps=entry["selected_optimizer_steps"])
