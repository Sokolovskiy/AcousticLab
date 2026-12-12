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
            if self.input["dtype"] == np.int8:
                value = quantize(value, self.input)
            self.interpreter.set_tensor(self.input["index"], value)
            self.interpreter.invoke()
            result = self.interpreter.get_tensor(self.output["index"])[0]
            if self.output["dtype"] == np.int8:
                result = dequantize(result, self.output)
            scores.append(result)
        return np.mean(scores, axis=0)

    def mel_image(self, features):
        return features[-1].T.copy()
