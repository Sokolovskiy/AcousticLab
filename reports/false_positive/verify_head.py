"""Check exported class order against original FP32 weights and saved Drone column."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import json
import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.special import expit
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.models.catalog import EXTENDED_DIRECTORY

original = YamnetFP32Adapter(ROOT / "models")
pool = next(layer for layer in original.model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
dense = next(layer for layer in original.model.layers if isinstance(layer, tf.keras.layers.Dense))
embedding = tf.keras.Model(original.model.input, pool.output)
kernel, bias = dense.get_weights()
column = np.load(EXTENDED_DIRECTORY / "drone_column.npz")
extended = ExtendedYamnetAdapter(EXTENDED_DIRECTORY)
records = []
for relative in ("research/yamnet_extended/datasets/processed/BACKGROUND_001.wav",
                 "reports/yamnet_extended/offline_comparison/-1LQP2wemiQ.wav"):
    x, rate = sf.read(ROOT / relative, dtype="float32", always_2d=True)
    mel, _ = extended.preprocess(x, rate)
    features = embedding(mel, training=False).numpy()
    old_scores = expit(features @ kernel + bias)
    drone_scores = expit(features @ column["kernel"] + column["bias"])
    expected = np.column_stack((old_scores, drone_scores)).mean(0)
    actual = extended.infer(mel)
    error = np.abs(expected-actual)
    assert error.max() < 1e-4
    records.append(dict(path=relative, all_522_max_abs_error=float(error.max()),
                        drone_expected=float(expected[521]), drone_actual=float(actual[521])))
(Path(__file__).resolve().parent / "head_verification.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
print(json.dumps(records, indent=2))
