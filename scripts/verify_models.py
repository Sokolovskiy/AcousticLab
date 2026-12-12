"""Record real model metadata, reference comparisons, and all three benchmark modes."""
from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from src.audio import AudioWindow, input_devices
from src.dsp import resample
from src.models.efficientat import EfficientATAdapter
from src.models.yamnet import YamnetAdapter, patches
from src.research import benchmark
from vendor.yamnet import features, params, yamnet
from vendor.efficientat.models.mn.model import get_model
from vendor.efficientat.models.preprocess import AugmentMelSTFT


def verify():
    cache = ROOT / "models"
    with contextlib.redirect_stdout(io.StringIO()):
        adapters = [YamnetAdapter(cache), EfficientATAdapter(cache)]
        official = get_model(width_mult=0.4, pretrained_name=None).eval()
        official_mel = AugmentMelSTFT().eval()
    official.load_state_dict(torch.load(cache / "mn04_as_mAP_432.pt", map_location="cpu", weights_only=True))
    reference = yamnet.yamnet_frames_model(params.Params())
    reference.load_weights(str(cache / "yamnet-reference.h5"))
    published = YamnetAdapter(cache, variant="published")
    report = {"date": "2026-12-10", "platform": platform.platform(), "python": platform.python_version(),
              "models": {a.name: a.metadata for a in adapters}, "inputs": {}, "benchmarks": {}}
    cases = [("silence", np.zeros(16000, dtype=np.float32), 16000),
             ("seeded_noise", np.random.default_rng(7).normal(0, 0.05, 16000).astype(np.float32), 16000)]
    for filename in ("metro_station-paris.wav", "speech_whistling2.wav"):
        path = cache / filename
        if path.exists():
            data, rate = sf.read(path, dtype="float32")
            cases.append((filename, data[:10 * rate], rate))
    for name, samples, rate in cases:
        window = AudioWindow(samples, rate, 0, len(samples) / rate)
        native_mel, _ = patches(samples, rate)
        padded = features.pad_waveform(resample(samples, rate, 16000), params.Params())
        _, official_patches = features.waveform_to_log_mel_spectrogram_patches(padded, params.Params())
        expected = reference(padded)[0].numpy().mean(0)
        actual = adapters[0].predict(window)
        pub = published.predict(window)
        with torch.inference_mode():
            mel = official_mel(torch.from_numpy(resample(samples, rate, 32000)[None]))
            logits, _ = official(mel.unsqueeze(1))
            eat = torch.sigmoid(logits)[0].numpy()
        eat_actual = adapters[1].predict(window)
        values = {"source_rate": rate, "source_seconds": window.end,
                  "yamnet_mel_max_abs_error": float(np.max(np.abs(native_mel - official_patches.numpy()))),
                  "verified_int8_mean_abs_error": float(np.mean(np.abs(actual.scores - expected))),
                  "verified_int8_max_abs_error": float(np.max(np.abs(actual.scores - expected))),
                  "published_int8_mean_abs_error": float(np.mean(np.abs(pub.scores - expected))),
                  "published_int8_max_abs_error": float(np.max(np.abs(pub.scores - expected))),
                  "efficientat_max_abs_error": float(np.max(np.abs(eat_actual.scores - eat))),
                  "google_top1": adapters[0].labels[int(np.argmax(expected))].name,
                  "verified_int8_top1": adapters[0].labels[int(actual.top(1)[0])].name,
                  "published_int8_top1": adapters[0].labels[int(pub.top(1)[0])].name,
                  "efficientat_top1": adapters[1].labels[int(eat_actual.top(1)[0])].name}
        report["inputs"][name] = values
    dense = next(layer for layer in reference.layers if layer.__class__.__name__ == "Dense").get_weights()[0].T
    tensor = next(t for t in published.interpreter.get_tensor_details()
                  if list(t["shape"]) == [521, 1024] and t["dtype"] == np.int8)
    q = tensor["quantization_parameters"]
    raw = published.interpreter.get_tensor(tensor["index"]).astype(np.float32)
    dequantized = (raw - q["zero_points"][0]) * q["scales"][0]
    report["published_classifier_correlation_with_google"] = float(np.corrcoef(dequantized.ravel(), dense.ravel())[0, 1])
    for mode, selected in (("yamnet_only", adapters[:1]), ("efficientat_only", adapters[1:]), ("both", adapters)):
        name, samples, rate = cases[-1]
        report["benchmarks"][mode] = benchmark(selected, AudioWindow(samples, rate, 0, len(samples) / rate), 10, 3)
        report["benchmarks"][mode]["input"] = name
    report["devices"] = {}
    for mode, loopback in (("microphone", False), ("wasapi_loopback", True)):
        try:
            report["devices"][mode] = {"enumerated": len(input_devices(loopback)), "capture_tested": False}
        except Exception as exc:
            report["devices"][mode] = {"error": str(exc), "capture_tested": False}
    report["caveat"] = "Reference checks are numerical smoke tests, not an accuracy evaluation on a labeled dataset."
    destination = ROOT / "docs/model-verification.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    verify()
