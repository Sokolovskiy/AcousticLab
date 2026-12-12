import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio import AudioWindow
from src.config import ROOT, Settings
from src.dsp import resample
from src.models.yamnet import patches, YamnetAdapter
from src.research import benchmark, evaluate

pytestmark = pytest.mark.integration


def test_original_class_maps(adapters):
    left, right = ({c.mid for c in a.labels} for a in adapters)
    assert len(left) == 521 and len(right) == 527
    assert len(left & right) == 521
    assert adapters[0].labels[0].name == "Speech"
    assert adapters[1].metadata["parameters"] == 983599


def test_verified_tflite_has_no_float_tensors(adapters):
    details = adapters[0].interpreter.get_tensor_details()
    assert all(t["dtype"] not in (np.float16, np.float32, np.float64) for t in details)


def test_yamnet_scores_exceed_half_without_changing_display_scale(adapters):
    adapter = adapters[0]
    result = adapter.predict(AudioWindow(np.zeros(15600, dtype=np.float32), 16000, 0, 0.975))
    silence = next(c.index for c in adapter.labels if c.name == "Silence")
    assert result.scores[silence] >= 0.98
    assert result.scores[silence] <= 255 / 256
    assert adapter.metadata["conversion_version"] == 2
    assert all(op["op_name"] != "DELEGATE" for op in adapter.interpreter._get_ops_details())


def test_yamnet_logit_precision_and_constant_weights_preserved(adapters):
    from tensorflow.lite.python import schema_py_generated as schema
    from scripts.prepare_yamnet import stabilize_logistic_input
    raw = (ROOT / "models/yamnet-google-verified-int8.tflite").read_bytes()
    before = schema.Model.GetRootAsModel(raw, 0)
    after = schema.Model.GetRootAsModel(stabilize_logistic_input(raw), 0)
    assert before.BuffersLength() == after.BuffersLength()
    for i in range(before.BuffersLength()):
        np.testing.assert_array_equal(before.Buffers(i).DataAsNumpy(), after.Buffers(i).DataAsNumpy())
    details = adapters[0].interpreter.get_tensor_details()
    logit = next(t for t in details if list(t["shape"]) == [1, 521] and t["index"] != adapters[0].output["index"])
    assert logit["quantization"] == (0.0625, 0)


def test_yamnet_builtin_matches_reference_integer_kernels(adapters):
    import tensorflow as tf
    from src.models.yamnet import quantize, dequantize
    adapter = adapters[0]
    reference = tf.lite.Interpreter(
        model_path=str(ROOT / "models/yamnet-google-verified-int8.tflite"),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    reference.allocate_tensors()
    inp, out = reference.get_input_details()[0], reference.get_output_details()[0]
    x = np.random.default_rng(21).normal(0, 0.05, 15600).astype(np.float32)
    mel, _ = patches(x, 16000)
    reference.set_tensor(inp["index"], quantize(mel, inp))
    reference.invoke()
    expected = dequantize(reference.get_tensor(out["index"])[0], out)
    actual = adapter.predict(AudioWindow(x, 16000, 0, 0.975))
    np.testing.assert_allclose(actual.scores, expected, atol=1 / 256, rtol=0)


def test_inference_runs_with_network_disabled(adapters, monkeypatch):
    import socket
    def deny(*args, **kwargs):
        raise AssertionError("Inference attempted network access")
    monkeypatch.setattr(socket, "create_connection", deny)
    for adapter in adapters:
        result = adapter.predict(AudioWindow(np.zeros(16000, dtype=np.float32), 16000, 0, 1))
        assert np.isfinite(result.scores).all()


def test_yamnet_frontend_against_google():
    from vendor.yamnet import features, params
    p = params.Params()
    x = np.random.default_rng(5).normal(0, 0.1, 48000).astype(np.float32)
    actual, _ = patches(x, 48000)
    padded = features.pad_waveform(resample(x, 48000, 16000), p)
    _, expected = features.waveform_to_log_mel_spectrogram_patches(padded, p)
    np.testing.assert_allclose(actual, expected.numpy(), atol=2e-5, rtol=2e-5)


def test_efficientat_matches_official_forward(adapters):
    import torch
    from vendor.efficientat.models.mn.model import get_model
    from vendor.efficientat.models.preprocess import AugmentMelSTFT
    with contextlib.redirect_stdout(io.StringIO()):
        model = get_model(width_mult=0.4, pretrained_name=None).eval()
        mel = AugmentMelSTFT().eval()
    model.load_state_dict(torch.load(ROOT / "models/mn04_as_mAP_432.pt", map_location="cpu", weights_only=True))
    x = np.random.default_rng(7).normal(0, 0.05, 32000).astype(np.float32)
    with torch.inference_mode():
        spec = mel(torch.from_numpy(x[None]))
        logits, _ = model(spec.unsqueeze(1))
        expected = torch.sigmoid(logits)[0].numpy()
    actual = adapters[1].predict(AudioWindow(x, 32000, 0, 1))
    np.testing.assert_allclose(actual.scores, expected, atol=1e-7)
    np.testing.assert_allclose(actual.mel, spec[0].numpy(), atol=1e-7)


def test_verified_int8_against_original_google_weights(adapters):
    from vendor.yamnet import yamnet, params, features
    reference = ROOT / "models/yamnet-reference.h5"
    if not reference.exists():
        pytest.skip("Reference weights not downloaded")
    model = yamnet.yamnet_frames_model(params.Params())
    model.load_weights(str(reference))
    inputs = [(np.zeros(16000, dtype=np.float32), 16000)]
    audio = ROOT / "models/metro_station-paris.wav"
    if audio.exists():
        x, sr = sf.read(audio, dtype="float32")
        inputs.append((x[:sr * 10], sr))
    for x, sr in inputs:
        padded = features.pad_waveform(resample(x, sr, 16000), params.Params())
        expected = model(padded)[0].numpy().mean(axis=0)
        actual = adapters[0].predict(AudioWindow(x, sr, 0, len(x) / sr)).scores
        assert np.mean(np.abs(actual - expected)) < 0.02
        # PTQ with synthetic calibration can shift individual sigmoid scores substantially.
        # Mean error and Top-1 are regression checks; the measured maximum is in the audit report.
        assert np.max(np.abs(actual - expected)) < 0.55
        assert np.argmax(actual) == np.argmax(expected)


def test_published_int8_classifier_provenance_failure_is_detected():
    from vendor.yamnet import yamnet, params
    reference = ROOT / "models/yamnet-reference.h5"
    if not reference.exists() or not (ROOT / "models/yamnet.tflite").exists():
        pytest.skip("Audit artifacts not downloaded")
    model = yamnet.yamnet_frames_model(params.Params())
    model.load_weights(str(reference))
    adapter = YamnetAdapter(ROOT / "models", variant="published")
    expected = next(layer for layer in model.layers if layer.__class__.__name__ == "Dense").get_weights()[0].T
    tensor = next(t for t in adapter.interpreter.get_tensor_details()
                  if list(t["shape"]) == [521, 1024] and t["dtype"] == np.int8)
    q = tensor["quantization_parameters"]
    raw = adapter.interpreter.get_tensor(tensor["index"]).astype(np.float32)
    actual = (raw - float(q["zero_points"][0])) * float(q["scales"][0])
    assert abs(np.corrcoef(actual.ravel(), expected.ravel())[0, 1]) < 0.01
    assert not adapter.metadata["provenance_verified"]


def test_real_model_benchmark_and_evaluation(adapters, tmp_path):
    x = np.zeros(16000, dtype=np.float32)
    report = benchmark(adapters, AudioWindow(x, 16000, 0, 1), repeats=3, warmup=1)
    assert all(m["mean_ms"] > 0 for m in report["models"].values())
    assert report["process_peak_sampled_rss_bytes"] > 0
    audio = tmp_path / "silence.wav"
    sf.write(audio, x, 16000)
    annotations = tmp_path / "labels.json"
    annotations.write_text(json.dumps([{"file": "silence.wav", "mids": ["/m/028v0c"]}]))
    result = evaluate(adapters, annotations)
    assert result["files"] == 1
    assert len(result["models"]) == 2
    assert all(len(row["native_classes"]["per_class"]) in (521, 527) for row in result["models"].values())
    json.dumps(result, allow_nan=False)


def test_gui_file_pipeline_and_clean_close(app, fp32_adapters, tmp_path):
    adapters = fp32_adapters[:1]
    from src.ui.main_window import MainWindow
    audio = tmp_path / "stereo.flac"
    sf.write(audio, np.zeros((24000, 2), dtype=np.float32), 16000)
    window = MainWindow(Settings(window_seconds=1, hop_seconds=0.5, playback=False), auto_load=False)
    window.show()
    window.models_loaded(adapters)
    window.file_path = str(audio)
    window.source_combo.setCurrentIndex(2)
    errors = []
    window.bridge.error.connect(errors.append)
    window.start()
    assert window.engine is not None
    deadline = time.monotonic() + 15
    while window.engine is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not errors
    assert window.engine is None
    assert all(p.prediction is None and p.results.rowCount() == 0 for p in window.panels)
    assert window.traces[0]
    assert not hasattr(window, "history_table")
    assert not hasattr(window, "compare_table")
    assert window.class_table.rowCount() == 521
    window.tabs.setCurrentIndex(2)
    app.processEvents()
    window.close()
    app.processEvents()
    assert not window.tasks


def test_gui_loopback_idle_late_result_and_resume(app, fp32_adapters):
    adapters = fp32_adapters[:1]
    from src.audio import AudioBlock, CaptureSource
    from src.engine import Engine
    from src.ui.main_window import MainWindow

    window = MainWindow(Settings(window_seconds=1), auto_load=False)
    window.models_loaded(adapters)
    # No hardware is opened: exercise the same capture callback/dispatcher/GUI path.
    window.engine = Engine([], window.settings, lambda p: None, lambda e: None)
    window.source = CaptureSource(window.engine.push, rate=16000, loopback=True)
    engine = window.engine
    prediction = adapters[0].predict(AudioWindow(np.zeros(16000, dtype=np.float32), 16000, 0, 1))
    try:
        window.source._deliver(np.ones((800, 2), dtype=np.float32))
        window.receive(window.session, prediction)
        assert window.panels[0].prediction is prediction
        assert 0 < window.panels[0].results.rowCount() <= 5
        window.update_capture_display(engine.last_audio_at + 0.6)
        assert window.latest == [None]
        assert all(p.state.text() == "NO AUDIO" and p.results.rowCount() == 0 for p in window.panels)
        assert window.signals.rms_bar.value() == 0
        assert window.mel_images[0].image is None
        assert window.traces[0]

        # A slow result completing after capture stalls must not restore stale detections.
        engine.last_audio_at = time.monotonic() - 1
        window.receive(window.session, prediction)
        assert window.panels[0].prediction is None
        assert window.panels[0].state.text() == "NO AUDIO"
        # Resume changes epoch, invalidating old inference still in flight.
        window.source._last_delivery = time.monotonic() - 1
        window.source._deliver(np.ones((800, 2), dtype=np.float32))
        window.update_capture_display(time.monotonic())
        assert window.panels[0].state.text() == "BUFFERING"
        window.receive(window.session, prediction)
        assert window.panels[0].prediction is None
        from dataclasses import replace
        prediction = replace(prediction, window=AudioWindow(prediction.window.samples, 16000, 0.05, 1.05, window.source.epoch))
        window.receive(window.session, prediction)
        assert window.panels[0].prediction is prediction
        assert window.panels[0].state.text() == "● ACTIVE"
        window.stop()
        deadline = time.monotonic() + 5
        while window.tasks and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert window.engine is None
        window.receive(window.session, prediction)
        assert window.panels[0].prediction is None
    finally:
        if window.engine is not None and not window.tasks:
            engine.close()
            window.engine = None
        window.close()
        app.processEvents()
