import json
import queue
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from src.audio import AudioBlock, AudioWindow, CaptureSource, FileSource, LatestQueue, WindowBuffer
from src.config import Settings
from src.dsp import levels, mono, resample, spectrum
from src.engine import Engine, InferenceWorker
from src.models.base import Adapter, ClassLabel, Prediction, load_labels
from src.models.yamnet import quantize, dequantize, patches
from src.research import compare_predictions, latency_statistics, load_dataset, multilabel_metrics


def test_stereo_downmix_and_resampling_frequency():
    rate = 48000
    t = np.arange(rate) / rate
    x = np.column_stack([np.sin(2 * np.pi * 1000 * t)] * 2)
    y = resample(x, rate, 16000)
    assert len(y) == 16000
    f, db = spectrum(y, 16000)
    assert abs(f[np.argmax(db)] - 1000) < 3
    assert abs(levels(y)[0] + 3.01) < 0.03
    with pytest.raises(ValueError):
        mono([np.nan])


def test_quantization_saturates_without_wrapping():
    detail = {"quantization": (0.25, -2), "dtype": np.int8}
    q = quantize(np.array([-1000, -1, 0, 1, 1000]), detail)
    assert q.tolist() == [-128, -6, -2, 2, 127]
    np.testing.assert_array_equal(dequantize(q[1:4], detail), [-1, 0, 1])
    with pytest.raises(ValueError):
        quantize([1], {"quantization": (0, 0), "dtype": np.int8})


def test_window_timestamps_and_gap_reset():
    buffer = WindowBuffer(1, 0.5)
    assert not buffer.push(AudioBlock(np.ones(50), 100, 0))[0]
    windows, gap = buffer.push(AudioBlock(np.ones(100), 100, 50))
    assert not gap
    assert [w.key for w in windows] == [(0, 0.0, 1.0), (0, 0.5, 1.5)]
    assert not windows[0].samples.flags.writeable
    windows, gap = buffer.push(AudioBlock(np.ones(100), 100, 200))
    assert gap and windows[0].key == (0, 2.0, 3.0)
    windows, gap = buffer.push(AudioBlock(np.ones(100), 100, 0, 1))
    assert gap and windows[0].key == (1, 0.0, 1.0)


@pytest.mark.parametrize("samples", [10, 50, 90, 99])
def test_short_file_flush_preserves_real_interval(samples):
    buffer = WindowBuffer(1, 0.1)
    buffer.push(AudioBlock(np.ones(samples), 100, 0))
    windows = buffer.finish()
    assert len(windows) == 1
    assert windows[0].key == (0, 0, samples / 100)
    assert len(windows[0].samples) == samples


def test_buffer_bounded_and_no_duplicate_final_window():
    buffer = WindowBuffer(1, 0.25)
    for i in range(200):
        buffer.push(AudioBlock(np.ones(25), 100, i * 25))
        assert len(buffer.data) <= 100
    assert buffer.finish() == []


def test_bounded_queue_retains_latest():
    q = LatestQueue(2)
    for i in range(10):
        q.put(i)
    assert q.dropped == 8
    assert [q.get(), q.get()] == [8, 9]
    q.queue.task_done()
    q.queue.task_done()
    assert q.queue.unfinished_tasks == 0


def test_dropped_audio_is_counted_in_actual_samples():
    q = LatestQueue(1)
    q.put(AudioBlock(np.ones(13), 100, 0))
    q.put(AudioBlock(np.ones(27), 100, 13))
    assert q.dropped_samples == 13


def test_capture_callback_overflow_starts_new_epoch():
    blocks = []
    source = CaptureSource(blocks.append)
    source._deliver(np.zeros((480, 2)))
    source._deliver(np.zeros((480, 2)), overflow=True)
    assert blocks[1].epoch != blocks[0].epoch
    assert blocks[1].discontinuity
    assert source.overflow_events == 1
    assert source.dropped_frames == 0  # Hardware loss count is unknown, not fabricated.


def test_loopback_resume_resets_context_without_inventing_silence(monkeypatch):
    from types import SimpleNamespace
    now = [10.0]
    monkeypatch.setattr("src.audio.time", SimpleNamespace(monotonic=lambda: now[0]))
    blocks = []
    source = CaptureSource(blocks.append, rate=100, loopback=True)
    buffer = WindowBuffer(1, 0.5)
    source._deliver(np.ones((50, 2)))
    buffer.push(blocks[-1])
    now[0] += 2
    source._deliver(np.ones((50, 2)))
    windows, gap = buffer.push(blocks[-1])
    assert gap and not windows
    assert blocks[0].epoch == 0 and blocks[1].epoch == 1
    assert source.position == 100  # Only the captured samples enter the timeline.
    assert source.overflow_events == 0
    now[0] += 0.1
    source._deliver(np.ones((50, 2)))
    windows, gap = buffer.push(blocks[-1])
    assert not gap and windows[0].key == (1, 0.5, 1.5)


def test_engine_distinguishes_absent_packets_from_captured_silence():
    engine = Engine([], Settings(), lambda result: None, lambda error: None)
    try:
        assert engine.source_activity()[0] == "waiting"
        assert engine.source_activity(engine.started_at + 0.6) == ("idle", None)
        engine.push(AudioBlock(np.zeros(512), 48000, 0, 3))
        received = engine.last_audio_at
        assert engine.source_activity(received + 0.1) == ("live", 3)
        assert engine.source_activity(received + 0.6) == ("idle", 3)
        engine.push(AudioBlock(np.zeros(512), 48000, 512, 4))
        assert engine.source_activity(engine.last_audio_at) == ("live", 4)
    finally:
        engine.close()


def test_live_defaults_use_one_complete_yamnet_patch_and_capture_time():
    settings = Settings()
    settings.validate()
    assert settings.window_seconds == 0.975
    assert settings.hop_seconds == 0.5
    assert settings.queue_size == 1
    buffer = WindowBuffer(settings.window_seconds, settings.hop_seconds)
    windows, _ = buffer.push(AudioBlock(np.zeros(48000), 48000, 0, received_at=50.0))
    assert windows[0].captured_at == pytest.approx(49.975)
    mel, padding = patches(windows[0].samples, windows[0].rate)
    assert mel.shape == (1, 96, 64) and padding == 0


def test_prediction_measures_time_waiting_for_processing():
    class TimedAdapter(Adapter):
        name = "test"
        labels = [ClassLabel(0, "/m/a", "A")]

        def preprocess(self, samples, rate):
            return np.zeros((1, 1)), 0

        def infer(self, features):
            return [0.2]

        def mel_image(self, features):
            return features

    captured = time.monotonic() - 0.25
    result = TimedAdapter().predict(AudioWindow(np.zeros(10), 10, 0, 1, captured_at=captured))
    assert result.queue_ms >= 250
    assert result.queue_ms < 1000
    assert result.total_ms < result.queue_ms


def test_slow_worker_takes_latest_pending_window():
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    results, errors = [], []

    class SlowAdapter:
        name = "slow"

        def predict(self, window):
            if window.start == 0:
                entered.set()
                release.wait(3)
            return Prediction(self.name, window, np.array([0.2]), 1, 1, time.monotonic(), np.zeros((1, 1)))

    def result(value):
        results.append(value.window.start)
        if len(results) == 2:
            done.set()

    worker = InferenceWorker(SlowAdapter(), result, errors.append, Settings().queue_size)
    try:
        worker.submit(AudioWindow(np.zeros(10), 10, 0, 1))
        assert entered.wait(2)
        for start in (1, 2, 3):
            worker.submit(AudioWindow(np.zeros(10), 10, start, start + 1))
        release.set()
        assert done.wait(2)
        assert results == [0, 3]
        assert worker.queue.dropped == 2
        assert not errors
    finally:
        release.set()
        worker.close()


@pytest.mark.parametrize("extension", ["wav", "mp3", "flac", "ogg"])
def test_audio_file_formats_decode(extension, tmp_path):
    path = tmp_path / ("sound." + extension)
    t = np.arange(16000) / 16000
    sf.write(path, np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.1, 16000)
    audio, rate = sf.read(path, dtype="float32")
    assert rate == 16000
    assert len(audio) >= 15900
    f, db = spectrum(audio, rate)
    assert abs(f[np.argmax(db)] - 440) < 3


def test_model_workers_independent_and_shutdown():
    release, fast = threading.Event(), threading.Event()
    got = []

    class Adapter:
        def __init__(self, name, wait=False):
            self.name, self.wait = name, wait

        def predict(self, window):
            if self.wait:
                release.wait(3)
            else:
                fast.set()
            return Prediction(self.name, window, np.array([0.4]), 1, 2, time.monotonic(), np.zeros((1, 1)))

    errors = []
    engine = Engine([Adapter("slow", True), Adapter("fast")], Settings(window_seconds=1, hop_seconds=1), got.append, errors.append)
    try:
        engine.push(AudioBlock(np.zeros(16000), 16000, 0))
        assert fast.wait(2), "Slow adapter blocked the fast adapter"
        assert not errors
    finally:
        release.set()
        engine.close()
    assert not engine.thread.is_alive()
    assert all(not w.thread.is_alive() for w in engine.workers)


def test_file_source_pause_seek_stereo_and_shutdown(tmp_path):
    path = tmp_path / "test.wav"
    sf.write(path, np.zeros((32000, 2)), 16000)
    blocks = []
    source = FileSource(path, blocks.append, playback=False)
    source.paused = True
    source.start()
    time.sleep(0.08)
    assert not blocks
    source.seek(1)
    source.paused = False
    deadline = time.monotonic() + 2
    while len(blocks) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    source.close()
    assert blocks[0].start_sample == 16000
    assert blocks[0].epoch == 1
    assert blocks[0].samples.shape[1] == 2
    assert not source.thread.is_alive()


def test_yamnet_patch_duration_and_padding():
    features, padding = patches(np.zeros(16000), 16000)
    assert features.shape == (2, 96, 64)
    assert padding == pytest.approx(0.455)
    np.testing.assert_allclose(features, np.log(0.001), atol=1e-6)


def test_mid_alignment_rejects_different_intervals():
    labels = [ClassLabel(0, "/m/a", "One"), ClassLabel(1, "/m/b", "Two")]
    reversed_labels = [ClassLabel(0, "/m/b", "Two"), ClassLabel(1, "/m/a", "One")]
    window = AudioWindow(np.zeros(10), 10, 0, 1)
    a = Prediction("a", window, np.array([0.8, 0.2]), 1, 1, 0, np.zeros((2, 2)))
    b = Prediction("b", window, np.array([0.2, 0.8]), 1, 1, 0, np.zeros((2, 2)))
    assert compare_predictions(a, b, labels, reversed_labels)["top1_agreement"]
    b.window = AudioWindow(np.zeros(10), 10, 1, 2)
    assert not compare_predictions(a, b, labels, reversed_labels)["synchronized"]


def test_latency_statistics():
    result = latency_statistics([10, 20, 30, 40, 50])
    assert result["mean_ms"] == 30
    assert result["p50_ms"] == 30
    assert result["p95_ms"] == 48
    assert result["p99_ms"] == pytest.approx(49.6)


def test_multilabel_metrics_with_known_errors():
    labels = [ClassLabel(0, "/m/a", "A"), ClassLabel(1, "/m/b", "B")]
    truth = [[1, 0], [1, 1], [0, 1]]
    scores = [[0.9, 0.1], [0.8, 0.4], [0.7, 0.9]]
    report = multilabel_metrics(truth, scores, labels, 0.5)
    assert report["precision_micro"] == pytest.approx(0.75)
    assert report["recall_micro"] == pytest.approx(0.75)
    assert report["f1_micro"] == pytest.approx(0.75)
    assert report["mAP_supported_classes"] == 1
    report = multilabel_metrics([[0, 0]], [[0.1, 0.1]], labels)
    assert report["mAP_supported_classes"] is None
    assert report["per_class"][0]["ap"] is None


def test_settings_roundtrip_and_validation(tmp_path):
    path = tmp_path / "settings.json"
    settings = Settings(window_seconds=2, threshold=0.6, yamnet_variant="improved")
    settings.save(path)
    assert Settings.load(path) == settings
    with pytest.raises(ValueError):
        Settings(hop_seconds=40).save(path)


def test_labels_and_annotation_import(tmp_path):
    audio = tmp_path / "clip.wav"
    sf.write(audio, np.zeros(16000), 16000)
    path = tmp_path / "truth.csv"
    path.write_text('file,mids\nclip.wav,/m/a;/m/b\n', encoding="utf-8")
    assert load_dataset(path) == [(audio.resolve(), {"/m/a", "/m/b"})]
    invalid = tmp_path / "labels.csv"
    invalid.write_text("index,mid,display_name\n1,/m/a,A\n")
    with pytest.raises(ValueError):
        load_labels(invalid, 1)
