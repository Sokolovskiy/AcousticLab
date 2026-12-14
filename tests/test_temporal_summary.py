"""Deterministic temporal rules and integration with accepted live results."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.models.base import ClassLabel, load_labels
from src.models.catalog import EXTENDED_DIRECTORY
from src.temporal_summary import TemporalSummary
from test_stale_inference import window, prediction, file_source


def sample(end, scores, epoch=0, generation=0):
    return SimpleNamespace(window=SimpleNamespace(end=end, epoch=epoch),
                           scores=np.asarray(scores, dtype=np.float32), generation=generation)


def summary(size=2):
    return TemporalSummary([ClassLabel(i, str(i), str(i)) for i in range(size)])


def test_startup_spike_and_no_candidate():
    buffer = summary()
    buffer.add(sample(1, [1, 0]))
    assert buffer.result(.3).count == 1
    assert buffer.result(.3).index is None
    buffer.add(sample(1.5, [0, 0]))
    assert buffer.result(.3).index is None
    buffer.add(sample(2, [0, 0]))
    assert buffer.result(.3).index is None


def test_repeat_tie_dominance_and_per_class_thresholds():
    buffer = summary()
    for end in [1, 1.5]:
        buffer.add(sample(end, [.8, .8]))
    assert buffer.result(.5).index == 0
    assert buffer.result(np.array([.9, .5])).index == 1
    for end in [2, 2.5, 3, 3.5, 4]:
        buffer.add(sample(end, [0, 1]))
    assert buffer.result(.5).index == 1


def test_majority_rounds_up_and_mean_is_required():
    buffer = summary()
    for end, scores in enumerate([[1, 1], [1, 1], [0, 0], [0, 0], [0, 0]]):
        buffer.add(sample(end / 2, scores))
    assert buffer.result(.3).index is None
    buffer.clear()
    for end, score in enumerate([.5, .5, 0]):
        buffer.add(sample(end, [score, 0]))
    assert buffer.result(.5).index is None


def test_exact_boundary_missing_windows_and_preliminary():
    buffer = summary()
    buffer.add(sample(1, [.8, 0]))
    buffer.add(sample(3.999, [.8, 0]))
    assert buffer.result(.5).preliminary
    assert buffer.result(.5).count == 2
    buffer.add(sample(4, [.8, 0]))
    assert not buffer.result(.5).preliminary
    assert [end for end, _ in buffer.entries] == [3.999, 4]
    buffer.add(sample(8, [.8, 0]))
    assert buffer.result(.5).count == 1
    assert buffer.result(.5).index is None


def test_context_duplicates_and_independent_buffers():
    first, second = summary(), summary()
    first.add(sample(1, [.8, 0]))
    second.add(sample(1, [0, .9]))
    assert not first.add(sample(1, [0, 1]))
    assert not first.add(sample(.5, [0, 1]))
    first.add(sample(2, [.8, 0], epoch=1))
    assert len(first.entries) == 1
    assert not first.add(sample(3, [1, 1], epoch=0))
    first.add(sample(3, [.8, 0], epoch=1, generation=1))
    assert len(first.entries) == 1
    first.clear()
    assert not first.entries
    np.testing.assert_array_equal(second.entries[0][1], [0, np.float32(.9)])


def test_extended_scores_and_class_map_unchanged():
    labels = load_labels(EXTENDED_DIRECTORY / 'yamnet_extended_class_map.csv')
    buffer = TemporalSummary(labels)
    scores = np.linspace(0, 1, 522, dtype=np.float32)
    original = scores.copy()
    buffer.add(sample(1, scores))
    buffer.add(sample(1.5, scores))
    assert buffer.labels == tuple(labels)
    assert len(buffer.labels) == 522
    np.testing.assert_array_equal(scores, original)
    np.testing.assert_array_equal(buffer.entries[0][1], original)
    scores[:] = 0
    np.testing.assert_array_equal(buffer.entries[0][1], original)
    assert buffer.result(.5).index == 521


def test_ui_current_short_event_and_duplicate_rejection(window):
    panel = window.panels[0]
    first = prediction(window)
    window.receive(window.session, first)
    assert 'Накопичення' in panel.stable.text()
    assert panel.adapter.labels[0].name in panel.top1.text()
    second = prediction(window, end=1.5)
    second.scores[:] = 0
    window.receive(window.session, second)
    assert 'Недостатньо підтвердження' in panel.stable.text()
    for rejected in [first, second, prediction(window, end=1.25)]:
        window.receive(window.session, rejected)
    assert window.latest[0] is second
    assert len(panel.summary.entries) == 2
    assert len(window.traces[0]) == 2
    third = prediction(window, end=2)
    window.receive(window.session, third)
    assert 'score' in panel.stable.text()
    assert 'попередній' in panel.stable.text()
    assert panel.prediction is third
    np.testing.assert_array_equal(third.scores, prediction(window).scores)


@pytest.mark.parametrize('action', ['seek', 'pause', 'disable', 'replace', 'source', 'stop', 'idle'])
def test_interruption_clears_summary(window, file_source, action, monkeypatch):
    panel = window.panels[0]
    window.receive(window.session, prediction(window))
    assert len(panel.summary.entries) == 1
    window.source = file_source
    if action == 'seek':
        window.seek_file()
    elif action == 'pause':
        old = prediction(window)
        window.pause()
        window.receive(window.session, old)
        window.pause()
        window.receive(window.session, old)
    elif action == 'disable':
        panel.enable.setChecked(False)
        panel.enable.setChecked(True)
    elif action == 'replace':
        window.models_loaded(window.adapters)
    elif action == 'source':
        window.source = None
        window.refresh_devices()
    elif action == 'stop':
        window.engine = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr(window, 'task', lambda work, done: done(work(lambda msg: None, None)))
        window.stop()
    else:
        from src.audio import CaptureSource
        window.source = CaptureSource(lambda block: None)
        window.engine = SimpleNamespace(source_activity=lambda now: ('idle', 0))
        window.update_capture_display(10)
    assert not panel.summary.entries
    assert 'Накопичення' in panel.stable.text()


def test_new_epoch_resets_summary(window, file_source):
    window.source = file_source
    window.receive(window.session, prediction(window))
    file_source.seek(.25)
    current = prediction(window, epoch=file_source.epoch, end=1.25)
    window.receive(window.session, current)
    assert len(window.panels[0].summary.entries) == 1
    assert window.panels[0].summary.first_end == 1.25


@pytest.mark.parametrize('key', ['extended_fp32', 'extended_int8', 'extended_fp16',
                                  'extended_int16x8', 'extended_qat_int8'])
def test_actual_extended_formats_summary_keeps_current_outputs(app, key):
    from src.audio import AudioWindow
    from src.config import Settings
    from src.models.catalog import load_model
    from src.ui.widgets import ModelPanel
    adapter = load_model(key, Settings(), manual_selection=True)
    panel = ModelPanel(adapter.name, '#439eff', Settings())
    try:
        panel.set_adapter(adapter)
        panel.k.setCurrentIndex(2)
        panel.show_below.setChecked(True)
        for end in [.975, 1.475]:
            p = adapter.predict(AudioWindow(np.zeros(15600, np.float32), 16000, end - .975, end))
            original = p.scores.copy()
            panel.set_prediction(p)
            assert panel.prediction is p
            assert panel.results.rowCount() == 522
            assert panel.summary.labels == tuple(adapter.labels)
            np.testing.assert_array_equal(panel.summary.entries[-1][1], original)
            np.testing.assert_array_equal(p.scores, original)
        assert len(panel.summary.entries) == 2
        assert 'score' in panel.stable.text() or 'Недостатньо' in panel.stable.text()
    finally:
        panel.close()


def test_pause_invalidates_inflight_generation(window, file_source):
    from src.engine import InferenceWorker
    worker = InferenceWorker(SimpleNamespace(name='Idle test worker'), lambda p: None, lambda e: None)
    window.source = file_source
    window.engine = SimpleNamespace(workers=[worker])
    try:
        old = prediction(window)
        window.receive(window.session, old)
        window.pause()
        assert not worker.enabled
        assert worker.generation == window.panels[0].processing_generation == 1
        window.pause()
        assert worker.enabled
        assert worker.generation == window.panels[0].processing_generation == 2
        window.receive(window.session, old)
        assert not window.panels[0].summary.entries
        current = prediction(window, epoch=file_source.epoch)
        window.receive(window.session, current)
        assert len(window.panels[0].summary.entries) == 1
    finally:
        worker.close()
        window.engine = None
