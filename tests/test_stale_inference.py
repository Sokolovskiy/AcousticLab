"""Deterministic lifecycle regressions using synthetic scores and controlled events."""
from collections import deque
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from PySide6 import QtCore

from src.audio import AudioWindow, CaptureSource, FileSource
from src.config import ROOT, Settings
from src.engine import InferenceWorker
from src.models.base import Prediction, load_labels


@pytest.fixture
def window(app):
    from src.ui.main_window import MainWindow
    widget = MainWindow(Settings(), auto_load=False)
    widget.timer.stop()
    adapter = SimpleNamespace(name='Synthetic A', labels=load_labels(ROOT/'models/yamnet_class_map.csv'),
        metadata=dict(precision='FP32', bytes=1, input='synthetic', output='[521]', parameters=1))
    widget.models_loaded([adapter])
    widget._logged_thresholds = None
    yield widget
    widget.source = widget.engine = None
    widget.close()
    app.processEvents()


def prediction(window, epoch=0, generation=None, index=0, end=1.):
    scores = np.zeros(521, dtype=np.float32)
    scores[0] = .8
    return Prediction(window.adapters[index].name,
        AudioWindow(np.zeros(16000), 16000, end-1, end, epoch),
        scores, 0, 0, end, np.full((64, 96), end),
        generation=window.panels[index].processing_generation if generation is None else generation)


def table_values(table):
    return tuple(tuple(table.item(r, c).text() if table.item(r, c) else None
                       for c in range(table.columnCount())) for r in range(table.rowCount()))


def snapshot(window):
    return (tuple(id(p) for p in window.latest),
        tuple(tuple(id(p) for p in trace) for trace in window.traces),
        tuple((id(p.prediction), p.state.text(), p.top1.text(), p.timing.text(), p.stable.text(),
               tuple((end, scores.tobytes()) for end, scores in p.summary.entries),
               tuple(p.completed_times), table_values(p.results)) for p in window.panels),
        table_values(window.class_table), window._logged_thresholds,
        tuple(None if im.image is None else im.image.tobytes() for im in window.mel_images),
        tuple(None if v is None else v.tobytes() for v in window.class_curve.getData()),
        window.journal.path.read_bytes())


def reject(window, p, session=None):
    before = snapshot(window)
    window.receive(window.session if session is None else session, p)
    assert snapshot(window) == before


def test_current_result(window):
    p = prediction(window)
    window.receive(window.session, p)
    assert window.latest[0] is p
    assert window.panels[0].prediction is p
    assert window.panels[0].results.rowCount() == 1
    assert list(window.traces[0]) == [p]
    np.testing.assert_array_equal(window.mel_images[0].image, p.mel)


@pytest.fixture
def file_source(tmp_path):
    path = tmp_path/'synthetic.wav'
    sf.write(path, np.zeros(32000), 16000)
    return FileSource(path, lambda b: None, playback=False)


def test_seek_during_inference_and_repeated_seeks(window, file_source):
    window.source = file_source
    old = prediction(window)
    file_source.seek(.5)
    reject(window, old)
    intermediate = prediction(window, epoch=file_source.epoch)
    file_source.seek(1.)
    file_source.seek(.25)
    reject(window, old)
    reject(window, intermediate)
    current = prediction(window, epoch=file_source.epoch, end=2)
    window.receive(window.session, current)
    assert window.latest[0] is current
    reject(window, old)
    reject(window, intermediate)


def test_file_decoder_uses_requested_epoch(file_source):
    blocks = []
    def deliver(block):
        blocks.append(block)
        if len(blocks) == 1:
            file_source.seek(.1)
            file_source.seek(.2)
        else:
            file_source._stop.set()
    file_source.callback = deliver
    file_source._run()
    assert [b.epoch for b in blocks] == [0, 2]
    assert blocks[1].start_sample == 3200


def test_disabled_inflight_result(window):
    p = prediction(window)
    window.receive(window.session, p)
    late = prediction(window, end=2)
    window.panels[0].enable.setChecked(False)
    reject(window, late)
    assert window.panels[0].state.text() == 'DISABLED'


def test_disabled_queued_qt_signal(window, app):
    window.bridge.prediction.disconnect(window.receive)
    window.bridge.prediction.connect(window.receive, QtCore.Qt.ConnectionType.QueuedConnection)
    window.bridge.prediction.emit(window.session, prediction(window))
    window.panels[0].enable.setChecked(False)
    before = snapshot(window)
    app.processEvents()
    assert snapshot(window) == before


def test_reenable_rejects_queued_previous_generation(window, app):
    window.bridge.prediction.disconnect(window.receive)
    window.bridge.prediction.connect(window.receive, QtCore.Qt.ConnectionType.QueuedConnection)
    old = prediction(window)
    window.bridge.prediction.emit(window.session, old)
    for _ in range(3):
        window.panels[0].enable.setChecked(False)
        window.panels[0].enable.setChecked(True)
    before = snapshot(window)
    app.processEvents()
    assert snapshot(window) == before
    current = prediction(window, end=2)
    window.receive(window.session, current)
    assert window.latest[0] is current
    reject(window, old)


@pytest.mark.parametrize('loopback', [False, True])
@pytest.mark.parametrize('state,epoch', [('live', 1), ('idle', 0)])
def test_capture_context_rejected_without_mutation(window, loopback, state, epoch):
    window.source = CaptureSource(lambda b: None, loopback=loopback)
    window.engine = SimpleNamespace(source_activity=lambda *args: (state, epoch))
    reject(window, prediction(window))
    window.engine.source_activity = lambda *args: ('live', 2)
    current = prediction(window, epoch=2)
    window.receive(window.session, current)
    assert window.latest[0] is current


def test_stop_and_restart(window, file_source, monkeypatch):
    class FakeEngine:
        def __init__(self, adapters, settings, on_result, on_error):
            self.workers = [SimpleNamespace(enabled=True, generation=0)]
        def push(self, block):
            pass
        def close(self):
            pass
    import src.ui.main_window as module
    monkeypatch.setattr(module, 'Engine', FakeEngine)
    monkeypatch.setattr(FileSource, 'start', lambda self: None)
    monkeypatch.setattr(window, 'task', lambda work, done: done(work(lambda message: None, None)))
    window.source_combo.setCurrentIndex(2)
    window.file_path = file_source.path
    window.start()
    first_session = window.session
    old = prediction(window)
    window.receive(first_session, old)
    window.stop()
    reject(window, old)
    window.start()
    assert window.session != first_session
    reject(window, old, first_session)
    current = prediction(window, end=2)
    window.receive(window.session, current)
    assert window.latest[0] is current
    window.stop()


def test_multiple_panels_are_independent(window):
    from src.ui.widgets import ModelPanel
    import pyqtgraph as pg
    other = SimpleNamespace(**vars(window.adapters[0]))
    other.name = 'Synthetic B'
    window.adapters.append(other)
    panel = ModelPanel('Synthetic B', '#439eff', window.settings)
    panel.set_adapter(other)
    panel.toggled.connect(lambda enabled: window.toggle_model(1, enabled))
    window.panels.append(panel)
    window.latest.append(None)
    window.traces.append(deque(maxlen=300))
    window.mel_images.append(pg.ImageItem())
    plot = pg.PlotWidget()
    window.mel_plots.append(plot)
    first, second = prediction(window), prediction(window, index=1)
    window.panels[0].enable.setChecked(False)
    reject(window, first)
    window.receive(window.session, second)
    assert window.latest[1] is second
    window.panels[0].enable.setChecked(True)
    reject(window, first)
    assert window.latest[1] is second
    plot.close()
    panel.close()


def test_worker_generation_bound_at_submission():
    entered, release, completed = Event(), Event(), Event()
    results, errors = [], []
    calls = []
    class Adapter:
        name = 'Synthetic worker'
        def predict(self, window):
            calls.append(window)
            if len(calls) == 1:
                entered.set()
                assert release.wait(5)
            return Prediction(self.name, window, np.array([.8]), 0, 0, len(calls), np.zeros((1, 1)))
    def receive(p):
        results.append(p)
        completed.set()
    worker = InferenceWorker(Adapter(), receive, errors.append)
    audio = AudioWindow(np.zeros(10), 10, 0, 1)
    try:
        worker.submit(audio)
        assert entered.wait(5)
        worker.submit(audio)
        worker.enabled = False
        worker.enabled = True
        worker.submit(audio)
        release.set()
        assert completed.wait(5)
        assert not errors
        assert len(results) == 1
        assert results[0].generation == worker.generation == 2
        assert len(calls) == 2
    finally:
        release.set()
        worker.close()



def test_real_worker_queued_signal_survives_toggle_safely(window, app):
    delivered = Event()
    class Adapter:
        name = window.adapters[0].name
        def predict(self, audio):
            return prediction(window)
    def deliver(p):
        window.bridge.prediction.emit(window.session, p)
        delivered.set()
    worker = InferenceWorker(Adapter(), deliver, lambda error: pytest.fail(error))
    window.engine = SimpleNamespace(workers=[worker])
    try:
        worker.submit(AudioWindow(np.zeros(10), 10, 0, 1))
        assert delivered.wait(5)
        window.panels[0].enable.setChecked(False)
        window.panels[0].enable.setChecked(True)
        assert window.panels[0].processing_generation == worker.generation == 2
        before = snapshot(window)
        app.processEvents()
        assert snapshot(window) == before
        delivered.clear()
        worker.submit(AudioWindow(np.zeros(10), 10, 0, 1))
        assert delivered.wait(5)
        app.processEvents()
        assert window.latest[0].generation == 2
        assert window.panels[0].state.text() == '● ACTIVE'
    finally:
        worker.close()
        window.engine = None
