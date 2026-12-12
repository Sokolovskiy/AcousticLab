"""Characterize current stale-result behavior without changing the application."""
import os
import time
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from src.audio import AudioWindow, CaptureSource, FileSource
from src.config import ROOT, Settings
from src.models.base import Prediction, load_labels


@pytest.fixture(scope='session')
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    from src.ui.main_window import MainWindow
    widget = MainWindow(Settings(), auto_load=False)
    adapter = SimpleNamespace(name='YAMNet FP32', labels=load_labels(ROOT/'models/yamnet_class_map.csv'),
        metadata=dict(precision='FP32', bytes=15296092, input='[N,96,64]', output='[N,521]', parameters=3752137))
    widget.adapters = [adapter]
    widget.panels[0].set_adapter(adapter)
    widget.latest = [None]
    widget.traces = [deque(maxlen=300)]
    widget._logged_thresholds = None
    widget._session_stopped = False
    yield widget
    widget.engine = None
    widget.source = None
    widget.close()
    app.processEvents()


def prediction(window, epoch=0):
    scores = np.zeros(521, dtype=np.float32)
    scores[0] = .8
    return Prediction(window.adapters[0].name, AudioWindow(np.zeros(46800),48000,0,.975,epoch),
                      scores,0,0,time.monotonic(),np.zeros((64,96)))


def test_old_session_is_rejected(window):
    window.receive(window.session-1, prediction(window))
    assert window.latest == [None]


def test_stopped_session_is_not_displayed(window):
    window._session_stopped = True
    window.receive(window.session, prediction(window))
    assert window.latest == [None]


def test_capture_old_epoch_is_not_displayed(window):
    window.source = CaptureSource(lambda block: None)
    window.engine = SimpleNamespace(source_activity=lambda *args: ('live',1))
    window.receive(window.session,prediction(window,0))
    assert window.latest == [None]


def test_file_old_epoch_can_be_displayed_observed_gap(window):
    # The live FileSource does not expose an epoch to receive; emulate a post-seek source.
    window.source = FileSource.__new__(FileSource)
    window.source.position = 10.
    p = prediction(window,0)
    window.receive(window.session,p)
    assert window.latest[0] is p
    assert window.panels[0].prediction is p


def test_disabled_panel_can_receive_queued_result_observed_gap(window):
    p = prediction(window)
    window.receive(window.session,p)
    window.panels[0].enable.setChecked(False)
    assert window.panels[0].prediction is p
    late = prediction(window)
    late.completed = p.completed + .1
    window.receive(window.session,late)
    assert window.latest[0] is late
    assert window.panels[0].state.text() == '● ACTIVE'


def test_topk_can_hide_accepted_multilabel_without_mutating_scores(window):
    p = prediction(window)
    p.scores[:7] = np.linspace(.9,.4,7)
    original = p.scores.copy()
    panel = window.panels[0]
    panel.set_prediction(p)
    assert panel.results.rowCount() == 5
    panel.k.setCurrentIndex(2)
    assert panel.results.rowCount() == 7
    panel.show_below.setChecked(True)
    assert panel.results.rowCount() == 521
    np.testing.assert_array_equal(p.scores,original)
