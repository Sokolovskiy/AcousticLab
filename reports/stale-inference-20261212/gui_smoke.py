"""Render and exercise the real GUI with synthetic predictions, without audio hardware."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.audio import AudioWindow
from src.config import Settings
from src.models.base import Prediction, load_labels
from src.ui.main_window import MainWindow

app = QApplication.instance() or QApplication([])
window = MainWindow(Settings(), auto_load=False)
window.timer.stop()
adapter = SimpleNamespace(name='Synthetic GUI smoke', labels=load_labels(ROOT/'models/yamnet_class_map.csv'),
    metadata=dict(precision='FP32', bytes=1, input='synthetic', output='[521]', parameters=1))
window.models_loaded([adapter])
window.show()
app.processEvents()
scores = np.zeros(521, dtype=np.float32)
scores[0] = .8
def prediction(end):
    return Prediction(adapter.name, AudioWindow(np.zeros(16000), 16000, end-1, end),
        scores, 0, 0, end, np.zeros((64, 96)), generation=window.panels[0].processing_generation)
p = prediction(1)
window.receive(window.session, p)
assert window.panels[0].results.rowCount() == 1
old = prediction(2)
window.panels[0].enable.setChecked(False)
window.receive(window.session, old)
assert window.panels[0].state.text() == 'DISABLED'
window.panels[0].enable.setChecked(True)
window.receive(window.session, old)
assert window.latest[0] is p
fresh = prediction(3)
window.receive(window.session, fresh)
assert window.latest[0] is fresh
for index in range(window.tabs.count()):
    window.tabs.setCurrentIndex(index)
    app.processEvents()
window.tabs.setCurrentIndex(0)
app.processEvents()
assert window.grab().save(str(Path(__file__).with_name('gui-smoke.png')))
window.close()
app.processEvents()
print(json.dumps(dict(passed=True, platform=app.platformName(), hardware_audio=False,
    synthetic=True, tabs=window.tabs.count(), scenario='render, disable, enable, stale rejection, fresh result, close')))
