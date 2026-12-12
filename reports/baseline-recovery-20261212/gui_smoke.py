"""Exercise baseline file analysis without opening audio hardware."""
import os
from pathlib import Path
import sys
import time
import json

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication
from src.config import Settings
from src.models.catalog import load_model
from src.session_log import SessionJournal
from src.ui import main_window

out = Path(__file__).resolve().parent / 'gui-final'
out.mkdir(exist_ok=True)
main_window.SessionJournal = lambda settings: SessionJournal(settings, out / 'sessions')
main_window.input_devices = lambda loopback=False: []
app = QApplication([])
for font in ('segoeui.ttf', 'seguisb.ttf', 'seguisym.ttf'):
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/' + font)
app.setFont(QFont('Segoe UI', 10))
window = main_window.MainWindow(Settings(playback=False), auto_load=False)
errors = []
window.show_error = errors.append
window.models_loaded([load_model(window.model_choice.currentData(), window.settings)])
window.set_busy(False)
window.file_path = str(ROOT / 'research/yamnet_extended/datasets/processed/DRONE_028.wav')
window.source_combo.setCurrentIndex(2)
window.show()
app.processEvents()
window.start()
deadline = time.monotonic() + 15
while len(window.traces[0]) < 2 and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(.01)
assert len(window.traces[0]) >= 2 and not errors, errors
window.grab().save(str(out / 'baseline-gui.png'))
window.panels[0].show_below.setChecked(True)
window.panels[0].k.setCurrentIndex(1)
window.pause()
window.pause()
window.stop()
while window.tasks and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(.01)
assert window.engine is None and not errors, errors
window.tabs.setCurrentIndex(window.tabs.count() - 1)
app.processEvents()
window.grab().save(str(out / 'model-details-gui.png'))
window.close()
app.processEvents()
rows = [json.loads(s) for s in window.journal.path.read_text(encoding='utf-8').splitlines()]
assert {'capture_configuration', 'capture_started', 'effective_thresholds', 'capture_stop_requested'} <= {r['event'] for r in rows}
(out / 'smoke.json').write_text(json.dumps(dict(default=window.model_choice.currentData(),
    models=[a.metadata for a in window.adapters], predictions=len(window.traces[0]), errors=errors,
    journal=str(window.journal.path), events=[r['event'] for r in rows]), indent=2), encoding='utf-8')
print('GUI file session and journal verified.')
