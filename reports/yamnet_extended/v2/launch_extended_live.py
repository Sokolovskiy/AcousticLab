"""Open the existing UI with Extended FP32 selected; user starts capture."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from src.ui.main_window import MainWindow

app = QApplication(sys.argv)
app.setFont(QFont('Segoe UI', 10))
app.setApplicationName('Acoustic Model Lab')
app.setOrganizationName('AcousticLab')
window = MainWindow(auto_load=False)
window.model_choice.setCurrentIndex(window.model_choice.findData('extended_fp32'))
window.source_combo.setCurrentIndex(1)
window.show()
QTimer.singleShot(100, window.load_models)
def ready():
    if window.adapters and not window.tasks:
        print(f'READY: {window.adapters[0].name}; classes={len(window.adapters[0].labels)}; '
              f'Start enabled={window.start_button.isEnabled()}; source={window.source_combo.currentText()}', flush=True)
        timer.stop()
timer = QTimer()
timer.timeout.connect(ready)
timer.start(500)
sys.exit(app.exec())
