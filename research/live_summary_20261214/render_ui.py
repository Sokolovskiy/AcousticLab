"""Render the live panel without starting audio capture or changing saved settings."""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication
from src.audio import AudioWindow
from src.config import Settings
from src.models.catalog import load_model
from src.ui.main_window import MainWindow

app = QApplication([])
for font in ('segoeui.ttf', 'seguisb.ttf', 'seguisym.ttf'):
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/' + font)
app.setFont(QFont('Segoe UI', 10))
widget = MainWindow(Settings(), auto_load=False)
widget.timer.stop()
adapter = load_model('extended_fp32', Settings(), manual_selection=True)
widget.models_loaded([adapter])
for end in [.975, 1.475, 1.975, 2.475, 2.975, 3.475, 3.975]:
    widget.receive(widget.session, adapter.predict(AudioWindow(np.zeros(15600, np.float32),
                                                              16000, end - .975, end)))
widget.show()
app.processEvents()
widget.grab().save(str(Path(__file__).with_name('ui.png')))
widget.close()
