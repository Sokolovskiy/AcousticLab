from dataclasses import asdict

from PySide6 import QtWidgets as W
from src.config import Settings


class SettingsDialog(W.QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Acoustic Model Lab — Settings")
        self.resize(620, 470)
        self.settings = settings
        self.fields = {}
        layout = W.QVBoxLayout(self)
        tabs = W.QTabWidget()
        layout.addWidget(tabs)
        for name in ("Audio", "Visualization", "YAMNet", "Performance", "Models"):
            page = W.QWidget()
            form = W.QFormLayout(page)
            form.setSpacing(15)
            tabs.addTab(page, name)
            if name == "Audio":
                combo = W.QComboBox()
                combo.addItems(["16000", "32000", "44100", "48000", "96000"])
                self.fields["sample_rate"] = combo
                form.addRow("Microphone sample rate", combo)
                self.spin(form, "window_seconds", "Source window (s)", 0.975, 30, True)
                self.spin(form, "hop_seconds", "Analysis hop (s)", 0.1, 30, True)
                calibrated = W.QCheckBox("Use validated live thresholds when the audio window matches")
                self.fields["live_calibration"] = calibrated
                form.addRow(calibrated)
                form.addRow(W.QLabel("Live default: 0.975 s context, 0.5 s hop (2 updates/s).\nLonger windows retain old sounds longer and delay event changes."))
                playback = W.QCheckBox("Play imported files through default output")
                self.fields["playback"] = playback
                form.addRow(playback)
            elif name == "Visualization":
                self.spin(form, "plot_fps", "Maximum display refresh (Hz)", 1, 60)
                form.addRow(W.QLabel("Waveform / FFT / spectrogram use actual source PCM.\nDisplay length: last 2 seconds."))
            elif name == "YAMNet":
                self.spin(form, "yamnet_live_threshold", "Manual / unvalidated classes threshold", 0.001, 0.999, True)
                form.addRow(W.QLabel("Improved YAMNet INT8 · 4.04 MB · 521 classes\nLive threshold: 0.085 (validated on 103 classes)."))
                form.addRow(W.QLabel("Locked to the original Google front end:\n16 kHz mono · 400-sample periodic Hann · 160 hop\n512 FFT magnitude · 64 HTK mel bands, 125–7500 Hz\nlog(mel + 0.001) · 96-frame patches · 48-frame hop\nPatch scores are averaged across the source window.\nFinal incomplete patches are padded with silence."))
            elif name == "Performance":
                self.spin(form, "tflite_threads", "YAMNet TFLite CPU threads", 1, 32)
                form.addRow(W.QLabel("TFLite thread settings apply when the model is initialized."))
                self.spin(form, "queue_size", "Pending windows per model", 1, 8)
                self.spin(form, "threshold", "Evaluation score threshold", 0.01, 0.99, True)
                form.addRow(W.QLabel("Disabling inference keeps weights loaded in process RAM.\nThresholds are model scores, not calibrated probabilities."))
            else:
                field = W.QLineEdit()
                self.fields["cache_dir"] = field
                form.addRow("Local weights cache", field)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Save |
                                     W.QDialogButtonBox.StandardButton.Cancel |
                                     W.QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        buttons.button(W.QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(lambda: self.fill(Settings()))
        layout.addWidget(buttons)
        self.fill(settings)

    def spin(self, form, key, title, low, high, floating=False):
        field = W.QDoubleSpinBox() if floating else W.QSpinBox()
        field.setRange(low, high)
        if floating:
            field.setDecimals(3 if key == "window_seconds" or "threshold" in key else 2)
        self.fields[key] = field
        form.addRow(title, field)

    def fill(self, settings):
        for key, value in asdict(settings).items():
            field = self.fields.get(key)
            if isinstance(field, W.QComboBox):
                if key == "yamnet_variant":
                    field.setCurrentIndex(field.findData(value))
                else:
                    field.setCurrentText(str(value))
            elif isinstance(field, W.QCheckBox):
                field.setChecked(value)
            elif isinstance(field, W.QLineEdit):
                field.setText(value)
            elif field:
                field.setValue(value)

    def save(self):
        values = asdict(self.settings)
        for key, field in self.fields.items():
            if isinstance(field, W.QComboBox):
                values[key] = field.currentData() if key == "yamnet_variant" else int(field.currentText())
            elif isinstance(field, W.QCheckBox):
                values[key] = field.isChecked()
            elif isinstance(field, W.QLineEdit):
                values[key] = field.text()
            else:
                values[key] = field.value()
        try:
            self.result_settings = Settings(**values)
            self.result_settings.save()
        except (ValueError, OSError) as exc:
            W.QMessageBox.warning(self, "Invalid settings", str(exc))
            return
        self.accept()
