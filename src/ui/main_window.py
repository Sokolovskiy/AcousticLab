from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import psutil
import pyqtgraph as pg
import soundfile as sf
from PySide6 import QtCore, QtWidgets as W

from src.audio import AudioWindow, CaptureSource, FileSource, input_devices
from src.config import Settings
from src.session_log import SessionJournal
from src.engine import Engine
from src.models.manager import sha256
from src.models.catalog import MODEL_OPTIONS, load_model
from src.models.yamnet_improved import ImprovedYamnetAdapter, improved_available, ensure_improved_cache, DIRECTORY, MODEL
from src.research import benchmark, evaluate
from src.ui.settings_dialog import SettingsDialog
from src.ui.theme import STYLE
from src.ui.widgets import ModelPanel, SignalView, label, plot, populate, table


class Task(QtCore.QThread):
    result = QtCore.Signal(object)
    error = QtCore.Signal(str)
    progress = QtCore.Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function
        self.cancel = threading.Event()

    def run(self):
        try:
            self.result.emit(self.function(self.progress.emit, self.cancel))
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")


class Bridge(QtCore.QObject):
    prediction = QtCore.Signal(int, object)
    error = QtCore.Signal(str)


class MainWindow(W.QMainWindow):
    def __init__(self, settings=None, auto_load=True):
        super().__init__()
        self.settings = settings or Settings.load()
        self.journal = SessionJournal(self.settings)
        self.capture_id = None
        self._logged_thresholds = None
        self.setWindowTitle("Acoustic Model Lab | YAMNet INT8")
        self.resize(1536, 1020)
        self.setMinimumSize(1150, 800)
        self.setStyleSheet(STYLE)
        self.adapters, self.tasks = [], []
        self.engine = self.source = None
        self.file_path = None
        self.session = 0
        self.traces = [deque(maxlen=300)]
        self.latest = [None]
        self.report = None
        self._closing = False
        self._stop_pending = False
        self._capture_display_state = None
        self._session_stopped = False
        self.bridge = Bridge()
        self.bridge.prediction.connect(self.receive)
        self.bridge.error.connect(self.show_error)
        self.process = psutil.Process()
        self.process.cpu_percent()
        root = W.QWidget()
        self.setCentralWidget(root)
        layout = W.QVBoxLayout(root)
        layout.setSpacing(9)
        header = W.QHBoxLayout()
        header.addWidget(label("▥", 29, "#42a4ff", True))
        header.addWidget(label("Acoustic Model Lab", 23, "#f1f6fd", True))
        header.addWidget(label("   │   Audio models", 15, "#92a8c1"))
        header.addStretch()
        settings_button = W.QPushButton("⚙  Settings")
        settings_button.clicked.connect(self.open_settings)
        header.addWidget(settings_button)
        layout.addLayout(header)
        self.tabs = W.QTabWidget()
        layout.addWidget(self.tabs)
        self.build_live()
        self.build_classes()
        self.build_mels()
        self.build_benchmark()
        self.build_evaluation()
        self.build_manager()
        self.banner = label("Ready · Select an audio source and press Start. No capture is running.", 12, "#91abc5")
        layout.addWidget(self.banner)
        self.statusBar().showMessage("IDLE  ·  Local inference  ·  No audio capture")
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(round(1000 / self.settings.plot_fps))
        self.last_stats = self.last_plot = 0
        self.start_button.setEnabled(False)
        self.refresh_devices()
        self.refresh_manager()
        if auto_load:
            QtCore.QTimer.singleShot(100, self.load_models)
        for panel in self.panels:
            panel.k.currentIndexChanged.connect(self.log_display)
            panel.show_below.toggled.connect(self.log_display)

    def log_display(self, *args):
        self.journal.write("display_changed", capture_id=self.capture_id,
                           display=self.journal.display(self.panels))

    def page(self, title):
        page = W.QWidget()
        layout = W.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        if title == "Live Analysis":
            scroll = W.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(W.QFrame.Shape.NoFrame)
            content = W.QWidget(objectName="liveContent")
            inner = W.QVBoxLayout(content)
            inner.setContentsMargins(0, 0, 0, 0)
            inner.setSizeConstraint(W.QLayout.SizeConstraint.SetMinimumSize)
            scroll.setWidget(content)
            layout.addWidget(scroll)
            layout = inner
        self.tabs.addTab(page, title)
        return layout

    def build_live(self):
        layout = self.page("Live Analysis")
        controls = W.QFrame(objectName="card")
        row = W.QHBoxLayout(controls)
        row.addWidget(label("Audio source", 11, "#9bb1c9"))
        self.source_combo = W.QComboBox()
        self.source_combo.addItems(["Microphone", "Windows Loopback", "Audio File"])
        self.source_combo.currentIndexChanged.connect(self.refresh_devices)
        row.addWidget(self.source_combo)
        self.devices = W.QComboBox()
        self.devices.setMinimumWidth(240)
        self.devices.setMaximumWidth(420)
        row.addWidget(self.devices, 2)
        refresh = W.QPushButton("↻")
        refresh.setMaximumWidth(42)
        refresh.clicked.connect(self.refresh_devices)
        row.addWidget(refresh)
        self.open_button = W.QPushButton("Open File…")
        self.open_button.clicked.connect(self.open_audio)
        row.addWidget(self.open_button)
        self.start_button = W.QPushButton("▶  Start", objectName="primary")
        self.start_button.clicked.connect(self.start)
        row.addWidget(self.start_button)
        self.pause_button = W.QPushButton("Pause")
        self.pause_button.setEnabled(False)
        self.pause_button.clicked.connect(self.pause)
        row.addWidget(self.pause_button)
        self.stop_button = W.QPushButton("■  Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.stop_button)
        layout.addWidget(controls)
        position = W.QHBoxLayout()
        self.position = label("No file selected", 11, "#8da6c1")
        self.seek = W.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.seek.setRange(0, 10000)
        self.seek.setEnabled(False)
        self.seek.sliderReleased.connect(self.seek_file)
        position.addWidget(self.position)
        position.addWidget(self.seek, 1)
        layout.addLayout(position)
        self.signals = SignalView()
        self.signals.setFixedHeight(245)
        layout.addWidget(self.signals, 3)
        models = W.QHBoxLayout()
        self.panels = [ModelPanel("YAMNet INT8", "#439eff", self.settings)]
        for i, panel in enumerate(self.panels):
            panel.toggled.connect(lambda enabled, index=i: self.toggle_model(index, enabled))
            models.addWidget(panel, 1)
        layout.addLayout(models, 4)

    def build_classes(self):
        layout = self.page("Classes")
        row = W.QHBoxLayout()
        self.class_model = label("YAMNet INT8 · classes from model map", 13, "#a3b7cf")
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Search original class name or AudioSet MID…")
        self.search.textChanged.connect(self.refresh_classes)
        self.class_sort = W.QComboBox()
        self.class_sort.addItems(["Original index", "Score descending", "Name A–Z"])
        self.class_sort.currentIndexChanged.connect(self.refresh_classes)
        for widget in (self.class_model, self.search, self.class_sort):
            row.addWidget(widget)
        layout.addLayout(row)
        self.class_table = table(["Original index", "AudioSet MID", "Original display name", "Latest score"])
        self.class_table.itemSelectionChanged.connect(self.class_selected)
        layout.addWidget(self.class_table, 3)
        self.class_plot = plot("Select a class to inspect its score history", "Source window end (s)", "Score")
        self.class_plot.setYRange(0, 1)
        self.class_curve = self.class_plot.plot(pen=pg.mkPen("#4aa4ff", width=2), symbol="o", symbolSize=4)
        layout.addWidget(self.class_plot, 2)
        self.selected_mid = None

    def build_mels(self):
        layout = self.page("Input Mels")
        note = label("Actual preprocessed input from the selected model's most recent inference.", 13, "#a3b7cf")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.mel_plots, self.mel_images = [], []
        row = W.QHBoxLayout()
        for title in ("YAMNet · log magnitude mel · 64 bands",):
            p = plot(title, "Input frame", "Mel band")
            image = pg.ImageItem(axisOrder="row-major")
            image.setLookupTable(pg.colormap.get("viridis").getLookupTable())
            p.addItem(image)
            self.mel_plots.append(p)
            self.mel_images.append(image)
            row.addWidget(p)
        layout.addLayout(row)

    def build_benchmark(self):
        layout = self.page("Benchmark")
        layout.addWidget(label("Measure CPU inference", 23, bold=True))
        text = label("Uses the first up to 10 seconds of a local audio file. Three warmup passes are excluded. "
                     "Measures selected model preprocessing and inference. RAM and CPU belong to the entire "
                     "Python process; execution memory and embedded RAM are not inferred.", 13, "#a3b7cf")
        text.setWordWrap(True)
        layout.addWidget(text)
        row = W.QHBoxLayout()
        self.bench_repeats = W.QSpinBox()
        self.bench_repeats.setRange(3, 100)
        self.bench_repeats.setValue(10)
        self.bench_button = W.QPushButton("Select audio & run benchmark")
        self.bench_button.clicked.connect(self.run_benchmark)
        self.bench_export = W.QPushButton("Export JSON…")
        self.bench_export.clicked.connect(lambda: self.export_report("benchmark"))
        for w in (label("Iterations"), self.bench_repeats, self.bench_button, self.bench_export):
            row.addWidget(w)
        layout.addLayout(row)
        self.bench_table = table(["Measured property", "YAMNet INT8"])
        layout.addWidget(self.bench_table, 2)
        self.bench_details = W.QPlainTextEdit()
        self.bench_details.setReadOnly(True)
        layout.addWidget(self.bench_details, 1)
        self.benchmark_report = None

    def build_evaluation(self):
        layout = self.page("Evaluation")
        layout.addWidget(label("Evaluate labeled local recordings", 23, bold=True))
        note = label('Import CSV with columns file,mids (semicolon-separated MIDs), or JSON [{"file":"clip.wav",'
                     '"mids":["/m/09x0r"]}]. Paths are relative to the annotation file. '
                     'Missing known_mids declares complete annotations. Add known_mids for partially reviewed labels; '
                     'only those labels contribute to metrics.', 13, "#a3b7cf")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = W.QHBoxLayout()
        self.eval_button = W.QPushButton("Import annotations & evaluate…")
        self.eval_button.clicked.connect(self.run_evaluation)
        self.cancel_button = W.QPushButton("Cancel current job")
        self.cancel_button.clicked.connect(self.cancel_jobs)
        export = W.QPushButton("Export complete JSON…")
        export.clicked.connect(lambda: self.export_report("evaluation"))
        for w in (self.eval_button, self.cancel_button, export):
            row.addWidget(w)
        layout.addLayout(row)
        sub = W.QTabWidget()
        self.eval_summary = W.QPlainTextEdit()
        self.eval_summary.setReadOnly(True)
        self.eval_metrics = table(["Model / scope", "MID", "Class", "Precision", "Recall", "F1", "AP", "Support"])
        self.eval_errors = table(["File", "Model", "False positives", "False negatives", "Unsupported gold"])
        sub.addTab(self.eval_summary, "Summary")
        sub.addTab(self.eval_metrics, "Per-class metrics")
        sub.addTab(self.eval_errors, "Prediction errors")
        layout.addWidget(sub)
        self.evaluation_report = None

    def build_manager(self):
        layout = self.page("Model Manager")
        layout.addWidget(label("Registered models · local cache", 23, bold=True))
        note = label("Default: Extended V1/V2 FP32 [BASELINE]. V3 candidates are REJECTED. "
                     "FP16, INT16×8 and trained QAT INT8 are EXPERIMENTAL; select and initialize manually. "
                     "The loaded model identity and full SHA256 appear below. "
                     "Independent sigmoid scores are dequantized for display.",13,"#a3b7cf")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = W.QHBoxLayout()
        self.download_button = W.QPushButton("Verify local YAMNet")
        self.download_button.clicked.connect(self.download)
        self.load_button = W.QPushButton("Initialize local model")
        self.load_button.clicked.connect(self.load_models)
        self.model_choice = W.QComboBox()
        for key, title in MODEL_OPTIONS:
            self.model_choice.addItem(title, key)
        from src.models.registry import default_model_id
        default_index = self.model_choice.findData(default_model_id())
        if default_index < 0:
            raise ValueError("Registry default is not available in the model catalog")
        self.model_choice.setCurrentIndex(default_index)
        row.addWidget(self.model_choice)
        row.addWidget(self.download_button)
        row.addWidget(self.load_button)
        self.compare_button = W.QPushButton("Compare offline models…")
        self.compare_button.clicked.connect(self.compare_offline)
        row.addWidget(self.compare_button)
        row.addStretch()
        layout.addLayout(row)
        self.download_progress = W.QProgressBar()
        self.download_progress.setTextVisible(False)
        self.download_progress.setRange(0, 100)
        layout.addWidget(self.download_progress)
        self.manager_table = table(["Artifact", "Local bytes", "Status"])
        self.manager_table.setMaximumHeight(180)
        layout.addWidget(self.manager_table)
        self.manager_details = W.QPlainTextEdit()
        self.manager_details.setReadOnly(True)
        layout.addWidget(self.manager_details)

    def task(self, function, done):
        task = Task(function, self)
        self.tasks.append(task)
        task.result.connect(done)
        task.error.connect(self.show_error)
        task.progress.connect(self.job_progress)
        task.finished.connect(lambda: self.task_finished(task))
        self.set_busy(True)
        task.start()

    def task_finished(self, task):
        self.tasks.remove(task)
        task.deleteLater()
        if not self.tasks:
            self.set_busy(False)
        if self._closing:
            QtCore.QTimer.singleShot(0, self.close)

    def set_busy(self, busy):
        for button in (self.download_button, self.load_button, self.bench_button, self.eval_button, self.compare_button, self.model_choice):
            button.setEnabled(not busy and self.engine is None)
        self.start_button.setEnabled(not busy and self.engine is None and bool(self.adapters)
                                     and not self.adapters[0].metadata.get("offline_only", False))

    def job_progress(self, text):
        self.banner.setText(text)
        if "%" in text:
            try:
                self.download_progress.setValue(int(text.rsplit(" ", 1)[-1].rstrip("%")))
            except ValueError:
                pass

    def show_error(self, message):
        self.journal.write("error", capture_id=self.capture_id, message=message)
        self.banner.setText("Error · " + message)
        self.banner.setToolTip(message)
        if not self._closing:
            W.QMessageBox.warning(self, "Acoustic Model Lab", message)
        if self.source is not None and getattr(self.source, "finished", False):
            self.stop()

    def load_models(self):
        if self.tasks or self.engine:
            return
        settings = self.settings
        choice = self.model_choice.currentData()

        def load(progress, cancel):
            progress("Initializing selected model on CPU…")
            return [load_model(choice, settings, manual_selection=True)]

        self.task(load, self.models_loaded)

    def models_loaded(self, adapters):
        if len(adapters) != 1:
            raise ValueError("The interface requires one YAMNet model")
        self.adapters = adapters
        self.journal.models_loaded(adapters)
        self.setWindowTitle("Acoustic Model Lab | " + adapters[0].name)
        self.bench_table.setHorizontalHeaderLabels(["Measured property", adapters[0].name])
        self.mel_plots[0].setTitle(adapters[0].name + " · actual preprocessed input")
        self.latest = [None]
        self.traces = [deque(maxlen=300)]
        for panel, adapter in zip(self.panels, adapters):
            panel.clear_prediction("NOT LOADED", "Initializing selected model")
            panel.set_adapter(adapter)
            panel.set_live_settings(self.settings)
        self.refresh_classes()
        self.refresh_manager()
        if adapters[0].metadata.get("offline_only"):
            self.banner.setText("Experimental model ready · Use Benchmark or Evaluation for offline recordings.")
            return
        self.banner.setText(f"{adapters[0].name} ready · Press Start to begin capture or file playback. "
                            f"Source context {self.settings.window_seconds:g} s, hop {self.settings.hop_seconds:g} s.")

    def download(self):
        if self.tasks or self.engine:
            return

        def work(progress, cancel):
            if cancel.is_set():
                raise InterruptedError("Verification cancelled")
            from src.models.registry import entries, verify_registered
            selected = self.model_choice.currentData()
            entry = next(r for r in entries() if r["model_id"] == selected)
            from src.config import ROOT
            path = ROOT / entry["model_path"]
            if selected in ("improved", "fp32", "efficientat"):
                path = Path(self.settings.cache_dir) / Path(entry["model_path"]).relative_to("models")
            identity = verify_registered(path, selected, manual_selection=True)
            progress("YAMNet verified 100%")
            return identity

        def done(manifest):
            self.refresh_manager()
            self.banner.setText("YAMNet SHA256 verified. Initialize the local model to begin.")

        self.task(work, done)

    def refresh_manager(self):
        from src.models.registry import entries
        from src.config import ROOT
        rows = []
        for entry in entries():
            path = ROOT / entry["model_path"]
            rows.append([entry["model_id"], path.stat().st_size if path.exists() else "—", entry["status"]])
        populate(self.manager_table, rows)
        data = {a.name: a.metadata for a in self.adapters}
        self.manager_details.setPlainText(f"Cache: {self.settings.cache_dir}\nSession log: {self.journal.path}\n\n" + json.dumps(data, indent=2, ensure_ascii=False))

    def refresh_devices(self):
        if self.engine:
            return
        for panel in self.panels:
            if panel.summary is not None:
                panel.clear_prediction("READY", "Awaiting audio")
        self.devices.clear()
        mode = self.source_combo.currentIndex()
        self.devices.setEnabled(mode != 2)
        if mode == 2:
            self.devices.addItem(Path(self.file_path).name if self.file_path else "Choose an audio file")
            return
        try:
            devices = input_devices(loopback=mode == 1)
            default = 0
            for i, device in enumerate(devices):
                index, name, rate, channels, is_default = device
                self.devices.addItem(("Default · " if is_default else "") + name, device)
                if is_default:
                    default = i
            self.devices.setCurrentIndex(default)
            if not devices:
                self.devices.addItem("No input devices available", None)
        except Exception as exc:
            self.devices.addItem(f"Unavailable: {exc}", None)

    def open_audio(self):
        if self.engine or self.tasks:
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Open local audio", "", "Audio (*.wav *.mp3 *.flac *.ogg)")
        if path:
            try:
                with sf.SoundFile(path) as f:
                    duration = len(f) / f.samplerate
                self.file_path = path
                self.source_combo.setCurrentIndex(2)
                self.refresh_devices()
                self.position.setText(f"{Path(path).name} · {duration:.2f} s")
            except Exception as exc:
                self.show_error(str(exc))

    def start(self):
        if self.engine or self.tasks or len(self.adapters) != 1:
            return
        if self.adapters[0].metadata.get("offline_only"):
            self.show_error("Use Benchmark or Evaluation for this offline experimental model")
            return
        if not any(p.enable.isChecked() for p in self.panels):
            self.show_error("Enable at least one model")
            return
        if self.source_combo.currentIndex() == 2 and not self.file_path:
            self.open_audio()
            if not self.file_path:
                return
        self.session += 1
        self._session_stopped = False
        session = self.session
        self.latest = [None]
        for trace in self.traces:
            trace.clear()
        self.engine = Engine(self.adapters, self.settings,
            lambda p: self.bridge.prediction.emit(session, p), self.bridge.error.emit)
        self._capture_display_state = None
        for i, panel in enumerate(self.panels):
            self.engine.workers[i].enabled = panel.enable.isChecked()
            panel.processing_generation = self.engine.workers[i].generation
            panel.clear_prediction("BUFFERING" if panel.enable.isChecked() else "DISABLED",
                                   "Buffering audio…" if panel.enable.isChecked() else "Disabled")
        try:
            mode = self.source_combo.currentIndex()
            if mode == 2:
                self.source = FileSource(self.file_path, self.engine.push, self.settings.playback, self.bridge.error.emit)
            else:
                device = self.devices.currentData()
                if device is None:
                    raise RuntimeError("Select an available audio device")
                index, name, native_rate, channels, _ = device
                rate = native_rate if mode == 1 else self.settings.sample_rate
                self.source = CaptureSource(self.engine.push, index, rate, mode == 1, channels if mode == 1 else 1)
            import uuid
            self.capture_id = str(uuid.uuid4())
            self._logged_thresholds = None
            source_info = dict(mode=self.source_combo.currentText(), sample_rate=self.source.rate,
                               channels=self.source.channels, device=self.devices.currentData())
            if mode == 2:
                source_info.update(path=str(Path(self.file_path).resolve()), sha256=sha256(self.file_path))
            self.journal.configuration(self.settings, self.adapters, self.panels, source_info, self.capture_id)
            self.source.start()
            self.journal.write("capture_started", capture_id=self.capture_id)
        except Exception as exc:
            self.journal.write("capture_failed", capture_id=self.capture_id, error=str(exc))
            self.stop()
            self.show_error(str(exc))
            return
        self.source_combo.setEnabled(False)
        self.devices.setEnabled(False)
        self.open_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.pause_button.setEnabled(mode == 2)
        self.seek.setEnabled(mode == 2)
        self.pause_button.setText("Pause")
        self.set_busy(False)
        self.banner.setText(f"Running · Results begin after {self.settings.window_seconds:g} seconds of contiguous source audio.")

    def stop(self):
        if self.engine is None or self._stop_pending:
            return
        self._stop_pending = True
        self.journal.write("capture_stop_requested", capture_id=self.capture_id)
        self._session_stopped = True
        self.clear_current_results("STOPPED", "Stopped", "Capture stopped.")
        self.signals.clear_audio("Capture stopped")
        source, engine = self.source, self.engine
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.seek.setEnabled(False)

        def shutdown(progress, cancel):
            progress("Stopping source and joining inference workers…")
            try:
                if source:
                    source.close()
            finally:
                engine.close()

        def done(value):
            self.source = self.engine = None
            self._stop_pending = False
            self.source_combo.setEnabled(True)
            self.devices.setEnabled(self.source_combo.currentIndex() != 2)
            self.open_button.setEnabled(True)
            for panel in self.panels:
                panel.state.setText("● READY" if panel.enable.isChecked() else "DISABLED")
            self.banner.setText("Stopped · Press Start to begin a new analysis.")

        self.task(shutdown, done)

    def pause(self):
        if isinstance(self.source, FileSource):
            self.source.paused = not self.source.paused
            for i, panel in enumerate(self.panels):
                if self.engine:
                    worker = self.engine.workers[i]
                    worker.enabled = panel.enable.isChecked() and not self.source.paused
                    panel.processing_generation = worker.generation
            # A seek to the current position starts a new contiguous audio epoch on resume.
            if self.source.paused:
                self.source.seek(self.source.position)
            self.clear_current_results("PAUSED" if self.source.paused else "BUFFERING",
                                       "Paused" if self.source.paused else "Buffering audio…", "")
            self.journal.write("file_pause", capture_id=self.capture_id, paused=self.source.paused)
            self.pause_button.setText("Play" if self.source.paused else "Pause")

    def seek_file(self):
        if isinstance(self.source, FileSource):
            self.clear_current_results("BUFFERING", "Buffering audio…", "")
            self.source.seek(self.seek.value() / 10000 * self.source.duration)
            self.journal.write("file_seek", capture_id=self.capture_id,
                               position_seconds=self.seek.value() / 10000 * self.source.duration)
            self.banner.setText("Seeking · Audio context resets at the new file position.")

    def toggle_model(self, index, enabled):
        self.log_display()
        panel = self.panels[index]
        panel.processing_generation += 1
        if self.engine:
            worker = self.engine.workers[index]
            worker.enabled = enabled and not (isinstance(self.source, FileSource) and self.source.paused)
            panel.processing_generation = worker.generation
        panel.clear_prediction("READY" if enabled else "DISABLED", "Awaiting audio" if enabled else "Disabled")
        self.panels[index].state.setText("● READY" if enabled and self.adapters else "DISABLED")

    def clear_current_results(self, state, message, detail):
        self.latest = [None for _ in self.panels]
        for panel in self.panels:
            panel.clear_prediction(state if panel.enable.isChecked() else "DISABLED",
                                   message if panel.enable.isChecked() else "Disabled", detail)
        for image in self.mel_images:
            image.clear()
        if self.adapters:
            self.refresh_classes()

    def update_capture_display(self, now):
        """Expire current detections without treating absent capture packets as measured silence."""
        if not isinstance(self.source, CaptureSource) or self.engine is None or self._stop_pending:
            return
        state, epoch = self.engine.source_activity(now)
        key = state, epoch
        if key == self._capture_display_state:
            return
        self._capture_display_state = key
        if state == "idle":
            self.clear_current_results("NO AUDIO", "No incoming audio",
                                       "Waiting for source packets.")
            self.signals.clear_audio("No incoming audio packets\nWaiting for playback to resume")
            self.banner.setText("No incoming audio · Waiting for playback or the audio device.")
        else:
            self.clear_current_results("BUFFERING", "Buffering audio…",
                                       f"Waiting for {self.settings.window_seconds:g} s of contiguous source audio.")
            self.banner.setText(f"Running · Buffering {self.settings.window_seconds:g} s of contiguous source audio.")

    def receive(self, session, prediction):
        if session != self.session or self._stop_pending or self._session_stopped:
            return
        index = next((i for i, a in enumerate(self.adapters) if a.name == prediction.model), None)
        if index is None:
            return
        panel = self.panels[index]
        if not panel.enable.isChecked() or prediction.generation != panel.processing_generation:
            return
        if isinstance(self.source, FileSource) and (self.source.paused or prediction.window.epoch != self.source.epoch):
            return
        if isinstance(self.source, CaptureSource) and self.engine is not None:
            state, epoch = self.engine.source_activity()
            if state != "live" or prediction.window.epoch != epoch:
                return
        if not panel.summary.accepts(prediction):
            return
        self.update_capture_display(time.monotonic())
        decision = self.panels[index].detection_policy.decide(self.adapters[index], prediction.window)
        effective = (prediction.window.rate, round(prediction.window.end - prediction.window.start, 9),
                     tuple(decision.thresholds.tolist()), decision.profile_active)
        if effective != self._logged_thresholds:
            self.journal.write("effective_thresholds", capture_id=self.capture_id,
                               sample_rate=prediction.window.rate, window_seconds=effective[1],
                               thresholds=list(effective[2]), profile_active=decision.profile_active,
                               note=decision.note)
            self._logged_thresholds = effective
        self.latest[index] = prediction
        self.panels[index].set_prediction(prediction)
        self.traces[index].append(prediction)
        image = self.mel_images[index]
        image.setImage(prediction.mel, autoLevels=True)
        image.setRect(QtCore.QRectF(0, 0, prediction.mel.shape[1], prediction.mel.shape[0]))
        self.mel_plots[index].autoRange()
        if self.tabs.currentIndex() == 1:
            self.refresh_classes()
        self.refresh_trace()

    def refresh_classes(self):
        index = 0
        if len(self.adapters) <= index:
            return
        adapter, prediction = self.adapters[index], self.latest[index]
        self.class_model.setText(f"{adapter.name} · {len(adapter.labels)}")
        query = self.search.text().casefold()
        labels = [c for c in adapter.labels if query in c.name.casefold() or query in c.mid.casefold()]
        if self.class_sort.currentIndex() == 1 and prediction is not None:
            labels.sort(key=lambda c: -prediction.scores[c.index])
        elif self.class_sort.currentIndex() == 2:
            labels.sort(key=lambda c: c.name.casefold())
        self.class_table.blockSignals(True)
        populate(self.class_table, [[c.index, c.mid, c.name, round(float(prediction.scores[c.index]), 5)
                                    if prediction is not None else "—"] for c in labels])
        self.class_table.blockSignals(False)
        self.refresh_trace()

    def class_selected(self):
        row = self.class_table.currentRow()
        if row >= 0 and self.class_table.item(row, 1):
            self.selected_mid = self.class_table.item(row, 1).text()
            self.refresh_trace()

    def refresh_trace(self):
        index = 0
        if self.selected_mid is None or len(self.adapters) <= index:
            return
        c = next((c for c in self.adapters[index].labels if c.mid == self.selected_mid), None)
        if c is None:
            self.class_curve.clear()
            return
        points = list(self.traces[index])
        if points:
            epoch = points[-1].window.epoch
            points = [p for p in points if p.window.epoch == epoch]
        self.class_plot.setTitle(c.name + " · " + c.mid)
        self.class_curve.setData([p.window.end for p in points], [p.scores[c.index] for p in points])

    def tick(self):
        now = time.monotonic()
        self.update_capture_display(now)
        for panel in self.panels:
            panel.update_age(now)
        if self.engine and not self._stop_pending:
            if self.tabs.currentIndex() == 0:
                if not isinstance(self.source, CaptureSource) or self.engine.source_activity(now)[0] == "live":
                    x, rate, channels = self.engine.snapshot()
                    self.signals.update_audio(x, rate, channels)
            if isinstance(self.source, FileSource):
                self.position.setText(f"{Path(self.source.path).name} · {self.source.position:.1f} / {self.source.duration:.1f} s")
                if not self.seek.isSliderDown():
                    self.seek.setValue(round(self.source.position / max(self.source.duration, 0.01) * 10000))
                if self.source.finished:
                    self.engine.finish_requested.set()
                    if self.engine.capture_finished.is_set() and all(w.queue.queue.unfinished_tasks == 0 for w in self.engine.workers):
                        self.stop()
        if now - self.last_stats >= 1:
            self.last_stats = now
            ram, cpu = self.process.memory_info().rss / 1048576, self.process.cpu_percent()
            if self.engine:
                depths = "/".join(str(w.queue.queue.qsize()) for w in self.engine.workers)
                skipped = "/".join(str(w.queue.dropped) for w in self.engine.workers)
                lost = self.engine.dropped_audio_frames + getattr(self.source, "dropped_frames", 0)
                overflows = getattr(self.source, "overflow_events", 0)
                activity = self.engine.source_activity(now)[0] if isinstance(self.source, CaptureSource) else "live"
                status = f"{'LIVE' if activity == 'live' else 'WAITING FOR AUDIO'} · {self.settings.window_seconds:g} s context · Queues {depths} · Skipped windows {skipped} · Known lost frames {lost} · Capture overflows {overflows} (loss unknown) · Gaps {self.engine.discontinuities}"
            else:
                status = "IDLE · No audio capture"
            self.statusBar().showMessage(f"{status}   |   Process RAM {ram:.0f} MiB · CPU {cpu:.1f}% (100% = one core)")

    def ready_for_research(self):
        if self.tasks or self.engine:
            self.show_error("Stop live analysis and wait for the current job to finish first")
            return False
        if len(self.adapters) != 1:
            self.show_error("Initialize YAMNet in Model Manager first")
            return False
        return True

    def run_benchmark(self):
        if not self.ready_for_research():
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Benchmark audio", "", "Audio (*.wav *.mp3 *.flac *.ogg)")
        if not path:
            return
        adapters = self.adapters
        repeats = self.bench_repeats.value()

        def run(progress, cancel):
            with sf.SoundFile(path) as f:
                data = f.read(f.samplerate * 10, dtype="float32", always_2d=True)
                rate = f.samplerate
            if len(data) < rate:
                raise ValueError("Benchmark audio must be at least one second")
            result = benchmark(adapters, AudioWindow(data, rate, 0, len(data) / rate), repeats,
                               progress=progress, cancel=cancel)
            result["file"] = path
            return result

        self.task(run, self.show_benchmark)

    def show_benchmark(self, report):
        self.benchmark_report = report
        keys = [("Weight file bytes", "bytes"), ("Parameters", "parameters"), ("Precision", "precision"),
                ("Mean total (ms)", "mean_ms"), ("Minimum (ms)", "min_ms"), ("Maximum (ms)", "max_ms"),
                ("P50 total (ms)", "p50_ms"), ("P95 total (ms)", "p95_ms"), ("P99 total (ms)", "p99_ms"), ("RTF", "rtf")]
        rows = []
        for title, key in keys:
            values = []
            for a in self.adapters:
                value = report["models"].get(a.name, {}).get(key, "—")
                values.append(round(value, 4) if isinstance(value, float) else value if value is not None else "Not measured")
            rows.append([title] + values)
        for phase in ("preprocessing", "inference"):
            rows.append([f"Mean {phase} (ms)"] + [round(report["models"][a.name][phase]["mean_ms"], 4)
                         if a.name in report["models"] else "—" for a in self.adapters])
        populate(self.bench_table, rows)
        self.bench_details.setPlainText(json.dumps(report, indent=2, ensure_ascii=False))
        self.banner.setText("Benchmark complete · All displayed timings are measured; warmup excluded.")

    def run_evaluation(self):
        if not self.ready_for_research():
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Import ground truth", "", "Annotations (*.csv *.json)")
        if path:
            self.task(lambda progress, cancel: evaluate(self.adapters, path, self.settings.threshold, progress, cancel),
                      self.show_evaluation)

    def compare_offline(self):
        if self.tasks or self.engine:
            return
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Offline model comparison")
        layout = W.QVBoxLayout(dialog)
        choices = []
        for key, title in MODEL_OPTIONS:
            check = W.QCheckBox(title)
            check.setChecked(key in ("improved", "fp32"))
            layout.addWidget(check)
            choices.append((key, check))
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != W.QDialog.DialogCode.Accepted:
            return
        keys = [key for key, check in choices if check.isChecked()]
        if len(keys) < 2:
            self.show_error("Select at least two models")
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Import complete annotations for offline comparison", "", "Annotations (*.csv *.json)")
        if not path:
            return
        def run(progress, cancel):
            adapters = []
            for key in keys:
                if cancel.is_set():
                    raise InterruptedError("Comparison cancelled")
                progress(f"Loading {key}")
                adapters.append(load_model(key, self.settings, manual_selection=True))
            return evaluate(adapters, path, self.settings.threshold, progress, cancel)
        self.task(run, self.show_evaluation)

    def show_evaluation(self, report):
        self.evaluation_report = report
        summary = {"files": report["files"], "threshold": report["threshold"], "models": {}}
        rows, errors = [], []
        for name, scopes in report["models"].items():
            summary["models"][name] = {}
            for scope, values in scopes.items():
                if len(report["models"]) == 1 and scope == "common_classes":
                    continue
                summary["models"][name][scope] = {k: v for k, v in values.items() if k != "per_class"}
                for c in values["per_class"]:
                    rows.append([f"{name} / {scope}", c["mid"], c["name"], round(c["precision"], 4),
                                 round(c["recall"], 4), round(c["f1"], 4), round(c["ap"], 4)
                                 if c["ap"] is not None else "No positives", c["support"]])
        for record in report["records"]:
            for name, values in record["models"].items():
                if any(values[k] for k in ("false_positives", "false_negatives", "unsupported_gold")):
                    errors.append([record["file"], name, ", ".join(values["false_positives"]),
                                   ", ".join(values["false_negatives"]), ", ".join(values["unsupported_gold"])])
        self.eval_summary.setPlainText(json.dumps(summary, indent=2, ensure_ascii=False))
        populate(self.eval_metrics, rows)
        populate(self.eval_errors, errors)
        self.banner.setText(f"Evaluation complete · {report['files']} labeled files analyzed by YAMNet.")

    def export_report(self, kind):
        report = self.benchmark_report if kind == "benchmark" else self.evaluation_report
        if report is None:
            self.show_error("Run the analysis before exporting")
            return
        path, _ = W.QFileDialog.getSaveFileName(self, "Export measured report", f"{kind}.json", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                self.banner.setText(f"Exported {path}")
            except OSError as exc:
                self.show_error(str(exc))

    def cancel_jobs(self):
        for task in self.tasks:
            task.cancel.set()
        self.banner.setText("Cancellation requested · Finishing the current inference safely…")

    def open_settings(self):
        if self.tasks or self.engine:
            self.show_error("Stop analysis and wait for active jobs before changing settings")
            return
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() == W.QDialog.DialogCode.Accepted:
            self.settings = dialog.result_settings
            self.timer.setInterval(round(1000 / self.settings.plot_fps))
            self.adapters = []
            self.latest = [None]
            self.refresh_devices()
            self.refresh_manager()
            self.load_models()

    def closeEvent(self, event):
        if self.engine or self.tasks:
            self._closing = True
            self.cancel_jobs()
            if self.engine and not self._stop_pending:
                self.stop()
            event.ignore()
        else:
            self.timer.stop()
            self.journal.write("application_closed")
            event.accept()
