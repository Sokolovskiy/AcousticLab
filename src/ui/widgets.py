from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets as W
import numpy as np
import pyqtgraph as pg

from src.dsp import levels, spectrum, spectrogram
from src.config import Settings
from src.live_thresholds import LiveThresholdPolicy
from src.temporal_summary import TemporalSummary


def label(text, size=12, color=None, bold=False):
    widget = W.QLabel(text)
    widget.setStyleSheet(f"font-size: {size}px;" + (f"color: {color};" if color else "") +
                        ("font-weight: 600;" if bold else ""))
    return widget


def table(headers):
    widget = W.QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().hide()
    widget.setAlternatingRowColors(True)
    widget.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
    widget.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
    return widget


def populate(widget, rows):
    widget.setSortingEnabled(False)
    widget.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = W.QTableWidgetItem()
            if isinstance(value, (float, int)):
                item.setData(QtCore.Qt.ItemDataRole.DisplayRole, value)
            else:
                item.setText(str(value))
            widget.setItem(r, c, item)


def plot(title, bottom=None, left=None):
    p = pg.PlotWidget(title=title, background="#101b28")
    p.setMenuEnabled(False)
    p.showGrid(x=True, y=True, alpha=0.12)
    if bottom:
        p.setLabel("bottom", bottom)
    if left:
        p.setLabel("left", left)
    for axis in ("left", "bottom"):
        p.getAxis(axis).setTextPen("#8b9fb7")
        p.getAxis(axis).setPen("#2c4057")
    return p


class SignalView(W.QWidget):
    def __init__(self):
        super().__init__()
        grid = W.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        self.wave = plot("WAVEFORM  ·  source PCM", "Time (s)", "Amplitude")
        self.wave.setYRange(-1, 1)
        self.wave_curve = self.wave.plot(pen=pg.mkPen("#22c7e6", width=1))
        self.fft = plot("FFT SPECTRUM", "Frequency (Hz)", "dBFS")
        self.fft.setYRange(-120, 0)
        self.fft_curve = self.fft.plot(pen="#22c7e6", fillLevel=-160, brush=(16, 152, 186, 45))
        self.spec = plot("SPECTROGRAM", "Time (s)", "Frequency (Hz)")
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setLookupTable(pg.colormap.get("viridis").getLookupTable())
        self.spec.addItem(self.image)
        meter = W.QFrame(objectName="card")
        meters = W.QVBoxLayout(meter)
        meters.addWidget(label("SOURCE METRICS", 11, "#8fa5be", True))
        self.rms = label("RMS     — dBFS", 15)
        self.peak = label("Peak    — dBFS", 15)
        self.rms_bar, self.peak_bar = W.QProgressBar(), W.QProgressBar()
        self.rms_bar.setTextVisible(False)
        self.peak_bar.setTextVisible(False)
        self.info = label("No audio received", 12, "#9fb3cb")
        self.info.setWordWrap(True)
        for w in (self.rms, self.rms_bar, self.peak, self.peak_bar, self.info):
            meters.addWidget(w)
        meters.addStretch()
        grid.addWidget(self.wave, 0, 0, 1, 2)
        grid.addWidget(self.fft, 1, 0)
        grid.addWidget(self.spec, 1, 1)
        grid.addWidget(meter, 0, 2, 2, 1)
        grid.setColumnStretch(0, 4)
        grid.setColumnStretch(1, 4)
        grid.setColumnStretch(2, 2)
        self.setMinimumHeight(245)

    def clear_audio(self, message="No audio received"):
        self.wave_curve.clear()
        self.fft_curve.clear()
        self.image.clear()
        self.rms.setText("RMS     — dBFS")
        self.peak.setText("Peak    — dBFS")
        self.rms_bar.setValue(0)
        self.peak_bar.setValue(0)
        self.info.setText(message)

    def update_audio(self, x, rate, channels):
        stride = max(1, len(x) // 3000)
        self.wave_curve.setData(np.arange(0, len(x), stride) / rate, x[::stride])
        f, db = spectrum(x, rate)
        self.fft_curve.setData(f, db)
        self.fft.setXRange(20, min(rate / 2, 20000), padding=0)
        f, t, z = spectrogram(x, rate)
        self.image.setImage(z, autoLevels=False, levels=(-100, -15))
        self.image.setRect(QtCore.QRectF(0, 0, len(x) / rate, rate / 2))
        self.spec.setYRange(0, min(8000, rate / 2), padding=0)
        rms, peak = levels(x)
        self.rms.setText(f"RMS    {rms:6.1f} dBFS")
        self.peak.setText(f"Peak   {peak:6.1f} dBFS")
        self.rms_bar.setValue(round(max(0, rms + 80) / 80 * 100))
        self.peak_bar.setValue(round(max(0, peak + 80) / 80 * 100))
        self.info.setText(f"{rate:,} Hz\n{channels} channel(s) → mono analysis\nDisplay: {len(x) / rate:.2f} s\ndBFS = RMS level")


class ModelPanel(W.QFrame):
    toggled = QtCore.Signal(bool)

    def __init__(self, name, color, settings=None):
        super().__init__(objectName="card")
        self.setMinimumHeight(340)
        self.color = color
        self.detection_policy = LiveThresholdPolicy(settings or Settings())
        self.setStyleSheet(f"QFrame#card {{ border-top: 3px solid {color}; }}")
        layout = W.QVBoxLayout(self)
        header = W.QHBoxLayout()
        self.model_title = label("▱  " + name, 20, "#eff6ff", True)
        header.addWidget(self.model_title)
        header.addStretch()
        self.state = label("NOT LOADED", 11, "#8fa5be")
        self.enable = W.QCheckBox("Enabled")
        self.enable.setChecked(True)
        self.enable.toggled.connect(self.toggled)
        header.addWidget(self.state)
        header.addWidget(self.enable)
        layout.addLayout(header)
        body = W.QHBoxLayout()
        self.meta = label("Waiting for model initialization…", 12, "#a3b7cf")
        self.meta.setWordWrap(True)
        self.meta.setMinimumWidth(180)
        self.meta.setMaximumWidth(240)
        body.addWidget(self.meta, 2)
        results = W.QVBoxLayout()
        results.addWidget(label("За останні 3 с · експериментально", 12, "#a3b7cf"))
        self.stable = label("Накопичення прогнозів…", 24, color, True)
        self.stable.setWordWrap(True)
        results.addWidget(self.stable)
        self.summary_note = label("Згладжування може затримувати реакцію та приглушувати короткі події. "
                                  "Чинні пороги не валідовані для середніх score.", 11, "#a3b7cf")
        self.summary_note.setWordWrap(True)
        results.addWidget(self.summary_note)
        self.top1 = label("Awaiting audio", 15, color, True)
        results.addWidget(label("Поточний прогноз", 11, "#a3b7cf"))
        results.addWidget(self.top1)
        mode = W.QHBoxLayout()
        mode.addWidget(label("Show", 11, "#91a7c0"))
        self.k = W.QComboBox()
        self.k.addItems(["Top-5", "Top-10", "All classes"])
        self.k.currentIndexChanged.connect(self.refresh)
        mode.addWidget(self.k)
        self.show_below = W.QCheckBox("Show below-threshold scores")
        self.show_below.toggled.connect(self.refresh)
        mode.addWidget(self.show_below)
        mode.addStretch()
        results.addLayout(mode)
        self.threshold_note = label("Thresholds will be applied to incoming audio", 11, "#a3b7cf")
        self.threshold_note.setWordWrap(True)
        results.addWidget(self.threshold_note)
        self.results = table(["Class", "Score", "Status", "Level"])
        self.results.horizontalHeaderItem(1).setToolTip(
            "Independent sigmoid score (averaged over patches for YAMNet) for this source window; "
            "not a calibrated probability of presence.")
        self.results.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.Stretch)
        self.results.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.ResizeMode.Fixed)
        self.results.setColumnWidth(1, 65)
        self.results.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.ResizeMode.Fixed)
        self.results.setColumnWidth(2, 112)
        self.results.verticalHeader().setDefaultSectionSize(25)
        self.results.setMinimumHeight(180)
        results.addWidget(self.results)
        self.timing = label("No inference yet", 11, "#90a8c1")
        self.timing.setWordWrap(True)
        results.addWidget(self.timing)
        body.addLayout(results, 5)
        layout.addLayout(body)
        self.summary = None
        self.adapter = self.prediction = None
        self.processing_generation = 0
        self.completed_times = []

    def set_live_settings(self, settings):
        self.detection_policy = LiveThresholdPolicy(settings)
        if self.adapter is not None:
            self.threshold_note.setText(self.detection_policy.configured_note(self.adapter))
        self.refresh()

    def set_adapter(self, adapter):
        self.adapter = adapter
        self.summary = TemporalSummary(adapter.labels)
        self.stable.setText("Накопичення прогнозів…")
        self.model_title.setText("▱  " + adapter.name)
        m = adapter.metadata
        params = f'{m["parameters"]:,}' if m.get("parameters") else "see model report"
        self.meta.setText(f'Version: {m.get("version", "unregistered")}\n'
                          f'Status: {m.get("status", "UNREGISTERED")}\n'
                          f'SHA256: {m.get("sha256", "unknown")[:12]}\n'
                          f'Classes: {len(adapter.labels)}\nPrecision: {m["precision"]}\n'
                          f'Weights: {m["bytes"] / 1048576:.3f} MiB\nParameters: {params}\n'
                          f'Input: {m["input"]}\nOutput: {m["output"]}')
        self.meta.setToolTip(f'Model ID: {m.get("model_id", "unregistered")}\n'
                             f'Path: {m.get("model_path", "unknown")}\nSHA256: {m.get("sha256", "unknown")}')
        self.state.setText("● READY")
        self.state.setStyleSheet(f"color: {self.color}; font-size: 11px;")
        self.threshold_note.setText(self.detection_policy.configured_note(adapter))

    def set_prediction(self, prediction):
        self.summary.add(prediction)
        self.prediction = prediction
        self.completed_times = (self.completed_times + [prediction.completed])[-10:]
        self.state.setText("● ACTIVE")
        self.refresh()

    def clear_prediction(self, state, message, detail=""):
        self.prediction = None
        if self.summary is not None:
            self.summary.clear()
        self.stable.setText("Накопичення прогнозів…")
        self.stable.setToolTip("")
        self.completed_times = []
        self.state.setText(state)
        self.top1.setText(message)
        self.top1.setToolTip("")
        self.results.setRowCount(0)
        self.timing.setText(detail)
        if self.adapter is not None:
            self.threshold_note.setText(self.detection_policy.configured_note(self.adapter))

    def refresh(self):
        if self.prediction is None or self.adapter is None:
            return
        p, a = self.prediction, self.adapter
        decision = self.detection_policy.decide(a, p.window)
        summary = self.summary.result(decision.thresholds)
        suffix = " · попередній" if summary.preliminary else ""
        if summary.count < 2:
            text = "Накопичення прогнозів…"
        elif summary.index is None:
            text = "Недостатньо підтвердження"
        else:
            text = f"{a.labels[summary.index].name} · score {summary.means[summary.index]:.3f}"
        self.stable.setText(text + suffix)
        self.stable.setToolTip(f"Прогнозів: {summary.count}" +
            (f" · {a.labels[summary.index].mid} · підтверджень: {summary.support[summary.index]}"
             if summary.index is not None else ""))
        detected = decision.accepted(p.scores)
        ranked = p.top(len(a.labels))
        accepted = ranked[detected[ranked]]
        self.threshold_note.setText(decision.note)
        if len(accepted):
            index = int(accepted[0])
            self.top1.setText(f"{a.labels[index].name}  {p.scores[index]:.3f}")
            self.top1.setToolTip(f"{a.labels[index].mid} · threshold {decision.thresholds[index]:.3f}")
        else:
            self.top1.setText("No score above threshold")
            self.top1.setToolTip("Raw scores remain available in Classes or Show below-threshold scores")
        k = [5, 10, len(a.labels)][self.k.currentIndex()]
        indices = (ranked if self.show_below.isChecked() else accepted)[:k]
        populate(self.results, [[a.labels[i].name, round(float(p.scores[i]), 4),
                                "Above threshold" if detected[i] else "Below threshold", ""] for i in indices])
        for row, i in enumerate(indices):
            source = decision.threshold_source(i)
            self.results.item(row, 2).setToolTip(f"{source} threshold {decision.thresholds[i]:.3f}")
            self.results.item(row, 2).setForeground(QtGui.QColor(self.color if detected[i] else "#8295aa"))
            bar = W.QProgressBar()
            bar.setTextVisible(False)
            bar.setRange(0, 1000)
            bar.setValue(round(float(p.scores[i]) * 1000))
            bar.setStyleSheet(f"QProgressBar::chunk {{ background: {self.color}; }}")
            holder = W.QWidget()
            l = W.QVBoxLayout(holder)
            l.setContentsMargins(8, 8, 8, 8)
            l.addWidget(bar)
            self.results.setCellWidget(row, 3, holder)
        self.update_age(p.completed)

    def update_age(self, now):
        if self.prediction is None:
            return
        p = self.prediction
        hz = ((len(self.completed_times) - 1) / (self.completed_times[-1] - self.completed_times[0])
              if len(self.completed_times) > 1 else 0)
        audio_age = f"{max(0, now - p.window.captured_at):.2f} s" if p.window.captured_at is not None else "offline"
        self.timing.setText(f"Inference {p.inference_ms:.1f} ms · Prep {p.preprocessing_ms:.1f} ms · Queue {p.queue_ms:.1f} ms\n"
                            f"{hz:.2f} updates/s · result age {max(0, now - p.completed):.1f} s · audio age {audio_age}\n"
                            f"Source {p.window.start:.3f}–{p.window.end:.3f} s · epoch {p.window.epoch} · "
                            f"padding {p.padding_seconds:.3f} s · RTF {p.total_ms / 1000 / (p.window.end - p.window.start):.3f}")
