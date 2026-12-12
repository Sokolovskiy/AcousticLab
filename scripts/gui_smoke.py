"""Render real model outputs in Qt without opening microphone or loopback capture."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import soundfile as sf
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontDatabase
from src.audio import AudioWindow
from src.config import Settings
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.efficientat import EfficientATAdapter
from src.ui.main_window import MainWindow


def main():
    app = QApplication([])
    if os.name == "nt":
        for filename in ("segoeui.ttf", "seguisb.ttf", "seguisym.ttf"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/" + filename)
    app.setFont(QFont("Segoe UI", 10))
    adapters = [YamnetFP32Adapter(ROOT / "models"), EfficientATAdapter(ROOT / "models")]
    window = MainWindow(Settings(), auto_load=False)
    window.models_loaded(adapters)
    window.show()
    audio = ROOT / "models/speech_whistling2.wav"
    x, rate = sf.read(audio, dtype="float32")
    window.file_path = str(audio)
    window.source_combo.setCurrentIndex(2)
    window.position.setText(f"{audio.name} · {len(x) / rate:.2f} s · reference review")
    window.signals.update_audio(x[-2 * rate:], rate, 1)
    for adapter in adapters:
        window.receive(0, adapter.predict(AudioWindow(x, rate, 0, len(x) / rate)))
    app.processEvents()
    window.banner.setText("Review · Actual outputs on Google's public speech / whistling clip. No capture is running.")
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    names = ["analysis", "classes", "comparison", "mels", "benchmark", "evaluation", "models"]
    for index, name in enumerate(names):
        window.tabs.setCurrentIndex(index)
        if name == "benchmark":
            report = json.loads((ROOT / "docs/fp32-model-benchmark.json").read_text(encoding="utf-8"))
            window.show_benchmark(report["benchmarks"]["both"])
        app.processEvents()
        window.grab().save(str(output / f"ui-{name}.png"))
    print(f"Rendered {len(names)} pages at {window.width()} × {window.height()}; no capture opened")
    window.close()
    app.processEvents()


if __name__ == "__main__":
    main()
