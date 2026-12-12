"""Open a visibly marked FP32 research candidate without replacing application defaults."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.ui.main_window import MainWindow

BUNDLE = Path(__file__).resolve().parent / "runs/public-20261212/candidates/C-0.01"
CHOICE = "manual_drone_v3_fp32"


class CandidateWindow(MainWindow):
    def load_models(self):
        if self.model_choice.currentData() != CHOICE:
            return super().load_models()
        if self.tasks or self.engine:
            return

        def load(progress, cancel):
            progress("Loading unaccepted Drone V3 FP32 candidate for manual inspection…")
            adapter = ExtendedYamnetAdapter(BUNDLE, "fp32", self.settings.tflite_threads)
            adapter.name = "YAMNet Drone V3 FP32 C=0.01 [UNACCEPTED]"
            adapter.metadata.update(candidate_directory=str(BUNDLE), accepted=False, manual_inspection=True)
            return [adapter]

        self.task(load, self.models_loaded)

    def models_loaded(self, adapters):
        super().models_loaded(adapters)
        if adapters[0].metadata.get("manual_inspection"):
            self.banner.setText("UNACCEPTED research candidate · FP32 C=0.01 · "
                                "Default model unchanged. Press Start to test system audio or select Audio File.")
            print(f"READY: {adapters[0].name}; classes={len(adapters[0].labels)}; bundle={BUNDLE}", flush=True)


def main():
    raise SystemExit("REJECTED: Drone V3 candidates are blocked. Start baseline with scripts/run.ps1.")
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    app.setApplicationName("Acoustic Model Lab")
    app.setOrganizationName("AcousticLab")
    window = CandidateWindow(auto_load=False)
    window.model_choice.addItem("Drone V3 FP32 C=0.01 — UNACCEPTED (manual test)", CHOICE)
    window.model_choice.setCurrentIndex(window.model_choice.findData(CHOICE))
    window.source_combo.setCurrentIndex(1)
    window.panels[0].show_below.setChecked(True)
    window.show()
    QTimer.singleShot(100, window.load_models)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
