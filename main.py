from __future__ import annotations

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")


def main():
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication, QMessageBox
    from src.ui.main_window import MainWindow
    app = QApplication(sys.argv)
    if os.name == "nt":
        for filename in ("segoeui.ttf", "seguisb.ttf", "seguisym.ttf"):
            QFontDatabase.addApplicationFont(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", filename))
    app.setFont(QFont("Segoe UI", 10))
    app.setApplicationName("Acoustic Model Lab")
    app.setOrganizationName("AcousticLab")
    try:
        window = MainWindow()
    except Exception as exc:
        QMessageBox.critical(None, "Unable to start Acoustic Model Lab", str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
