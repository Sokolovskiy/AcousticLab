import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def adapters():
    from src.models.yamnet import YamnetAdapter
    from src.models.efficientat import EfficientATAdapter
    required = ["yamnet-google-verified-int8.tflite", "mn04_as_mAP_432.pt", "yamnet_class_map.csv"]
    if not all((ROOT / "models" / name).exists() for name in required):
        pytest.skip("Run scripts/install.ps1 first")
    return [YamnetAdapter(ROOT / "models"), EfficientATAdapter(ROOT / "models")]


@pytest.fixture(scope="session")
def app():
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFontDatabase, QFont
    application = QApplication.instance() or QApplication([])
    if os.name == "nt":
        for font in ("segoeui.ttf", "seguisb.ttf", "seguisym.ttf"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/" + font)
    application.setFont(QFont("Segoe UI", 10))
    yield application


@pytest.fixture(scope="session")
def fp32_adapters(adapters):
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    return [YamnetFP32Adapter(ROOT / "models"), adapters[1]]
