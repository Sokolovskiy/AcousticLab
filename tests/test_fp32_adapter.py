import numpy as np
from src.audio import AudioWindow
from src.config import Settings, ROOT


def test_fp32_adapter_reproduces_original_waveform_model(fp32_adapters):
    from vendor.yamnet import yamnet, params
    reference = yamnet.yamnet_frames_model(params.Params())
    reference.load_weights(str(ROOT / "models/yamnet-reference.h5"))
    x = np.random.default_rng(90).normal(0,0.04,32000).astype(np.float32)
    expected = reference(x,training=False)[0].numpy().mean(0)
    prediction = fp32_adapters[0].predict(AudioWindow(x,16000,0,2))
    np.testing.assert_allclose(prediction.scores,expected,atol=2e-5,rtol=2e-5)
    assert fp32_adapters[0].metadata['precision'] == 'FP32 CPU'
    assert prediction.mel.shape == (64,96)


def test_legacy_settings_migrate_to_improved_int8(tmp_path):
    path=tmp_path/'settings.json'
    path.write_text('{"yamnet_variant":"published","hop_seconds":0.5}')
    settings=Settings.load(path)
    assert settings.yamnet_variant=='improved'
    assert settings.hop_seconds==0.5


def test_gui_initialization_selects_improved_int8(app, monkeypatch):
    from src.ui.main_window import MainWindow
    from PySide6.QtWidgets import QComboBox
    window=MainWindow(Settings(),auto_load=False)
    assert 'INT8' in window.windowTitle()
    assert 'INT8' in window.class_model.text()
    assert not hasattr(window,'history_table')
    window.close()
