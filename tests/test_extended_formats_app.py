"""Exercise manual format selection, pinned artifacts, and integer I/O."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from src.config import ROOT, Settings
from src.models.base import load_labels
from src.models.catalog import EXTENDED_FORMATS, EXTENDED_FORMATS_DIRECTORY, load_model
from src.models.manager import sha256
from src.models.registry import default_model_id, entries, verify_registered


@pytest.mark.parametrize('key', EXTENDED_FORMATS)
def test_experiments_require_explicit_selection_before_runtime(key, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'tensorflow', None)
    with pytest.raises(ValueError, match='EXPERIMENTAL'):
        load_model(key, Settings())


@pytest.mark.parametrize('key', EXTENDED_FORMATS)
def test_actual_format_preserves_labels_frontend_scores_and_thresholds(key):
    from src.models.yamnet import patches
    from src.live_thresholds import LiveThresholdPolicy
    from src.audio import AudioWindow
    adapter = load_model(key, Settings(), manual_selection=True)
    labels = load_labels(ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv')
    assert adapter.labels == labels and len(labels) == 522
    assert adapter.metadata['status'] == 'EXPERIMENTAL'
    assert adapter.metadata['manual_selection_only'] and not adapter.metadata['hardware_validated']
    mel = np.load(EXTENDED_FORMATS_DIRECTORY / 'benchmark-input.npy')
    expected = np.load(EXTENDED_FORMATS_DIRECTORY / 'test-window-scores.npz')[EXTENDED_FORMATS[key]][0]
    np.testing.assert_array_equal(adapter.infer(mel), expected)
    pcm = np.zeros(15600, np.float32)
    actual, padding = adapter.preprocess(pcm, 16000)
    reference, reference_padding = patches(pcm, 16000)
    np.testing.assert_array_equal(actual, reference)
    assert padding == reference_padding
    policy = LiveThresholdPolicy(Settings()).decide(adapter, AudioWindow(pcm, 16000, 0, .975))
    np.testing.assert_array_equal(policy.thresholds[:521], np.full(521, .3, np.float32))
    assert policy.thresholds[521] == np.float32(.768 if key == 'extended_qat_int8' else .781)
    assert not policy.profile_active
    assert adapter.input['dtype'] == (np.int16 if key == 'extended_int16x8' else np.int8 if key == 'extended_qat_int8' else np.float32)
    if key == 'extended_qat_int8':
        assert adapter.metadata['training_performed'] and adapter.metadata['selected_optimizer_steps'] == 60


def test_manual_permission_does_not_allow_other_experiments_or_rejected_models():
    assert default_model_id() == 'extended_fp32'
    for row in entries():
        if row['status'] == 'REJECTED' or (row['status'] == 'EXPERIMENTAL' and not row.get('desktop_manual_selection')):
            with pytest.raises(ValueError, match='blocked'):
                verify_registered(ROOT / row['model_path'], manual_selection=True)


def test_experimental_default_is_rejected(tmp_path, monkeypatch):
    from src.models import registry
    data = json.loads(registry.REGISTRY_PATH.read_text())
    data['default_model_id'] = 'extended_fp16'
    path = tmp_path / 'registry.json'
    path.write_text(json.dumps(data))
    monkeypatch.setattr(registry, 'REGISTRY_PATH', path)
    with pytest.raises(ValueError, match='default'):
        registry.default_model_id()


def test_manifest_tampering_fails_before_tensorflow(tmp_path, monkeypatch):
    from src.models import registry
    from src.models.yamnet_extended import ExperimentalExtendedYamnetAdapter
    import shutil
    import sys
    key = 'extended_fp16'
    row = next(r for r in entries() if r['model_id'] == key)
    source = ROOT / row['model_path']
    shutil.copyfile(source, tmp_path / source.name)
    manifest = EXTENDED_FORMATS_DIRECTORY / 'artifact_manifest.json'
    (tmp_path / manifest.name).write_bytes(manifest.read_bytes() + b' ')
    monkeypatch.setattr(registry, 'entries', lambda: [dict(row, model_path=str(tmp_path / source.name))])
    monkeypatch.setitem(sys.modules, 'tensorflow', None)
    with pytest.raises(ValueError, match='manifest checksum'):
        ExperimentalExtendedYamnetAdapter(tmp_path, EXTENDED_FORMATS[key], manual_selection=True)


@pytest.mark.parametrize('key', EXTENDED_FORMATS)
def test_gui_explicit_initialization_shows_format_and_all_classes(app, monkeypatch, key):
    from src.ui.main_window import MainWindow
    window = MainWindow(Settings(playback=False), auto_load=False)
    errors = []
    monkeypatch.setattr(window, 'show_error', errors.append)
    try:
        assert window.model_choice.currentData() == 'extended_fp32'
        index = window.model_choice.findData(key)
        assert index >= 0 and 'EXPERIMENTAL' in window.model_choice.itemText(index)
        window.model_choice.setCurrentIndex(index)
        window.load_models()
        deadline = time.monotonic() + 30
        while window.tasks and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert not errors and not window.tasks
        assert window.adapters[0].metadata['model_id'] == key
        assert window.class_table.rowCount() == 522
        assert window.start_button.isEnabled()
        assert 'EXPERIMENTAL' in window.panels[0].meta.text()
        assert window.adapters[0].metadata['sha256'] in window.manager_details.toPlainText()
    finally:
        window.close()
        app.processEvents()
