"""Freeze operational identity, preprocessing, outputs and session evidence."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import soundfile as sf

from src.config import ROOT, Settings
from src.models.catalog import EXTENDED_DIRECTORY, MODEL_OPTIONS, load_model
from src.models.manager import sha256
from src.models.registry import entries, verify_registered
from src.models.yamnet_extended import ExtendedYamnetAdapter

AUDIT = ROOT / 'reports/regression-audit-20261212-01/run-01'


def test_frozen_preprocessing_and_regression_evidence():
    references = json.loads((ROOT / 'tests/baseline-reference.json').read_text())
    lifecycle = json.loads((ROOT / 'tests/stale-inference-reference.json').read_text())
    assert set(lifecycle) == {'src/audio.py', 'src/engine.py'}
    for path, record in lifecycle.items():
        assert references[path] == record['previous_sha256']
        tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
        frozen = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                  for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                  and node.name in record['frozen_ast']}
        assert frozen == record['frozen_ast'], path
        references[path] = record['sha256']
    for path, expected in references.items():
        assert sha256(ROOT / path) == expected, path


def test_registry_inventory_and_manifest_fingerprints():
    rows = entries()
    paths = {p.resolve() for base in ('models', 'research') for p in (ROOT / base).rglob('*')
             if p.suffix in ('.tflite', '.h5', '.pt', '.keras')}
    # Unregistered research exports remain offline; every desktop entry is pinned.
    assert {(ROOT / r['model_path']).resolve() for r in rows} <= paths
    assert {key for key, _ in MODEL_OPTIONS} <= {r['model_id'] for r in rows}
    assert len([r for r in rows if r['status'] == 'REJECTED']) == 6
    for row in rows:
        assert row['status'] in {'BASELINE', 'ACCEPTED', 'EXPERIMENTAL', 'REJECTED'}
        assert sha256(ROOT / row['model_path']) == row['sha256']
        assert row['creation_date'] and (ROOT / row['research_report']).is_file()
        if row['manifest_path']:
            manifest = json.loads((ROOT / row['manifest_path']).read_text())
            export_key = row.get('manifest_export', row['precision'].lower())
            assert manifest['exports'][export_key]['sha256'] == row['sha256']


def test_rejected_and_unknown_models_fail_before_runtime(monkeypatch, tmp_path):
    import sys
    monkeypatch.setitem(sys.modules, 'tensorflow', None)
    for row in entries():
        if row['status'] == 'REJECTED':
            with pytest.raises(ValueError, match='REJECTED'):
                ExtendedYamnetAdapter((ROOT / row['model_path']).parent, row['precision'].lower())
    with pytest.raises(ValueError, match='registered'):
        verify_registered(tmp_path / 'unknown.tflite')
    corrupt = tmp_path / 'corrupt.tflite'
    corrupt.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='SHA256'):
        verify_registered(corrupt, 'extended_fp32')
    result = subprocess.run([sys.executable, '-B', str(ROOT / 'research/drone_only_v3/launch_candidate.py')],
                            capture_output=True, text=True)
    assert result.returncode != 0 and 'REJECTED' in result.stderr


@pytest.mark.parametrize('precision', ['fp32', 'int8'])
def test_baseline_numeric_outputs_are_frozen(precision):
    adapter = load_model('extended_' + precision, Settings())
    assert adapter.metadata['status'] == 'BASELINE'
    assert adapter.metadata['version'] == 'V1/V2'
    assert Path(adapter.metadata['model_path']).parent == EXTENDED_DIRECTORY
    inputs = np.load(AUDIT / 'fresh_features.npz')['mel']
    expected = np.load(AUDIT / 'fresh_scores.npz')['baseline_' + precision]
    actual = np.asarray([adapter.infer(m[None]) for m in inputs])
    # Same pinned CPU runtime: compare every output, including all original classes.
    np.testing.assert_array_equal(actual, expected)
    if precision == 'int8':
        from src.models.yamnet import dequantize
        raw = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
        np.testing.assert_array_equal(dequantize(raw, adapter.output), np.arange(256) / 256)


def test_frontend_matches_all_public_frozen_windows():
    from src.models.yamnet import patches
    corpus = json.loads((AUDIT / 'corpus.json').read_text())
    frozen = np.load(AUDIT / 'fresh_features.npz')['mel']
    for i, row in enumerate(corpus['windows']):
        if row['corpus'] != 'public_validation':
            continue
        pcm, rate = sf.read(ROOT / row['path'], dtype='float32', always_2d=True)
        mel, padding = patches(pcm[round(row['start'] * rate):round(row['end'] * rate)], rate)
        np.testing.assert_array_equal(mel, frozen[i:i+1])
        assert padding == 0


def test_default_gui_identity_and_journal(app, monkeypatch, tmp_path):
    from src.ui import main_window
    from src.session_log import SessionJournal
    from src.audio import AudioWindow
    monkeypatch.setattr(main_window, 'SessionJournal', lambda settings: SessionJournal(settings, tmp_path))
    window = main_window.MainWindow(Settings(), auto_load=False)
    try:
        assert window.model_choice.currentData() == MODEL_OPTIONS[0][0] == 'extended_fp32'
        adapter = load_model(window.model_choice.currentData(), window.settings)
        window.models_loaded([adapter])
        panel = window.panels[0]
        assert 'V1/V2' in panel.meta.text() and 'BASELINE' in panel.meta.text()
        assert adapter.metadata['sha256'][:12] in panel.meta.text()
        assert adapter.metadata['sha256'] in panel.meta.toolTip()
        assert adapter.metadata['sha256'] in window.manager_details.toPlainText()
        source = dict(mode='Audio File', sample_rate=44100, channels=1, path='fixture.wav')
        window.journal.configuration(window.settings, [adapter], [panel], source, 'capture-test')
        panel.show_below.setChecked(True)
        panel.k.setCurrentIndex(1)
        rows = [json.loads(line) for line in window.journal.path.read_text(encoding='utf-8').splitlines()]
        assert len({r['session_id'] for r in rows}) == 1
        assert any(name.lower().startswith('tensorflow') and version == '2.15.1'
                   for name, version in rows[0]['dependencies'].items())
        assert next(r for r in rows if r['event'] == 'models_loaded')['runtime_versions']['tensorflow'] == '2.15.1'
        config = next(r for r in rows if r['event'] == 'capture_configuration')
        assert config['source']['sample_rate'] == 44100
        assert config['window_samples'] == 42998 and config['hop_samples'] == 22050
        np.testing.assert_array_equal(config['thresholds'][0]['thresholds'][:521], np.full(521, np.float32(.3)))
        assert config['thresholds'][0]['thresholds'][521] == np.float32(.781)
        assert rows[-1]['display'][0]['ranking'] == 'Top-10'
        assert rows[-1]['display'][0]['show_below_threshold']
        prediction = adapter.predict(AudioWindow(np.zeros(15600, np.float32), 16000, 0, .975))
        panel.set_prediction(prediction)
        ranked = prediction.top(10)
        for row, index in enumerate(ranked):
            assert float(panel.results.item(row, 1).text()) == pytest.approx(prediction.scores[index], abs=.00051)
    finally:
        window.close()
        app.processEvents()


def test_multilabel_metrics_count_only_known_labels():
    from src.research import multilabel_metrics
    from src.models.base import ClassLabel
    labels = [ClassLabel(0, 'a', 'A'), ClassLabel(1, 'b', 'B')]
    result = multilabel_metrics([[1, 1], [0, 1], [1, 0]], [[.9, .1], [.8, .9], [.2, .99]],
                               labels, .5, [[1, 1], [1, 1], [1, 0]])
    assert result['precision_micro'] == pytest.approx(2 / 3)
    assert result['recall_micro'] == .5
    assert result['f1_micro'] == pytest.approx(4 / 7)
