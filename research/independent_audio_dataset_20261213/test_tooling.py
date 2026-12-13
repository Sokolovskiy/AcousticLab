"""Unit and integration coverage for blind annotations and corpus isolation."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (HERE, SPLITS, allocate, analyze_audio, export_reviews, initial_annotation,
                  near_duplicate, pcm_hash, read, save_review, sha, validate_annotation, write)


@pytest.fixture
def record(tmp_path):
    path = tmp_path / 'test.wav'
    generator = np.random.default_rng(52)
    sf.write(path, generator.normal(0, .1, 16000), 16000)
    metrics, _, _ = analyze_audio(path)
    return dict(record_id='test:1', path=path.name, sha256=sha(path), source_category='test',
                acoustics=metrics, license='synthetic test fixture',
                original_annotation=dict(clip_states=['Unknown'] * 522, provenance='Synthetic test, not corpus ground truth'))


def test_pcm_contract_includes_rate_shape_and_endianness():
    audio = np.arange(20, dtype=np.float32).reshape(-1, 1)
    assert pcm_hash(audio, 16000) == pcm_hash(audio.astype('>f4'), 16000)
    assert pcm_hash(audio, 16000) != pcm_hash(audio, 8000)
    assert pcm_hash(audio, 16000) != pcm_hash(audio.reshape(-1, 2), 16000)


def test_fuzzy_shift_gain_polarity_and_unrelated():
    generator = np.random.default_rng(9)
    audio = generator.normal(size=24000).astype(np.float32)
    transformed = np.r_[np.zeros(500), -.6 * audio, np.zeros(1000)].astype(np.float32)
    assert near_duplicate(audio, transformed)[0]
    assert near_duplicate(audio[4000:20000], transformed)[0]
    assert not near_duplicate(audio, generator.normal(size=24000))[0]
    assert not near_duplicate(np.zeros(16000), np.zeros(16000))[0]


def test_analysis_keeps_original_and_does_not_invent_noise(record, tmp_path):
    before = sha(tmp_path / record['path'])
    metrics, fingerprint, waveform = analyze_audio(tmp_path / record['path'])
    assert metrics['duration_seconds'] == 1
    assert metrics['sample_rate'] == 16000 and metrics['channels'] == 1
    assert metrics['background_noise'] is None and metrics['simultaneous_sound_count'] is None
    assert len(fingerprint) == 32 and len(waveform) == 8000
    assert sha(tmp_path / record['path']) == before


def test_split_groups_never_leak_and_is_deterministic():
    records = [dict(record_id=str(index), source_category=str(index % 8), related_group=str(index // 3)) for index in range(180)]
    first = allocate(copy.deepcopy(records))
    second = allocate(list(reversed(copy.deepcopy(records))))
    assert {row['record_id']: row['split'] for row in first} == {row['record_id']: row['split'] for row in second}
    assert {row['split'] for row in first} == set(SPLITS)
    assert all(len({row['split'] for row in first if row['related_group'] == group}) == 1 for group in {row['related_group'] for row in first})


@pytest.mark.parametrize('mutation', ['size', 'state', 'reviewer', 'nan', 'boundary', 'index', 'identity'])
def test_reject_invalid_annotations(record, mutation):
    annotation = initial_annotation(record)
    if mutation == 'size': annotation['clip_states'].pop()
    if mutation == 'state': annotation['clip_states'][0] = 'absent'
    if mutation == 'reviewer': annotation['status'] = 'reviewed'
    if mutation == 'nan': annotation['events'] = [dict(index=0, start=float('nan'), end=1, state='Positive')]
    if mutation == 'boundary': annotation['events'] = [dict(index=0, start=0, end=2, state='Positive')]
    if mutation == 'index': annotation['events'] = [dict(index=522, start=0, end=1, state='Positive')]
    if mutation == 'identity': annotation['record_id'] = 'wrong'
    with pytest.raises(ValueError):
        validate_annotation(annotation, record)


def test_reviews_and_export_preserve_unknown_and_original(record, tmp_path):
    original = copy.deepcopy(record)
    annotation = initial_annotation(record)
    annotation['clip_states'][0:2] = ['Positive', 'Negative']
    annotation.update(status='reviewed', reviewer='synthetic tester', events=[dict(index=0, start=.1, end=.4, state='Positive')])
    path = tmp_path / 'review.json'
    save_review(path, {record['record_id']: annotation}, {record['record_id']: record}, 'map-lock', 'manifest-lock')
    saved = read(path)
    assert saved['annotations'][record['record_id']]['clip_states'][521] == 'Unknown'
    assert record == original
    export_reviews(tmp_path / 'export.csv', saved['annotations'])
    export_reviews(tmp_path / 'export.json', saved['annotations'], dict(class_map_sha256='map-lock', manifest_sha256='manifest-lock'))
    assert read(tmp_path / 'export.json')['class_map_sha256'] == 'map-lock'
    assert len((tmp_path / 'export.csv').read_text().splitlines()) == 524
    with pytest.raises(FileExistsError):
        export_reviews(tmp_path / 'export.json', saved['annotations'])


@pytest.fixture
def gui_directory(record, tmp_path):
    labels = list(__import__('csv').DictReader((HERE.parents[1] / 'research/yamnet_extended/models/yamnet_extended_class_map.csv').open(encoding='utf-8')))
    write(tmp_path / 'class-mapping.json', dict(classes=labels, canonical_sha256='fixture-lock'))
    second = copy.deepcopy(record)
    second['record_id'] = 'test:2'
    for split in SPLITS:
        write(tmp_path / f'{split}-manifest.json', dict(records=[record, second], class_map_sha256='fixture-lock'))
    return tmp_path


def test_gui_save_resume_events_filters_and_holdout_gate(gui_directory, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtWidgets
    from annotate import AnnotationWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = AnnotationWindow(gui_directory)
    window.show()
    app.processEvents()
    assert [window.split.itemText(index) for index in range(window.split.count())] == ['development', 'validation']
    assert window.record_list.count() == 2
    window.search.setText('/m/09x0r')
    assert not window.table.isRowHidden(0)
    window.table.cellWidget(0, 4).setCurrentText('Positive')
    window.table.cellWidget(1, 4).setCurrentText('Negative')
    window.add_event(dict(index=0, start=.1, end=.5, state='Positive'))
    window.status.setCurrentText('reviewed')
    assert not window.save_current()
    window.reviewer.setText('synthetic tester')
    window.comments.setText('Fixture annotation only')
    assert window.save_current()
    window.record_list.setCurrentRow(1)
    window.record_list.setCurrentRow(0)
    assert window.table.cellWidget(1, 4).currentText() == 'Negative'
    assert window.events.rowCount() == 1
    window.status_filter.setCurrentText('reviewed')
    assert window.record_list.count() == 1
    window.close()
    resumed = AnnotationWindow(gui_directory)
    assert resumed.table.cellWidget(0, 4).currentText() == 'Positive'
    resumed.close()
    separate = AnnotationWindow(gui_directory, holdout=True)
    assert separate.split.count() == 1 and separate.split.currentText() == 'holdout'
    assert separate.review_directory.name == 'holdout'
    separate.close()


def test_frozen_corpus_integrity_and_no_cross_split_groups():
    manifest = read(HERE / 'dataset-manifest.json')
    rows = manifest['records']
    assert len(rows) == len({row['original_source_id'] for row in rows})
    assert len(rows) == len({row['sha256'] for row in rows}) == len({row['acoustics']['decoded_pcm_sha256'] for row in rows})
    identities = {row['source_id'] for row in read(HERE / 'historical-sources.json')['sources']}
    for row in rows:
        assert row['original_source_id'].split(':')[1] not in identities
        assert sha(HERE / row['path']) == row['sha256']
        assert row['original_annotation']['clip_states'][521] == 'Unknown'
        assert 'Negative' not in row['original_annotation']['clip_states']
    for group in {row['related_group'] for row in rows}:
        assert len({row['split'] for row in rows if row['related_group'] == group}) == 1
    union = set()
    for split in SPLITS:
        subset = read(HERE / f'{split}-manifest.json')
        expected = {row['record_id'] for row in rows if row['split'] == split}
        assert {row['record_id'] for row in subset['records']} == expected
        assert not union & expected
        union |= expected
        assert subset['reserved'] == (split == 'holdout')
    assert union == {row['record_id'] for row in rows}


def test_tooling_has_no_classifier_imports():
    import ast
    for name in ('core.py', 'prepare.py', 'annotate.py'):
        tree = ast.parse((HERE / name).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(alias.name.startswith(('tensorflow', 'torch', 'src.models')) for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('tensorflow', 'torch', 'src.models'))
