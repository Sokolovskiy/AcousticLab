"""Regression gates for scoped human intake, quarantine, grouping and metrics."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from research.drone_multicopter_v2_20261214 import prepare
from research.drone_multicopter_v2_20261214.core import evaluate, paired_bootstrap, validate, windows, weights

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def reviewed():
    overlay = prepare.read(ROOT/'research/drone_review_intake_20261213/human-overlay.json')['records'][0]
    candidates = []
    for split in ('development', 'validation'):
        candidates += prepare.read(ROOT/f'research/non_music_expansion_20261213/{split}-manifest.json')['records']
    source = next(r for r in candidates if r['record_id'] == overlay['record_id'])
    return copy.deepcopy(overlay), copy.deepcopy(source)


def test_scoped_negative_keeps_unknown_background(reviewed):
    item, source = reviewed
    row = prepare.adapt_overlay(item, source, 'esc50')
    assert row['family_audibility'] == 'Unknown'
    assert row['background_states'] == ['Unknown']*521
    assert row['family'] == 'unresolved_non_drone'
    assert row['intervals'] == item['intervals']
    assert {w['label'] for w in windows(row)} == {0}
    assert row['previously_reviewed'] and not row['independent_session']


@pytest.mark.parametrize('mutation', ['rights', 'checksum', 'scope', 'status', 'background', 'license', 'identity'])
def test_adapter_fails_closed(reviewed, mutation):
    item, source = reviewed
    if mutation == 'rights':
        item['quarantined'] = True
    elif mutation == 'checksum':
        item['audio_sha256'] = '0'*64
    elif mutation == 'scope':
        item['review_scope'] = [0,521]
    elif mutation == 'status':
        item['status'] = 'pending'
    elif mutation == 'background':
        item['clip_states'][0] = 'Negative'
    elif mutation == 'license':
        source['license'] = item['license'] = 'unresolved'
    else:
        source['record_id'] = 'unrelated'
    with pytest.raises(ValueError):
        prepare.adapt_overlay(item, source, 'esc50')


def test_quarantine_cannot_enter_even_with_positive_human_label(reviewed):
    row = prepare.adapt_overlay(*reviewed, 'esc50')
    row['quarantined'] = True
    row['intervals'][0]['label'] = 1
    with pytest.raises(ValueError, match='rights'):
        validate([row], check_files=False)


def test_unknown_and_unverified_intervals_are_excluded(reviewed):
    row = prepare.adapt_overlay(*reviewed, 'esc50')
    row['intervals'] = [dict(start=0., end=2., label=None, verified=True),
                        dict(start=2., end=5., label=0, verified=False)]
    assert list(windows(row)) == []


def test_approximate_copy_gain_polarity_and_offset():
    rng = np.random.default_rng(9)
    wave = rng.normal(size=3000)
    longer = np.r_[rng.normal(size=1000), -2*wave+0.3, rng.normal(size=1000)]
    match = prepare.ncc_match(wave, longer)
    assert match['offset_samples'] == 1000
    assert match['ncc'] > .9999
    assert prepare.ncc_match(wave, rng.normal(size=5000)) is None


def test_session_and_duplicate_split_leakage_rejected(reviewed):
    first = prepare.adapt_overlay(*reviewed, 'esc50')
    second = copy.deepcopy(first)
    second.update(id='different', split='validation')
    with pytest.raises(ValueError, match='crosses splits'):
        validate([first, second], check_files=False)


def test_group_and_recording_contributions():
    rows = [dict(recording_id='a', group_id='x')]*4 + [dict(recording_id='b',group_id='x')]*2
    rows += [dict(recording_id='c',group_id='y')]
    values = weights(rows)
    assert values[:4].sum() == pytest.approx(values[4:6].sum())
    assert values[:6].sum() == pytest.approx(values[6])


def test_metrics_reproduce_from_saved_windows():
    rows = [dict(recording_id='n',group_id='g1',interval_id=0,interval_start=0.,start=t,end=t+.975,label=0,family='diesel')
            for t in (0.,.5,1.)]
    rows += [dict(recording_id='p',group_id='g2',interval_id=0,interval_start=0.,start=t,end=t+.975,label=1,family='drone')
             for t in (0.,.5)]
    old, new = np.array([.8,.7,.1,.1,.2]), np.array([.8,.1,.1,.1,.9])
    result = evaluate(rows,new,.5)
    assert result['false_alarms'] == 1 and result['negative_seconds'] == pytest.approx(1.975)
    assert result['event_recall'] == 1 and result['recall'] == .5
    assert result['event_precision'] == .5
    assert result['latency_median_seconds'] == 1.475
    assert result == evaluate(json.loads(json.dumps(rows)),new.tolist(),.5)
    assert paired_bootstrap(rows,old,new,.5,.5,100) == paired_bootstrap(rows,old,new,.5,.5,100)


def test_blinded_queue_contains_diesel_and_whole_video():
    directory = Path(__file__).resolve().parent/'review'
    data = prepare.read(directory/'development-manifest.json')['records']
    assert len(data) == 4
    assert sum(r['family']=='diesel' for r in data) == 3
    video = next(r for r in data if r['record_id']=='youtube:QO91wfmHPMo')
    assert video['acoustics']['duration_seconds'] > 69
    for row in data:
        assert row['original_annotation']['clip_states'] == ['Unknown']*522
        assert not any('score' in key or 'prediction' in key for key in row)


def test_existing_gui_opens_separate_v2_queue(tmp_path):
    from research.drone_manual_review_20261213.review import QtWidgets, ReviewWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = ReviewWindow(directory=Path(__file__).resolve().parent/'review', review_directory=tmp_path)
    try:
        window.show()
        app.processEvents()
        assert len(window.records) == 4
        assert all(r['original_annotation']['clip_states'] == ['Unknown']*522 for r in window.records.values())
        assert window.search.isReadOnly()
    finally:
        window.close()
        app.processEvents()


def test_human_record_id_creates_portable_cache(reviewed, tmp_path):
    from types import SimpleNamespace
    from research.drone_multicopter_v2_20261214.run import feature_data
    row = prepare.adapt_overlay(*reviewed, 'esc50')
    row['id'] = 'human:portable:cache:test'
    extractor = lambda value, training=False: SimpleNamespace(numpy=lambda: np.zeros((len(value),1024)))
    baseline = SimpleNamespace(predict=lambda value: np.zeros(522))
    rows, embeddings, scores, mel = feature_data([row], {'train'}, extractor, baseline, tmp_path)
    files = list((tmp_path/'cache').glob('*.npz'))
    assert len(files) == 1 and ':' not in files[0].name
    assert len(rows) == len(embeddings) == len(scores) == len(mel) > 0
    # A second read must use the exact cached data, including patch counts.
    broken = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('Cache was not reused'))
    again = feature_data([row], {'train'}, broken, baseline, tmp_path)
    np.testing.assert_array_equal(embeddings, again[1])
