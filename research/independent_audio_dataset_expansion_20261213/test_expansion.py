"""Tests target leakage, missing-label conservatism and event provenance."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import extend_splits, group_components, make_record, read, HERE
from core import near_duplicate, validate_annotation
from annotate_expansion import initial_annotation, export_reviews


def test_transitive_group_components():
    rows = [dict(group_keys=['speaker:1','book:A']), dict(group_keys=['speaker:2','book:A']),
            dict(group_keys=['speaker:2','book:B']), dict(group_keys=['speaker:3','book:C'])]
    group_components(rows)
    assert len({row['related_group'] for row in rows[:3]}) == 1
    assert rows[3]['related_group'] != rows[0]['related_group']


def test_frozen_conflict_quarantined():
    old = [dict(related_group='a', split='holdout'), dict(related_group='b', split='development'),
           dict(related_group='b', split='holdout')]
    before = copy.deepcopy(old)
    new = [dict(record_id='1',related_group='a'), dict(record_id='2',related_group='b')]
    accepted, quarantine = extend_splits(old, new)
    assert old == before
    assert accepted[0]['split'] == 'holdout'
    assert quarantine == [dict(record_id='2', reason='conflicting_frozen_groups')]


def test_imported_events_preserved_without_manual_review():
    row = dict(record_id='example', original_annotation=dict(clip_states=['Unknown']*522,
               events=[dict(index=301,start=1.,end=2.,state='Positive',provenance='source')]))
    annotation = initial_annotation(row)
    assert annotation['events'] == row['original_annotation']['events']
    annotation['events'][0]['start'] = 0.
    assert row['original_annotation']['events'][0]['start'] == 1.
    assert annotation['status'] == 'pending' and not annotation['reviewer']


def test_gain_shift_and_stereo_mono_duplicate_search():
    rng = np.random.default_rng(20261213)
    wave = rng.normal(size=24000).astype(np.float32)
    assert near_duplicate(wave, np.r_[np.zeros(900), -.3*wave])[0]
    assert near_duplicate(wave[2000:18000], wave)[0]
    assert not near_duplicate(wave, rng.normal(size=24000))[0]


def test_documented_duplicate_blind_spots():
    rng = np.random.default_rng(25)
    wave = rng.normal(size=24000).astype(np.float32)
    # These expected misses document scope; no detector tuning uses corpus labels.
    assert not near_duplicate(wave[:16000], wave[8000:])[0]
    assert not near_duplicate(wave[:7000], wave[:7000])[0]


def test_event_csv_export_retains_source_provenance(tmp_path):
    import csv
    row = dict(record_id='example',original_annotation=dict(clip_states=['Unknown']*522,
               events=[dict(index=301,start=1.,end=2.,state='Positive',provenance='published',source_label='car')]))
    annotation=initial_annotation(row)
    path=tmp_path/'review.csv'
    export_reviews(path,{'example':annotation},{'class_map_sha256':'locked'})
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    assert len(rows)==523
    assert rows[-1]['event_provenance']=='published' and rows[-1]['source_label']=='car'
    assert rows[-1]['status']=='pending' and rows[-1]['class_map_sha256']=='locked'


def test_frozen_real_corpus_integration():
    from verify import verify
    result = verify()
    assert result['old_records_and_splits_unchanged']
    assert result['verified_audio_files'] >= 1000
    rows = read(HERE / 'dataset-manifest.json')['records'][677:]
    if (HERE/'v2/dataset-manifest.json').exists():
        rows=read(HERE/'v2/dataset-manifest.json')['records'][677:]
    for row in rows:
        states = row['original_annotation']['clip_states']
        if row['dataset'] in ('FMA','LibriSpeech'):
            assert states.count('Positive') in (1,2)
            assert states.count('Unknown') == 522-states.count('Positive')
            assert states.count('Negative') == 0
        elif row['dataset']=='TUT-SED2017':
            assert {i for i,state in enumerate(states) if state=='Negative'} <= {48,301}
        else:
            from extend_household import MAPPING,NEGATIVE_TARGETS
            labels=read(HERE/'class-mapping.json')['classes']
            by_name={label['display_name']:int(label['index']) for label in labels}
            allowed={by_name[MAPPING[label]] for label in NEGATIVE_TARGETS[row['source_category']]}
            assert {i for i,state in enumerate(states) if state=='Negative'} <= allowed
        for event in row['original_annotation']['events']:
            assert states[event['index']] == 'Positive' and event['provenance']


@pytest.mark.parametrize('start,end', [(-1,1),(1,float('nan')),(0,10),(2,1)])
def test_interval_bounds(start,end):
    row = dict(record_id='x',acoustics=dict(duration_seconds=5))
    with pytest.raises(ValueError):
        validate_annotation(dict(record_id='x',clip_states=['Unknown']*522,status='pending',
                            events=[dict(index=0,start=start,end=end,state='Positive')]),row)


def test_degenerate_silence_windows_do_not_confirm_duplicates():
    from duplicate_diagnostics import nondegenerate_correlation
    rng=np.random.default_rng(313)
    left=rng.normal(size=240000).astype(np.float32)*2
    right=np.r_[rng.normal(size=240000),np.zeros(300000)].astype(np.float32)*2
    assert near_duplicate(left,right)[0]
    assert not nondegenerate_correlation(left,right)[0]
    assert nondegenerate_correlation(left,np.r_[np.zeros(5000),-.4*left])[0]


def test_source_text_container_preserves_exact_bytes(tmp_path,monkeypatch):
    import source_texts
    source=tmp_path/'source'
    source.mkdir()
    raw=b'0.0\t1.0\tlabel \t\r\n\r\n'
    (source/'original.ann').write_bytes(raw)
    packed=source/'text-artifacts.json'
    monkeypatch.setattr(source_texts,'SOURCES',source)
    monkeypatch.setattr(source_texts,'PACK',packed)
    source_texts.pack()
    restored=tmp_path/'restored'
    monkeypatch.setattr(source_texts,'SOURCES',restored)
    source_texts.restore()
    assert (restored/'original.ann').read_bytes()==raw
    (restored/'original.ann').write_bytes(b'corrupted')
    with pytest.raises(AssertionError):
        source_texts.restore()
