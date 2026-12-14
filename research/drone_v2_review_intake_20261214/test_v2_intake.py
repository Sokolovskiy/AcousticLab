"""Check private evidence handling and fail-closed human review admission."""
import copy

import pytest

from research.drone_v2_review_intake_20261214.intake import (
    GUI, development_delta, freeze, read, unknown_time,
)
from research.drone_multicopter_v2_20261214.core import validate, windows


@pytest.fixture
def reviewed_queue():
    records = copy.deepcopy(read(GUI/'development-manifest.json')['records'])
    annotations = {}
    for record in records:
        state = 'Positive' if record['kind']=='fpv' else 'Negative'
        annotation = dict(record_id=record['record_id'],clip_states=['Unknown']*522,
            events=[],comments='',status='reviewed',reviewer='test-fixture',review_scope=[521],
            full_clip_listened=True,family_audibility='Unknown',reviewed_at='2026-12-14T09:00:00+00:00',
            protocol_version='electric-multicopter-human-review-v1')
        annotation['clip_states'][521] = state
        if state == 'Positive':
            annotation['events'] = [dict(index=521,start=2.,end=16.,state='Positive')]
        annotations[record['record_id']] = annotation
    return records, annotations


def test_freeze_preserves_scope_privacy_and_conservative_license(reviewed_queue):
    overlay = freeze(*reviewed_queue)
    assert len(overlay)==4
    assert overlay[0]['license']=='CC-BY-NC-4.0'
    assert overlay[0]['archived_license'].endswith('/by/3.0/')
    for row in overlay:
        assert row['clip_states'][:521]==['Unknown']*521
        assert 'reviewer' not in row and row['reviewer_recorded']
        assert row['family_audibility']=='Unknown'
        assert row['speech_annotation_state']=='Unknown' and not row['speech_absence_inferred']


def test_whole_negative_is_explicit_even_with_shorter_negative_event(reviewed_queue):
    records, annotations = reviewed_queue
    record = records[2]
    annotations[record['record_id']]['events'] = [dict(index=521,start=0.,end=10.,state='Negative')]
    row = freeze(records, annotations)[2]
    assert row['intervals'][0]['end']==record['acoustics']['duration_seconds']
    assert row['unknown_intervals']==[]


def test_positive_does_not_clear_quarantine_or_fill_gaps(reviewed_queue):
    row = freeze(*reviewed_queue)[-1]
    assert row['quarantined'] and row['license_review_resolved'] is False
    assert row['unknown_intervals'][0]['start']==0. and row['unknown_intervals'][0]['end']==2.
    assert row['unknown_intervals'][1]['start']==16.
    assert row['independent_test_eligible'] is False
    assert row['next_training_review_eligible'] is False


@pytest.mark.parametrize('mutation', ['missing','extra','pending','scope','time','overlap','range'])
def test_invalid_or_incomplete_review_rejected(reviewed_queue, mutation):
    records, annotations = reviewed_queue
    key = records[-1]['record_id']
    if mutation=='missing':
        annotations.pop(key)
    elif mutation=='extra':
        annotations['unrelated']=copy.deepcopy(annotations[key])
    elif mutation=='pending':
        annotations[key]['status']='pending'
    elif mutation=='scope':
        annotations[key]['clip_states'][0]='Positive'
    elif mutation=='time':
        annotations[key]['reviewed_at']='2026-12-14T09:00:00'
    elif mutation=='overlap':
        annotations[key]['events'].append(dict(index=521,start=3.,end=4.,state='Positive'))
    else:
        annotations[key]['events'][0]['end']=1000.
    with pytest.raises(ValueError):
        freeze(records, annotations)


def test_delta_is_review_only_and_groups_same_uploader(reviewed_queue):
    records, annotations = reviewed_queue
    rows = development_delta(records, freeze(records,annotations))
    validate(rows)
    assert len(rows)==3 and len({r['group_id'] for r in rows})==2
    assert all(r['split']=='review' and r['prospective_split']=='development_only' for r in rows)
    assert all(r['previously_reviewed'] and not r['independent_session'] for r in rows)
    assert rows[0]['license']=='CC-BY-NC-4.0'
    assert all(r['family']=='unresolved_non_drone' for r in rows)
    assert all(w['label']==0 for r in rows for w in windows(r))


def test_explicit_unknown_intervals_remain_unknown():
    intervals = [dict(start=0.,end=1.,label=None,verified=False),
                 dict(start=1.,end=2.,label=1,verified=True)]
    assert unknown_time(3.,intervals)==[dict(start=0.,end=1.,label=None,verified=False),
                                      dict(start=2.,end=3.,label=None,verified=False)]
