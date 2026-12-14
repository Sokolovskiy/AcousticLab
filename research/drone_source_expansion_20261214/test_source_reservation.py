"""Synthetic safety gates and metadata-only integrity checks; no test scoring."""
import copy
import numpy as np
import pytest
from research.drone_source_expansion_20261214 import prepare as p
from research.drone_source_expansion_20261214.inspect_sources import sha


@pytest.mark.parametrize('path',['Final Holdout/x.wav','research/final_holdout/x.wav','../outside.wav'])
def test_forbidden_paths(path):
    with pytest.raises(ValueError):
        p.checked_path(path)


def test_partial_duplicate_detection():
    rng=np.random.default_rng(34)
    original=rng.normal(size=18000)
    crop=original[5000:12000]*0.25
    result=p.approximate_overlap(crop,original)
    assert result and result['ncc_1khz']>.999
    assert p.approximate_overlap(crop,rng.normal(size=18000)) is None


def record(prefix='poland15190811:',label=1,license='CC-BY-4.0'):
    return dict(id=prefix+'fixture',group_id='single-session',license=license,
                label=label,duration=30.,evidence='Synthetic fixture')


def test_whole_group_exclusion():
    assert p.test_records([record()],{'single-session'})==[]


@pytest.mark.parametrize('license',[None,'Unknown','CC-BY-NC-4.0'])
def test_unknown_or_unapproved_rights_rejected(license):
    assert p.test_records([record(license=license)],set())==[]


def test_presence_is_not_window_truth():
    row=p.test_records([record('svanstrom:',license='CC0-1.0')],set())[0]
    assert not row['window_metrics_eligible']
    assert row['intervals'][0]['label'] is None
    assert not row['intervals'][0]['verified']


def test_protocol_annotations_and_grouping():
    rows=p.test_records([record(),record('glasgow1348:',0)],set())
    assert all(r['window_metrics_eligible'] for r in rows)
    assert all(r['group_id']=='single-session' for r in rows)
    assert not any(r['human_audibility_verified'] for r in rows)
    assert p.test_records([record('freesound:')],set())==[]


def test_closed_metadata_both_labels_and_policy():
    data=p.read(p.HERE/'closed-test-v2.manifest.json')
    rows=data['records']
    assert {r['label'] for r in rows}=={0,1}
    assert len({r['group_id'] for r in rows})==3
    assert sum(r['duration'] for r in rows)==420
    assert all(r['split']=='test' and r['sealed'] for r in rows)
    lock=p.read(p.HERE/'closed-test-v2.lock.json')
    assert lock['test_evaluations']==0
    assert not lock['existing_final_holdout_accessed']
    assert 'threshold selection' in lock['forbidden_usage']


@pytest.mark.parametrize('version',['','-v2'])
def test_sealed_input_and_code_snapshots(version):
    lock=p.read(p.HERE/f'closed-test{version}.lock.json')
    for name,value in lock['inputs'].items():
        assert sha(p.HERE/name)==value
    directory=p.HERE/'source-snapshot'/('selection-v2' if version else 'selection-v1')
    for name,value in lock['code_sha256'].items():
        assert sha(directory/(name+'.txt'))==value


def test_blinded_queue_preserves_all_classes():
    rows=p.read(p.HERE/'review/development-manifest.json')['records']
    assert len(rows)==4 and len({r['source_group'] for r in rows})==2
    assert all(r['original_annotation']['clip_states']==['Unknown']*522 for r in rows)
    assert all(not r['original_annotation']['events'] and not r['quarantined'] for r in rows)
    assert all(r['license']=='CC0-1.0' and r['split']=='development' for r in rows)


def test_no_new_duplicate_suspicions():
    audit=p.read(p.HERE/'noise-v2-duplicate-audit.json')
    assert not audit['matches'] and not audit['cross_group_suspicions']
    assert not audit['model_inference'] and not audit['final_holdout_accessed']
