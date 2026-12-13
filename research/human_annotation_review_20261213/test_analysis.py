"""Independent reconciliation, safe replay and exact export regression checks."""
import copy
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze

RUN = Path(__file__).resolve().parent / 'run-01'


def session_annotations():
    annotations = {}
    for split in ('development', 'validation'):
        session = json.loads(gzip.decompress((RUN/'snapshots'/f'{split}-reviews.json.gz').read_bytes()))
        annotations.update(session['annotations'])
    return annotations


def test_snapshot_counts_and_independent_pair_reconciliation():
    annotations = session_annotations()
    _, rows = analyze.inputs()
    records = {r['record_id']: r for r in rows}
    completed = {rid: a for rid, a in annotations.items() if a['status'] == 'reviewed'}
    assert len(annotations) == 88 and len(completed) == 76
    pairs = [(records[rid]['original_annotation']['clip_states'][i], a['clip_states'][i])
             for rid, a in completed.items() for i in a['review_scope']]
    assert len(pairs) == 118
    assert sum(old == new and new != 'Unknown' for old, new in pairs) == 110
    assert sum(old != new for old, new in pairs) == 8
    assert sum(old == 'Positive' and new != 'Positive' for old, new in pairs) == 5
    assert sum(new == 'Unknown' for old, new in pairs) == 5
    result = analyze.read(RUN/'analysis.json')
    for field in ('by_dataset','by_split'):
        assert sum(g['reviewed'] for g in result[field].values()) == 76
        for metric in ('checked','confirmed','corrected','rejected','ambiguous'):
            assert sum(g['counts'][metric] for g in result[field].values()) == result['counts'][metric]
    assert sum(g['counts']['checked'] for g in result['by_class']) == 118
    assert result['transitions'] == {
        'Positive': {'Positive':91,'Negative':0,'Unknown':5},
        'Negative': {'Positive':0,'Negative':19,'Unknown':0},
        'Unknown': {'Positive':3,'Negative':0,'Unknown':0}}
    with (RUN/'reviewed-pairs.csv').open(encoding='utf-8', newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 118
    with (RUN/'queue-status.csv').open(encoding='utf-8', newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 100


def test_overlay_is_exact_completed_subset_and_provenance():
    annotations = session_annotations()
    overlay = analyze.read(RUN/'human-overlay-v1.json')
    assert overlay['annotations'] == {rid:a for rid,a in annotations.items() if a['status']=='reviewed'}
    assert overlay['parent_locks'] == analyze.read(analyze.AUDIT/'input-locks.json')
    assert overlay['original_annotations_overwritten'] is False
    assert all(len(a['clip_states']) == 522 for a in overlay['annotations'].values())
    provenance = analyze.read(RUN/'provenance.json')
    for path, expected in provenance['local_review_sha256'].items():
        raw = gzip.decompress((RUN/'snapshots'/f'{Path(path).name}.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest() == expected
    for path, expected in provenance['input_sha256'].items():
        assert analyze.sha(analyze.ROOT/path) == expected
    for path, expected in analyze.read(RUN/'SHA256.json').items():
        assert analyze.sha(RUN/path) == expected


def test_event_comparison_preserves_duplicates_and_ignores_order():
    first = dict(events=[dict(index=0,state='Positive',start=0,end=1),
                         dict(index=1,state='Unknown',start=1,end=2)])
    second = copy.deepcopy(first)
    second['events'].reverse()
    second['events'][0]['provenance'] = 'different metadata'
    assert analyze.event_signature(first) == analyze.event_signature(second)
    second['events'].append(copy.deepcopy(second['events'][0]))
    assert analyze.event_signature(first) != analyze.event_signature(second)
    second = copy.deepcopy(first)
    second['events'][0]['end'] = 0.5
    assert analyze.event_signature(first) != analyze.event_signature(second)


def test_no_interval_edits_in_current_or_history_and_unknown_caveat():
    result = analyze.read(RUN/'analysis.json')
    interval = result['intervals']
    assert interval['original_events'] == interval['reviewed_events'] == 402
    assert interval['records_with_original_events'] == 9
    assert interval['changed_records'] == interval['removed_events'] == interval['added_events'] == 0
    assert result['history_entries'] == 235 and result['history_event_changes'] == 0
    assert interval['retained_positive_events_with_unknown_clip'] == 23
    assert set(interval['records_with_positive_events_unknown_clip']) == {'tut-sed2017:a005','tut-sed2017:b004'}


def test_safe_deterministic_replay_and_no_overwrite(tmp_path, monkeypatch):
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        assert 'holdout' not in path.name.lower()
        assert path.name != 'dataset-manifest.json'
        assert path.suffix.lower() not in ('.wav','.flac','.mp3','.tflite','.h5','.onnx')
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded_open)
    output = tmp_path/'replay'
    analyze.main(output, RUN)
    for name in ('analysis.json','human-overlay-v1.json','REPORT.uk.md','reviewed-pairs.csv','queue-status.csv'):
        assert (output/name).read_bytes() == (RUN/name).read_bytes()
    with pytest.raises(FileExistsError):
        analyze.main(output, RUN)
