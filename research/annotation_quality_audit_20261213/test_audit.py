"""Unit and integration tests for audit boundaries and scoped review persistence."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import HERE, SOURCE, audit_record, inputs, main, read, rules, select_queue, sha
from reviews import PROTOCOL, agreement, export_version, metrics, save, validate


@pytest.fixture(scope='module')
def corpus():
    return inputs()


def synthetic():
    record = dict(record_id='fixture', split='development', acoustics=dict(duration_seconds=2),
                  original_annotation=dict(clip_states=['Unknown']*522, events=[]))
    record['original_annotation']['clip_states'][0] = 'Positive'
    review = dict(record_id='fixture', clip_states=list(record['original_annotation']['clip_states']), events=[],
                  status='reviewed', reviewer='test-only', reviewed_at='2026-12-13T12:00:00+00:00',
                  review_scope=[0], protocol_version=PROTOCOL, full_clip_listened=True, comments='synthetic')
    return record, review


def test_scope_and_identity_requirements():
    record, review = synthetic()
    validate(review, record)
    for key, value in [('reviewer', ''), ('full_clip_listened', False), ('review_scope', []), ('protocol_version', 'bad')]:
        changed = dict(review, **{key: value})
        with pytest.raises(ValueError):
            validate(changed, record)
    review['clip_states'][1] = 'Negative'
    with pytest.raises(ValueError, match='outside'):
        validate(review, record)


@pytest.mark.parametrize('start,end', [(-1, 1), (1, 0), (0, 3), (0, float('nan'))])
def test_interval_validation(start, end):
    record, review = synthetic()
    review['events'] = [dict(index=0, start=start, end=end, state='Positive')]
    with pytest.raises(ValueError, match='interval'):
        validate(review, record)


def test_history_resume_locks_and_export(tmp_path):
    record, review = synthetic()
    records = {'fixture': record}
    path = tmp_path/'session.json'
    save(path, review, records, 'parent', 'canonical', 'queue')
    save(path, review, records, 'parent', 'canonical', 'queue')
    assert len(read(path)['history']) == 1
    review['clip_states'][0] = 'Unknown'
    save(path, review, records, 'parent', 'canonical', 'queue')
    session = read(path)
    assert len(session['history']) == 2
    assert session['history'][0]['after']['clip_states'][0] == 'Positive'
    with pytest.raises(ValueError, match='provenance'):
        save(path, review, records, 'changed-parent', 'canonical', 'queue')
    output = tmp_path/'overlay.json'
    export_version(output, session['annotations'], records, {})
    assert read(output)['metrics']['rejection_rate'] == 1
    assert record['original_annotation']['clip_states'][0] == 'Positive'
    with pytest.raises(FileExistsError):
        export_version(output, session['annotations'], records, {})
    assert metrics({}, records)['confirmation_rate'] is None


def test_agreement_requires_independent_reviewers():
    record, review = synthetic()
    other = copy.deepcopy(review)
    assert agreement({'fixture': review}, {'fixture': other})['pairs'] == 0
    other['reviewer'] = 'independent-test-only'
    assert agreement({'fixture': review}, {'fixture': other})['observed_agreement'] == 1
    other['clip_states'][0] = 'Unknown'
    assert agreement({'fixture': review}, {'fixture': other})['observed_agreement'] == 0


def test_queue_reproducibility_and_boundaries(corpus):
    mapping, rows = corpus
    issues = [i for r in rows for i in audit_record(r, mapping['classes'], rules())]
    queue = select_queue(rows, issues)
    assert queue == read(HERE/'review-queue.json')
    assert select_queue(list(reversed(rows)), list(reversed(issues))) == queue
    assert len(queue['records']) == 100
    assert len({r['parent_recording_id'] for r in queue['records']}) == 100
    assert {r['split'] for r in queue['records']} == {'development', 'validation'}
    assert len({r['dataset'] for r in queue['records']}) == 6
    assert queue['total_duration_seconds'] <= 7200


def test_auditor_detects_corruption(corpus):
    mapping, rows = corpus
    row = copy.deepcopy(next(r for r in rows if r['dataset'] == 'RealDESED' and r['original_annotation']['events']))
    event = row['original_annotation']['events'][0]
    row['original_annotation']['clip_states'][event['index']] = 'Negative'
    event['end'] = row['acoustics']['duration_seconds']+1
    row['original_annotation']['events'].append(copy.deepcopy(event))
    categories = {i['category'] for i in audit_record(row, mapping['classes'], rules())}
    assert {'negative', 'semantic_mapping', 'interval', 'duplicate_annotation', 'clip_event_conflict', 'provenance'} <= categories


def test_integration_rebuild_without_holdout(tmp_path, monkeypatch):
    original = Path.open
    def guarded(path, *args, **kwargs):
        if path.name in ('dataset-manifest.json', 'holdout-manifest.json'):
            # Byte-only integrity hashing is allowed; parsing annotations is not.
            assert (args and args[0] == 'rb') or kwargs.get('mode') == 'rb'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    main(tmp_path)
    for name in ('annotation-audit.json', 'annotation-eligibility.json', 'review-queue.json', 'coverage-report.json', 'input-locks.json'):
        assert read(tmp_path/name) == read(HERE/name)
    assert sha(tmp_path/'annotation-issues.csv') == sha(HERE/'annotation-issues.csv')
    assert read(tmp_path/'human-reviewed-annotations.json')['annotations'] == {}
