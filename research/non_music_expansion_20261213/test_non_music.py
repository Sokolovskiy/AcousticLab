"""Guard missing-label semantics, frozen splits and published timing provenance."""
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location('non_music_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load('build')
acquisition = load('acquire')
policy = builder.read(HERE / 'policy.json')
labels = builder.read(HERE.parent / 'independent_audio_dataset_expansion_20261213/v2/class-mapping.json')['classes']
by_name = {row['display_name']: int(row['index']) for row in labels}


def test_disjunctive_labels_and_broader_absences_remain_unknown():
    annotated, invalid = builder.annotation([dict(filename='x', **{'class': 'cutlery_dishes'}, onset='0', offset='1')], 3, policy, by_name)
    states = annotated['clip_states']
    assert not invalid
    for name in ('Cutlery, silverware', 'Dishes, pots, and pans', 'Door', 'Speech', 'Conversation', 'Music', 'Water', 'Bell'):
        assert states[by_name[name]] == 'Unknown'
    assert states.count('Negative') == len(policy['negative_targets'])


def test_publisher_broad_appliance_label_does_not_become_microwave():
    raw = [dict(filename='x', **{'class': label}, onset='0', offset='1') for label in ('microwave', 'bell_ringing', 'keychain')]
    annotated, invalid = builder.annotation(raw, 3, policy, by_name)
    states = annotated['clip_states']
    assert not invalid
    assert states[by_name['Microwave oven']] == 'Unknown'
    assert states[by_name['Bell']] == 'Unknown'
    assert states[by_name['Doorbell']] == 'Positive'
    assert states[by_name['Keys jangling']] == 'Positive'
    empty, _ = builder.annotation([], 3, policy, by_name)
    assert empty['clip_states'][by_name['Keys jangling']] == 'Unknown'


@pytest.mark.parametrize('start,end', [(-1, 2), (2, 1), (0, 4), (0, float('nan'))])
def test_invalid_source_timing_is_not_clamped(start, end):
    raw = dict(filename='x', **{'class': 'vacuum_cleaner'}, onset=str(start), offset=str(end))
    annotated, invalid = builder.annotation([raw], 3, policy, by_name)
    assert invalid == [raw] and not annotated['events']
    assert annotated['clip_states'][by_name['Vacuum cleaner']] == 'Positive'


def test_sampling_ignores_class_labels_and_requires_training_review():
    creator = next(str(i) for i in range(10000) if acquisition.selected_creator(str(i)))
    metadata = [dict(filename='a', target_classes='one')]
    raw = [dict(filename='a', annotator_is_creator='True', annotator_id=creator, review_status='unreviewed')]
    assert acquisition.select(metadata, raw, 'train')[0] == []
    first = acquisition.select(metadata, raw, 'test')[0]
    metadata[0]['target_classes'] = 'different'
    second = acquisition.select(metadata, raw, 'test')[0]
    assert len(first) == len(second) == 1
    raw.append(dict(filename='a', annotator_is_creator='True', annotator_id='ambiguous', review_status='accepted'))
    assert acquisition.select(metadata, raw, 'test')[0] == []


def test_bounded_range_rejects_mismatched_server_bytes():
    reader = acquisition.RangeReader.__new__(acquisition.RangeReader)
    reader.pos, reader.size = 10, 50
    class Response:
        content = b'12345'
        headers = {'Content-Range': 'bytes 0-4/50'}
    reader.request = lambda bounds: Response()
    with pytest.raises(ValueError, match='Invalid publisher range'):
        reader.read(5)


def test_frozen_corpus_integration():
    result = load('verify').verify()
    assert result['old_records_and_splits_unchanged']
    assert result['additions'] > 0


def test_conversation_events_use_manual_speech_segments_only():
    rows = builder.read(HERE / 'dataset-manifest.json')['records']
    meetings = [row for row in rows if row['dataset'] == 'AMI']
    assert {row['split'] for row in meetings} == {'development', 'validation', 'holdout'}
    for row in meetings:
        annotated = row['original_annotation']
        assert annotated['clip_states'].count('Positive') == 2
        assert annotated['clip_states'].count('Negative') == 0
        if row['record_id'].split(':')[-1] in policy['ami_publisher_timing_warnings']:
            assert not annotated['events']
        else:
            assert annotated['events']
        assert all(event['index'] == by_name['Speech'] and 'manual' in event['provenance'] for event in annotated['events'])
