"""Verify immutable inputs, group separation, annotation scope and artifact integrity."""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/independent_audio_dataset_20261213'))
from core import read, sha, validate_annotation, SPLITS


def verify():
    manifest = read(HERE / 'dataset-manifest.json')
    policy = read(HERE / 'policy.json')
    parent = ROOT / policy['parent']
    old, rows = read(parent)['records'], manifest['records']
    assert manifest['parent_manifest_sha256'] == sha(parent)
    assert manifest['policy_sha256'] == sha(HERE / 'policy.json')
    assert rows[:len(old)] == old
    assert len({row['record_id'] for row in rows}) == len(rows)
    assert sha(HERE / 'class-mapping.json') == sha(parent.parent / 'class-mapping.json')
    labels = read(HERE / 'class-mapping.json')['classes']
    mapping = read(HERE / 'class-mapping.json')
    assert sha(ROOT / mapping['canonical_path']) == mapping['canonical_sha256'] == manifest['class_map_sha256']
    by_name = {label['display_name']: int(label['index']) for label in labels}
    assert len(labels) == 522
    assert len({row['sha256'] for row in rows}) == len(rows)
    assert len({row['acoustics']['decoded_pcm_sha256'] for row in rows}) == len(rows)
    allowed = {by_name[policy['positive_mapping'][key]] for key in policy['negative_targets']}
    groups, identities, keys = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        groups[row['related_group']].add(row['split'])
        identities[row['parent_recording_id']].add(row['split'])
        for key in row.get('group_keys', [row['related_group']]):
            keys[key].add(row['split'])
        assert sha(HERE / row['path']) == row['sha256']
        assert (HERE / row['path']).stat().st_size == row['bytes']
    assert all(len(value) == 1 for mapping in (groups, identities, keys) for value in mapping.values())
    for split in SPLITS:
        part = read(HERE / f'{split}-manifest.json')
        assert part['records'] == [row for row in rows if row['split'] == split]
        assert part['reserved'] == (split == 'holdout')
    for row in rows[len(old):]:
        annotated = row['original_annotation']
        validate_annotation(dict(record_id=row['record_id'], status='pending', **annotated), row)
        assert row['review_status'] == 'pending' and row['human_reviewed_annotation'] is None
        negatives = {index for index, state in enumerate(annotated['clip_states']) if state == 'Negative'}
        if row['dataset'] == 'RealDESED':
            assert negatives <= allowed
            assert row['publisher_reviewed']
            assert row['split'] == policy['split_mapping'][row['source_split']]
            if row['source_split'] == 'train':
                assert any(raw['review_status'] == 'accepted' for raw in row['source_original_annotation']['raw_annotations'])
        else:
            assert row['dataset'] == 'AMI' and not negatives
            assert annotated['clip_states'][by_name['Conversation']] == 'Positive'
        for event in annotated['events']:
            assert annotated['clip_states'][event['index']] == 'Positive' and event['provenance']
    protected = read(HERE / 'protected-before.json')
    for name, digest in protected.items():
        assert sha(ROOT / name) == digest, name
    if (HERE / 'SHA256.json').exists():
        for name, digest in read(HERE / 'SHA256.json').items():
            assert sha(HERE / name) == digest, name
    if (HERE / 'sources/text-artifacts.json').exists():
        import base64
        import gzip
        import hashlib
        container = read(HERE / 'sources/text-artifacts.json')
        additional = HERE / 'sources/additional-text-artifacts.json'
        if additional.exists():
            container.update(read(additional))
        for name, item in container.items():
            data = gzip.decompress(base64.b64decode(item['gzip_base64']))
            assert hashlib.sha256(data).hexdigest() == item['sha256']
            path = HERE / 'sources' / name
            if path.exists():
                assert path.read_bytes() == data
    return dict(records=len(rows), additions=len(rows)-len(old), verified_audio_files=len(rows),
                protected_files=len(protected), old_records_and_splits_unchanged=True,
                known_group_and_parent_cross_split_conflicts=0, model_execution_performed=False)


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
