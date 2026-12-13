"""Verify source bytes, frozen assignments, events and known identity groups."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'independent_audio_dataset_20261213'
ROOT = HERE.parents[1]
sys.path.insert(0, str(BASE))
from core import read, sha, SPLITS, validate_annotation


def verify():
    from source_texts import restore
    restore()
    protected = read(HERE / 'protected-before.json')
    authorized = read(HERE/'authorized-changes.json') if (HERE/'authorized-changes.json').exists() else {}
    changed = [name for name, digest in protected.items() if not (ROOT / name).exists() or sha(ROOT / name) != authorized.get(name,digest)]
    assert not changed, changed
    old = read(BASE / 'dataset-manifest.json')['records']
    directory = HERE/'v2' if (HERE/'v2/dataset-manifest.json').exists() else HERE
    manifest = read(directory / 'dataset-manifest.json')
    rows = manifest['records']
    assert rows[:len(old)] == old
    if directory!=HERE:
        previous=read(HERE/'dataset-manifest.json')['records']
        assert rows[:len(previous)]==previous
    mapping = read(directory / 'class-mapping.json')
    assert sha(ROOT / mapping['canonical_path']) == manifest['class_map_sha256'] == mapping['canonical_sha256']
    assert len(mapping['classes']) == 522
    groups, keys, parents, files, pcm = {}, {}, set(), set(), set()
    for row in rows:
        path = (directory / row['path']).resolve()
        assert path.is_relative_to(directory) and sha(path) == row['sha256']
        assert path.stat().st_size == row['bytes']
        assert row['parent_recording_id'] not in parents
        assert row['sha256'] not in files
        assert row['acoustics']['decoded_pcm_sha256'] not in pcm
        parents.add(row['parent_recording_id'])
        files.add(row['sha256'])
        pcm.add(row['acoustics']['decoded_pcm_sha256'])
        annotation = row['original_annotation']
        validate_annotation(dict(record_id=row['record_id'], clip_states=annotation['clip_states'], events=annotation['events'], status='pending'), row)
        assert row['review_status'] == 'pending'
        assert groups.setdefault(row['related_group'], row['split']) == row['split']
        for key in row.get('group_keys', []):
            assert keys.setdefault(key, row['split']) == row['split']
    for split in SPLITS:
        assert read(directory / f'{split}-manifest.json')['records'] == [row for row in rows if row['split'] == split]
    if (HERE / 'SHA256.json').exists():
        for name, digest in read(HERE / 'SHA256.json').items():
            assert sha(HERE / name) == digest, name
    model_count=sum(Path(name).suffix.lower() in ('.tflite','.h5','.pt','.pth','.onnx') for name in protected)
    return dict(protected_files=len(protected), protected_model_files=model_count, changed_protected_files=changed, verified_audio_files=len(rows),
                old_records_and_splits_unchanged=True, canonical_outputs=522, groups_disjoint=True,
                all_intervals_valid=True, inference_on_new_corpus=False)


if __name__ == '__main__':
    print(verify())
