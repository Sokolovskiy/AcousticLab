"""Verify frozen corpus and protected historical/model bytes, without inference."""
from core import HERE, ROOT, SPLITS, read, sha, validate_annotation, initial_annotation, write
import hashlib


def main():
    expected = read(HERE / 'protected-before.json')
    changed = [name for name, digest in expected.items() if not (ROOT / name).exists() or sha(ROOT / name) != digest]
    assert not changed, changed
    mapping = read(HERE / 'class-mapping.json')
    assert sha(ROOT / mapping['canonical_path']) == mapping['canonical_sha256']
    tree = read(ROOT / 'models/validation/esc50/source-tree.json')
    blobs = {row['path']: row['sha'] for row in tree['tree'] if row['type'] == 'blob'}
    for local_name, upstream_name in (('esc50.csv', 'meta/esc50.csv'), ('ESC50-LICENSE.txt', 'LICENSE')):
        raw = (HERE / local_name).read_bytes()
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == blobs[upstream_name]
    manifest = read(HERE / 'dataset-manifest.json')
    records = manifest['records']
    assert len(mapping['classes']) == 522
    assert manifest['class_map_sha256'] == mapping['canonical_sha256']
    for row in records:
        assert sha(HERE / row['path']) == row['sha256']
        validate_annotation(initial_annotation(row), row)
    union = []
    for split in SPLITS:
        subset = read(HERE / f'{split}-manifest.json')
        assert subset['records'] == [row for row in records if row['split'] == split]
        union.extend(row['record_id'] for row in subset['records'])
    assert len(union) == len(set(union)) == len(records)
    for group in {row['related_group'] for row in records}:
        assert len({row['split'] for row in records if row['related_group'] == group}) == 1
    result = dict(protected_files=len(expected), changed_protected_files=changed, audio_files_verified=len(records),
                  canonical_outputs=522, split_partition='PASS', model_inference_on_new_corpus=False)
    output = HERE / 'verification.json'
    if output.exists():
        assert read(output) == result
    else:
        write(output, result)
    if (HERE / 'SHA256.json').exists():
        for name, digest in read(HERE / 'SHA256.json').items():
            assert sha(HERE / name) == digest, name
    print(result)


if __name__ == '__main__':
    main()
