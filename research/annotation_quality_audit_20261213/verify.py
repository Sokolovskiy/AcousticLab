"""Verify audit artifacts, immutable parent files and model byte integrity."""
import argparse
from audit import HERE, ROOT, inputs, read, sha, verify_source_locks, write


def verify():
    mapping, rows = inputs()
    protected = read(HERE/'protected-before.json')
    for name, digest in protected.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Protected file changed: ' + name)
    source_locks = verify_source_locks()
    if (HERE/'SHA256.json').exists():
        for name, digest in read(HERE/'SHA256.json').items():
            if sha(HERE/name) != digest:
                raise ValueError('Audit artifact changed: ' + name)
    records = {r['record_id']: r for r in rows}
    queue = read(HERE/'review-queue.json')
    for row in queue['records']:
        original = records[row['record_id']]
        assert row['sha256'] == original['sha256']
        assert row['split'] == original['split'] in ('development', 'validation')
    assert sha(HERE/'review-queue.json') == read(HERE/'input-locks.json')['queue_sha256']
    assert read(HERE/'annotation-progress.json')['reviewed'] == 0
    assert read(HERE/'human-reviewed-annotations.json')['annotations'] == {}
    assert read(HERE/'smoke-complete/gui-smoke-native.json')['pass']
    return dict(protected_files_verified=len(protected), source_locks_verified=source_locks,
                canonical_classes=len(mapping['classes']), records_audited=len(rows), queued=len(queue['records']),
                prior_research_and_models_unchanged=True, holdout_byte_integrity_only=True,
                human_reviewed=0, inference_performed=False)


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    result = verify()
    if args.save:
        write(HERE/'verification.json', result)
    print(json.dumps(result, indent=2))
