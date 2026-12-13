"""Apply source-definition corrections to a preserved draft; reuse model-free audio audit."""
import copy
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('non_music_builder', HERE / 'build.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
read, write, sha = builder.read, builder.write, builder.sha


def main():
    draft = HERE / 'draft-before-guideline-review'
    original = read(draft / 'dataset-manifest.json')
    policy = read(HERE / 'policy.json')
    old = read(builder.ROOT / policy['parent'])['records']
    labels = read(draft / 'class-mapping.json')
    by_name = {row['display_name']: int(row['index']) for row in labels['classes']}
    rows = copy.deepcopy(original['records'])
    invalid = [event for event in read(draft / 'interval-quarantine.json')['events'] if event['record_id'].startswith('ami:')]
    for row in rows:
        assert sha(HERE / row['path']) == row['sha256']
    for row in rows[len(old):]:
        if row['dataset'] != 'RealDESED':
            continue
        annotated, rejected = builder.annotation(row['source_original_annotation']['events'], row['acoustics']['duration_seconds'], policy, by_name)
        row['original_annotation'] = annotated
        invalid.extend(dict(record_id=row['record_id'], event=event) for event in rejected)
        builder.validate_annotation(dict(record_id=row['record_id'], status='pending', **annotated), row)
    contract = {key: value for key, value in original.items() if key != 'records'}
    contract.update(version=policy['version'], policy_sha256=sha(HERE / 'policy.json'),
                    preparation_draft_sha256=sha(draft / 'dataset-manifest.json'),
                    source_definition_review='RealDESED annotation guidelines Appendix A; no labels or audio changed')
    write(HERE / 'dataset-manifest.json', dict(contract, records=rows))
    for split in builder.SPLITS:
        write(HERE / f'{split}-manifest.json', dict(contract, split=split, reserved=split == 'holdout', records=[row for row in rows if row['split'] == split]))
    write(HERE / 'class-mapping.json', labels)
    audit = read(draft / 'duplicates-report.json')
    write(HERE / 'duplicates-report.json', dict(audit, reused_audit_sha256=sha(draft / 'duplicates-report.json'),
          reused_audio_manifest_sha256=sha(draft / 'dataset-manifest.json'),
          reason='Only source label mapping changed; all source bytes, groups, inputs and duplicate detector unchanged'))
    write(HERE / 'interval-quarantine.json', dict(events=invalid, policy='No clamping; known publisher timing warnings excluded'))
    write(HERE / 'dataset-statistics.json', dict(before=builder.statistics(old), after=builder.statistics(rows)))
    write(HERE / 'environment.json', dict(read(draft / 'environment.json'), source_document_parser='pypdf==6.4.1 (existing isolated prior-stage deps)'))
    print('Final source-definition-reviewed snapshot:', len(rows), policy['version'])


if __name__ == '__main__':
    main()
