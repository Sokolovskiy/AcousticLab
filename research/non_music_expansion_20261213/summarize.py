"""Report measured annotation support and package byte-exact source metadata."""
import base64
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/independent_audio_dataset_20261213'))
from core import read, write, sha, SPLITS


def support(rows, index):
    return {state: sum(row['original_annotation']['clip_states'][index] == state for row in rows) for state in ('Positive', 'Negative', 'Unknown')}


def main():
    policy = read(HERE / 'policy.json')
    parent = ROOT / policy['parent']
    old, rows = read(parent)['records'], read(HERE / 'dataset-manifest.json')['records']
    labels = read(HERE / 'class-mapping.json')['classes']
    by_name = {label['display_name']: int(label['index']) for label in labels}
    classes = []
    for label in labels:
        index = int(label['index'])
        item = dict(label, before=support(old, index), after=support(rows, index),
                    by_split={split: support([row for row in rows if row['split'] == split], index) for split in SPLITS})
        classes.append(item)
    write(HERE / 'class-coverage.json', dict(classes=classes))
    with (HERE / 'class-coverage.csv').open('x', encoding='utf-8', newline='') as stream:
        fields = ['index', 'mid', 'display_name', 'before_positive', 'before_negative', 'after_positive', 'after_negative', 'after_unknown']
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for item in classes:
            writer.writerow(dict(index=item['index'], mid=item['mid'], display_name=item['display_name'],
                            before_positive=item['before']['Positive'], before_negative=item['before']['Negative'],
                            after_positive=item['after']['Positive'], after_negative=item['after']['Negative'], after_unknown=item['after']['Unknown']))
    family_source = read(parent.parent / 'general-category-coverage.json')['families']
    families = []
    for family in family_source:
        indices = family['indices']
        families.append(dict(family=family['family'], indices=indices,
                 before=sum(any(row['original_annotation']['clip_states'][i] == 'Positive' for i in indices) for row in old),
                 after=sum(any(row['original_annotation']['clip_states'][i] == 'Positive' for i in indices) for row in rows)))
    write(HERE / 'general-category-coverage.json', dict(policy='Same explicit class families as frozen v2; not exhaustive scene semantics', families=families))
    scope_rows = [row for row in rows if row['dataset'] == 'RealDESED']
    eligible = []
    for target in policy['negative_targets']:
        index = by_name[policy['positive_mapping'][target]]
        per_split = {split: dict(support([row for row in scope_rows if row['split'] == split], index),
                          positive_groups=len({row['related_group'] for row in scope_rows if row['split'] == split and row['original_annotation']['clip_states'][index] == 'Positive'}),
                          negative_groups=len({row['related_group'] for row in scope_rows if row['split'] == split and row['original_annotation']['clip_states'][index] == 'Negative'})) for split in SPLITS}
        eligible.append(dict(index=index, display_name=policy['positive_mapping'][target], by_split=per_split,
                             scoped_support=support(scope_rows, index),
                             positive_and_negative_in_all_splits=all(per_split[s]['Positive'] and per_split[s]['Negative'] for s in SPLITS)))
    prior = read(parent.parent / 'annotation-quality.json')['metric_eligible']
    eligible_names = {item['name'] for item in prior}
    eligible_names.update(item['display_name'] for item in eligible if item['scoped_support']['Positive'] and item['scoped_support']['Negative'])
    write(HERE / 'metric-eligibility.json', dict(before_scoped_classes=len(prior), after_scoped_classes=len(eligible_names),
          before_all_split_classes=0, after_all_split_classes=sum(bool(item['positive_and_negative_in_all_splits']) for item in eligible),
          realdesed_classes=eligible, scope='Known labels only in each documented target vocabulary; no unrestricted 522-class metrics; no metrics computed',
          support_is_not_statistical_power=True))
    split_audit = {split: dict(before_records=sum(row['split'] == split for row in old), after_records=sum(row['split'] == split for row in rows),
          before_groups=len({row['related_group'] for row in old if row['split'] == split}),
          after_groups=len({row['related_group'] for row in rows if row['split'] == split}),
          new_groups=len({row['related_group'] for row in rows[len(old):] if row['split'] == split}),
          before_timed_groups=len({row['related_group'] for row in old if row['split'] == split and row['original_annotation'].get('events')}),
          after_timed_groups=len({row['related_group'] for row in rows if row['split'] == split and row['original_annotation'].get('events')})) for split in SPLITS}
    write(HERE / 'overlap-audit.json', dict(parent_manifest_sha256=sha(parent),
          historical_inventory_sha256=sha(parent.parent.parent / 'historical-sources.json'),
          historical_extension_sha256=sha(parent.parent / 'historical-inventory-extension.json'),
          historical_audio_inventory_sha256=sha(ROOT / 'research/independent_audio_dataset_20261213/overlap-audit.json'),
          old_records_and_assignments_preserved=rows[:len(old)] == old, splits=split_audit,
          source_namespaces=['realdesed:collector', 'ami:meeting', 'ami:speaker'],
          known_cross_split_group_conflicts=0,
          limitations=['Approximate spectral top10 retrieval has no measured recall', 'Partial overlaps, codecs, speed changes and reuploads can escape detection',
                      'Unknown identities in archived audio and pretraining cannot be ruled out',
                      'AMI components are speaker-disjoint but can share rooms and equipment; no statistical independence proof']))
    sources = HERE / 'sources'
    container = {}
    for folder in ('train', 'validation', 'test', 'ami'):
        for path in sorted((sources / folder).glob('*')):
            if path.is_file():
                data = path.read_bytes()
                container[path.relative_to(sources).as_posix()] = dict(sha256=sha(path), bytes=len(data),
                                      gzip_base64=base64.b64encode(gzip.compress(data, mtime=0)).decode())
    write(sources / 'text-artifacts.json', container)
    excluded = []
    document_urls = {
        'paper.html': 'https://arxiv.org/html/2607.16736v1',
        'publisher-README.md': 'https://raw.githubusercontent.com/fschmid56/RealDESED/main/README.md',
        'ami-download.html': 'https://groups.inf.ed.ac.uk/ami/download/'
    }
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.name.endswith('.tmp'):
            continue
        if path.suffix in ('.wav', '.npz', '.zip', '.interrupted') or path.name in ('paper.html', 'publisher-README.md', 'ami-download.html'):
            excluded.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path),
                purpose='Original corpus audio / immutable annotation archive / reproducible duplicate cache',
                restore=document_urls.get(path.name, 'Audio: source_url and archive_member in acquired.json / ami-acquired.json; old audio: parent restore.py; cache: rebuild in new version directory; interrupted caches: diagnostic only, not needed; verify exact SHA256'),
                backup_status='Only local copy/hardlinks; independent backup not confirmed'))
    write(HERE / 'excluded-artifacts.json', dict(artifacts=excluded, backup_confirmed=False))
    write(HERE / 'historical-inventory-extension.json', dict(parent_manifest_sha256=sha(parent),
          sources=[{key: row[key] for key in ('record_id', 'dataset', 'parent_recording_id', 'related_group', 'split', 'sha256')} for row in rows[len(old):]],
          role='Evaluation corpus preparation only; no inference, training, calibration or quantization'))
    print('Summary complete; eligible scoped classes', len(eligible_names), flush=True)


if __name__ == '__main__':
    main()
