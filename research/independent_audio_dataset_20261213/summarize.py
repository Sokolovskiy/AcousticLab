"""Generate measured statistics, source attribution and immutable-file checksums."""
from collections import Counter
import importlib.metadata
from pathlib import Path
import sys

import numpy as np

from core import HERE, ROOT, SPLITS, STATES, read, sha, write as create


def write(path, value):
    if path.exists():
        assert read(path) == value, path
    else:
        create(path, value)


def main():
    records = read(HERE / 'dataset-manifest.json')['records']
    labels = read(HERE / 'class-mapping.json')['classes']
    counts = Counter(state for row in records for state in row['original_annotation']['clip_states'])
    classes = []
    for index, label in enumerate(labels):
        support = {state: sum(row['original_annotation']['clip_states'][index] == state for row in records) for state in STATES}
        classes.append(dict(label, **support, manually_reviewed_positive=0,
                       by_split={split: {state: sum(row['split'] == split and row['original_annotation']['clip_states'][index] == state for row in records) for state in STATES} for split in SPLITS}))
    acoustic = {}
    for key in ('duration_seconds', 'sample_rate', 'channels', 'rms', 'peak_amplitude', 'crest_factor_db', 'amplitude_p95_minus_p05', 'clipping_fraction'):
        values = [row['acoustics'][key] for row in records if row['acoustics'][key] is not None]
        acoustic[key] = dict(count=len(values), minimum=min(values), p05=float(np.quantile(values, .05)), median=float(np.median(values)),
                             p95=float(np.quantile(values, .95)), maximum=max(values))
    stats = dict(records=len(records), independent_known_parent_ids=len({row['parent_recording_id'] for row in records}),
                 uploaders=len({row['uploader'] for row in records}),
                 source_categories=dict(Counter(row['source_category'] for row in records)),
                 sources_by_dataset=dict(Counter(row['dataset'] for row in records)),
                 split_counts=dict(Counter(row['split'] for row in records)),
                 split_fractions={split: sum(row['split'] == split for row in records)/len(records) for split in SPLITS},
                 label_state_counts={state: counts[state] for state in STATES}, classes=classes,
                 classes_with_source_positive=sum(row['Positive'] > 0 for row in classes),
                 classes_with_manual_validation=0,
                 insufficient_support_threshold=10,
                 classes_below_10_positive=[int(row['index']) for row in classes if row['Positive'] < 10],
                 multi_label_records=sum(sum(state == 'Positive' for state in row['original_annotation']['clip_states']) > 1 for row in records),
                 unlabelled_in_canonical_map=sum(all(state == 'Unknown' for state in row['original_annotation']['clip_states']) for row in records),
                 incomplete_annotations=len(records), ambiguous_mapping_records=sum(row['source_category'] in ('can_opening', 'washing_machine', 'drinking_sipping', 'mouse_click') for row in records),
                 event_level_annotations=0, acoustics=acoustic,
                 unknown_acoustic_fields=['background_noise', 'simultaneous_sound_count', 'event_temporality'],
                 warning='Published source positives are not completed AcousticLab manual validation; no claim of exhaustive annotation or independent recording sessions')
    write(HERE / 'dataset-statistics.json', stats)
    # Uploader coincidence is evidence, not sufficient proof of the same session.
    historical_ids = {row['source_id'] for row in read(HERE / 'historical-sources.json')['sources']}
    old_users = set()
    for kind in ('dev', 'eval'):
        path = ROOT / f'models/validation/fsd50k/FSD50K.metadata/{kind}_clips_info_FSD50K.json'
        for identifier, info in read(path).items():
            if identifier in historical_ids:
                old_users.add(str(info['uploader']))
    uploader_audit = [dict(record_id=row['record_id'], uploader=row['uploader'], historical_fsd_uploader_match=row['uploader'] in old_users,
                           parent_recording_known=True, recording_session_known=False) for row in records]
    write(HERE / 'uploader-audit.json', dict(records=uploader_audit, matched_records=sum(row['historical_fsd_uploader_match'] for row in uploader_audit),
          policy='New split grouping uses uploader; historical same-uploader match is reported and does not certify or refute session independence'))
    artifacts = []
    accepted = {row['path'] for row in records}
    for path in sorted((HERE / 'audio').glob('*.wav')):
        relative = path.relative_to(HERE).as_posix()
        artifacts.append(dict(path=relative, sha256=sha(path), bytes=path.stat().st_size,
                              purpose='Accepted corpus input' if relative in accepted else 'Quarantined downloaded evidence',
                              restore=read(HERE / 'environment.json')['revision'] + ' https://raw.githubusercontent.com/karolpiczak/ESC-50/{revision}/audio/' + path.name,
                              license='ESC50-LICENSE.txt individual attribution + CC BY-NC 3.0 collection', backup_status='Local only; independent backup unconfirmed'))
    write(HERE / 'local-artifacts.json', dict(audio=artifacts, cache=dict(path='cache/', purpose='Recomputable acoustic fingerprints and normalized analysis derivatives; never original inputs',
          restore='Run prepare.py in a fresh isolated result directory with pinned inputs', backup_status='Not backed up; disposable derivatives'),
          reviews=dict(path='local-review/', purpose='User manual annotations and exports; kept separate from frozen originals', backup_status='No independent backup configured; none reviewed at delivery')))
    schema = {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        'title': 'YAMNet Extended blind reviewed annotation', 'type': 'object',
        'required': ['record_id', 'clip_states', 'events', 'status', 'reviewer', 'comments'],
        'additionalProperties': False,
        'properties': {
            'record_id': {'type': 'string', 'minLength': 1},
            'clip_states': {'type': 'array', 'minItems': 522, 'maxItems': 522, 'items': {'enum': list(STATES)}},
            'events': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                        'required': ['index', 'start', 'end', 'state'], 'properties': {
                            'index': {'type': 'integer', 'minimum': 0, 'maximum': 521},
                            'start': {'type': 'number', 'minimum': 0}, 'end': {'type': 'number', 'exclusiveMinimum': 0}, 'state': {'enum': list(STATES)}}}},
            'status': {'enum': ['pending', 'reviewed', 'flagged']}, 'reviewer': {'type': 'string'}, 'comments': {'type': 'string'}},
        'allOf': [{'if': {'properties': {'status': {'const': 'reviewed'}}}, 'then': {'properties': {'reviewer': {'minLength': 1, 'pattern': '\\S'}}}}],
        '$comment': 'Runtime additionally enforces record identity, finite start < end <= duration and canonical class-map/manifest SHA locks. Array position is canonical output index. Clip states never propagate to event windows.'}
    write(HERE / 'annotation-schema.json', schema)
    plotting_dependencies = HERE / 'deps'
    if not plotting_dependencies.exists():
        plotting_dependencies = ROOT / 'research/independent_extended_20261212/deps'
    sys.path.insert(0, str(plotting_dependencies))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (HERE / 'figures').mkdir(exist_ok=True)
    figures, axes = plt.subplots(2, 2, figsize=(16, 10))
    category_counts = Counter(row['source_category'] for row in records)
    axes[0, 0].bar(range(len(category_counts)), list(category_counts.values()))
    axes[0, 0].set_title('Original sources per ESC-50 category')
    axes[0, 0].set_xticks(range(len(category_counts)), list(category_counts), rotation=90, fontsize=6)
    axes[0, 1].hist([row['acoustics']['duration_seconds'] for row in records], bins=10)
    axes[0, 1].set_title('Measured duration (seconds); upstream clips are fixed length')
    axes[1, 0].bar(SPLITS, [stats['split_counts'].get(split, 0) for split in SPLITS])
    axes[1, 0].set_title('Uploader-grouped split sizes')
    axes[1, 1].bar(['source positive', 'manual validated', 'no source positive'], [stats['classes_with_source_positive'], 0, 522-stats['classes_with_source_positive']])
    axes[1, 1].set_title('Canonical classes: source coverage differs from manual validation')
    figures.tight_layout()
    figures.savefig(HERE / 'figures/distributions.png', dpi=150)
    plt.close(figures)
    figures, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].bar(range(522), [row['Positive'] for row in classes], label='Source Positive')
    axes[0].set_title('522 outputs: positive source support (all other labels Unknown)')
    axes[0].set_xlabel('Canonical output index')
    axes[1].bar(STATES, [counts[state] for state in STATES])
    axes[1].set_yscale('symlog')
    axes[1].set_title('Annotation states, symlog; manual validation 0')
    figures.tight_layout()
    figures.savefig(HERE / 'figures/coverage.png', dpi=150)
    plt.close(figures)
    write(HERE / 'plot-environment.json', dict(matplotlib=importlib.metadata.version('matplotlib')))
    print({key: stats[key] for key in ('records', 'split_counts', 'classes_with_source_positive', 'label_state_counts', 'ambiguous_mapping_records')})


if __name__ == '__main__':
    main()
