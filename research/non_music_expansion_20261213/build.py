"""Freeze an additive evaluation snapshot using existing model-free corpus tooling."""
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'research/independent_audio_dataset_expansion_20261213'
BASE = ROOT / 'research/independent_audio_dataset_20261213'
sys.path.insert(0, str(BASE))
from core import analyze_audio, read, sha, validate_annotation, write, SPLITS
sys.path.insert(0, str(LEGACY))
from duplicate_diagnostics import nondegenerate_correlation
from summarize import statistics


def annotation(raw, duration, policy, by_name):
    """Keep broader absences unknown and quarantine invalid intervals without clamping."""
    states, events, invalid = ['Unknown'] * 522, [], []
    present = {row['class'] for row in raw}
    for row in raw:
        name = policy['positive_mapping'].get(row['class'])
        if name is None:
            continue
        index = by_name[name]
        states[index] = 'Positive'
        start, end = float(row['onset']), float(row['offset'])
        if not np.isfinite([start, end]).all() or not 0 <= start < end <= duration:
            invalid.append(row)
            continue
        events.append(dict(index=index, start=start, end=end, state='Positive', source_label=row['class'],
                           provenance='RealDESED publisher reviewed majority-vote event annotation'))
    for label in policy['negative_targets']:
        if label not in present:
            states[by_name[policy['positive_mapping'][label]]] = 'Negative'
    return dict(clip_states=states, events=events, event_timing_available=bool(events),
                provenance='Publisher human reviewed annotations; no AcousticLab listening review',
                annotation_confidence=None, negative_policy=policy['negative_scope']), invalid


def reference(row):
    path = LEGACY / 'v2' / row['path']
    assert sha(path) == row['sha256'], path
    cache = HERE / 'cache' / (row['sha256'] + '.npz')
    if cache.exists():
        try:
            with cache.open('rb') as stream:
                with np.load(stream) as data:
                    data['fingerprint']
                    data['waveform']
        except (zipfile.BadZipFile, EOFError, ValueError):
            cache.rename(cache.with_suffix('.interrupted'))
    previous_cache = LEGACY / 'cache' / ('reference-' + row['sha256'] + '.npz')
    if not cache.exists() and previous_cache.exists():
        cache = previous_cache
    if not cache.exists():
        metrics, fingerprint, wave = analyze_audio(path)
        assert metrics['decoded_pcm_sha256'] == row['acoustics']['decoded_pcm_sha256']
        np.savez_compressed(cache, fingerprint=fingerprint, waveform=wave)
    with np.load(cache) as data:
        fingerprint = data['fingerprint']
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=row['sha256'],
                decoded_pcm_sha256=row['acoustics']['decoded_pcm_sha256'], cache=str(cache), fingerprint=fingerprint)


def historical_reference(row):
    path = ROOT / row['path']
    assert sha(path) == row['sha256'], path
    key = hashlib.sha256(str(path).encode()).hexdigest()
    cache = BASE / 'cache' / (key + '.npz')
    with np.load(cache) as data:
        assert str(data['file_hash']) == row['sha256']
        assert str(data['pcm_hash']) == row['decoded_pcm_sha256']
        fingerprint = data['fingerprint']
    return dict(row, cache=str(cache), fingerprint=fingerprint)


def ami_annotation(item, duration, by_name):
    """Use human transcriber segment boundaries, excluding nonword-only regions."""
    states, events, invalid = ['Unknown'] * 522, [], []
    states[by_name['Conversation']] = 'Positive'
    originals = []
    timing_warning = item['metadata']['observation'] in read(HERE / 'policy.json')['ami_publisher_timing_warnings']
    for filename in item['annotation_files']:
        if not filename.endswith('.segments.xml'):
            continue
        segments = ET.parse(HERE / filename).getroot()
        words = list(ET.parse(HERE / filename.replace('.segments.xml', '.words.xml')).getroot())
        lookup = {word.attrib['{http://nite.sourceforge.net/}id']: index for index, word in enumerate(words)}
        for segment in segments:
            children = list(segment)
            if not children:
                continue
            identifiers = re.findall(r'id\(([^)]+)\)', children[0].attrib['href'])
            start_index, end_index = lookup[identifiers[0]], lookup[identifiers[-1]]
            if not any(word.tag == 'w' and (word.text or '').strip() for word in words[start_index:end_index+1]):
                continue
            raw = dict(segment.attrib, annotation_file=filename)
            originals.append(raw)
            states[by_name['Speech']] = 'Positive'
            if timing_warning:
                invalid.append(dict(raw, reason='Publisher README flags incomplete/incorrect timing; no temporal mapping'))
                continue
            start, end = float(segment.attrib['transcriber_start']), float(segment.attrib['transcriber_end'])
            if not np.isfinite([start, end]).all() or not 0 <= start < end <= duration:
                invalid.append(raw)
                continue
            events.append(dict(index=by_name['Speech'], start=start, end=end, state='Positive',
                         source_label='manual speech transcript segment', speaker=filename.split('.')[-3],
                         provenance='AMI manual v1.6.2 transcriber segment containing lexical words'))
    return dict(clip_states=states, events=events, event_timing_available=bool(events),
                provenance='AMI natural meeting metadata plus manual human transcript segments',
                annotation_confidence=None, negative_policy='No negatives from transcripts or meeting metadata'), invalid, originals


def main():
    import csv
    if (HERE / 'dataset-manifest.json').exists():
        raise SystemExit('Frozen snapshot exists; choose a new version directory')
    (HERE / 'cache').mkdir(exist_ok=True)
    policy = read(HERE / 'policy.json')
    parent = ROOT / policy['parent']
    old = read(parent)['records']
    labels = read(LEGACY / 'v2/class-mapping.json')
    by_name = {row['display_name']: int(row['index']) for row in labels['classes']}
    acquired = read(HERE / 'acquired.json')
    ami = read(HERE / 'ami-acquired.json')
    inputs = acquired['records'] + [dict(item, source_split=item['split'], creator=item['related_group']) for item in ami['records']]
    raw_by_split, original_by_split = {}, {}
    for split in policy['split_mapping']:
        raw_by_split[split], original_by_split[split] = defaultdict(list), defaultdict(list)
        for name, destination in [('annotations.csv', raw_by_split[split]), ('annotations_raw.csv', original_by_split[split])]:
            with (HERE / 'sources' / split / name).open(encoding='utf-8', newline='') as stream:
                for row in csv.DictReader(stream):
                    destination[row['filename']].append(row)
    historical = read(BASE / 'overlap-audit.json')['historical_audio']
    errors = [row for row in historical if 'error' in row]
    with ThreadPoolExecutor(max_workers=4) as pool:
        references = list(pool.map(historical_reference, [row for row in historical if 'error' not in row]))
        references.extend(pool.map(reference, old))
    print('Verified historical and parent audio references:', len(references), flush=True)
    fingerprints = np.array([row['fingerprint'] for row in references])
    exact = defaultdict(list)
    for row in references:
        for key in ('sha256', 'decoded_pcm_sha256'):
            exact[row[key]].append(row['path'])
    rows, matches, invalid_intervals = [], [], []
    comparisons = 0
    blocked_creators = set()
    for number, item in enumerate(inputs, 1):
        path = HERE / item['path']
        assert sha(path) == item['sha256']
        metrics, fingerprint, wave = analyze_audio(path)
        is_ami = 'annotation_files' in item
        identifier = 'ami:meeting:' + item['metadata']['observation'] if is_ami else 'realdesed:' + Path(path).stem
        group = item['related_group'] if is_ami else 'realdesed:collector:' + item['creator']
        duplicates = set(exact[item['sha256']] + exact[metrics['decoded_pcm_sha256']])
        scores = fingerprints @ fingerprint
        for index in np.argsort(scores)[-10:]:
            if scores[index] < .95:
                continue
            with np.load(references[index]['cache']) as data:
                confirmed, score = nondegenerate_correlation(wave, data['waveform'])
            comparisons += 1
            if confirmed:
                duplicates.add(references[index]['path'])
        if duplicates:
            blocked_creators.add(group)
            matches.append(dict(record_id=identifier, related_group=group, matches=sorted(duplicates)))
        source_split = item['source_split']
        if is_ami:
            annotated, invalid, raw = ami_annotation(item, metrics['duration_seconds'], by_name)
        else:
            raw = raw_by_split[source_split][path.name]
            annotated, invalid = annotation(raw, metrics['duration_seconds'], policy, by_name)
        invalid_intervals.extend(dict(record_id=identifier, event=row) for row in invalid)
        license_name = 'CC BY 4.0; AMI Consortium; Carletta et al., 2005' if is_ami else item['metadata']['license']
        row = dict(record_id=identifier, dataset='AMI' if is_ami else 'RealDESED', dataset_revision='manual:1.6.2' if is_ami else 'zenodo:20056072',
                   original_source_id=identifier, parent_recording_id=identifier, related_group=group,
                   group_keys=item['group_keys'] if is_ami else [group, identifier], recording_session_id=None, uploader=item['creator'],
                   split=source_split if is_ami else policy['split_mapping'][source_split], source_split=source_split,
                   source_category='natural conversation' if is_ami else 'domestic', path=item['path'], sha256=item['sha256'], bytes=item['bytes'],
                   acoustics=metrics, license=license_name, attribution=license_name,
                   source_url=item['source_url'], archive_member=item.get('archive_member'), archive_crc32=item.get('archive_crc32'),
                   source_original_annotation=dict(metadata=item['metadata'], events=raw,
                         raw_annotations=item['speakers'] if is_ami else original_by_split[source_split][path.name]),
                   original_annotation=annotated, review_status='pending', human_reviewed_annotation=None,
                   publisher_reviewed=not is_ami)
        validate_annotation(dict(record_id=identifier, status='pending', **annotated), row)
        rows.append(row)
        cache = HERE / 'cache' / (item['sha256'] + '.npz')
        if not cache.exists():
            np.savez_compressed(cache, waveform=wave, fingerprint=fingerprint)
        references.append(dict(path=path.relative_to(ROOT).as_posix(), cache=str(cache), fingerprint=fingerprint))
        fingerprints = np.vstack([fingerprints, fingerprint])
        for digest in (item['sha256'], metrics['decoded_pcm_sha256']):
            exact[digest].append(path.relative_to(ROOT).as_posix())
        if number % 10 == 0:
            print('Audited', number, '/', len(inputs), flush=True)
    accepted = [row for row in rows if row['related_group'] not in blocked_creators]
    quarantine = [dict(record_id=row['record_id'], reason='collector_group_contains_duplicate') for row in rows if row['related_group'] in blocked_creators]
    combined = old + accepted
    for row in old:
        target = HERE / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(LEGACY / 'v2' / row['path'], target)
        assert sha(target) == row['sha256']
    contract = dict(schema_version=2, version=policy['version'], class_count=522,
                    class_map_sha256=read(parent)['class_map_sha256'], parent_manifest_sha256=sha(parent),
                    policy_sha256=sha(HERE / 'policy.json'), inference_performed=False,
                    manual_review_performed=False, originals_unmodified=True,
                    unknown_policy='Unconfirmed classes remain Unknown; negatives scoped to published exhaustive targets')
    write(HERE / 'dataset-manifest.json', dict(contract, records=combined))
    for split in SPLITS:
        write(HERE / f'{split}-manifest.json', dict(contract, split=split, reserved=split == 'holdout', records=[row for row in combined if row['split'] == split]))
    write(HERE / 'class-mapping.json', labels)
    write(HERE / 'duplicates-report.json', dict(candidates=len(rows), accepted=len(accepted),
          quarantine=quarantine, matches=matches, correlation_comparisons=comparisons,
          historical_references=len(references)-len(rows), historical_decode_errors=errors,
          method=policy['near_duplicate_policy'], absolute_independence_proven=False))
    write(HERE / 'interval-quarantine.json', dict(events=invalid_intervals, policy='No clamping; clip presence retained; invalid event excluded'))
    write(HERE / 'dataset-statistics.json', dict(before=statistics(old), after=statistics(combined)))
    write(HERE / 'environment.json', dict(initial_head=policy['initial_head'], python=platform.python_version(),
          dependencies={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'soundfile', 'requests', 'pytest')}))
    print('Frozen additions:', len(accepted), dict(Counter(row['split'] for row in accepted)), flush=True)


if __name__ == '__main__':
    main()
