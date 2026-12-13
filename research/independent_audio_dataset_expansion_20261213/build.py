"""Extend frozen manifests using measured audio and published annotations only."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / 'independent_audio_dataset_20261213'
sys.path.insert(0, str(BASE))
from core import SPLITS, allocate, analyze_audio, near_duplicate, read, sha, validate_annotation, write
import prepare as previous
sys.path.insert(0, str(HERE))


def retain(path, value):
    if path.exists():
        assert read(path) == value, path
    else:
        write(path, value)


def protect():
    names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    paths = {ROOT / name for name in names if name}
    paths.update(path for folder in ('models', 'research') for path in (ROOT / folder).rglob('*')
                 if path.suffix.lower() in ('.tflite', '.h5', '.pt', '.pth', '.onnx') and 'deps' not in path.parts)
    write(HERE / 'protected-before.json', {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths) if path.is_file()})


def group_components(rows):
    """Union all known artist, album, speaker, book and parent identities."""
    parents = {}
    def find(key):
        parents.setdefault(key, key)
        if parents[key] != key:
            parents[key] = find(parents[key])
        return parents[key]
    for row in rows:
        keys = row['group_keys']
        for key in keys[1:]:
            parents[find(key)] = find(keys[0])
    for row in rows:
        row['related_group'] = find(row['group_keys'][0])
    return rows


def extend_splits(old, new):
    """Freeze existing groups; quarantine conflicts and balance remaining additions."""
    locked = defaultdict(set)
    for row in old:
        locked[row['related_group']].add(row['split'])
    free, accepted, quarantine = [], [], []
    for row in new:
        splits = locked[row['related_group']]
        if len(splits) > 1:
            quarantine.append(dict(record_id=row['record_id'], reason='conflicting_frozen_groups'))
        elif splits:
            row['split'] = next(iter(splits))
            accepted.append(row)
        else:
            free.append(row)
    allocate(free)
    return accepted + free, quarantine


def make_record(item, by_name):
    dataset, identifier = item['dataset'], item['identifier']
    states, events, original = ['Unknown'] * 522, [], copy.deepcopy(item)
    source = (HERE / 'audio' / item['path']).resolve()
    if dataset == 'FMA':
        meta = item['metadata']
        parent = 'fma:track:' + identifier
        keys = ['fma:artist:' + meta['artist.id'], parent]
        if meta['album.id'] not in ('', '-1', '0'):
            keys.append('fma:album:' + meta['album.id'])
        category, license_name, uploader = 'Music', meta['track.license'], meta['artist.name']
        states[by_name['Music']] = 'Positive'
        genre_mapping = {'Pop':'Pop music', 'Hip-Hop':'Hip hop music', 'Rock':'Rock music',
                         'Folk':'Folk music', 'Electronic':'Electronic music'}
        genre = genre_mapping.get(meta['track.genre_top'])
        if genre:
            states[by_name[genre]] = 'Positive'
        provenance = 'Published FMA music selection and curator genre; no instrument or vocal inference'
    elif dataset == 'LibriSpeech':
        parent = 'librispeech:chapter:' + item['parent']
        chapter_file = HERE / 'sources/librispeech/LibriSpeech/CHAPTERS.TXT'
        chapter = next(line.split('|') for line in chapter_file.read_text(encoding='utf-8').splitlines()
                       if line.strip() and not line.startswith(';') and line.split('|')[0].strip() == item['parent'])
        original['chapter_metadata'] = chapter
        keys = ['librispeech:speaker:' + item['speaker'], 'librispeech:book:' + chapter[5].strip(), parent]
        category, license_name, uploader = 'Speech', 'CC BY 4.0', 'LibriVox speaker ' + item['speaker']
        states[by_name['Speech']] = 'Positive'
        provenance = 'Human-read LibriVox audiobook with published LibriSpeech transcript; one excerpt per chapter'
    else:
        parent = 'tut:sed2017:' + identifier
        # Collector sessions are unresolved: conservatively keep this whole corpus together.
        keys = ['tut:sed2017:unknown-session', parent]
        category, license_name, uploader = 'street', 'TUT EULA: internal noncommercial scientific research', 'TUT research collection'
        annotation = HERE / 'sources/tut/TUT-sound-events-2017-evaluation/meta/street' / (identifier + '.ann')
        raw = [line.split('\t') for line in annotation.read_text().splitlines() if line.strip()]
        original['events'] = raw
        mapped = {'car': 'Car', 'people walking': 'Walk, footsteps', 'people speaking': 'Speech'}
        for start, end, label in raw:
            if label in mapped:
                index = by_name[mapped[label]]
                states[index] = 'Positive'
                events.append(dict(index=index, start=float(start), end=float(end), state='Positive',
                                   provenance='TUT published human strong annotation', source_label=label))
        # Absence transfers only for semantically matching target classes in the all-audible-event protocol.
        for name in ('Car', 'Walk, footsteps'):
            if states[by_name[name]] == 'Unknown':
                states[by_name[name]] = 'Negative'
        provenance = 'TUT trained annotator, all audible events; presence checked by three additional listeners; timing not independently verified'
    metrics, fingerprint, waveform = analyze_audio(source)
    if metrics['rms'] < 1e-7:
        raise ValueError('Silent recording')
    target = HERE / 'audio' / (dataset.lower() + '-' + identifier + source.suffix)
    if target != source and not target.exists():
        os.link(source, target)
    return dict(record_id=dataset.lower() + ':' + identifier, dataset=dataset,
                dataset_revision={'FMA': '2017-small', 'LibriSpeech': 'SLR12-test-clean', 'TUT-SED2017': 'zenodo:1040179-v1'}[dataset],
                original_source_id=parent, parent_recording_id=parent, group_keys=keys,
                uploader=uploader, recording_session_id=None, path=target.relative_to(HERE).as_posix(),
                sha256=sha(source), bytes=source.stat().st_size, acoustics=metrics,
                source_url=item['source_url'], original_source_url=item['source_url'],
                source_category=category, license=license_name, attribution=uploader,
                source_original_annotation=original,
                original_annotation=dict(clip_states=states, events=events, provenance=provenance,
                    annotation_confidence=None, event_timing_available=bool(events),
                    negative_policy='TUT Car/Walk only: absent in exhaustive target-class human annotations; others Unknown'),
                human_reviewed_annotation=None, review_status='pending'), fingerprint, waveform


def main():
    if (HERE / 'dataset-manifest.json').exists():
        raise SystemExit('Frozen result exists')
    if not (HERE / 'protected-before.json').exists():
        protect()
    previous.HERE = HERE
    history = previous.historical_inventory()
    retain(HERE / 'historical-sources.json', history)
    mapping = read(BASE / 'class-mapping.json')
    retain(HERE / 'class-mapping.json', mapping)
    by_name = {row['display_name']: int(row['index']) for row in mapping['classes']}
    old = read(BASE / 'dataset-manifest.json')['records']
    for row in old:
        target = HERE / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(BASE / row['path'], target)
    audit = read(BASE / 'overlap-audit.json')
    historical = []
    for item in audit['historical_audio']:
        if 'error' in item:
            continue
        key = hashlib.sha256(str(ROOT / item['path']).encode()).hexdigest()
        cache = BASE / 'cache' / (key + '.npz')
        if cache.exists():
            with np.load(cache) as data:
                assert str(data['file_hash']) == item['sha256'] == sha(ROOT / item['path'])
                assert str(data['pcm_hash']) == item['decoded_pcm_sha256']
                historical.append(dict(path=item['path'], sha256=item['sha256'], decoded_pcm_sha256=item['decoded_pcm_sha256'],
                                       fingerprint=data['fingerprint'], cache=str(cache)))
    (HERE / 'cache').mkdir(exist_ok=True)
    # Audit the existing 677 only for identity/duplication; no label-driven development.
    for row in old:
        metrics, fingerprint, waveform = analyze_audio(BASE / row['path'])
        cache = HERE / 'cache' / (row['sha256'] + '.npz')
        np.savez_compressed(cache, waveform=waveform)
        historical.append(dict(path=(BASE / row['path']).relative_to(ROOT).as_posix(), sha256=row['sha256'],
                               decoded_pcm_sha256=metrics['decoded_pcm_sha256'], fingerprint=fingerprint, cache=str(cache)))
    print('Historical retrieval references', len(historical), flush=True)
    fingerprints = np.array([row['fingerprint'] for row in historical])
    exact = set(history['known_hashes']) | {row[key] for row in historical for key in ('sha256', 'decoded_pcm_sha256')}
    accepted, accepted_fingerprints, waves, quarantine, comparisons = [], [], [], [], 0
    acquired = read(HERE / 'acquired.json')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, (row, fingerprint, waveform) in enumerate(pool.map(lambda item: make_record(item, by_name), acquired)):
            matches = []
            if row['sha256'] in exact or row['acoustics']['decoded_pcm_sha256'] in exact:
                matches.append(dict(reason='exact_hash'))
            scores = fingerprints @ fingerprint
            for index in np.argsort(scores)[-10:]:
                if scores[index] < .95:
                    continue
                with np.load(historical[index]['cache']) as data:
                    duplicate, score = near_duplicate(waveform, data['waveform'])
                comparisons += 1
                if duplicate:
                    matches.append(dict(path=historical[index]['path'], correlation=score))
            if accepted_fingerprints:
                scores = np.array(accepted_fingerprints) @ fingerprint
                for index in np.argsort(scores)[-10:]:
                    if scores[index] >= .95:
                        duplicate, score = near_duplicate(waveform, waves[index])
                        comparisons += 1
                        if duplicate:
                            matches.append(dict(record_id=accepted[index]['record_id'], correlation=score))
            if matches:
                quarantine.append(dict(record_id=row['record_id'], reason='duplicate', matches=matches))
                continue
            validate_annotation(dict(record_id=row['record_id'], clip_states=row['original_annotation']['clip_states'],
                                     events=row['original_annotation']['events'], status='pending'), row)
            accepted.append(row)
            accepted_fingerprints.append(fingerprint)
            waves.append(waveform)
            exact.update((row['sha256'], row['acoustics']['decoded_pcm_sha256']))
            if count % 50 == 0:
                print('Audited', count, '/', len(acquired), flush=True)
    group_components(accepted)
    accepted, conflicts = extend_splits(old, accepted)
    quarantine.extend(conflicts)
    contract = dict(class_map_sha256=mapping['canonical_sha256'], class_count=522, schema_version=2,
                    version='expansion-20261213-v1', parent_manifest_sha256=sha(BASE / 'dataset-manifest.json'),
                    inference_performed=False, manual_review_performed=False, originals_unmodified=True,
                    unknown_policy='Unlabelled remains Unknown; no automatic negative completion')
    rows = old + accepted
    write(HERE / 'dataset-manifest.json', dict(**contract, records=rows, target_sources=1000, target_met=len(rows)>=1000))
    for split in SPLITS:
        write(HERE / f'{split}-manifest.json', dict(**contract, split=split, reserved=split=='holdout',
                                                  records=[row for row in rows if row['split']==split]))
    write(HERE / 'duplicates-report.json', dict(acquired=len(acquired), accepted=len(accepted), quarantine=quarantine,
          historical_references=len(historical), historical_decode_errors=audit['historical_audio_errors'],
          correlation_comparisons=comparisons, method=read(BASE / 'duplicates-report.json')['method'],
          limitations=read(BASE / 'duplicates-report.json')['limitations'],
          baseline_cache_reused=True, no_absolute_independence_claim=True))
    write(HERE / 'overlap-audit.json', dict(historical_inventory_sha256=sha(HERE / 'historical-sources.json'),
          existing_sources=677, existing_assignments_unchanged=old == rows[:677],
          new_parent_ids=len({row['parent_recording_id'] for row in accepted}),
          namespaces=['fma:track', 'librispeech:chapter', 'tut:sed2017'],
          source_identity_audit='No prior corpus references in historical inventory or repository text scan; numeric Freesound IDs not conflated with other namespaces',
          limitations=['Unknown AudioSet pretraining overlap', 'Unknown reuploads and recording sessions',
                      'Archived historical audio only checked via available IDs/hashes; loose audio cache reused',
                      'Mean spectrum top10 retrieval is approximate; does not prove absence of all acoustic copies']))
    write(HERE / 'environment.json', dict(python=platform.python_version(), platform=platform.platform(),
          dependencies={name: importlib.metadata.version(name) for name in ('numpy','scipy','soundfile','requests','pytest','PySide6','pyqtgraph')},
          initial_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()))
    print('Accepted',len(rows),dict(Counter(row['dataset'] for row in rows)),dict(Counter(row['split'] for row in rows)),flush=True)


if __name__ == '__main__':
    main()
