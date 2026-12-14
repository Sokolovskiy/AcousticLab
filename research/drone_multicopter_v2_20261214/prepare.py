"""Adapt scoped human labels and freeze conservative source groups before windows."""
import copy
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, save, validate, windows
from research.drone_only_v3.prepare_public_data import recording


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def adapt_overlay(item, source, origin):
    """Human target review never resolves rights or labels the other 521 categories."""
    if (item['review_scope'] != [521] or item['status'] != 'reviewed'
            or not item['full_clip_listened'] or not item['reviewed_at']
            or any(state != 'Unknown' for state in item['clip_states'][:521])):
        raise ValueError('Incomplete or out-of-scope human decision')
    allowed = {'CC0', 'CC-BY', 'CC-BY-NC', 'TUT EULA: internal noncommercial scientific research'}
    if (item['quarantined'] or source.get('license') not in allowed
            or item['license'] != source['license'] or item['record_id'] != source['record_id']):
        raise ValueError('Unresolved source rights')
    if item['audio_sha256'] != source['sha256'] or digest(ROOT / item['source_path']) != item['audio_sha256']:
        raise ValueError('Overlay source checksum mismatch')
    row = recording(ROOT / item['source_path'], origin, 'unresolved_non_drone', None,
        origin + ':' + str(item['source_group']), source['source_url'], source['license'],
        'Human full-clip review, custom:drone only; background categories remain Unknown',
        verification='human_review', previously_reviewed=True, previous_use='Human Drone development review',
        independent_session=False, split='train', session_id=origin + ':' + str(item['source_group']),
        source_recording_id=origin + ':' + item['record_id'],
        intervals=copy.deepcopy(item['intervals']), family_audibility=item['family_audibility'],
        background_states=['Unknown']*521, license_status='documented_research_use',
        attribution=source.get('attribution'), original_source_url=source.get('original_source_url'),
        dataset_revision=source.get('dataset_revision'), original_source_id=source.get('original_source_id'),
        review_scope=[521], reviewed_at=item['reviewed_at'])
    row['id'] = 'human:' + item['record_id']
    return row


def ncc_match(first, second, threshold=.98):
    """Detect whole-shorter-waveform matches, invariant to gain and polarity."""
    short, long = sorted((np.asarray(first, dtype=float), np.asarray(second, dtype=float)), key=len)
    short = short - short.mean()
    energy = np.sum(short*short)
    if energy < 1e-12:
        return None
    n = len(short)
    sums = np.r_[0., np.cumsum(long)]
    squares = np.r_[0., np.cumsum(long*long)]
    local = squares[n:]-squares[:-n] - (sums[n:]-sums[:-n])**2/n
    corr = np.abs(correlate(long, short, mode='valid', method='fft'))
    score = corr / np.sqrt(np.maximum(local*energy, 1e-24))
    index = int(np.argmax(score))
    return dict(ncc=float(min(score[index], 1.)), offset_samples=index) if score[index] >= threshold else None


def unify(records):
    """Unite exact identities and approximate copies before any window extraction."""
    parent = {r['id']: r['id'] for r in records}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    seen, audio, links = {}, {}, []
    for row in records:
        for field in ('group_id', 'session_id', 'source_recording_id', 'sha256', 'pcm_sha256'):
            value = row.get(field)
            if value:
                key = (field, value)
                if key in seen:
                    union(row['id'], seen[key])
                seen[key] = row['id']
        pcm, rate = sf.read(ROOT / row['path'], dtype='float32', always_2d=True)
        divisor = math.gcd(rate, 1000)
        audio[row['id']] = resample_poly(pcm.mean(axis=1), 1000//divisor, rate//divisor)
    for index, first in enumerate(records):
        for second in records[index+1:]:
            if find(first['id']) == find(second['id']):
                continue
            match = ncc_match(audio[first['id']], audio[second['id']])
            if match:
                links.append(dict(first=first['id'], second=second['id'], **match))
                union(first['id'], second['id'])
    groups = defaultdict(list)
    for row in records:
        groups[find(row['id'])].append(row)
    for key, rows in groups.items():
        # Preserve validation coverage when a new duplicate connects to an existing validation group.
        split = 'validation' if any(r['split'] == 'validation' for r in rows) else 'train'
        group = min(r['group_id'] for r in rows)
        for row in rows:
            row['original_group_id'] = row['group_id']
            row.update(group_id=group, split=split)
    return dict(approximate_matches=links, groups=len(groups), rate=1000, threshold=.98,
        limitation='Whole-shorter-recording scan; partial overlaps, time stretching and heavy edits can remain undetected. No independent test is claimed.')


def main():
    if (HERE / 'manifest.json').exists():
        raise FileExistsError('Frozen corpus cannot be overwritten')
    previous = ROOT / 'research/drone_multicopter_20261213'
    records = copy.deepcopy(read(previous / 'manifest.json'))
    for row in records:
        row['previous_group_id'] = row['group_id']
        row['group_id'] = 'legacy-v1:' + str(row['group_id'])
        for field in ('session_id', 'source_recording_id'):
            if row.get(field):
                row[field] = 'legacy-v1:' + row[field]
        row.update(previously_reviewed=True, independent_session=False,
                   previous_use='drone_multicopter_20261213: ' + row['split'],
                   license_status='inherited_research_restrictions')
        if row['split'] == 'test':
            row['split'] = 'train'
    original_sources = {}
    for split in ('development', 'validation'):
        for row in read(ROOT / f'research/non_music_expansion_20261213/{split}-manifest.json')['records']:
            original_sources[row['record_id']] = row
    overlay_path = ROOT / 'research/drone_review_intake_20261213/human-overlay.json'
    overlay = read(overlay_path)
    canonical = ROOT/'research/yamnet_extended/models/yamnet_extended_class_map.csv'
    if overlay['annotation_scope'] != [521] or overlay['class_map_sha256'] != digest(canonical):
        raise ValueError('Unexpected overlay contract')
    quarantine = []
    for item in overlay['records']:
        if item['source_kind'] == 'negative':
            source = original_sources[item['record_id']]
            origin = 'esc50' if item['record_id'].startswith('esc50:') else 'tut-sed2016'
            records.append(adapt_overlay(item, source, origin))
        else:
            quarantine.append(dict(**item, primary_source='https://pixabay.com/sound-effects/' + {
                'l3hrja-dji-avata-sound-237674': 'technology-dji-avata-sound-237674/',
                'l3hrja-overfly_dji-avata-audio-237675': 'technology-overfly-dji-avata-audio-237675/',
                'soundzee-dji-fpv-370961': 'technology-dji-fpv-370961/',
                'u_fdacz9w8dw-drone-fly-amp-crash-200744': 'technology-drone-fly-amp-crash-200744/',
            }[item['source_group']],
                quarantine_reason='Primary pages identified; original waveform-to-chunk mapping and acquired rights for these redistributed bytes remain unverified',
                training_admitted=False, test_admitted=False))
    acquisition = read(HERE / 'acquisition.json')
    for item in acquisition:
        if 'error' in item:
            continue
        identifier = item['source']
        # IDMT Align is a helicopter, not a target multicopter. Never infer the subtype from a WAV name.
        if identifier == '17525810':
            quarantine.append(dict(**item, training_admitted=False, test_admitted=False,
                quarantine_reason='Need confirmed aircraft identity and audible intervals; campaign includes Align helicopters'))
            continue
        session = '2023-04-15-Gdansk' if item['archive'] == 'X4_D3_MavicAir2S.zip' else '2023-03-15-Kielce'
        row = recording(ROOT / item['path'], 'Poland outdoor 15190811', 'drone', 1,
            'zenodo15190811:' + session, 'https://zenodo.org/records/15190811', 'CC-BY-4.0',
            'Publisher physical multicopter recording and file documentation; first 30 s channel 0',
            verification='controlled_recording', split='validation' if 'Gdansk' in session else 'train',
            session_id='zenodo15190811:' + session,
            source_recording_id='zenodo15190811:' + item['member'],
            provenance=item, previous_use='None known before this experiment',
            independent_session=True, license_status='documented_research_use')
        records.append(row)
    duplicate_audit = unify(records)
    validate(records)
    save(HERE / 'duplicate-audit.json', duplicate_audit)
    save(HERE / 'manifest.json', records)
    save(HERE / 'quarantine.json', quarantine)
    prior = read(previous / 'data-audit.json')
    save(HERE / 'data-audit.json', dict(recordings=len(records), groups=len({r['group_id'] for r in records}),
        seconds=sum(r['duration'] for r in records),
        splits=dict(Counter(r['split'] for r in records)),
        split_groups={s:len({r['group_id'] for r in records if r['split']==s}) for s in ('train','validation','test')},
        window_counts=dict(Counter((w['split'] + ':' + str(w['label'])) for r in records for w in windows(r))),
        missing_negative_families=prior['missing_negative_families'], fpv_verified=False,
        imported_human_negatives=9, overlay_sha256=digest(overlay_path),
        existing_final_holdout_accessed=False, closed_test_available=False,
        split_policy='Retain previous development validation; all historical test negatives become development train. New limited campaign groups stay development; no fabricated 70/15/15 split.'))


if __name__ == '__main__':
    main()
