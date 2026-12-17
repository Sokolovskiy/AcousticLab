"""Build a new development manifest after checking the reviewed FPV recordings."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
from itertools import combinations, product
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from research.drone_multicopter_v2_20261214.core import validate
from research.drone_multicopter_v2_20261214.prepare import ncc_match
from research.drone_review_intake_20261213.intake import read, save, sha
from research.drone_source_expansion_20261214.prepare import approximate_overlap, audio

BASE = ROOT / 'research/drone_false_alarms_20261214/manifest.json'
DELTA = ROOT / 'research/drone_fpv_intake_20261217/intake/development-delta.json'
SOURCE = ROOT / 'research/drone_source_expansion_20261214/fpv-acquisition.json'
ASSIGNMENTS = HERE / 'group-splits.json'
IDENTITY_FIELDS = ('group_id', 'session_id', 'source_recording_id', 'original_group_id', 'previous_group_id')


def fingerprint(row):
    path = (ROOT / row['path']).resolve()
    if not path.is_relative_to(ROOT) or 'holdout' in path.as_posix().lower():
        raise ValueError('Path is outside the development scope')
    if sha(path) != row['sha256']:
        raise ValueError(f'File SHA-256 mismatch: {row["id"]}')
    pcm, rate = sf.read(path, dtype='float32', always_2d=True)
    pcm_hash = hashlib.sha256(pcm.astype('<f4', copy=False).tobytes()).hexdigest()
    if pcm_hash != row['pcm_sha256'] or not np.isfinite(pcm).all():
        raise ValueError(f'Decoded PCM mismatch: {row["id"]}')
    factor = math.gcd(rate, 1000)
    return resample_poly(pcm.mean(axis=1), 1000 // factor, rate // factor)


def identities(row):
    return {row[field] for field in IDENTITY_FIELDS if row.get(field)}


def compare(first, second, low, normalized, high):
    """Check known identities, exact audio, and likely waveform matches."""
    kinds = [field for field in ('id', 'sha256', 'pcm_sha256') if first[field] == second[field]]
    if normalized[first['id']] == normalized[second['id']]:
        kinds.append('normalized_pcm_sha256_1khz')
    shared = sorted(identities(first) & identities(second))
    if shared:
        kinds.append('shared_origin')
    pair = dict(first=first['id'], second=second['id'])
    if kinds and kinds != ['shared_origin']:
        return dict(**pair, exact_or_identity=kinds, shared_origin=shared, waveform_checks=[])
    checks = []
    for template, reference in ((first, second), (second, first)):
        x, y = low[template['id']], low[reference['id']]
        found = approximate_overlap(x, y, threshold=.995)
        if found is None and len(x) <= len(y) and len(x) >= 2000:
            whole = ncc_match(x, y, .98)
            if whole:
                found = dict(candidate_start=0, reference_start=whole['offset_samples'] / 1000,
                             seconds=len(x) / 1000, ncc_1khz=whole['ncc'])
        if found is None:
            continue
        for row in (template, reference):
            if row['id'] not in high:
                high[row['id']] = audio(row['path'], 8000)
        start = round(found['candidate_start'] * 8000)
        offset = round(found['reference_start'] * 8000)
        length = round(found['seconds'] * 8000)
        fragment = high[template['id']][start:start + length]
        region = high[reference['id']][max(0, offset - 80):offset + length + 80]
        confirmation = ncc_match(fragment, region, .98) if len(region) >= len(fragment) else None
        checks.append(dict(template=template['id'], **found, ncc_8khz=confirmation['ncc'] if confirmation else None))
    if kinds or checks:
        return dict(**pair, exact_or_identity=kinds, shared_origin=shared, waveform_checks=checks)
    return None


def classify_pairs(pairs, low, normalized, high):
    return [hit for first, second in pairs if (hit := compare(first, second, low, normalized, high))]


def run(output):
    existing = read(BASE)
    candidates = read(DELTA)['records']
    assignments = read(ASSIGNMENTS)
    if (len(candidates) != 4 or set(assignments) != {r['group_id'] for r in candidates}
            or set(assignments.values()) != {'train', 'validation'}):
        raise ValueError('Unexpected group assignments')
    if {r['split'] for r in existing} != {'train', 'validation'} or any(r['split'] != 'review' for r in candidates):
        raise ValueError('Only development and reviewed inputs are allowed')
    if any(r['speech_state'] != 'Unknown' or r['drone_speech_intervals'] for r in candidates):
        raise ValueError('Unexpected speech labels')
    validate(existing, check_files=False)
    validate(candidates, check_files=False)
    sources = {row['id']: row for row in read(SOURCE)}
    for row in candidates:
        source = sources[row['id']]
        for field in ('group_id', 'path', 'sha256', 'license', 'source_url'):
            if row[field] != source[field]:
                raise ValueError(f'Acquisition metadata mismatch: {row["id"]} / {field}')
        if any(r['id'] == row['id'] for r in existing):
            raise ValueError('Review ID already present in the target corpus')
    low = {row['id']: fingerprint(row) for row in existing + candidates}
    normalized = {key: hashlib.sha256(value.astype('<f4').tobytes()).hexdigest() for key, value in low.items()}
    high = {}
    cross = classify_pairs(product(candidates, existing), low, normalized, high)
    internal = classify_pairs(combinations(candidates, 2), low, normalized, high)
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'duplicate-audit.json', dict(target_records=len(existing), incoming_records=len(candidates),
         target_pairs=len(existing) * len(candidates), incoming_pairs=math.comb(len(candidates), 2),
         target_findings=cross, within_batch_findings=internal,
         method='File/PCM SHA-256, origin identities, 1 kHz whole-clip NCC >= 0.98 and 2–5 s template NCC >= 0.995, confirmed at 8 kHz >= 0.98',
         limitations='Truncated templates, time stretching and heavy edits can evade matching'))
    if cross or any(hit['exact_or_identity'] != ['shared_origin'] or hit['waveform_checks'] for hit in internal):
        raise ValueError('Possible duplicate requires review; see duplicate-audit.json')

    imported = [dict(row, split=assignments[row['group_id']], development_imported=True) for row in candidates]
    merged = existing + imported
    validate(merged)
    save(output / 'development-manifest.json', merged)
    save(output / 'import-summary.json', dict(records=Counter(row['split'] for row in merged),
         groups=Counter({split: len({row['group_id'] for row in merged if row['split'] == split})
                         for split in assignments.values()}),
         imported={row['id']: dict(group=row['group_id'], split=row['split']) for row in imported},
         speech='Unknown', previous_records_preserved=merged[:len(existing)] == existing))
    save(output / 'input-lock.json', dict(
         files={p.relative_to(ROOT).as_posix(): sha(p) for p in (BASE, DELTA, SOURCE, ASSIGNMENTS, Path(__file__))},
         head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         python=sys.version, versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'soundfile')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
