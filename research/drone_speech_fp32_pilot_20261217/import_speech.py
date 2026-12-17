"""Audit the reviewed speech batch before appending it to development."""
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from research.drone_fpv_development_import_20261217.import_fpv import compare, fingerprint
from research.drone_multicopter_v2_20261214.core import validate
from research.drone_review_intake_20261213.intake import read, save, sha

TARGET = ROOT/'research/drone_fpv_development_import_20261217/run-01/development-manifest.json'
DELTA = ROOT/'research/drone_speech_intake_20261217/intake/development-delta.json'
PLAN = HERE/'protocol.json'


def main(output):
    if output.exists():
        raise FileExistsError(output)
    target, batch = read(TARGET), read(DELTA)['records']
    splits = read(PLAN)['new_group_splits']
    if len(target) != 213 or len(batch) != 15 or {r['group_id'] for r in batch} != splits.keys():
        raise ValueError('Unexpected target or reviewed group inventory')
    if {r['split'] for r in target} != {'train', 'validation'} or {r['split'] for r in batch} != {'review'}:
        raise ValueError('Only development and reviewed records may be opened')
    for r in batch:
        interval, = r['intervals']
        if (r['family'] != 'speech' or r['full_clip_listened'] is not True or interval['label'] != 0
                or interval['verified'] is not True or interval['start'] != 0 or interval['end'] != r['duration']):
            raise ValueError(f'Expected a reviewed full-record Negative: {r["id"]}')
    validate(target, check_files=False)
    validate(batch, check_files=False)
    if len({r['id'] for r in target+batch}) != len(target+batch):
        raise ValueError('Incoming recording ID already exists in development')
    low = {row['id']: fingerprint(row) for row in target+batch}
    pcm = {key: hashlib.sha256(signal.astype('<f4').tobytes()).hexdigest() for key, signal in low.items()}
    high = {}
    cross = []
    for i, incoming in enumerate(batch, 1):
        cross.extend(hit for prior in target if (hit := compare(incoming, prior, low, pcm, high)))
        print(f'Duplicate audit {i}/{len(batch)}: {incoming["id"]}', flush=True)
    within = [hit for a, b in combinations(batch, 2) if (hit := compare(a, b, low, pcm, high))]
    groups = {r['id']: r['group_id'] for r in batch}
    blocked = {groups[hit['first']] for hit in cross}
    for hit in within:
        first, second = groups[hit['first']], groups[hit['second']]
        if first != second or hit['exact_or_identity'] != ['shared_origin'] or hit['waveform_checks']:
            blocked.update((first, second))
    incoming = [dict(r, split=splits[r['group_id']]) for r in batch if r['group_id'] not in blocked]
    merged = target + incoming
    validate(merged)
    output.mkdir(parents=True, exist_ok=False)
    save(output/'duplicate-audit.json', dict(target_pairs=len(target)*len(batch), incoming_pairs=len(batch)*14//2,
         target_findings=cross, within_batch_findings=within, blocked_groups=sorted(blocked),
         method='Exact file and PCM hashes, source identities, bidirectional 1 kHz NCC templates 0.995 or whole shorter clip 0.98, confirmation at 8 kHz 0.98',
         limitations='Time stretching, edits and unmatched portions can evade waveform checks'))
    save(output/'development-manifest.json', merged)
    save(output/'import-summary.json', dict(records=Counter(r['split'] for r in merged),
         groups={part: len({r['group_id'] for r in merged if r['split']==part}) for part in ('train', 'validation')},
         added=Counter(r['split'] for r in incoming),
         added_negative_seconds={part: sum(r['duration'] for r in incoming if r['split']==part)
                                 for part in ('train', 'validation')},
         previous_records_preserved=True, sources={p.relative_to(ROOT).as_posix(): sha(p) for p in (TARGET, DELTA, PLAN)}))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output)
