"""Freeze reviewed FPV intervals as a development-only import delta."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from research.drone_multicopter_v2_20261214.core import validate
from research.drone_review_intake_20261213.intake import build_overlay, read, save, sha, verify

QUEUE = ROOT / 'research/drone_source_expansion_20261214/review'
SESSION = QUEUE / 'local-review/default/development-reviews.json'
CANONICAL = ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv'


def partition(intervals, duration):
    """Preserve explicit events and represent every unreviewed gap as Unknown."""
    result = []
    end = 0.0
    for event in sorted(intervals, key=lambda item: item['start']):
        start, stop = event['start'], event['end']
        if not end <= start < stop <= duration:
            raise ValueError('Invalid or overlapping interval')
        if end < start:
            result.append(dict(start=end, end=start, label=None, verified=False, evidence='Unspecified gap'))
        result.append(event)
        end = stop
    if end < duration:
        result.append(dict(start=end, end=duration, label=None, verified=False, evidence='Unspecified tail'))
    return result


def prepare(output):
    verify(QUEUE)
    raw = SESSION.read_bytes()
    session = json.loads(raw)
    manifest = QUEUE / 'development-manifest.json'
    mapping = read(QUEUE / 'class-mapping.json')
    if (session['manifest_sha256'] != sha(manifest)
            or session['class_map_sha256'] != mapping['canonical_sha256']
            or session['class_map_sha256'] != sha(CANONICAL)):
        raise ValueError('Review provenance mismatch')
    records = read(manifest)['records']
    protocol = read(QUEUE / 'queue-lock.json')['protocol']
    if len(records) != 4:
        raise ValueError('Expected four records in the licensed FPV queue')
    overlay = build_overlay(records, session['annotations'])
    rows, summary = [], []
    for source, reviewed in zip(records, overlay):
        annotation = session['annotations'][source['record_id']]
        if (not annotation['reviewer'].strip()
                or datetime.fromisoformat(annotation['reviewed_at']).utcoffset() is None
                or annotation['protocol_version'] != protocol):
            raise ValueError('Incomplete annotation provenance')
        if (source['quarantined'] or source['license'] != 'CC0-1.0' or source['kind'] != 'fpv'
                or source['source_split'] != 'development'):
            raise ValueError('Ineligible recording')
        path = ROOT / source['source_path']
        if sha(path) != source['sha256']:
            raise ValueError('Source hash differs from reviewed audio')
        pcm, rate = sf.read(path, dtype='float32', always_2d=True)
        duration = len(pcm) / rate
        if (duration != source['acoustics']['duration_seconds']
                or rate != source['acoustics']['sample_rate']
                or pcm.shape[1] != source['acoustics']['channels']):
            raise ValueError('Source audio metadata differs from the review queue')
        intervals = partition(reviewed['intervals'], duration)
        comments_present = bool(annotation.get('comments', '').strip())
        totals = Counter()
        for interval in intervals:
            totals[interval['label']] += interval['end'] - interval['start']
        rows.append(dict(id=source['record_id'], path=source['source_path'], sha256=source['sha256'],
                         pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(), duration=duration,
                         sample_rate=rate, channels=pcm.shape[1], group_id=source['source_group'],
                         session_id=source['source_group'], source_recording_id=source['source_group'],
                         source='Licensed FPV development queue', source_url=source['source_url'],
                         license=source['license'], license_status='documented_research_use',
                         family='drone', target_type='electric_fpv_multicopter',
                         intervals=intervals, split='review', prospective_split='development_only',
                         quarantined=False, previously_reviewed=True, independent_session=False,
                         verification='human_review', evidence='Completed human annotation of Drone intervals',
                         previous_use='Human FPV development review',
                         reviewed_at=reviewed['reviewed_at'], review_scope=[521],
                         speech_state='Unknown', drone_speech_intervals=[],
                         speech_comment_status='requires_review' if comments_present else 'empty'))
        summary.append(dict(id=source['record_id'], duration=duration, drone_seconds=totals[1],
                            no_drone_seconds=totals[0], unknown_seconds=totals[None],
                            comments_present=comments_present))
    validate(rows)
    raw_sha = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'development-delta.json', dict(records=rows, training_admitted=False,
         independent_test_eligible=False, required_before_admission=['cross-corpus deduplication', 'group split freeze']))
    save(output / 'verification.json', dict(records=summary, groups=len({row['group_id'] for row in rows}),
         totals={key: sum(row[key] for row in summary)
                 for key in ('duration', 'drone_seconds', 'no_drone_seconds', 'unknown_seconds')}))
    save(output / 'input-lock.json', dict(
         files={p.relative_to(ROOT).as_posix(): sha(p) for p in (
             manifest, QUEUE / 'queue-lock.json', QUEUE / 'class-mapping.json', CANONICAL,
             QUEUE.parent / 'ATTRIBUTION.uk.md', Path(__file__))},
         private_review=dict(path=SESSION.relative_to(ROOT).as_posix(), sha256=raw_sha,
                             bytes=len(raw), backup_status='not confirmed'),
         git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         python=sys.version, dependencies={name: importlib.metadata.version(name)
             for name in ('soundfile', 'numpy', 'scikit-learn', 'PySide6')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
