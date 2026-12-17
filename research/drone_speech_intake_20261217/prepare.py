"""Freeze the first reviewed speech batch as a development-only import delta."""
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

from research.drone_manual_review_20261213.review import validate_review
from research.drone_multicopter_v2_20261214.core import validate
from research.drone_review_intake_20261213.intake import build_overlay, read, save, sha, verify

QUEUE = ROOT / 'output/drone-speech-review-20261217'
LIVE = QUEUE / 'local-review/default/development-reviews.json'
FROZEN = ROOT / 'output/drone-speech-intake-20261217-private/source-review.json'
CANONICAL = ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv'
SOURCES = ROOT / 'research/non_music_expansion_20261213/SOURCES.uk.md'
ALLOWED_LICENSES = {'CC BY 4.0', 'CC BY 4.0; AMI Consortium; Carletta et al., 2005'}


def completed_negative(annotation):
    return (annotation['status'] == 'reviewed' and annotation['clip_states'][521] == 'Negative'
            and annotation.get('full_clip_listened') is True)


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    verify(QUEUE)
    raw = (FROZEN if FROZEN.exists() else LIVE).read_bytes()
    session = json.loads(raw)
    manifest = QUEUE / 'development-manifest.json'
    if session['manifest_sha256'] != sha(manifest) or session['class_map_sha256'] != sha(CANONICAL):
        raise ValueError('Review provenance mismatch')
    records = read(manifest)['records']
    annotations = session['annotations']
    if not annotations.keys() <= {r['record_id'] for r in records}:
        raise ValueError('An annotation refers to a source outside the review queue')
    selected = {key: value for key, value in annotations.items() if completed_negative(value)}
    if len(selected) != 15 or 'ami:meeting:IN1009' not in selected:
        raise ValueError('Expected the 15 completed negative reviews including IN1009')
    sources = [source for source in records if source['record_id'] in selected]
    overlay = build_overlay(sources, selected)
    protocol = read(QUEUE / 'queue-lock.json')['protocol']
    rows, summary = [], []
    for source, reviewed in zip(sources, overlay, strict=True):
        annotation = selected[source['record_id']]
        validate_review(annotation, source)
        if (not annotation['reviewer'].strip() or annotation['protocol_version'] != protocol
                or datetime.fromisoformat(annotation['reviewed_at']).utcoffset() is None):
            raise ValueError('Incomplete annotation provenance')
        if (source['quarantined'] or source['source_split'] != 'development'
                or source['license'] not in ALLOWED_LICENSES or source['kind'] != 'negative'):
            raise ValueError('Recording is outside the approved speech development sources')
        path = (ROOT / source['source_path']).resolve()
        if not path.is_relative_to((SOURCES.parent / 'audio').resolve()) or sha(path) != source['sha256']:
            raise ValueError('Original source differs from reviewed audio')
        pcm, rate = sf.read(path, dtype='float32', always_2d=True)
        duration = len(pcm) / rate
        expected = source['acoustics']
        if (duration, rate, pcm.shape[1]) != (expected['duration_seconds'], expected['sample_rate'], expected['channels']):
            raise ValueError('Original source metadata differs from review queue')
        intervals = reviewed['intervals']
        if (len(intervals) != 1 or intervals[0]['start'] != 0 or intervals[0]['end'] != duration
                or intervals[0]['label'] != 0 or intervals[0]['verified'] is not True):
            raise ValueError('Full-record Negative was not preserved')
        group = source['source_group']
        rows.append(dict(id=source['record_id'], path=source['source_path'], sha256=source['sha256'],
                         pcm_sha256=hashlib.sha256(pcm.astype('<f4', copy=False).tobytes()).hexdigest(),
                         duration=duration, sample_rate=rate, channels=pcm.shape[1], group_id=group,
                         session_id=source['source_session'] or None, source_recording_id=source['source_parent'],
                         source='Human speech development review', source_url=source['source_url'],
                         license=source['license'], license_status='documented_research_use', family='speech',
                         speech_audibility=reviewed['family_audibility'], intervals=intervals, split='review',
                         prospective_split='development_only', quarantined=False, previously_reviewed=True,
                         independent_session=False, verification='human_review', evidence=intervals[0]['evidence'],
                         review_scope=[521], reviewed_at=reviewed['reviewed_at'], full_clip_listened=True))
        summary.append(dict(id=source['record_id'], group=group, duration=duration,
                            raw_negative_intervals=annotation['events'], prepared_interval=intervals[0],
                            extended_from_partial_intervals=sum(e['end']-e['start'] for e in annotation['events']) < duration))
    validate(rows)
    if not FROZEN.exists():
        FROZEN.parent.mkdir(parents=True, exist_ok=True)
        with FROZEN.open('xb') as handle:
            handle.write(raw)
    output.mkdir(parents=True, exist_ok=False)
    save(output/'development-delta.json', dict(records=rows, training_admitted=False,
         independent_test_eligible=False, required_before_admission=['cross-corpus deduplication', 'group split freeze']))
    save(output/'verification.json', dict(records=summary, total_negative_seconds=sum(r['duration'] for r in rows),
         source_groups=Counter(r['group_id'] for r in rows),
         extended_from_partial_intervals=sum(r['extended_from_partial_intervals'] for r in summary)))
    save(output/'input-lock.json', dict(files={p.relative_to(ROOT).as_posix(): sha(p) for p in (
         manifest, QUEUE/'queue-lock.json', CANONICAL, SOURCES, Path(__file__),
         ROOT/'research/drone_review_intake_20261213/intake.py')},
         private_snapshot=dict(path=FROZEN.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                               bytes=len(raw), backup_status='not confirmed'),
         git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         python=sys.version, dependencies={name: importlib.metadata.version(name)
             for name in ('soundfile', 'numpy', 'scikit-learn', 'PySide6')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    prepare(parser.parse_args().output)
