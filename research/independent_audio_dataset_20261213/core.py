"""Model-free audio corpus primitives and validated annotation persistence."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATES = ('Positive', 'Negative', 'Unknown')
SPLITS = ('development', 'validation', 'holdout')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        formatted = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
        formatted = re.sub(r'\[\s*"(?:Positive|Negative|Unknown)"(?:,\s*"(?:Positive|Negative|Unknown)")*\s*\]',
                           lambda match: json.dumps(json.loads(match[0]), separators=(',', ':')), formatted)
        stream.write(formatted)
        stream.write('\n')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pcm_hash(audio, rate):
    audio = np.asarray(audio, dtype='<f4')
    header = json.dumps([int(rate), list(audio.shape)], separators=(',', ':')).encode()
    return hashlib.sha256(header + audio.tobytes(order='C')).hexdigest()


def analyze_audio(path):
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Empty or non-finite audio')
    absolute = np.abs(audio.astype(np.float64))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak = float(absolute.max())
    mono = audio.mean(axis=1)
    divisor = math.gcd(rate, 8000)
    reduced = signal.resample_poly(mono, 8000 // divisor, rate // divisor)
    # Analysis derivative only; original bytes are never resampled or overwritten.
    _, _, spectrum = signal.spectrogram(reduced, 8000, nperseg=256, noverlap=128)
    bands = np.array([part.mean(axis=0) for part in np.array_split(spectrum, 32, axis=0)])
    features = np.log1p(bands * 1e6).astype(np.float32)
    energy = np.sqrt(np.mean(reduced ** 2))
    normalized = reduced / max(float(energy), 1e-9)
    fingerprint = np.mean(features, axis=1)
    fingerprint /= max(float(np.linalg.norm(fingerprint)), 1e-9)
    return dict(decoded_pcm_sha256=pcm_hash(audio, rate), duration_seconds=len(audio) / rate,
                sample_rate=rate, channels=audio.shape[1], rms=rms, peak_amplitude=peak,
                crest_factor_db=20 * math.log10(peak / rms) if rms else None,
                amplitude_p95_minus_p05=float(np.quantile(absolute, .95) - np.quantile(absolute, .05)),
                clipping_fraction=float(np.mean(absolute >= .999)),
                background_noise=None, simultaneous_sound_count=None, event_temporality=None), fingerprint, normalized


def near_duplicate(left, right, threshold=.985):
    """Find gain/polarity invariant aligned matches, including shifted excerpts >=1s."""
    if len(left) > len(right):
        left, right = right, left
    if len(left) < 8000 or np.std(left) < 1e-7 or np.std(right) < 1e-7:
        return False, 0.0
    # Compare the shorter full signal; the retrieval stage limits expensive comparisons.
    centered = left.astype(np.float64) - np.mean(left)
    correlation = signal.correlate(right.astype(np.float64), centered, mode='valid', method='fft')
    sums = np.r_[0., np.cumsum(right.astype(np.float64))]
    squares = np.r_[0., np.cumsum(right.astype(np.float64) ** 2)]
    length = len(left)
    variance = squares[length:] - squares[:-length] - (sums[length:] - sums[:-length]) ** 2 / length
    denominator = np.sqrt(np.maximum(variance, 0) * np.sum(centered ** 2))
    score = float(np.max(np.abs(correlation) / np.maximum(denominator, 1e-12)))
    return score >= threshold, min(score, 1.0)


def allocate(records):
    """Allocate whole uploader/source components deterministically with class balancing."""
    from collections import Counter, defaultdict
    groups = defaultdict(list)
    for row in records:
        groups[row['related_group']].append(row)
    targets = dict(zip(SPLITS, (.4, .2, .4)))
    totals = Counter(row['source_category'] for row in records)
    counts = {split: Counter() for split in SPLITS}
    sizes = Counter()
    for group, members in sorted(groups.items(), key=lambda item: (-len(item[1]), hashlib.sha256(item[0].encode()).hexdigest())):
        classes = Counter(row['source_category'] for row in members)
        def cost(split):
            size_cost = ((sizes[split] + len(members)) / max(targets[split] * len(records), 1)) ** 2
            class_cost = sum(((counts[split][cat] + count) / max(targets[split] * totals[cat], 1)) ** 2 for cat, count in classes.items()) / len(classes)
            return size_cost + class_cost
        chosen = min(SPLITS, key=cost)
        for row in members:
            row['split'] = chosen
        sizes[chosen] += len(members)
        counts[chosen].update(classes)
    return records


def validate_annotation(annotation, record):
    if annotation['record_id'] != record['record_id']:
        raise ValueError('Record identity mismatch')
    states = annotation['clip_states']
    if len(states) != 522 or any(state not in STATES for state in states):
        raise ValueError('Expected exactly 522 tri-state labels')
    if annotation['status'] not in ('pending', 'reviewed', 'flagged'):
        raise ValueError('Invalid review status')
    if annotation['status'] == 'reviewed' and not annotation.get('reviewer', '').strip():
        raise ValueError('Manual reviewer identity required')
    for event in annotation['events']:
        if type(event['index']) is not int or not 0 <= event['index'] < 522 or event['state'] not in STATES:
            raise ValueError('Invalid event class/state')
        start, end = event['start'], event['end']
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (start, end)):
            raise ValueError('Non-finite interval')
        if not 0 <= start < end <= record['acoustics']['duration_seconds']:
            raise ValueError('Interval outside audio')


def initial_annotation(record):
    return dict(record_id=record['record_id'], clip_states=list(record['original_annotation']['clip_states']),
                events=[], comments='', status='pending', reviewer='')


def save_review(path, annotations, records, class_map_sha256, manifest_sha256):
    for record_id, annotation in annotations.items():
        validate_annotation(annotation, records[record_id])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(dict(class_map_sha256=class_map_sha256, manifest_sha256=manifest_sha256,
                       annotations=annotations), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def export_reviews(path, annotations, provenance=None):
    path = Path(path)
    provenance = provenance or {}
    if path.suffix.lower() == '.json':
        write(path, dict(annotations=annotations, **provenance))
        return
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['record_id', 'index', 'state', 'level', 'start', 'end', 'status', 'reviewer', 'comments'] + list(provenance))
        writer.writeheader()
        for row in annotations.values():
            common = dict({key: row[key] for key in ('record_id', 'status', 'reviewer', 'comments')}, **provenance)
            for index, state in enumerate(row['clip_states']):
                writer.writerow(dict(common, index=index, state=state, level='clip'))
            for event in row['events']:
                writer.writerow(dict(common, **event, level='event'))
