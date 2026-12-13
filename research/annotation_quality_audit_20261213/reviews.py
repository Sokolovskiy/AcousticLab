"""Scoped human review validation, atomic history, metrics and version exports."""
from __future__ import annotations

import copy
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from audit import HERE, STATES, read, sha, write

PROTOCOL = 'annotation-quality-v1'


def validate(review, record):
    states = review['clip_states']
    scope = review['review_scope']
    if review['record_id'] != record['record_id'] or len(states) != 522 or any(s not in STATES for s in states):
        raise ValueError('Invalid identity/522 states')
    if review['status'] not in ('pending', 'reviewed', 'flagged'):
        raise ValueError('Invalid status')
    if len(set(scope)) != len(scope) or any(type(i) is not int or not 0 <= i < 522 for i in scope):
        raise ValueError('Invalid explicit review scope')
    if review['protocol_version'] != PROTOCOL:
        raise ValueError('Protocol mismatch')
    original = record['original_annotation']['clip_states']
    if any(states[i] != original[i] and i not in scope for i in range(522)):
        raise ValueError('Changed class outside explicit scope')
    if review['status'] == 'reviewed':
        if not review.get('reviewer', '').strip() or not scope or not review.get('full_clip_listened'):
            raise ValueError('Reviewer, explicit scope and full listening confirmation required')
        datetime.fromisoformat(review['reviewed_at'])
    for event in review['events']:
        index = event['index']
        if type(index) is not int or not 0 <= index < 522 or event['state'] not in STATES:
            raise ValueError('Invalid event class/state')
        start, end = event['start'], event['end']
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= record['acoustics']['duration_seconds']:
            raise ValueError('Invalid event interval')
        if event['state'] == 'Positive' and states[index] == 'Negative':
            raise ValueError('Positive event contradicts Negative clip')
    old_events = record['original_annotation']['events']
    for index in range(522):
        if index not in scope:
            fields = ('index', 'start', 'end', 'state')
            old = [tuple(e[k] for k in fields) for e in old_events if e['index'] == index]
            new = [tuple(e[k] for k in fields) for e in review['events'] if e['index'] == index]
            if old != new:
                raise ValueError('Changed event outside explicit scope')


def atomic(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def save(path, annotation, records, manifest_hash, mapping_hash, queue_hash):
    validate(annotation, records[annotation['record_id']])
    locks = dict(manifest_sha256=manifest_hash, class_map_sha256=mapping_hash, queue_sha256=queue_hash,
                 protocol_version=PROTOCOL)
    value = read(path) if Path(path).exists() else dict(**locks, annotations={}, history=[])
    if any(value.get(key) != expected for key, expected in locks.items()):
        raise ValueError('Session provenance mismatch')
    old = value['annotations'].get(annotation['record_id'])
    if old != annotation:
        value['history'].append(dict(saved_at=datetime.now(timezone.utc).isoformat(), record_id=annotation['record_id'],
                                     before=copy.deepcopy(old), after=copy.deepcopy(annotation)))
        value['annotations'][annotation['record_id']] = copy.deepcopy(annotation)
        atomic(path, value)
    return value['annotations']


def metrics(annotations, records):
    reviewed = [r for r in annotations.values() if r['status'] == 'reviewed']
    counts = dict(confirmed=0, corrected=0, rejected=0, ambiguous=0, checked=0)
    changes = []
    for row in reviewed:
        for i in row['review_scope']:
            old = records[row['record_id']]['original_annotation']['clip_states'][i]
            new = row['clip_states'][i]
            counts['checked'] += 1
            counts['confirmed'] += old == new and new != 'Unknown'
            counts['ambiguous'] += new == 'Unknown'
            counts['rejected'] += old == 'Positive' and new != 'Positive'
            counts['corrected'] += old != new
            if old != new:
                changes.append(dict(record_id=row['record_id'], index=i, original=old, reviewed=new))
    denominator = counts['checked']
    return dict(reviewed=len(reviewed), counts=counts, changes=changes,
                **{name + '_rate': counts[key] / denominator if denominator else None for name, key in
                   [('confirmation', 'confirmed'), ('correction', 'corrected'), ('rejection', 'rejected'), ('ambiguous', 'ambiguous')]})


def agreement(first, second):
    pairs = []
    for rid in first.keys() & second.keys():
        a, b = first[rid], second[rid]
        if a['status'] == b['status'] == 'reviewed' and a['reviewer'] != b['reviewer']:
            for i in set(a['review_scope']) & set(b['review_scope']):
                pairs.append((a['clip_states'][i], b['clip_states'][i]))
    if not pairs:
        return dict(pairs=0, observed_agreement=None, cohens_kappa=None)
    observed = sum(a == b for a, b in pairs) / len(pairs)
    expected = sum(sum(a == s for a, b in pairs) * sum(b == s for a, b in pairs) for s in STATES) / len(pairs)**2
    return dict(pairs=len(pairs), observed_agreement=observed,
                cohens_kappa=(observed - expected) / (1 - expected) if expected < 1 else None)


def export_version(output, annotations, records, locks):
    reviewed = {rid: row for rid, row in annotations.items() if row['status'] == 'reviewed'}
    for rid, row in reviewed.items():
        if rid not in records or records[rid]['split'] not in ('development', 'validation'):
            raise ValueError('Record outside audit scope')
        validate(row, records[rid])
    write(output, dict(version=PROTOCOL + '/human-overlay', parent_locks=locks, annotations=reviewed,
                       metrics=metrics(reviewed, records), original_annotations_overwritten=False,
                       note='Overlay only; apply only review_scope indices/events to locked parent. Pending/flagged excluded.'))
    return sha(output)
