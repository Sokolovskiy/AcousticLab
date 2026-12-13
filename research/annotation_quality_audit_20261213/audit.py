"""Model-free annotation audit and deterministic development/validation sampling."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import platform
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'research/non_music_expansion_20261213'
SEED = 'AcousticLab/annotation-quality/20261213/v1'
SPLITS = ('development', 'validation')
STATES = ('Positive', 'Negative', 'Unknown')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def constant(path, name):
    """Read historical mapping literals without executing acquisition/build code."""
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)


def inputs(source=SOURCE):
    mapping = read(source / 'class-mapping.json')
    with (ROOT / mapping['canonical_path']).open(encoding='utf-8-sig', newline='') as stream:
        canonical = list(csv.DictReader(stream))
    assert mapping['classes'] == canonical and len(canonical) == 522
    assert sha(ROOT / mapping['canonical_path']) == mapping['canonical_sha256']
    rows = []
    for split in SPLITS:
        manifest = read(source / f'{split}-manifest.json')
        assert manifest['version'] == 'non-music-20261213-v2'
        assert not manifest['reserved'] and manifest['split'] == split
        assert manifest['class_map_sha256'] == mapping['canonical_sha256']
        assert all(row['split'] == split for row in manifest['records'])
        rows.extend(manifest['records'])
    assert len({row['record_id'] for row in rows}) == len(rows)
    return mapping, rows


def rules():
    base = ROOT / 'research/independent_audio_dataset_20261213'
    expansion = ROOT / 'research/independent_audio_dataset_expansion_20261213'
    return dict(esc=constant(base / 'prepare.py', 'CATEGORY_MAP'),
                tut=constant(expansion / 'extend_household.py', 'MAPPING'),
                negatives=constant(expansion / 'extend_household.py', 'NEGATIVE_TARGETS'),
                policy=read(SOURCE / 'policy.json'))


def expected_labels(row, rule):
    """Reconstruct source-policy projections; this is not an acoustic truth test."""
    dataset = row['dataset']
    raw = row.get('source_original_annotation', {})
    mapped = {}
    negative = set()
    if dataset == 'ESC-50':
        name = rule['esc'][row['source_category']]
        if name:
            mapped[row['source_category']] = name
        labels = [row['source_category']]
    elif dataset == 'FMA':
        labels = ['Music']
        mapped = {'Music': 'Music'}
        genre = raw['metadata']['track.genre_top']
        genres = {'Pop': 'Pop music', 'Hip-Hop': 'Hip hop music', 'Rock': 'Rock music',
                  'Folk': 'Folk music', 'Electronic': 'Electronic music'}
        if genre in genres:
            mapped[genre] = genres[genre]
            labels.append(genre)
    elif dataset == 'LibriSpeech':
        labels, mapped = ['Speech'], {'Speech': 'Speech'}
    elif dataset.startswith('TUT-'):
        labels = [e[2] for e in raw['events']]
        if dataset == 'TUT-SED2016':
            mapped = rule['tut']
            targets = {e[2] for e in raw['target_events']}
            negative = {mapped[label] for label in rule['negatives'][row['source_category']] if label not in targets}
        else:
            mapped = {'car': 'Car', 'people walking': 'Walk, footsteps', 'people speaking': 'Speech'}
            negative = {name for label, name in mapped.items() if label not in labels and name != 'Speech'}
    elif dataset == 'RealDESED':
        labels = [e['class'] for e in raw['events']]
        mapped = rule['policy']['positive_mapping']
        negative = {mapped[label] for label in rule['policy']['negative_targets'] if label not in labels}
    elif dataset == 'AMI':
        labels, mapped = ['meeting', 'transcript'], {'meeting': 'Conversation', 'transcript': 'Speech'}
    else:
        raise ValueError(dataset)
    positive = {mapped[label] for label in labels if label in mapped}
    return positive, negative - positive, sorted(set(labels) - set(mapped))


def audit_record(row, classes, rule):
    issues = []
    def issue(category, severity, evidence, index=None):
        issues.append(dict(record_id=row['record_id'], split=row['split'], dataset=row['dataset'],
                           category=category, severity=severity, index=index,
                           source=row['source_url'], evidence=evidence,
                           action='manual_review' if severity == 'warning' else 'repair_required'))
    annotation = row['original_annotation']
    states = annotation['clip_states']
    if len(states) != 522 or any(state not in STATES for state in states):
        issue('structure', 'error', 'Expected 522 mutually exclusive tri-state values')
        return issues
    for key in ('provenance',):
        if not annotation.get(key):
            issue('provenance', 'error', f'Missing {key}')
    if not row.get('dataset_revision') or not row.get('source_url'):
        issue('provenance', 'error', 'Missing source revision or URL')
    names = {c['display_name']: int(c['index']) for c in classes}
    positive, negative, unmapped = expected_labels(row, rule)
    for state, expected in [('Positive', positive), ('Negative', negative)]:
        actual = {classes[i]['display_name'] for i, value in enumerate(states) if value == state}
        if actual != expected:
            issue('negative' if state == 'Negative' else 'semantic_mapping', 'error',
                  json.dumps(dict(state=state, expected=sorted(expected), actual=sorted(actual))))
    if unmapped:
        issue('semantic_ambiguity', 'warning', 'Unmapped source labels remain Unknown: ' + ', '.join(unmapped))
    if row['dataset'] == 'ESC-50':
        issue('scope', 'warning', 'One curated target label does not exhaustively describe co-occurring sounds')
    if row['dataset'] == 'FMA':
        issue('scope', 'warning', 'Track curator genre is not independently verified for this 30-second excerpt; music low priority')
    if row['dataset'] == 'LibriSpeech':
        issue('provenance', 'warning', 'Speech supported by read-audiobook origin; per-utterance transcript text not embedded in this manifest')
    raw = row.get('source_original_annotation', {})
    source_events = []
    if row['dataset'].startswith('TUT-'):
        source_events = [(float(e[0]), float(e[1]), e[2]) for e in raw['events']]
    elif row['dataset'] == 'RealDESED':
        source_events = [(float(e['onset']), float(e['offset']), e['class']) for e in raw['events']]
    for number, (start, end, label) in enumerate(source_events):
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= row['acoustics']['duration_seconds']:
            issue('source_interval', 'warning', f'Original source event {number}: {label!r} [{start}, {end}] outside duration {row["acoustics"]["duration_seconds"]}; retained raw, not repaired')
    if row['dataset'] == 'AMI':
        issue('temporal_precision', 'warning', 'Transcriber speech segments can contain pauses; not precise acoustic onset/offset; Conversation has no event timing')
        if raw.get('metadata', {}).get('type') != 'nonscenario':
            issue('protocol', 'error', 'AMI meeting must be nonscenario')
    if row['dataset'] == 'RealDESED':
        if not row.get('publisher_reviewed'):
            issue('protocol', 'error', 'Missing publisher review flag')
        if row['source_split'] == 'train' and not any(e.get('review_status') == 'accepted' for e in raw['raw_annotations']):
            issue('protocol', 'error', 'Training source has no accepted publisher review')
    seen = set()
    for number, event in enumerate(annotation.get('events', [])):
        index, start, end, state = (event.get(key) for key in ('index', 'start', 'end', 'state'))
        if type(index) is not int or not 0 <= index < 522 or state not in STATES:
            issue('structure', 'error', f'Event {number}: invalid class/state')
            continue
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= row['acoustics']['duration_seconds']:
            issue('interval', 'error', f'Event {number}: invalid bounds {start}, {end}', index)
        signature = (index, start, end, state, event.get('speaker'))
        if signature in seen:
            issue('duplicate_annotation', 'error', f'Event {number}: duplicate {signature}', index)
        seen.add(signature)
        if (state == 'Positive' and states[index] == 'Negative') or (state == 'Negative' and states[index] == 'Positive' and start == 0 and end == row['acoustics']['duration_seconds']):
            issue('clip_event_conflict', 'error', f'Event {number}: conflicts with clip {states[index]}', index)
        if state == 'Positive' and states[index] == 'Unknown':
            issue('clip_event_unknown', 'warning', f'Event {number}: positive event with Unknown clip', index)
        if not event.get('provenance') or not event.get('source_label'):
            issue('provenance', 'error', f'Event {number}: missing provenance/source label', index)
        label = event.get('source_label')
        if source_events and (start, end, label) not in source_events:
            issue('provenance', 'error', f'Event {number}: bounds/label not present in raw source', index)
        if row['dataset'].startswith('TUT-'):
            source_map = rule['tut'] if row['dataset'] == 'TUT-SED2016' else {'car': 'Car', 'people walking': 'Walk, footsteps', 'people speaking': 'Speech'}
            if label not in source_map or names[source_map[label]] != index:
                issue('semantic_mapping', 'error', f'Event {number}: unsupported label projection {label}', index)
        if row['dataset'] == 'TUT-SED2016' and label in ('cupboard', 'drawer', 'cutlery', 'dishes', 'microwave running'):
            issue('semantic_ambiguity', 'warning', f'Event {number}: object/activity label {label!r} requires listening to confirm canonical acoustic event', index)
    return issues


def rank(record_id):
    return hashlib.sha256((SEED + ':' + record_id).encode()).hexdigest()


def select_queue(rows, issues, count=100):
    """Greedy metadata coverage with a duration budget and seeded stable ties."""
    ambiguous = {i['record_id'] for i in issues if i['category'] == 'semantic_ambiguity'}
    eligible = [r for r in rows if r['split'] in SPLITS and r['dataset'] != 'FMA']
    def features(row):
        states = row['original_annotation']['clip_states']
        duration = row['acoustics']['duration_seconds']
        result = {f"dataset:{row['dataset']}", f"split:{row['split']}", f"source:{row['source_category']}",
                  'duration:short' if duration <= 10 else 'duration:long'}
        result.update(f'class:{i}' for i, state in enumerate(states) if state == 'Positive')
        if 'Negative' in states:
            result.add('negative')
        if row['record_id'] in ambiguous:
            result.add('ambiguous')
        events = row['original_annotation']['events']
        if any(a['index'] != b['index'] and max(a['start'], b['start']) < min(a['end'], b['end'])
               for pos, a in enumerate(events) for b in events[pos+1:]):
            result.add('overlap')
        return result
    tags = {r['record_id']: features(r) for r in eligible}
    selected, covered, parents, total = [], set(), set(), 0.
    while len(selected) < count:
        candidates = [r for r in eligible if r['parent_recording_id'] not in parents and
                      total + r['acoustics']['duration_seconds'] <= 7200]
        if not candidates:
            break
        def score(row):
            new = tags[row['record_id']] - covered
            weights = sum(100 if t.startswith('dataset:') else 10 if t in ('ambiguous', 'negative', 'overlap') else 1 for t in new)
            return (-weights / (1 + row['acoustics']['duration_seconds'] / 300), rank(row['record_id']))
        chosen = min(candidates, key=score)
        total += chosen['acoustics']['duration_seconds']
        parents.add(chosen['parent_recording_id'])
        covered.update(tags[chosen['record_id']])
        selected.append(dict(record_id=chosen['record_id'], split=chosen['split'], dataset=chosen['dataset'],
                             parent_recording_id=chosen['parent_recording_id'], path=chosen['path'], sha256=chosen['sha256'],
                             duration_seconds=chosen['acoustics']['duration_seconds'], tags=sorted(tags[chosen['record_id']]),
                             review_scope=[i for i, s in enumerate(chosen['original_annotation']['clip_states']) if s != 'Unknown']))
    return dict(seed=SEED, algorithm='greedy unseen metadata features/duration cost; SHA256 seeded ties; unique parent; max 7200 seconds; exclude FMA',
                predictions_used=False, source_version='non-music-20261213-v2', records=selected,
                total_duration_seconds=total,
                independent_second_review=[r['record_id'] for r in sorted(selected, key=lambda r: rank(r['record_id']))[:10]])


def verify_source_locks():
    locks = read(SOURCE / 'SHA256.json')
    for name, digest in locks.items():
        assert sha(SOURCE / name) == digest, name
    return len(locks)


def main(output=HERE):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mapping, rows = inputs()
    source_locks = verify_source_locks()
    rule = rules()
    issues = [issue for row in rows for issue in audit_record(row, mapping['classes'], rule)]
    eligibility = []
    for row in rows:
        deferred = sorted({i['index'] for i in issues if i['record_id'] == row['record_id'] and
                           i['category'] == 'semantic_ambiguity' and i['index'] is not None})
        states = row['original_annotation']['clip_states']
        eligibility.append(dict(record_id=row['record_id'], split=row['split'],
            source_supported_positive=[i for i, s in enumerate(states) if s == 'Positive' and i not in deferred],
            manual_semantic_check_indices=deferred,
            protocol_scoped_negative=[i for i, s in enumerate(states) if s == 'Negative'],
            status='source-supported only; not AcousticLab human verified'))
    write(output / 'annotation-eligibility.json', dict(records=eligibility,
        policy='No acoustic reliability claim; defer ambiguous projections; all negatives limited to source protocol; Unknown excluded from negative metrics; use reviewed overlay after human verification'))
    for row in rows:
        assert sha(SOURCE / row['path']) == row['sha256'], row['record_id']
    queue = select_queue(rows, issues)
    write(output / 'review-queue.json', queue)
    fields = ['record_id', 'split', 'dataset', 'category', 'severity', 'index', 'source', 'evidence', 'action']
    with (output / 'annotation-issues.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(issues)
    write(output / 'annotation-audit.json', dict(records=len(rows), splits=dict(Counter(r['split'] for r in rows)),
          datasets=dict(Counter(r['dataset'] for r in rows)), source_locks_verified=source_locks,
          issues_by_category=dict(Counter(i['category'] for i in issues)), issues_by_severity=dict(Counter(i['severity'] for i in issues)),
          affected_records=len({i['record_id'] for i in issues}),
          structural_problems=sum(i['category'] in ('structure', 'duplicate_annotation', 'clip_event_conflict') for i in issues),
          semantic_ambiguities=sum(i['category'] == 'semantic_ambiguity' for i in issues),
          problematic_negatives=sum(i['category'] == 'negative' for i in issues),
          invalid_active_intervals=sum(i['category'] == 'interval' for i in issues),
          manual_listening=False, inference=False, holdout_annotations_read=False,
          limitation='Metadata/policy consistency only. Acoustic correctness requires listening; warnings are candidates, not proven mislabels.'))
    selected = {r['record_id'] for r in queue['records']}
    coverage = []
    for i, category in enumerate(mapping['classes']):
        coverage.append(dict(category, available_positive=sum(r['original_annotation']['clip_states'][i] == 'Positive' for r in rows),
                             queued_positive=sum(r['record_id'] in selected and r['original_annotation']['clip_states'][i] == 'Positive' for r in rows),
                             queued_negative=sum(r['record_id'] in selected and r['original_annotation']['clip_states'][i] == 'Negative' for r in rows)))
    write(output / 'coverage-report.json', dict(classes=coverage, queue_records=len(selected),
          duration_seconds=queue['total_duration_seconds'], positive_classes=sum(c['queued_positive'] > 0 for c in coverage),
          datasets=dict(Counter(r['dataset'] for r in queue['records'])),
          tags=dict(Counter(tag for r in queue['records'] for tag in r['tags'])),
          note='Coverage is source metadata, not verified acoustic presence. Natural musical background retained.'))
    locks = {f'{split}-manifest.json': sha(SOURCE / f'{split}-manifest.json') for split in SPLITS}
    write(output / 'input-locks.json', dict(source=str(SOURCE.relative_to(ROOT).as_posix()), manifests=locks,
          class_mapping_sha256=sha(SOURCE / 'class-mapping.json'), queue_sha256=sha(output / 'review-queue.json'),
          canonical_sha256=mapping['canonical_sha256'], policy_sha256=sha(SOURCE / 'policy.json')))
    write(output / 'review-protocol.json', dict(version='annotation-quality-v1', class_count=522,
          states=list(STATES), scope='Explicit per-record checked indices; no exhaustive 522-class obligation',
          negative='Only explicitly checked classes after listening to the complete clip; reject uncertain labels to Unknown',
          completion_requires=['reviewer', 'reviewed_at', 'protocol_version', 'review_scope', 'full_clip_listened'],
          independent_review='10 seeded records; separate reviewer directories; no prior decisions visible',
          source_layers=dict(original='source_original_annotation or original_annotation.source_label in locked source manifests',
                             canonical='original_annotation in locked source manifests', issues='annotation-issues.csv', human='local-review/<reviewer>/*.json')))
    write(output / 'human-reviewed-annotations.json', dict(annotations={}, human_reviewed=0, explanation='No human participation yet; imported labels are not human AcousticLab reviews'))
    write(output / 'annotation-progress.json', dict(queued=len(selected), reviewed=0, flagged=0, pending=len(selected),
          confirmation_rate=None, correction_rate=None, rejection_rate=None, ambiguous_rate=None, inter_annotator_agreement=None))
    import importlib.metadata
    packages = ['numpy', 'scipy', 'soundfile', 'PySide6', 'pyqtgraph', 'pytest']
    write(output / 'environment.json', dict(python=platform.python_version(), platform=platform.platform(),
          packages={name: importlib.metadata.version(name) for name in packages},
          initial_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE)
    main(parser.parse_args().output)
