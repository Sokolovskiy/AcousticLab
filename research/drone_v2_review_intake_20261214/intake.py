"""Freeze the scoped v2 human review without modifying the completed experiment."""
import copy
import csv
import importlib.metadata
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GUI = ROOT / 'research/drone_multicopter_v2_20261214/review'
PARENT = GUI.parent
sys.path.insert(0, str(ROOT))
from research.drone_manual_review_20261213.review import validate_review, verify, sha
from research.drone_review_intake_20261213.intake import build_overlay
from research.drone_multicopter_v2_20261214.prepare import adapt_overlay


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def unknown_time(duration, intervals):
    """Unannotated time stays unknown, including tails and gaps between events."""
    result, position = [], 0.
    known = [i for i in intervals if i['label'] in (0, 1) and i.get('verified')]
    for item in sorted(known, key=lambda value: value['start']):
        if position < item['start']:
            result.append(dict(start=position, end=item['start'], label=None, verified=False))
        position = item['end']
    if position < duration:
        result.append(dict(start=position, end=duration, label=None, verified=False))
    return result


def freeze(records, annotations):
    if set(annotations) != {r['record_id'] for r in records}:
        raise ValueError('Human decisions must exactly match the entire four-record queue')
    for record in records:
        annotation = annotations[record['record_id']]
        validate_review(annotation, record)
        if annotation['protocol_version'] != 'electric-multicopter-human-review-v1':
            raise ValueError('Unexpected review protocol')
        timestamp = datetime.fromisoformat(annotation.get('reviewed_at', '').replace('Z', '+00:00'))
        if timestamp.tzinfo is None:
            raise ValueError('Human review timestamp needs an explicit timezone')
    overlay = build_overlay(records, annotations)
    for record, item in zip(records, overlay):
        item['unknown_intervals'] = unknown_time(record['acoustics']['duration_seconds'], item['intervals'])
        item['independent_test_eligible'] = False
        item['speech_annotation_state'] = 'Unknown'
        item['speech_absence_inferred'] = False
        item['comments_recorded_privately'] = bool(annotations[item['record_id']].get('comments', '').strip())
        item['license_review_source'] = 'research/drone_multicopter_v2_20261214/source-decisions.json'
        if item['record_id'] == 'fsd50k-dev:423606':
            item['archived_license'] = item['license']
            item['license'] = 'CC-BY-NC-4.0'
            item['license_discrepancy'] = 'FSD50K archived BY 3.0; primary page BY-NC 4.0; conservative internal noncommercial research only'
        elif item['record_id'] in ('fsd50k-dev:241756', 'fsd50k-dev:332850'):
            item['license'] = 'CC0'
        elif item['record_id'] != 'youtube:QO91wfmHPMo':
            raise ValueError('Unknown source needs an explicit license decision')
        item['training_admitted_this_task'] = False
    return overlay


def development_delta(records, overlay):
    """Provide human negatives as a future development delta, never a new split."""
    sources = {r['record_id']: r for r in records}
    result = []
    for item in overlay:
        if item['quarantined'] or item['source_kind'] != 'negative':
            continue
        source = copy.deepcopy(sources[item['record_id']])
        source.update(license=item['license'], original_source_url=source['source_url'],
                      original_source_id='freesound:' + item['record_id'].split(':')[-1],
                      dataset_revision='FSD50K v1.0 metadata; see source queue lock')
        adapter_item = copy.deepcopy(item)
        if item['license'] == 'CC-BY-NC-4.0':
            # The existing adapter uses a generic NC token; retain the exact version in the result.
            adapter_item['license'] = source['license'] = 'CC-BY-NC'
        row = adapt_overlay(adapter_item, source, 'fsd50k-dev')
        row['group_id'] = 'fsd50k-dev:' + source['source_group']
        row['session_id'] = row['group_id']
        row.update(split='review', prospective_split='development_only',
                   license=item['license'],
                   previous_use='V2 blinded human review; local FSD50K validation corpus',
                   prior_training_admission=False,
                   license_discrepancy=item.get('license_discrepancy'),
                   license_evidence=item['license_review_source'])
        result.append(row)
    return result


def main():
    if (HERE / 'human-overlay.json').exists():
        raise FileExistsError('Completed intake cannot be overwritten')
    verify(GUI)
    source = GUI / 'local-review/default/development-reviews.json'
    raw = source.read_bytes()
    session = json.loads(raw)
    mapping = read(GUI / 'class-mapping.json')
    canonical = ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv'
    if (session['manifest_sha256'] != sha(GUI / 'development-manifest.json')
            or session['class_map_sha256'] != mapping['canonical_sha256']
            or sha(canonical) != mapping['canonical_sha256']):
        raise ValueError('Human review provenance mismatch')
    with canonical.open(encoding='utf-8') as stream:
        classes = list(csv.DictReader(stream))
    if len(classes) != 522 or classes[521] != dict(index='521', mid='custom:drone', display_name='Drone'):
        raise ValueError('Canonical class contract changed')
    records = read(GUI / 'development-manifest.json')['records']
    if len(records) != 4:
        raise ValueError('Unexpected queue size')
    for record in records:
        if sha(ROOT / record['source_path']) != record['sha256']:
            raise ValueError('Original source bytes differ from the reviewed copy')
    overlay = freeze(records, session['annotations'])
    delta = development_delta(records, overlay)
    inherited = read(PARENT / 'SHA256.json')
    mismatches = [name for name, value in inherited.items() if sha(PARENT / name) != value]
    if mismatches:
        raise ValueError('Completed parent experiment changed: ' + repr(mismatches))
    protected = {name:sha(ROOT / name) for name in (
        'models/registry.json', 'research/yamnet_extended/models/yamnet_extended_fp32.tflite',
        'research/drone_multicopter_v2_20261214/manifest.json',
        'research/drone_multicopter_v2_20261214/runs/pilot-03/results.json')}
    save(HERE / 'initial-state.json', dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         initial_worktree_clean=True, protected=protected,
         parent_sha_manifest_sha256=sha(PARENT/'SHA256.json'),
         source_review_sha256=__import__('hashlib').sha256(raw).hexdigest()))
    private = HERE / 'private/source-review.json'
    private.parent.mkdir(exist_ok=True)
    with private.open('xb') as stream:
        stream.write(raw)
    save(HERE / 'human-overlay.json', dict(records=overlay, annotation_scope=[521],
        source_review_sha256=sha(private), source_manifest_sha256=sha(GUI/'development-manifest.json'),
        class_map_sha256=sha(canonical), existing_final_holdout_accessed=False,
        reviewer_identity_location=private.relative_to(ROOT).as_posix()))
    save(HERE / 'development-delta.json', dict(records=delta, automatic_training=False,
        changes_existing_splits=False, independent_test_eligible=False,
        note='Requires a separate deduplication/split freeze before any future training; not a change to the completed v2 corpus'))
    video = next(item for item in overlay if item['record_id'] == 'youtube:QO91wfmHPMo')
    save(HERE / 'video-development-annotation.json', dict(record=video,
        group_id='youtube:QO91wfmHPMo', previous_use='Baseline first 30 s; full video reviewed for v2 development',
        independent_sessions=1, training_admitted=False, independent_test_eligible=False,
        visual_evidence_sha256=sha(PARENT/'videos.json')))
    save(HERE / 'review-summary.json', dict(records=len(overlay),
        drone_states=dict(Counter(r['clip_states'][521] for r in overlay)),
        family_audibility=dict(Counter(r['family_audibility'] for r in overlay)),
        positive_seconds=sum(i['end']-i['start'] for r in overlay for i in r['intervals'] if i['label']==1),
        negative_seconds=sum(i['end']-i['start'] for r in overlay for i in r['intervals'] if i['label']==0),
        positive_intervals=sum(i['label']==1 for r in overlay for i in r['intervals']),
        quarantined=sum(r['quarantined'] for r in overlay), development_delta_records=len(delta),
        human_verified_diesel_family_records=sum(r['family_audibility']=='Positive' for r in overlay if r['source_kind']=='negative'),
        speech_state='Unknown', models_trained=False, model_promotion=False, existing_final_holdout_accessed=False))
    save(HERE / 'environment.json', dict(python=sys.version,
        packages={name:importlib.metadata.version(name) for name in ('numpy','soundfile','PySide6','pytest','scikit-learn')}))
    save(HERE / 'excluded-artifacts.json', [dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,
        sha256=sha(path),purpose='Exact private human evidence' if path==private else 'Reviewed immutable audio',
        restore='Exact source review snapshot required' if path==private else 'Parent v2 source paths and artifact inventory; verify SHA-256',
        backup_status='Independent backup not confirmed') for path in [private]+[ROOT/r['source_path'] for r in records]])


if __name__ == '__main__':
    main()
