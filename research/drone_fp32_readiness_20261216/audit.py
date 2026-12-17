"""Audit allowlisted development evidence without opening reserved audio or tests."""
import argparse
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
OLD = ROOT / 'research/drone_false_alarms_20261214'
FPV = ROOT / 'research/drone_source_expansion_20261214'
EXTRA = ROOT / 'research/non_music_expansion_20261213/development-manifest.json'
OVERLAY = ROOT / 'research/human_annotation_review_20261213/run-01/human-overlay-v1.json'
PRIORITIES = ('speech', 'natural conversation', 'vacuum_cleaner', 'engine', 'clock_alarm',
              'siren', 'chainsaw', 'hand_saw', 'washing_machine', 'helicopter', 'train',
              'car_horn', 'airplane', 'wind', 'insects', 'crickets')
REVIEW_LICENSES = {'CC0', 'CC-BY', 'CC BY 4.0', 'CC BY 4.0; AMI Consortium; Carletta et al., 2005'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def union_seconds(intervals):
    total, stop = 0., float('-inf')
    for start, end in sorted(intervals):
        if end <= start:
            raise ValueError('Invalid interval')
        total += max(0., end - max(start, stop))
        stop = max(stop, end)
    return total


def coverage(records, windows):
    groups = defaultdict(set)
    for record in records:
        if record['split'] not in ('train', 'validation'):
            raise ValueError('Reserved split')
        groups[record['group_id']].add(record['split'])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError('Group leakage')
    output = []
    for split in ('train', 'validation'):
        for family in sorted({r['family'] for r in records if r['split'] == split}):
            selected = [r for r in records if r['split'] == split and r['family'] == family]
            ids = {r['id'] for r in selected}
            item = dict(split=split, family=family, records=len(selected),
                        conservative_groups=len({r['group_id'] for r in selected}),
                        proven_independent_sessions=None)
            for label, name in ((0, 'negative'), (1, 'positive')):
                item[name + '_annotated_seconds'] = sum(union_seconds([
                    (i['start'], i['end']) for i in r['intervals']
                    if i.get('verified') and i['label'] == label]) for r in selected)
                by_record = defaultdict(list)
                for w in windows:
                    if w['recording_id'] in ids and w['label'] == label:
                        by_record[w['recording_id']].append((w['start'], w['end']))
                item[name + '_evaluated_seconds'] = sum(map(union_seconds, by_record.values()))
            output.append(item)
    return output


def negative_review_queue(manifest, prior, development_dir):
    """Propose listening candidates; source categories are cues, never Drone labels."""
    if manifest['reserved'] or manifest['split'] != 'development':
        raise ValueError('Restricted review manifest')
    used_ids = {r['id'] for r in prior}
    used_hashes = {r['sha256'] for r in prior}
    used_pcm = {r['pcm_sha256'] for r in prior}
    queue = []
    for r in sorted(manifest['records'], key=lambda r: r['record_id']):
        family = r['source_category'].lower()
        if family not in PRIORITIES or r['license'] not in REVIEW_LICENSES:
            continue
        if r['split'] != 'development' or r.get('quarantined', False):
            continue
        pcm = r['acoustics']['decoded_pcm_sha256']
        if r['record_id'] in used_ids or r['sha256'] in used_hashes or pcm in used_pcm:
            continue
        path = (development_dir / r['path']).resolve()
        if not path.is_relative_to((development_dir / 'audio').resolve()):
            raise ValueError('Review source escapes development audio directory')
        if digest(path) != r['sha256']:
            raise ValueError('Changed review audio')
        queue.append(dict(priority=PRIORITIES.index(family) + 1, id=r['record_id'],
                          source_hint=family, group=r['related_group'],
                          session=r['recording_session_id'], parent=r['parent_recording_id'],
                          path=path.relative_to(ROOT).as_posix(), sha256=r['sha256'],
                          seconds=r['acoustics']['duration_seconds'], source_url=r['source_url'],
                          license=r['license'], state='Unknown', admitted=False))
        used_ids.add(r['record_id'])
        used_hashes.add(r['sha256'])
        used_pcm.add(pcm)
    return sorted(queue, key=lambda r: (r['priority'], r['group'], r['id']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ('.', '..'):
        raise ValueError('Run must be a simple new directory name')
    output = LAB / 'runs' / args.run
    output.mkdir(parents=True, exist_ok=False)
    inputs = [OLD / 'manifest.json', OLD / 'runs/run-02/windows.json',
              OLD / 'runs/run-02/analysis/baseline.json',
              FPV / 'review/development-manifest.json', LAB / 'protocol.json', Path(__file__),
              EXTRA, OVERLAY, OLD / 'study.py', OLD / 'ATTRIBUTION.uk.md',
              FPV / 'ATTRIBUTION.uk.md',
              ROOT / 'research/yamnet_extended/models/model_metadata.json',
              ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv',
              ROOT / 'research/yamnet_extended/scripts/run_experiment.py',
              ROOT / 'research/yamnet_extended/datasets/preparation.json',
              ROOT / 'research/drone_multicopter_v2_20261214/core.py']
    records, windows = read(inputs[0]), read(inputs[1])
    pending = read(inputs[3])['records']
    extra_queue = negative_review_queue(read(EXTRA), records, EXTRA.parent)
    overlay = read(OVERLAY)['annotations']
    with (output / 'negative-review-queue.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(extra_queue[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(extra_queue)
    rows = coverage(records, windows)
    train = [w for w in windows if w['split'] == 'train']
    counts = Counter(w['recording_id'] for w in train)
    members = defaultdict(set)
    for w in train:
        members[w['group_id']].add(w['recording_id'])
    raw = [1 / (counts[w['recording_id']] * len(members[w['group_id']])) for w in train]
    scale = len(raw) / sum(raw)
    totals, recording_totals = defaultdict(float), defaultdict(float)
    for w, value in zip(train, raw):
        totals[w['group_id']] += value * scale
        recording_totals[w['recording_id']] += value * scale
    queue = []
    for r in pending:
        path = ROOT / r['source_path']
        if r['quarantined'] or r['license'] != 'CC0-1.0':
            raise ValueError('Unapproved pending source')
        if digest(path) != r['sha256']:
            raise ValueError('Changed pending audio')
        inputs.append(path)
        queue.append(dict(id=r['record_id'], group=r['source_group'], path=r['source_path'],
                          sha256=r['sha256'], duration=r['acoustics']['duration_seconds'],
                          state='Unknown', admitted=False, license=r['license'],
                          source_url=r['source_url'], action='Human interval review and separate validated intake'))
    result = dict(status='blocked_data_not_accepted', training_executed=False,
                  final_test_opened=False, coverage=rows, pending_review=queue,
                  weight_audit=dict(class_weight=None, group_sums=totals, recording_sums=recording_totals,
                                    total=sum(totals.values()), windows=len(train)),
                  historical_baseline=read(inputs[2]), confirmed_drone_speech_seconds=0,
                  additional_queue=dict(records=len(extra_queue),
                                        seconds=sum(r['seconds'] for r in extra_queue),
                                        source_hint_counts=Counter(r['source_hint'] for r in extra_queue),
                                        groups=len({r['group'] for r in extra_queue}),
                                        human_overlay_records=len(overlay),
                                        overlay_drone_scope_records=sum(521 in r['review_scope'] for r in overlay.values())),
                  interpretation='Historical metrics only; no new inference or independent evidence')
    (output / 'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8', newline='\n')
    lock = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs}
    (output / 'input-lock.json').write_text(json.dumps(lock, indent=2)+'\n', encoding='utf-8', newline='\n')
    environment = dict(python=sys.version, platform=platform.platform(),
                       head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                       dependencies=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']).decode().splitlines())
    (output / 'environment.json').write_text(json.dumps(environment, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(status=result['status'], coverage=rows, pending_records=len(queue)), indent=2))


if __name__ == '__main__':
    main()
