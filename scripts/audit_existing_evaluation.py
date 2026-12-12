"""Read-only recheck of local evaluation provenance and cached metric arithmetic."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.manager import sha256
from src.models.base import load_labels

PRIOR = ROOT / 'reports/regression-audit-20261212-01/run-01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit():
    corpus = read(PRIOR / 'corpus.json')
    public = read(ROOT / 'research/drone_only_v3/runs/public-20261212/manifest.json')
    public_checks = [dict(path=r['path'], matches=sha256(ROOT / r['path']) == r['sha256']) for r in public]
    with (ROOT / 'research/yamnet_extended/datasets/datasets_manifest.csv').open(encoding='utf-8', newline='') as f:
        legacy = list(csv.DictReader(f))
    legacy_checks = []
    for r in legacy:
        path = ROOT / 'research/yamnet_extended/datasets/original' / r['original_filename']
        legacy_checks.append(dict(path=str(path.relative_to(ROOT)), matches=sha256(path) == r['checksum']))
    decoded = defaultdict(list)
    for path in sorted((ROOT / 'research/yamnet_extended/datasets/original').glob('*.wav')):
        pcm, rate = sf.read(path, dtype='float32', always_2d=True)
        fingerprint = hashlib.sha256(str((rate, pcm.shape)).encode() + pcm.tobytes()).hexdigest()
        decoded[fingerprint].append(path.name)
    overlaps = []
    for pair in read(PRIOR / 'legacy_overlap_recheck.json'):
        arrays = [sf.read(ROOT / 'research/yamnet_extended/datasets/processed' / (pair[key] + '.wav'),
                          dtype='float32', always_2d=True)[0].mean(axis=1) for key in ('a', 'b')]
        a, b = arrays
        lag = pair['lag_samples']
        if lag >= 0:
            a, b = a[lag:], b[:len(a)-lag]
        else:
            a, b = a[:len(b)+lag], b[-lag:]
        correlation = float(np.corrcoef(a, b)[0, 1])
        overlaps.append(dict(pair, correlation_rechecked=correlation,
                             correlation_matches=abs(correlation - pair['correlation']) < 1e-10))
    windows = corpus['windows']
    overlapping = []
    by_source = defaultdict(list)
    for i, w in enumerate(windows):
        if 'start' in w:
            by_source[(w['corpus'], w['path'])].append((i, w))
    for (name, path), group in by_source.items():
        group.sort(key=lambda row: row[1]['start'])
        for i, (left_index, left) in enumerate(group):
            for right_index, right in group[i+1:]:
                if right['start'] >= left['end']:
                    break
                overlapping.append(dict(corpus=name, path=path, left=left_index, right=right_index,
                                        overlap_seconds=min(left['end'], right['end']) - right['start']))
    old = read(ROOT / 'reports/yamnet_extended/original_results.json')
    plan = read(ROOT / 'reports/live-thresholds/plan.json')
    truth = np.load(ROOT / 'reports/live-thresholds/test-truth.npy')[:, plan['calibrated_indices']].astype(bool)
    label_index = {c.mid: c.index for c in load_labels(ROOT / 'models/yamnet_class_map.csv')}
    ix = [label_index[plan['classes'][j]['mid']] for j in plan['calibrated_indices']]
    arithmetic = {}
    for name, values in np.load(ROOT / 'reports/yamnet_extended/original_scores.npz').items():
        pred = values[:, ix] >= old['models'][name]['threshold']
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        f1 = 2 * tp / (2 * tp + fp + fn)
        arithmetic[name] = dict(tp=tp, fp=fp, fn=fn, micro_f1=f1,
                                matches=abs(f1 - old['models'][name]['micro']['f1']) < 1e-12 and
                                all(old['models'][name][k] == v for k, v in [('TP', tp), ('FP', fp), ('FN', fn)]))
    drone_counts = {}
    scores = np.load(PRIOR / 'fresh_scores.npz')
    metrics = read(PRIOR / 'metrics.json')
    for precision, threshold in [('fp32', .781), ('int8', .768)]:
        values = scores['baseline_' + precision]
        for name, split in [('public_validation', 'validation'), ('legacy_windows', 'test')]:
            selected = [i for i, w in enumerate(windows) if w['corpus'] == name and w['split'] == split]
            gold = np.asarray([windows[i]['label'] for i in selected], dtype=bool)
            pred = values[selected, 521] >= threshold
            counts = dict(tp=int((pred & gold).sum()), fp=int((pred & ~gold).sum()),
                          fn=int((~pred & gold).sum()), tn=int((~pred & ~gold).sum()))
            recorded = metrics['window']['baseline_' + precision][name + '_' + split]
            drone_counts[precision + '_' + name] = dict(counts, matches=all(recorded[k] == v for k, v in counts.items()))
    result = dict(
        evidence_scope='Local provenance and checksums only; publishers and labels not independently verified online or by listening.',
        public_checksums=public_checks, legacy_checksums=legacy_checks,
        decoded_duplicate_groups=[names for names in decoded.values() if len(names) > 1],
        known_shifted_overlaps=overlaps, overlapping_window_pairs=overlapping,
        public_splits=dict(Counter(r['split'] for r in public)),
        public_source_groups=len({r['group_id'] for r in public}),
        reviewed_data_eligible_for_independent_final_test=False,
        independent_final_test_available=False,
        annotation_review=[dict(recording_id=r['id'], source=r['source'], source_url=r['source_url'],
                                split=r['split'], source_verification=r['verification'],
                                original_independent_session=r['independent_session'],
                                review_status='Previously inspected development evidence; local expert temporal verification unconfirmed',
                                label_strength='Publisher/protocol label; source-only negatives are weak') for r in public],
        legacy_label_strength='Weak source-level labels; parent-session independence and temporal Drone labels unconfirmed',
        evaluation_units=dict(file_level='35 validation/test clips in prior audit; 17 test clips, 6 positive and 11 negative',
                              window_level=dict(Counter(w['corpus'] for w in windows)),
                              independent_events='Unknown; overlapping windows are dependent and must not be summed as independent events'),
        aggregate_metric_arithmetic=arithmetic, drone_window_counts=drone_counts,
        limitations=['No new exhaustive near-duplicate search; six known shifted pairs rechecked.',
                     'Cached metric arithmetic is not new independent inference or validation.',
                     'Original-class annotations cover 103 classes, not all 521; missing Drone labels are not negative evidence.'])
    assert all(r['matches'] for r in public_checks + legacy_checks)
    assert all(r['correlation_matches'] for r in overlaps)
    assert all(r['matches'] for r in arithmetic.values())
    assert all(r['matches'] for r in drone_counts.values())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print('Checksums, known overlaps and aggregate metric arithmetic verified.')
