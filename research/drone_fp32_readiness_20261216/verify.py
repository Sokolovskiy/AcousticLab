"""Verify frozen evidence and compare the audit with saved training weights."""
import argparse
from collections import defaultdict
import csv
import json

import numpy as np

from audit import LAB, OLD, ROOT, digest, read


def verify(run):
    for path, checksum in read(run / 'input-lock.json').items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f'Input hash mismatch: {path}')
    with (run / 'negative-review-queue.csv').open(encoding='utf-8', newline='') as stream:
        queue = list(csv.DictReader(stream))
    for item in queue:
        if item['state'] != 'Unknown' or item['admitted'] != 'False':
            raise ValueError('Review queue cannot admit labels')
        if digest(ROOT / item['path']) != item['sha256']:
            raise ValueError(f'Review audio mismatch: {item["id"]}')
    parent = OLD / 'runs/run-02'
    rows = [w for w in read(parent / 'windows.json') if w['split'] == 'train']
    weights_path = parent / 'training-weights.npy'
    weights = np.load(weights_path, allow_pickle=False)
    if weights.shape != (len(rows),) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Invalid historical training weights')
    expected = read(run / 'audit.json')['weight_audit']
    errors = {}
    for key, field in (('group_sums', 'group_id'), ('recording_sums', 'recording_id')):
        totals = defaultdict(float)
        for row, value in zip(rows, weights):
            totals[row[field]] += float(value)
        if totals.keys() != expected[key].keys():
            raise ValueError(f'Weight keys changed: {key}')
        errors[key] = max(abs(value - expected[key][name]) for name, value in totals.items())
        if errors[key] > 1e-9:
            raise ValueError(f'Weight sums changed: {key}')
    models = ROOT / 'research/yamnet_extended/models'
    metadata = read(models / 'model_metadata.json')
    fp32 = metadata['exports']['fp32']
    baseline_hash = digest(models / fp32['filename'])
    class_map = models / 'yamnet_extended_class_map.csv'
    class_map_hash = digest(class_map)
    if baseline_hash != fp32['sha256'] or class_map_hash != metadata['class_map_sha256']:
        raise ValueError('Baseline identity changed')
    with class_map.open(encoding='utf-8', newline='') as stream:
        classes = list(csv.reader(stream))[1:]
    if [int(row[0]) for row in classes] != list(range(522)) or classes[-1][1:] != ['custom:drone', 'Drone']:
        raise ValueError('Unexpected class map contract')
    return dict(status='passed', verified_review_queue_records=len(queue),
                weights_sha256=digest(weights_path), weight_sum_max_errors=errors,
                baseline_fp32_sha256=baseline_hash, class_map_sha256=class_map_hash, classes=len(classes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    print(json.dumps(verify(LAB / 'runs' / args.run), indent=2))
