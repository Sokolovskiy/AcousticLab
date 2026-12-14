"""Warm development-only features while independent acquisition is in progress."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.run import BASE, ResearchInterpreter, feature_data
from research.drone_multicopter_v2_20261214.prepare import read
from research.drone_only_v3.train import build_reference

if __name__ == '__main__':
    metadata = read(BASE/'model_metadata.json')['exports']['fp32']
    baseline = ResearchInterpreter(BASE/metadata['filename'], metadata['sha256'])
    _, extractor = build_reference()
    records = read(ROOT/'research/drone_multicopter_20261213/manifest.json')
    for row in records:
        if row['split'] == 'test':
            row['split'] = 'train'
    feature_data(records, {'train', 'validation'}, extractor, baseline, HERE/'runs/pilot-01')
