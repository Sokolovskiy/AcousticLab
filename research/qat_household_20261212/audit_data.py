"""Inventory existing annotations without modifying any source dataset."""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    validation = ROOT / 'models/validation'
    esc = {}
    for path in validation.glob('*/subset-manifest.json'):
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        rows = data['recordings']
        esc[path.parent.name] = dict(clips=len(rows), sources=len({r['src_file'] for r in rows}),
                                   folds=dict(Counter(r['fold'] for r in rows)),
                                   categories=len({r['category'] for r in rows}),
                                   label_kind='Single positive clip category; other labels unknown')
    fsd = validation / 'fsd50k'
    dev = list(csv.DictReader((fsd / 'FSD50K.ground_truth/dev.csv').open(encoding='utf-8')))
    available = {p.stem for p in (fsd / 'val_audio').glob('*.wav')}
    local = [r for r in dev if r['fname'] in available]
    audioset = validation / 'audioset-strong-live'
    inventory = dict(esc50=esc,
                     fsd50k=dict(local_wav=len(available), annotated_local=len(local),
                                 official_splits=dict(Counter(r['split'] for r in local)),
                                 mids=len({m for r in local for m in r['mids'].split(',')}),
                                 label_kind='AudioSet MID clip positives; official val annotations may be incomplete',
                                 suitability='Useful exact ontology mapping and guard coverage; all local decoded dev audio is official validation, not an untouched training set. Full eval audio archives are held-out evaluation, not training.'),
                     audioset_strong=dict(local_audio={name: len(list((audioset / name).glob('*.flac'))) for name in ('validation', 'test')},
                                          label_kind='Temporal AudioSet annotations keyed by YouTube source',
                                          suitability='Original YAMNet AudioSet pretraining overlap cannot be ruled out. Existing evaluation/calibration subsets are not silently repurposed for this pilot.'),
                     extended_drone=dict(suitability='Drone/background labels do not provide trustworthy supervision for general 521-category household classification; excluded.'),
                     decision='Small ESC-50 pilot is feasible, but existing evidence cannot establish general improvement or absence of forgetting across all 521 categories.')
    (HERE / 'data-inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
