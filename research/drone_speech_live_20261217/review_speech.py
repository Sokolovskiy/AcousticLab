"""Build and open a blinded review queue for the 36 development speech sources."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_manual_review_20261213.review import (PROTOCOL, QtWidgets, ReviewWindow, sha, verify, write)

QUEUE = ROOT / 'research/drone_fp32_readiness_20261216/runs/audit-02/negative-review-queue.csv'
MAPPING = ROOT / 'research/drone_manual_review_20261213/class-mapping.json'
CANONICAL = ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv'
DEFAULT = ROOT / 'output/drone-speech-review-20261217'


def prepare(directory):
    if (directory / 'queue-lock.json').exists():
        verify(directory)
        return
    with QUEUE.open(encoding='utf-8', newline='') as handle:
        selected = [r for r in csv.DictReader(handle) if r['source_hint'] in ('speech', 'natural conversation')]
    if len(selected) != 36 or any(r['state'] != 'Unknown' or r['admitted'] != 'False' for r in selected):
        raise ValueError('Unexpected speech review candidates')
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'audio').mkdir()
    records = []
    for index, item in enumerate(selected):
        source = ROOT / item['path']
        if sha(source) != item['sha256']:
            raise ValueError('Changed review audio')
        target = directory / 'audio' / f'{index:02d}-{source.name}'
        shutil.copy2(source, target)
        info = sf.info(target)
        records.append(dict(record_id=item['id'], split='development', source_split='development',
                            kind='negative', path=target.relative_to(directory).as_posix(), source_path=item['path'],
                            sha256=item['sha256'], source_category='Мовлення: перевірка присутності Drone',
                            family='speech', source_group=item['group'], source_session=item['session'],
                            source_parent=item['parent'], license=item['license'], source_url=item['source_url'],
                            quarantined=False, physical_onset_known=False,
                            acoustics=dict(duration_seconds=info.duration, sample_rate=info.samplerate, channels=info.channels),
                            original_annotation=dict(clip_states=['Unknown'] * 522, events=[],
                                                     provenance='Unreviewed development speech candidate')))
    shutil.copy2(MAPPING, directory / 'class-mapping.json')
    for split in ('development', 'validation'):
        write(directory / f'{split}-manifest.json', dict(class_map_sha256=sha(CANONICAL),
              records=records if split == 'development' else []))
    write(directory / 'queue-lock.json', dict(protocol=PROTOCOL, records=len(records), negatives=len(records), fpv=0,
          parents={p.relative_to(ROOT).as_posix(): sha(p) for p in (QUEUE, MAPPING, CANONICAL)},
          files={name: sha(directory / name) for name in ('development-manifest.json', 'validation-manifest.json', 'class-mapping.json')}))
    verify(directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=DEFAULT)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    prepare(args.directory)
    if args.prepare:
        return
    app = QtWidgets.QApplication(sys.argv[:1])
    window = ReviewWindow(directory=args.directory)
    window.setWindowTitle('AcousticLab — мовлення — ручна перевірка Drone')
    for label in window.findChildren(QtWidgets.QLabel):
        if label.text().startswith('Drone: Positive'):
            label.setText('Позначте часові межі Drone / No drone / Unknown. Якщо чутні Drone і мовлення одночасно, запишіть межі у коментарі.')
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
