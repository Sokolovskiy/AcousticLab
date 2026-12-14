"""Prepare and open a blinded development-only queue for licensed FPV excerpts."""
import argparse
import shutil
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save,sha
from research.drone_source_expansion_20261214.prepare import read


def prepare_queue():
    directory=HERE/'review'
    if (directory/'queue-lock.json').exists():
        from research.drone_manual_review_20261213.review import verify
        verify(directory)
        return
    directory.mkdir(exist_ok=True)
    (directory/'audio').mkdir(exist_ok=True)
    canonical=ROOT/'research/yamnet_extended/models/yamnet_extended_class_map.csv'
    mapping=read(ROOT/'research/drone_manual_review_20261213/class-mapping.json')
    assert len(mapping['classes'])==522 and mapping['canonical_sha256']==sha(canonical)
    rows=[]
    for item in read(HERE/'fpv-acquisition.json'):
        source=ROOT/item['path']
        if sha(source)!=item['sha256'] or item['license']!='CC0-1.0':
            raise ValueError('Changed audio or unverified license')
        destination=directory/'audio'/source.name
        if not destination.exists():
            shutil.copy2(source,destination)
        if sha(destination)!=item['sha256']:
            raise ValueError('Review copy changed')
        rows.append(dict(record_id=item['id'],split='development',source_split='development',
            kind='fpv',path=destination.relative_to(directory).as_posix(),source_path=item['path'],
            sha256=item['sha256'],source_category='Ліцензований FPV: перевірка чутних інтервалів',
            family=None,source_group=item['group_id'],license=item['license'],source_url=item['source_url'],
            quarantined=False,physical_onset_known=False,
            acoustics=dict(duration_seconds=item['duration'],sample_rate=item['sample_rate'],channels=item['channels']),
            original_annotation=dict(clip_states=['Unknown']*522,events=[],
                provenance='Source describes flight; audible intervals pending human review')))
    save(directory/'class-mapping.json',mapping)
    for split in ('development','validation'):
        save(directory/(split+'-manifest.json'),dict(records=rows if split=='development' else [],
            class_map_sha256=mapping['canonical_sha256'],note='Blinded development review; no test records'))
    names=('class-mapping.json','development-manifest.json','validation-manifest.json')
    save(directory/'queue-lock.json',dict(protocol='electric-multicopter-human-review-v1',
        parents={p.relative_to(ROOT).as_posix():sha(p) for p in (HERE/'fpv-acquisition.json',canonical)},
        files={name:sha(directory/name) for name in names},records=len(rows),negatives=0,fpv=len(rows)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    prepare_queue()
    if args.prepare:
        return
    from research.drone_manual_review_20261213.review import ReviewWindow,QtWidgets
    app=QtWidgets.QApplication(sys.argv[:1])
    window=ReviewWindow(directory=HERE/'review')
    window.setWindowTitle('AcousticLab — ліцензований FPV — ручна перевірка')
    for label in window.findChildren(QtWidgets.QLabel):
        if label.text().startswith('Drone: Positive'):
            label.setText('Ліцензії цих чотирьох записів підтверджені. Позначте лише чутні інтервали Drone; невпевнені ділянки залишайте Unknown. Це development, не закритий test.')
    window.show()
    sys.exit(app.exec())


if __name__=='__main__':
    main()
