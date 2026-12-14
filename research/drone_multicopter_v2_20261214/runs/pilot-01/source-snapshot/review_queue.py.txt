"""Launch the existing blinded review GUI with a separate immutable v2 queue."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, save
from research.drone_manual_review_20261213.review import ReviewWindow, QtWidgets, verify


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare():
    directory = HERE / 'review'
    if (directory / 'queue-lock.json').exists():
        verify(directory)
        return directory
    directory.mkdir(exist_ok=True)
    mapping = read(ROOT / 'research/drone_manual_review_20261213/class-mapping.json')
    source_metadata = ROOT / 'models/validation/fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json'
    metadata = read(source_metadata)
    entries = []
    for identifier in ('423606', '241756', '332850'):
        item = metadata[identifier]
        entries.append(dict(record_id='fsd50k-dev:' + identifier,
            source_path=f'models/validation/fsd50k/val_audio/{identifier}.wav',
            source_group='freesound-uploader:' + item['uploader'],
            source_url=f'https://freesound.org/s/{identifier}/', license=item['license'],
            attribution=item, family='diesel', kind='negative', quarantined=False,
            source_category='Дизель: перевірити чутність та відсутність мультикоптера'))
    video = HERE / 'private/QO91wfmHPMo.mp4'
    audio_path = HERE / 'private/QO91wfmHPMo.wav'
    if not audio_path.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-vn',
                        '-c:a', 'pcm_f32le', str(audio_path)], check=True)
    entries.append(dict(record_id='youtube:QO91wfmHPMo', source_path=audio_path.relative_to(ROOT).as_posix(),
        source_group='youtube:QO91wfmHPMo', source_url='https://www.youtube.com/watch?v=QO91wfmHPMo',
        license='Unresolved rights; auxiliary development only', family=None, kind='fpv', quarantined=True,
        source_category='DJI: розмітити чутність Drone; окремо занотувати мовлення й неоднозначні ділянки'))
    records = []
    for index, entry in enumerate(entries):
        source = ROOT / entry['source_path']
        path = directory / 'audio' / f'{index:02d}-{source.name}'
        path.parent.mkdir(exist_ok=True)
        shutil.copy2(source, path)
        info = sf.info(path)
        records.append(dict(**entry, split='development', source_split='previous_development',
            path=path.relative_to(directory).as_posix(), sha256=digest(source), physical_onset_known=False,
            acoustics=dict(duration_seconds=info.duration, sample_rate=info.samplerate, channels=info.channels),
            original_annotation=dict(clip_states=['Unknown']*522, events=[],
                provenance='No Drone decision yet; source tags are hints only')))
    save(directory / 'class-mapping.json', mapping)
    for split in ('development', 'validation'):
        save(directory / f'{split}-manifest.json', dict(class_map_sha256=mapping['canonical_sha256'],
            records=records if split == 'development' else []))
    save(directory / 'queue-lock.json', dict(protocol='electric-multicopter-human-review-v1',
        parents={source_metadata.relative_to(ROOT).as_posix():digest(source_metadata)},
        files={name:digest(directory/name) for name in ('class-mapping.json','development-manifest.json','validation-manifest.json')},
        records=len(records), predictions_present=False))
    verify(directory)
    return directory


if __name__ == '__main__':
    directory = prepare()
    if '--prepare' not in sys.argv:
        app = QtWidgets.QApplication(sys.argv[:1])
        window = ReviewWindow(directory=directory)
        window.setWindowTitle('AcousticLab — Drone v2: дизель і повний DJI — ручна перевірка')
        window.show()
        sys.exit(app.exec())
