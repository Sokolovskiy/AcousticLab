"""Acquire metadata-selected physical recordings with bounded HTTP ranges."""
import io
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import requests
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, save
from research.drone_multicopter_v2_20261214.download import RemoteFile, download


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    if (HERE / 'acquisition.json').exists():
        raise FileExistsError('Completed acquisition cannot be overwritten')
    result = []
    record = read(HERE / 'sources/15190811-record.json')
    doc = next(f for f in record['files'] if f['key'].endswith('.docx'))
    path = download('https://zenodo.org/records/15190811/files/dataset_files_information.docx?download=1',
                    HERE / 'private/source-description.docx')
    document = ElementTree.fromstring(zipfile.ZipFile(path).read('word/document.xml'))
    text = '\n'.join(''.join(p.itertext()) for p in document.findall('.//{*}p'))
    (HERE / 'sources/15190811-description.txt').write_text(text, encoding='utf-8')
    print(text[:12000], flush=True)
    for identifier, keys in [('15190811', ['X4_D1_MATRICE300.zip', 'X4_D2_MAVIC3.zip', 'X4_D3_MavicAir2S.zip']),
                             ('17525810', ['MicArrayData30s.zip'])]:
        metadata = read(HERE / f'sources/{identifier}-record.json')
        for key in keys:
            entry = next(f for f in metadata['files'] if f['key'] == key)
            try:
                url = f'https://zenodo.org/records/{identifier}/files/{key}?download=1'
                archive = zipfile.ZipFile(RemoteFile(url, entry['size']))
                index = [dict(name=i.filename, bytes=i.file_size, compressed_bytes=i.compress_size)
                         for i in archive.infolist()]
                save(HERE / f'sources/{key}.index.json', index)
                print(key, [i for i in index if i['name'].lower().endswith(('.wav', '.txt', '.csv'))][:15], flush=True)
                # Fixed before inference: lexicographically first three bounded physical WAVs per archive.
                selected = sorted([i for i in archive.infolist() if i.filename.lower().endswith('.wav')
                                   and i.compress_size < 30*1024*1024], key=lambda i: i.filename)[:3]
                save(HERE / f'sources/{key}.selection.json', [i.filename for i in selected])
                for number, item in enumerate(selected):
                    raw = archive.read(item)
                    path = HERE / 'data' / identifier / f'{key[:-4]}-{number}.wav'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with sf.SoundFile(io.BytesIO(raw)) as stream:
                        rate, channels = stream.samplerate, stream.channels
                        pcm = stream.read(min(stream.frames, 30*rate), dtype='float32', always_2d=True)[:, :1]
                    sf.write(path, pcm, rate, subtype='FLOAT')
                    result.append(dict(source=identifier, archive=key, member=item.filename,
                        member_sha256=__import__('hashlib').sha256(raw).hexdigest(),
                        path=path.relative_to(ROOT).as_posix(), sha256=digest(path),
                        seconds=len(pcm)/rate, rate=rate, original_channels=channels,
                        channel=0, source_start=0, source_end=len(pcm)/rate))
                    print('Acquired', result[-1], flush=True)
            except (ValueError, RuntimeError, requests.RequestException, zipfile.BadZipFile) as error:
                result.append(dict(source=identifier, archive=key, error=str(error)))
    save(HERE / 'acquisition.json', result)


if __name__ == '__main__':
    main()
