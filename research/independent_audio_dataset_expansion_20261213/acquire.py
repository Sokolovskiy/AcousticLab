"""Acquire original publisher bytes; range ZIP reads verify member CRCs."""
import csv
import hashlib
import io
import json
import shutil
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
SOURCES = HERE / 'sources'
AUDIO = HERE / 'audio'


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        response = requests.get(url, headers={'Range': 'bytes=-65536'}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise ValueError('Server must support bounded range reads')
        self.size = int(response.headers['Content-Range'].split('/')[-1])
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b''
        response = requests.get(self.url, headers={'Range': f'bytes={self.pos}-{end-1}'}, timeout=120)
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != end - self.pos:
            raise ValueError('Invalid range response')
        self.pos = end
        return response.content


def fetch(url, path):
    path = Path(path)
    if not path.exists():
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        with path.open('xb') as stream:
            stream.write(response.content)
    return path


def main():
    SOURCES.mkdir(exist_ok=True)
    AUDIO.mkdir(exist_ok=True)
    metadata_url = 'https://os.unil.cloud.switch.ch/fma/fma_metadata.zip'
    with zipfile.ZipFile(RemoteZip(metadata_url)) as archive:
        for name in ('tracks.csv', 'genres.csv', 'README.txt'):
            member = 'fma_metadata/' + name
            if member in archive.namelist() and not (SOURCES / name).exists():
                (SOURCES / name).write_bytes(archive.read(member))
    with (SOURCES / 'tracks.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        top, sub, _ = next(reader), next(reader), next(reader)
        columns = list(zip(top, sub))
        rows = [dict(zip(columns, row)) for row in reader]
    small = [row for row in rows if row[('set', 'subset')] == 'small' and row[('track', 'license')].startswith('Attribution')]
    selected, artists = [], set()
    for genre in sorted({row[('track', 'genre_top')] for row in small}):
        count = 0
        for row in sorted(small, key=lambda row: hashlib.sha256(row[('', '')].encode()).hexdigest()):
            if row[('track', 'genre_top')] != genre or row[('artist', 'id')] in artists:
                continue
            selected.append(row)
            artists.add(row[('artist', 'id')])
            count += 1
            if count == 45:
                break
    audio_url = 'https://os.unil.cloud.switch.ch/fma/fma_small.zip'
    with zipfile.ZipFile(RemoteZip(audio_url)) as archive:
        members = {name: archive.getinfo(name) for name in archive.namelist() if name.endswith('.mp3')}
    def music(row):
        identifier = int(row[('', '')])
        name = f'fma_small/{identifier//1000:03d}/{identifier:06d}.mp3'
        path = AUDIO / f'fma-{identifier:06d}.mp3'
        if not path.exists():
            with zipfile.ZipFile(RemoteZip(audio_url)) as archive:
                path.write_bytes(archive.read(members[name]))
        raw = path.read_bytes()
        import zlib
        assert zlib.crc32(raw) == members[name].CRC
        return dict(dataset='FMA', identifier=str(identifier), path=path.name, archive_member=name,
                    source_url=audio_url, archive_crc32=members[name].CRC,
                    metadata={f'{a}.{b}': value for (a, b), value in row.items()})
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(music, selected))
    print('FMA acquired', len(records), flush=True)
    url = 'https://www.openslr.org/resources/12/test-clean.tar.gz'
    path = fetch(url, SOURCES / 'test-clean.tar.gz')
    chapters = set()
    with tarfile.open(path) as archive:
        for member in archive:
            if member.name.endswith(('LICENSE.TXT', 'SPEAKERS.TXT', 'CHAPTERS.TXT', 'BOOKS.TXT', 'README.TXT', '.trans.txt')):
                target = SOURCES / 'librispeech' / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(archive.extractfile(member).read())
            if not member.name.endswith('.flac'):
                continue
            identifier = Path(member.name).stem
            speaker, chapter, _ = identifier.split('-')
            if chapter in chapters:
                continue
            chapters.add(chapter)
            target = AUDIO / ('libri-' + identifier + '.flac')
            if not target.exists():
                target.write_bytes(archive.extractfile(member).read())
            records.append(dict(dataset='LibriSpeech', identifier=identifier, parent=chapter, speaker=speaker,
                                path=target.name, source_url=url, archive_member=member.name))
    print('LibriSpeech chapters acquired', len(chapters), flush=True)
    record = json.loads((SOURCES / 'tut-zenodo.json').read_text())
    for item in record['files']:
        path = fetch(item['links']['self'], SOURCES / item['key'])
        assert hashlib.md5(path.read_bytes()).hexdigest() == item['checksum'].split(':')[-1]
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith('/'):
                    continue
                target = SOURCES / 'tut' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(archive.read(name))
                if name.endswith('.wav'):
                    records.append(dict(dataset='TUT-SED2017', identifier=Path(name).stem,
                                        path='../sources/tut/' + name, source_url=item['links']['self'], archive_member=name))
    (HERE / 'acquired.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Acquired total', len(records), flush=True)


if __name__ == '__main__':
    raise SystemExit('Historical v1 acquisition retained for reproducibility. New specialized music acquisition is disabled by the updated AGENTS.md. Use restore.py for accepted existing bytes and acquire_household.py for nonmusical additions.')
