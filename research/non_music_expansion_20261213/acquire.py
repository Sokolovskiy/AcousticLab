"""Acquire a collector-hash sample of reviewed RealDESED without model execution."""
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'research/independent_audio_dataset_expansion_20261213'
sys.path.insert(0, str(LEGACY))


class RangeReader(io.RawIOBase):
    """Bound range transfers and respect the publisher's rate limit."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        response = self.request('bytes=-65536')
        self.size = int(response.headers['Content-Range'].split('/')[-1])

    def request(self, bounds):
        import requests
        for attempt in range(8):
            time.sleep(.3)
            response = requests.get(self.url, headers={'Range': bounds}, timeout=120)
            if response.status_code in (429, 500, 502, 503, 504):
                delay = min(60, max(int(response.headers.get('Retry-After', 0)), 5 * 2 ** attempt))
                print('Publisher retry:', response.status_code, delay, 'seconds', flush=True)
                time.sleep(delay)
                continue
            response.raise_for_status()
            if response.status_code != 206:
                raise ValueError('Server must honor bounded range requests')
            return response
        raise RuntimeError('Publisher retry budget exhausted')

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b''
        start = self.pos
        response = self.request(f'bytes={start}-{end-1}')
        if len(response.content) != end - start or not response.headers['Content-Range'].startswith(f'bytes {start}-{end-1}/'):
            raise ValueError('Invalid publisher range response')
        self.pos = end
        return response.content


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def selected_creator(identifier):
    value = 'AcousticLab/non-music/v1/collector:' + identifier
    return int(hashlib.sha256(value.encode()).hexdigest(), 16) % 16 == 0


def select(metadata, raw, split):
    creators, reviewed = defaultdict(set), set()
    for row in raw:
        if row['annotator_is_creator'] == 'True':
            creators[row['filename']].add(row['annotator_id'])
        if row['review_status'] == 'accepted':
            reviewed.add(row['filename'])
    selected = []
    for row in metadata:
        identifiers = creators[row['filename']]
        if len(identifiers) != 1:
            continue
        creator = next(iter(identifiers))
        if selected_creator(creator) and (split != 'train' or row['filename'] in reviewed):
            selected.append(dict(metadata=row, creator=creator, source_split=split))
    return selected, sorted(set().union(*creators.values()))


def main():
    import requests
    sources = HERE / 'sources'
    sources.mkdir(exist_ok=True)
    record_path = sources / 'zenodo-record.json'
    if not record_path.exists():
        response = requests.get('https://zenodo.org/api/records/20056072', timeout=60)
        response.raise_for_status()
        record_path.write_bytes(response.content)
    record = json.loads(record_path.read_text(encoding='utf-8'))
    selected, creator_sets = [], {}
    for split in ('train', 'validation', 'test'):
        url = next(x['links']['self'] for x in record['files'] if x['key'] == split + '.zip')
        folder = sources / split
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(RangeReader(url)) as archive:
            for name in ('metadata.csv', 'annotations_raw.csv', 'annotations.csv'):
                target = folder / name
                if not target.exists():
                    target.write_bytes(archive.read(name))
            rows, creators = select(csv_rows(folder / 'metadata.csv'), csv_rows(folder / 'annotations_raw.csv'), split)
            creator_sets[split] = creators
            for row in rows:
                member = archive.getinfo('audio/' + row['metadata']['filename'])
                row.update(source_url=url, archive_member=member.filename, archive_crc32=member.CRC)
            selected.extend(rows)
    assert all(not set(creator_sets[a]) & set(creator_sets[b]) for a in creator_sets for b in creator_sets if a != b)
    audio = HERE / 'audio'
    audio.mkdir(exist_ok=True)

    def download(row, reader, member):
        path = audio / row['metadata']['filename']
        if not path.exists():
            import struct
            import zlib
            reader.seek(member.header_offset)
            header = reader.read(30)
            values = struct.unpack('<4s5H3I2H', header)
            assert values[0] == b'PK\x03\x04' and not values[2] & 1
            reader.seek(values[-2] + values[-1], 1)
            compressed = reader.read(member.compress_size)
            data = zlib.decompress(compressed, -15) if member.compress_type == zipfile.ZIP_DEFLATED else compressed
            assert len(data) == member.file_size
            with path.open('xb') as stream:
                stream.write(data)
        import zlib
        assert zlib.crc32(path.read_bytes()) == row['archive_crc32']
        return dict(row, path=path.relative_to(HERE).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)

    acquired = []
    for split in ('train', 'validation', 'test'):
        subset = sorted([row for row in selected if row['source_split'] == split], key=lambda x: x['metadata']['filename'])
        reader = RangeReader(subset[0]['source_url'])
        with zipfile.ZipFile(reader) as archive:
            members = {row['archive_member']: archive.getinfo(row['archive_member']) for row in subset}
        for row in subset:
            acquired.append(download(row, reader, members[row['archive_member']]))
            if len(acquired) % 10 == 0:
                print('Acquired', len(acquired), '/', len(selected), flush=True)
    acquired.sort(key=lambda x: x['metadata']['filename'])
    target = HERE / 'acquired.json'
    result = dict(records=acquired, publisher_creator_ids=creator_sets, archive_verification='ZIP member CRC32 plus local SHA256; full archive MD5 not checked')
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('Verified acquired recordings:', len(acquired), flush=True)


if __name__ == '__main__':
    main()
