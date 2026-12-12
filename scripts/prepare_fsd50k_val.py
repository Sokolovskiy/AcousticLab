"""Download official val clips from a pinned mirror, verified against official ZIP CRCs."""
import csv
import json
import hashlib
import struct
import time
import urllib.request
import urllib.error
import zipfile
import zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'models/validation/fsd50k'
OUT = ROOT/'reports/fsd50k-thresholds'
REVISION = 'ccf1acaff12f3f4a4c10052dddafbb6d22152c9b'
MIRROR = 'https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/' + REVISION


def sha(data):
    return hashlib.sha256(data).hexdigest()


def official_directory():
    target = DATA/'dev-central-directory.bin'
    record = json.loads((DATA/'zenodo-record.json').read_text())
    entry = next(e for e in record['files'] if e['key']=='FSD50K.dev_audio.zip')
    def read_range(start, end):
        url = entry['links']['self'] + f'?acousticlab-range={start}-{end}'
        request = urllib.request.Request(url, headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(request, timeout=90) as r:
            if r.status!=206 or r.headers.get('Content-Range')!=f"bytes {start}-{end}/{entry['size']}":
                raise ValueError('Official server did not honor byte range')
            data = r.read()
        assert len(data)==end-start+1
        return data
    tail = read_range(entry['size']-128, entry['size']-1)
    at = tail.index(b'PK\x06\x06')
    end64 = struct.unpack('<4sQHHLLQQQQ', tail[at:at+56])
    size, offset = end64[-2:]
    assert end64[4:6]==(5,5)
    if not target.exists():
        target.write_bytes(read_range(offset,offset+size-1))
    data = target.read_bytes()
    assert len(data)==size
    entries = {}
    at = 0
    while at<len(data):
        fields = struct.unpack(zipfile.structCentralDir, data[at:at+46])
        assert fields[0]==b'PK\x01\x02'
        name_len,extra_len,comment_len = fields[12:15]
        name = data[at+46:at+46+name_len].decode('utf-8')
        entries[name] = dict(crc32=fields[9],size=fields[11])
        at += 46+name_len+extra_len+comment_len
    assert len(entries)==40967
    return entries, dict(url=entry['links']['self'],central_directory_sha256=sha(data),
                         official_archive_md5=entry['checksum'],range_start=offset,range_bytes=size,
                         note='Only central-directory ranges fetched; full dev archive MD5 not checked. '
                              'Each downloaded original WAV checked against official per-file size and CRC32.')


def main():
    OUT.mkdir(exist_ok=True)
    audio_dir=DATA/'val_audio'
    audio_dir.mkdir(exist_ok=True)
    with (DATA/'FSD50K.ground_truth/dev.csv').open(newline='',encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='val']
    assert len(rows)==4170
    directory, provenance=official_directory()
    print('Official dev ZIP directory verified; 4170 val clips selected',flush=True)
    def fetch(row):
        name=row['fname']+'.wav'
        expected=directory['FSD50K.dev_audio/'+name]
        path=audio_dir/name
        def valid(data):
            return len(data)==expected['size'] and zlib.crc32(data)==expected['crc32']
        if path.exists():
            data=path.read_bytes()
            if valid(data):return dict(fname=row['fname'],sha256=sha(data),**expected)
        for attempt in range(8):
            try:
                url=MIRROR+'/clips/dev/'+name
                with urllib.request.urlopen(url,timeout=90) as r:data=r.read()
                if not valid(data):raise ValueError(f'Official WAV CRC/size mismatch: {name}')
                part=path.with_suffix('.part')
                part.write_bytes(data)
                part.replace(path)
                return dict(fname=row['fname'],sha256=sha(data),**expected)
            except (OSError,ValueError) as error:
                if attempt==7:raise
                print(f'Retry {name} ({attempt+1}): {error}',flush=True)
                time.sleep(min(30,2**attempt))
    records=[]
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(fetch,r) for r in rows]
        for future in as_completed(jobs):
            records.append(future.result())
            if len(records)%100==0 or len(records)==len(rows):
                print(f'Downloaded/verified {len(records)}/4170 clips; {(time.monotonic()-started)/60:.1f} min',flush=True)
    by_name={r['fname']:r for r in records}
    manifest=dict(mirror_revision=REVISION,mirror=MIRROR,official_directory=provenance,
                  ground_truth_sha256=sha((DATA/'FSD50K.ground_truth/dev.csv').read_bytes()),
                  records=[by_name[r['fname']] for r in rows])
    (OUT/'validation-data.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('All validation audio verified and manifest saved',flush=True)


if __name__=='__main__':
    main()
