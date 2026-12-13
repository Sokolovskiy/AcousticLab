"""Restore missing accepted audio only, checking locked SHA256 before writing."""
import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import requests

from acquire import RemoteZip, fetch
from build import HERE, BASE, read, sha


def main():
    restored, verified = 0, 0
    directory=HERE/'v2' if (HERE/'v2/dataset-manifest.json').exists() else HERE
    for row in read(directory/'dataset-manifest.json')['records']:
        path = directory / row['path']
        if path.exists():
            assert sha(path)==row['sha256'],path
            verified+=1
            continue
        if row['dataset']=='ESC-50':
            original = BASE / row['path']
            if original.exists():
                raw=original.read_bytes()
            else:
                response=requests.get(row['source_url'],timeout=90)
                response.raise_for_status();raw=response.content
        elif row['dataset']=='FMA':
            source=row['source_original_annotation']
            with zipfile.ZipFile(RemoteZip(row['source_url'])) as archive:
                raw=archive.read(source['archive_member'])
        else:
            source=row['source_original_annotation']
            name=source.get('archive_name') or ('test-clean.tar.gz' if row['dataset']=='LibriSpeech' else 'TUT-sound-events-2017-evaluation.audio.zip')
            archive_path=fetch(row['source_url'],HERE/'sources'/name)
            expected=next(item['sha256'] for item in read(directory/'excluded-artifacts.json') if item['path'].endswith('/sources/'+name))
            assert sha(archive_path)==expected
            if row['dataset']=='LibriSpeech':
                with tarfile.open(archive_path) as archive:
                    raw=archive.extractfile(source['archive_member']).read()
            else:
                with zipfile.ZipFile(archive_path) as archive:
                    raw=archive.read(source['archive_member'])
        assert hashlib.sha256(raw).hexdigest()==row['sha256'],row['record_id']
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:
            stream.write(raw)
        restored+=1
    print(dict(verified_existing=verified,restored=restored))


if __name__=='__main__':
    main()
