"""Preserve publisher bytes in a JSON envelope without normalizing original text."""
import base64
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCES=HERE/'sources'
PACK=SOURCES/'text-artifacts.json'


def restore():
    if not PACK.exists():
        return
    for name,item in json.loads(PACK.read_text(encoding='utf-8')).items():
        raw=base64.b64decode(item['base64'],validate=True)
        assert hashlib.sha256(raw).hexdigest()==item['sha256']
        path=SOURCES/name
        assert path.resolve().is_relative_to(SOURCES.resolve())
        if path.exists():
            assert path.read_bytes()==raw,path
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:
                stream.write(raw)


def pack():
    rows={}
    for path in sorted(SOURCES.rglob('*')):
        if not path.is_file() or path==PACK or path.suffix in ('.wav','.mp3','.flac','.zip','.gz') or path.name=='tracks.csv':
            continue
        raw=path.read_bytes()
        rows[path.relative_to(SOURCES).as_posix()]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),base64=base64.b64encode(raw).decode())
    with PACK.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(rows,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print('Packed original source documents',len(rows))


if __name__=='__main__':
    pack() if '--pack' in sys.argv else restore()
