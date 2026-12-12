"""Fetch verified official FSD50K eval archives and read the split ZIP without extraction."""
import io
import json
import hashlib
import time
import urllib.request
import zipfile
import struct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "models/validation/fsd50k"
RECORD = "https://zenodo.org/api/records/4060432"


def digest(path, algorithm="md5"):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()


def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    meta=DATA/'zenodo-record.json'
    if not meta.exists():
        with urllib.request.urlopen(RECORD,timeout=60) as r:meta.write_bytes(r.read())
    record=json.loads(meta.read_text())
    files={f['key']:f for f in record['files']}
    def fetch(name):
        entry=files[name];path=DATA/name
        expected=entry['checksum'].split(':')[1]
        if path.exists() and path.stat().st_size==entry['size'] and digest(path)==expected:
            print(f'Verified cached {name}',flush=True);return
        part=path.with_suffix(path.suffix+'.part')
        for attempt in range(4):
            try:
                start=part.stat().st_size if part.exists() else 0
                request=urllib.request.Request(entry['links']['self'],headers={'User-Agent':'AcousticLab-research/1.0',**({'Range':f'bytes={start}-'} if start else {})})
                with urllib.request.urlopen(request,timeout=60) as r:
                    append=start>0 and r.status==206
                    if not append:start=0
                    total=start;last=time.monotonic()
                    with part.open('ab' if append else 'wb') as f:
                        while chunk:=r.read(4*1024*1024):
                            f.write(chunk);total+=len(chunk)
                            if time.monotonic()-last>20:
                                print(f'{name}: {total/1e9:.2f}/{entry["size"]/1e9:.2f} GB',flush=True);last=time.monotonic()
                if part.stat().st_size!=entry['size'] or digest(part)!=expected:
                    raise ValueError(f'Archive checksum mismatch: {name}')
                part.replace(path);print(f'Verified download {name}',flush=True);return
            except Exception as e:
                print(f'{name} attempt {attempt+1}: {e}',flush=True)
                if attempt==3:raise
    for name in ['FSD50K.ground_truth.zip','FSD50K.metadata.zip','FSD50K.doc.zip']:fetch(name)
    for name in ['ground_truth','metadata','doc']:
        with zipfile.ZipFile(DATA/f'FSD50K.{name}.zip') as z:
            for member in z.infolist():
                target=(DATA/member.filename).resolve()
                if DATA.resolve() not in target.parents:raise ValueError('Unsafe archive path')
                if not member.is_dir():
                    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(member))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,['FSD50K.eval_audio.z01','FSD50K.eval_audio.zip']))


class JoinedVolumes(io.RawIOBase):
    def __init__(self, paths):
        self.files=[Path(p).open('rb') for p in paths]
        self.sizes=[Path(p).stat().st_size for p in paths]
        self.position=0
        self.patches={}
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else sum(self.sizes)+offset
        if self.position<0:raise ValueError('Negative seek')
        return self.position
    def read(self,n=-1):
        start=self.position
        n=sum(self.sizes)-self.position if n<0 else n
        output=[];offset=self.position
        for f,size in zip(self.files,self.sizes):
            if offset>=size:offset-=size;continue
            f.seek(offset);chunk=f.read(min(n,size-offset));output.append(chunk)
            self.position+=len(chunk);n-=len(chunk);offset=0
            if n<=0:break
        result=bytearray(b''.join(output))
        for position,patch in self.patches.items():
            left=max(start,position);right=min(self.position,position+len(patch))
            if left<right:result[left-start:right-start]=patch[left-position:right-position]
        return bytes(result)
    def close(self):
        for f in self.files:f.close()
        super().close()


def open_eval():
    stream=JoinedVolumes([DATA/'FSD50K.eval_audio.z01',DATA/'FSD50K.eval_audio.zip'])
    # CPython rejects multi-volume ZIP64 solely at its locator, although the
    # concatenated stream contains all bytes. Present a single-volume locator
    # in memory; preserve per-entry disk numbers for the offset fix below.
    # The official archive has no ZIP comment and a standard 56-byte ZIP64 EOCD.
    stream.seek(-42,2)
    locator=stream.read(20)
    if locator[:4]==b'PK\x06\x07':
        _,disk,offset,disks=struct.unpack('<4sLQL',locator)
        if disk!=1 or disks!=2:raise ValueError('Unexpected ZIP64 volume layout')
        position=sum(stream.sizes)-42
        stream.patches={position+4:struct.pack('<L',0),position+16:struct.pack('<L',1)}
    archive=zipfile.ZipFile(stream)
    for info in archive.infolist():
        if info.volume==0:info.header_offset-=stream.sizes[0]
        elif info.volume!=1:raise ValueError('Unexpected split archive volume')
    end=archive.start_dir
    for info in sorted(archive.infolist(),key=lambda i:i.header_offset,reverse=True):
        info._end_offset=end;end=info.header_offset
    return archive,stream


if __name__=='__main__':prepare()
