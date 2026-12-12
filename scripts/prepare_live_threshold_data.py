"""Fetch pinned AudioSet Strong shards and the original temporal annotations."""
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'models/validation/audioset-strong-live'
REVISION='e73e1318430f2ce3fce12cfd26229b0be203642e'
REPO='enyoukai/AudioSet-Strong'
ASSETS={
 'train-00000-of-00216.parquet':('https://huggingface.co/datasets/'+REPO+'/resolve/'+REVISION+'/data/train-00000-of-00216.parquet','2a94730e41a90895ff9b545adb3e28db0c5ff184e6516d8a69ace4227a7ad85e'),
 'test-00000-of-00039.parquet':('https://huggingface.co/datasets/'+REPO+'/resolve/'+REVISION+'/data/test-00000-of-00039.parquet','c0a43dd982f790ff54e29e5a7ed27c9a979ce9c433afe6732798041e68da880b'),
 'audioset_train_strong.tsv':('https://storage.googleapis.com/us_audioset/youtube_corpus/strong/audioset_train_strong.tsv',None),
 'audioset_eval_strong.tsv':('https://storage.googleapis.com/us_audioset/youtube_corpus/strong/audioset_eval_strong.tsv',None),
 'ontology.json':('https://raw.githubusercontent.com/audioset/ontology/master/ontology.json',None),
}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    def fetch(item):
        name,(url,expected)=item
        path=DATA/name
        if path.exists() and (expected is None or sha256(path)==expected):
            return dict(file=name,url=url,sha256=sha256(path),bytes=path.stat().st_size)
        partial=path.with_suffix(path.suffix+'.part')
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url,timeout=90) as r,partial.open('wb') as f:
                    total=0;last=time.monotonic()
                    while chunk:=r.read(4*1024*1024):
                        f.write(chunk);total+=len(chunk)
                        if time.monotonic()-last>20:
                            print(f'{name}: {total/1e6:.0f} MB',flush=True);last=time.monotonic()
                checksum=sha256(partial)
                if expected and checksum!=expected:raise ValueError(f'Checksum mismatch: {name}')
                partial.replace(path)
                print(f'Verified {name}',flush=True)
                return dict(file=name,url=url,sha256=checksum,bytes=path.stat().st_size)
            except Exception as e:
                print(f'Retry {name}: {e}',flush=True)
                if attempt==3:raise
                time.sleep(2)
    with ThreadPoolExecutor(max_workers=3) as pool:assets=list(pool.map(fetch,ASSETS.items()))
    (DATA/'source-manifest.json').write_text(json.dumps(dict(repo=REPO,revision=REVISION,assets=assets),indent=2),encoding='utf-8')
    print('Live calibration sources ready',flush=True)


if __name__=='__main__':main()
