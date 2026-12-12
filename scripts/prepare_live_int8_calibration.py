"""Prepare source-disjoint real mel patches for INT8 conversion, never val/test."""
import os,sys,json,urllib.request,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
from src.audio import AudioBlock,WindowBuffer
from src.dsp import resample
from src.models.yamnet import patches
from src.models.manager import sha256

OUT=ROOT/'reports/yamnet-int8-improved'
DATA=ROOT/'models/validation/yamnet-live-calibration'
REV='e73e1318430f2ce3fce12cfd26229b0be203642e'
NAME='train-00001-of-00216.parquet'


def main():
    OUT.mkdir(exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/api/datasets/enyoukai/AudioSet-Strong/tree/{REV}/data?limit=1000'
    with urllib.request.urlopen(url,timeout=60) as r:
        entry=next(v for v in json.load(r) if v['path']=='data/'+NAME)
    checksum=entry['lfs']['oid']
    path=DATA/NAME
    if not path.exists() or sha256(path)!=checksum:
        partial=path.with_suffix('.part')
        with urllib.request.urlopen(f'https://huggingface.co/datasets/enyoukai/AudioSet-Strong/resolve/{REV}/data/{NAME}',timeout=90) as r,partial.open('wb') as f:
            total=0;last=time.monotonic()
            while chunk:=r.read(4*1024*1024):
                f.write(chunk);total+=len(chunk)
                if time.monotonic()-last>20:
                    print(f'Calibration shard: {total/1e6:.0f} MB',flush=True);last=time.monotonic()
        assert sha256(partial)==checksum
        partial.replace(path)
    source=json.loads((ROOT/'reports/live-thresholds/dataset.json').read_text())
    reserved_ids={r['video_id'] for rows in source.values() for r in rows}
    reserved_hashes={r['sha256'] for rows in source.values() for r in rows}
    audio_dir=DATA/'audio';audio_dir.mkdir(exist_ok=True)
    records=[];mel=[];patch_index=[]
    file=pq.ParquetFile(path)
    for group in range(file.metadata.num_row_groups):
        for row in file.read_row_group(group).to_pylist():
            assert row['video_id'] not in reserved_ids
            raw=row['audio']['bytes'];h=hashlib.sha256(raw).hexdigest()
            assert h not in reserved_hashes
            audio_path=audio_dir/(row['video_id']+'.flac')
            if not audio_path.exists() or sha256(audio_path)!=h:audio_path.write_bytes(raw)
            x,sr=sf.read(audio_path,dtype='float32',always_2d=True)
            pcm=resample(x,sr,48000)
            windows,_=WindowBuffer(.975,.5).push(AudioBlock(pcm,48000,0))
            positions=np.unique(np.linspace(0,len(windows)-1,5).astype(int))
            for j in positions:
                w=windows[j]
                feature,_=patches(w.samples,w.rate)
                assert feature.shape==(1,96,64)
                mel.append(feature[0]);patch_index.append(dict(video=row['video_id'],start=w.start,end=w.end))
            records.append(dict(video_id=row['video_id'],path=str(audio_path),sha256=h,duration=len(x)/sr))
            if len(records)%50==0:print(f'Calibration prepared {len(records)} clips / {len(mel)} patches',flush=True)
    np.save(DATA/'mel.npy',np.array(mel,dtype=np.float32))
    plan=dict(revision=REV,shard=NAME,shard_sha256=checksum,records=records,patches=patch_index,
              mel_sha256=sha256(DATA/'mel.npy'),calibration_videos=len(records),calibration_patches=len(mel),
              video_overlap_val_test=0,exact_audio_overlap_val_test=0,
              labels_used=False,preprocessing='Production 0.975 s/0.5 s windows at 48 kHz, 5 evenly spaced patches per clip; official-compatible YAMNet mel.')
    (OUT/'calibration.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in plan.items() if k not in ('records','patches')},indent=2),flush=True)


if __name__=='__main__':main()
