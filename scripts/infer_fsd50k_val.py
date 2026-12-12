"""Run the unchanged production models on official validation clips, with resume."""
import os
import sys
import csv
import io
import json
import time
import zipfile
import zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import soundfile as sf
from src.audio import AudioWindow
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.efficientat import EfficientATAdapter
from src.models.manager import sha256
from scripts.fsd50k_data import DATA,digest
from scripts.prepare_fsd50k_val import official_directory,REVISION,OUT


def main():
    OUT.mkdir(exist_ok=True)
    dev=DATA/'FSD50K.ground_truth/dev.csv'
    with dev.open(newline='',encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='val']
    with (DATA/'FSD50K.ground_truth/eval.csv').open() as f:
        test_ids={r['fname'] for r in csv.DictReader(f)}
    assert len(rows)==4170 and not ({r['fname'] for r in rows}&test_ids)
    record=json.loads((DATA/'zenodo-record.json').read_text())
    expected=next(e['checksum'].split(':')[1] for e in record['files'] if e['key']=='FSD50K.ground_truth.zip')
    assert digest(DATA/'FSD50K.ground_truth.zip')==expected
    with zipfile.ZipFile(DATA/'FSD50K.ground_truth.zip') as z:
        assert z.read('FSD50K.ground_truth/dev.csv')==dev.read_bytes()
    dev_info=json.loads((DATA/'FSD50K.metadata/dev_clips_info_FSD50K.json').read_text())
    eval_info=json.loads((DATA/'FSD50K.metadata/eval_clips_info_FSD50K.json').read_text())
    val_users={dev_info[r['fname']]['uploader'] for r in rows}
    eval_users={v['uploader'] for v in eval_info.values()}
    assert not (val_users&eval_users)
    reference=json.loads((ROOT/'reports/fsd50k/evaluation-plan.json').read_text(encoding='utf-8'))
    weights={n:sha256(ROOT/'models'/n) for n in reference['model_weights_sha256']}
    assert weights==reference['model_weights_sha256']
    for name,checksum in reference['adapter_source_sha256'].items():
        assert sha256(ROOT/name)==checksum,name
    directory,provenance=official_directory()
    plan=dict(split='Official FSD50K dev.csv split=val',files=len(rows),
              file_order=[r['fname'] for r in rows],ground_truth_sha256=sha256(dev),
              classes=reference['classes'],model_weights_sha256=weights,
              adapter_source_sha256=reference['adapter_source_sha256'],runtime=reference['runtime'],
              mirror_revision=REVISION,official_directory=provenance,
              shared_eval_ids=0,shared_eval_uploaders=0,
              annotation_note='Official validation labels may be incomplete; not all val clips exhaustively annotated.',
              search=dict(objective='micro-F1 across all clip-class pairs',
                          kind='one global threshold per model',grid_start=0,grid_end=1,grid_step=.001,
                          operator='score >= threshold',tie_break='highest threshold',baseline=.3,
                          selection_data='validation only; eval scores never used in selection'),
              aggregation=reference['method'],inference_script_sha256=sha256(Path(__file__)))
    plan_path=OUT/'validation-plan.json'
    if plan_path.exists():assert json.loads(plan_path.read_text(encoding='utf-8'))==plan
    else:plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    truth=np.array([[c['mid'] in r['mids'].split(',') for c in plan['classes']] for r in rows],dtype=bool)
    np.save(OUT/'val-truth.npy',truth)
    adapters=[YamnetFP32Adapter(ROOT/'models'),EfficientATAdapter(ROOT/'models')]
    arrays=[]
    for i,a in enumerate(adapters):
        p=OUT/f'val-scores-{i}.npy'
        if p.exists():scores=np.load(p,mmap_mode='r+')
        else:
            scores=np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=(len(rows),len(a.labels)))
            scores[:]=np.nan
            scores.flush()
        assert scores.shape==(len(rows),len(a.labels))
        arrays.append(scores)
    labels=[[dict(index=c.index,mid=c.mid,name=c.name) for c in a.labels] for a in adapters]
    (OUT/'native-labels.json').write_text(json.dumps(labels,indent=2),encoding='utf-8')
    started=time.monotonic()
    initial=sum(all(np.isfinite(a[j]).all() for a in arrays) for j in range(len(rows)))
    audio_records=[]
    durations=[]
    print(f'Validation isolated: {len(rows)} clips; no eval IDs or uploaders shared. Starting inference.',flush=True)
    for j,row in enumerate(rows):
        path=DATA/'val_audio'/f"{row['fname']}.wav"
        deadline=time.monotonic()+600
        while not path.exists():
            if time.monotonic()>deadline:raise TimeoutError(f'Waiting for validation download: {path}')
            time.sleep(.5)
        raw=path.read_bytes()
        expected=directory[f"FSD50K.dev_audio/{row['fname']}.wav"]
        assert len(raw)==expected['size'] and zlib.crc32(raw)==expected['crc32'],path
        audio_records.append(dict(fname=row['fname'],sha256=sha256(path),**expected))
        audio,rate=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        assert rate==44100 and audio.shape[1]==1 and np.isfinite(audio).all()
        duration=len(audio)/rate
        durations.append(duration)
        window=AudioWindow(audio[:,0],rate,0,duration)
        for a,scores in zip(adapters,arrays):
            if not np.isfinite(scores[j]).all():scores[j]=a.predict(window).scores
        if (j+1)%100==0 or j+1==len(rows):
            for s in arrays:s.flush()
            elapsed=time.monotonic()-started
            n=max(0,j+1-initial)
            eta=elapsed*(len(rows)-j-1)/n if n else 0
            print(f'{j+1}/4170 val clips; elapsed {elapsed/60:.1f} min, ETA {eta/60:.1f} min',flush=True)
    assert weights=={n:sha256(ROOT/'models'/n) for n in weights}
    completion=dict(files=len(rows),hours=sum(durations)/3600,
                    audio=audio_records,plan_sha256=sha256(plan_path),
                    scores_sha256=[sha256(OUT/f'val-scores-{i}.npy') for i in range(2)],
                    truth_sha256=sha256(OUT/'val-truth.npy'))
    (OUT/'validation-inference.json').write_text(json.dumps(completion,indent=2),encoding='utf-8')
    print('Validation inference complete; weights unchanged',flush=True)


if __name__=='__main__':main()
