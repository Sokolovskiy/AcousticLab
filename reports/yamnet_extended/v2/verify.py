"""Confirm shifted audio matches and frozen TFLite cache without writing models."""
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import csv
import hashlib
import json
import numpy as np
import soundfile as sf
from src.models.yamnet import patches
from src.models.yamnet_extended import ExtendedYamnetAdapter
OUT=Path(__file__).resolve().parent
DATA=ROOT/'research/yamnet_extended/datasets'
MODELS=ROOT/'research/yamnet_extended/models'
diagnostic=json.loads((OUT/'diagnostics.json').read_text(encoding='utf-8'))
pairs=diagnostic['near_duplicate_screen']['top20'][:6]
verified=[]
for pair in pairs:
    entry=dict(pair)
    for kind in ('original','processed'):
        a,rate=sf.read(DATA/kind/(pair['a']+'.wav'),always_2d=True,dtype='float64')
        b,rate_b=sf.read(DATA/kind/(pair['b']+'.wav'),always_2d=True,dtype='float64')
        assert rate==rate_b
        a=a.mean(axis=1);b=b.mean(axis=1)
        center=round(pair['lag_seconds']*rate)
        best=None
        for lag in range(center-round(rate*.001),center+round(rate*.001)+1):
            lo=max(0,lag);hi=min(len(a),len(b)+lag)
            aa=a[lo:hi].copy();bb=b[lo-lag:hi-lag].copy()
            aa-=aa.mean();bb-=bb.mean()
            corr=float(np.dot(aa,bb)/np.sqrt(np.dot(aa,aa)*np.dot(bb,bb)))
            gain=np.dot(aa,bb)/np.dot(bb,bb)
            residual=float(np.linalg.norm(aa-gain*bb)/np.linalg.norm(aa))
            item=dict(correlation=corr,lag_samples=lag,rate=rate,overlap_seconds=len(aa)/rate,
                      residual_rms_over_signal_rms=residual)
            if best is None or abs(corr)>abs(best['correlation']):best=item
        entry[kind]=best
    verified.append(entry)
    print('Verified pair',pair['a'],pair['b'],entry['original']['correlation'],flush=True)
(OUT/'shifted_matches.json').write_text(json.dumps(verified,indent=2),encoding='utf-8')
rows=list(csv.DictReader((DATA/'datasets_manifest.csv').open(encoding='utf-8')))
cache=np.load(ROOT/'reports/yamnet_extended/drone_scores.npz')
adapters={p:ExtendedYamnetAdapter(MODELS,p) for p in ('fp32','int8')}
records=[];errors={p:[] for p in adapters}
for i,row in enumerate(rows):
    x,rate=sf.read(DATA/'processed'/row['original_filename'],dtype='float32')
    mel,_=patches(x,rate)
    entry=dict(id=row['recording_id'],label=row['labels'],split=row['split'])
    for precision,adapter in adapters.items():
        scores=np.stack([adapter.infer(m[None]) for m in mel])
        mean=scores.mean(axis=0)
        errors[precision].append(float(np.abs(mean-cache[precision][i]).max()))
        t=adapter.metadata['drone_threshold'];drone=scores[:,521]
        entry[precision]=dict(mean=float(drone.mean()),min=float(drone.min()),max=float(drone.max()),
                              patches=len(drone),above_threshold=int(sum(drone>=t)))
    records.append(entry)
    if (i+1)%20==0:print('Frozen inference',i+1,flush=True)
(OUT/'patch_scores.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
summary={p:dict(all_outputs_max_abs_error=max(v),recordings=len(v)) for p,v in errors.items()}
assert all(max(v)<1e-5 for v in errors.values())
sources=json.loads((ROOT/'reports/yamnet_extended/reproduction_sources.json').read_text())
summary['previous_source_hashes_match']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in sources.items()}
before=json.loads((OUT/'integrity_before.json').read_text())
changed=[p for p,h in before.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
summary['protected_files_checked']=len(before);summary['protected_files_changed']=changed
assert not changed
(OUT/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)
