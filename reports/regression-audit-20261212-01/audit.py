"""Read-only regression diagnosis. Run with --output pointing to a NEW directory."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import sys, json, csv, hashlib, argparse, platform, subprocess
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.signal import correlate, correlation_lags
from src.models.manager import sha256
from src.models.yamnet import patches
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.config import Settings
from src.live_thresholds import LiveThresholdPolicy
from research.drone_only_v3.protocol import metrics, labeled_windows
from research.drone_only_v3.preservation import integer_graph_audit

RUN = ROOT/'research/drone_only_v3/runs/public-20261212'
BASE = ROOT/'research/yamnet_extended/models'
BUNDLES = {'baseline': BASE, **{f'C-{c}': RUN/f'candidates/C-{c}' for c in ('0.01','0.1','1')}}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def stat_metrics(y, scores, threshold):
    m = metrics(y, scores, threshold)
    m['precision'] = m['tp']/(m['tp']+m['fp']) if m['tp']+m['fp'] else 0.0
    m['f1'] = 2*m['tp']/(2*m['tp']+m['fp']+m['fn']) if 2*m['tp']+m['fp']+m['fn'] else 0.0
    return m

def snapshot(paths):
    return {str(p): sha256(p) for p in sorted(set(paths)) if p.is_file()}

def main():
    protected = [ROOT/p for p in read(RUN/'integrity_before.json')]
    for folder in (RUN, BASE, ROOT/'reports/yamnet_extended', ROOT/'research/drone_only_v3'):
        protected += [p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                      and p.suffix in ('.py','.json','.tflite','.npz','.npy','.md','.csv','.log','.txt','.xml')]
    protected += [Settings.default_path(), ROOT/'profiles/live-thresholds.json']
    before = snapshot(protected)
    write('integrity_before.json', before)
    historical = {}
    for name, p in [('pre_V3',RUN/'integrity_before.json'),('V2',ROOT/'reports/yamnet_extended/v2/integrity_before.json'),
                    ('V1_sources',ROOT/'reports/yamnet_extended/reproduction_sources.json')]:
        saved = read(p)
        historical[name] = {'checked':len(saved), 'changed':[s for s,h in saved.items() if not (ROOT/s).is_file() or sha256(ROOT/s)!=h]}
    historical['V3_implementation'] = {p:sha256(ROOT/'research/drone_only_v3'/p)==h for p,h in read(RUN/'implementation_hashes_after_run.json').items()}
    settings = Settings.load()
    write('configuration.json',dict(saved=read(Settings.default_path()), loaded=vars(settings), default_path=str(Settings.default_path()),
         historical=historical, profile=read(ROOT/'profiles/live-thresholds.json')))
    processes = subprocess.run(['powershell','-NoProfile','-Command',
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|Acoustic' } | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json"],capture_output=True,text=True)
    (OUT/'processes.json').write_text(processes.stdout,encoding='utf-8')
    write('environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        tensorflow=tf.__version__,numpy=np.__version__,script_sha256=sha256(__file__),
        command=' '.join(sys.argv), cwd=str(Path.cwd())))
    inventory=[]
    adapters={}
    policy=LiveThresholdPolicy(settings)
    for version,directory in BUNDLES.items():
        manifest=read(directory/'model_metadata.json')
        for precision in ('fp32','int8'):
            adapter=ExtendedYamnetAdapter(directory,precision,2)
            adapters[(version,precision)]=adapter
            e=manifest['exports'][precision]; path=directory/e['filename']
            decision=policy.decide(adapter,type('Context',(),dict(rate=settings.sample_rate,start=0,end=settings.window_seconds))())
            inventory.append(dict(version=version,precision=precision,path=str(path.resolve()),sha256=sha256(path),
                manifest_sha256=e['sha256'],sha256_matches=sha256(path)==e['sha256'],bytes=path.stat().st_size,
                manifest_path=str(directory/'model_metadata.json'),class_map_sha256=sha256(directory/'yamnet_extended_class_map.csv'),
                input_shape=adapter.input['shape'].tolist(),output_shape=adapter.output['shape'].tolist(),
                input_dtype=str(adapter.input['dtype']),output_dtype=str(adapter.output['dtype']),
                input_quantization=list(adapter.input['quantization']),output_quantization=list(adapter.output['quantization']),
                threshold=e['drone_threshold'],policy_drone_threshold=float(decision.thresholds[521]),
                policy_old_thresholds=np.unique(decision.thresholds[:521]).tolist(),policy_note=decision.note))
    write('model_inventory.json',inventory)
    write('integer_graph_audits.json',{v:integer_graph_audit(BASE/'yamnet_extended_int8.tflite',p/'yamnet_extended_int8.tflite')
          for v,p in BUNDLES.items() if v!='baseline'})
    print('Inventory and historical integrity complete',historical,flush=True)
    records=read(RUN/'manifest.json'); byid={r['id']:r for r in records}
    for r in records:
        assert sha256(ROOT/r['path'])==r['sha256']
    oldwindows=read(RUN/'windows.json'); freshwindows=[]; features=[]; sources=[]
    cached=np.load(RUN/'features.npz'); validation_indices=[]
    for i,w in enumerate(oldwindows):
        if w['split']!='validation': continue
        r=byid[w['recording_id']]
        x,rate=sf.read(ROOT/r['path'],dtype='float32',always_2d=True)
        m,padding=patches(x[round(w['start']*rate):round(w['end']*rate)],rate)
        assert len(m)==1
        features.extend(m); freshwindows.append(dict(w,corpus='public_validation',path=r['path']))
        validation_indices.append(i)
    npublic=len(features)
    public_features=np.asarray(features)
    write('frontend_verification.json',dict(windows=npublic,cached_mel_max_abs_error=float(np.max(np.abs(public_features-cached['mel'][validation_indices]))),
        all_135_audio_sha256_match=True,regenerated_windows_equal=[w for r in records for w in labeled_windows(r)]==oldwindows))
    legacy=list(csv.DictReader((ROOT/'research/yamnet_extended/datasets/datasets_manifest.csv').open(encoding='utf-8')))
    clips=[]
    for r in legacy:
        path=ROOT/'research/yamnet_extended/datasets/processed'/r['original_filename']
        sources.append(dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),split=r['split'],category=r['labels']))
        if r['split'] not in ('validation','test'): continue
        x,rate=sf.read(path,dtype='float32',always_2d=True)
        for i in range(int(np.floor((len(x)/rate-.975+1e-9)/.5))+1):
            start=i*.5; m,_=patches(x[round(start*rate):round((start+.975)*rate)],rate)
            features.extend(m)
            freshwindows.append(dict(corpus='legacy_windows',path=str(path.relative_to(ROOT)),start=start,end=start+.975,
                label=int(r['labels']=='Drone'),category=r['labels'],split=r['split'],recording_id=r['recording_id']))
        m,_=patches(x,rate)
        clips.append(dict(row=r,features=m))
    # Existing ESC50/audio controls cover legacy class outputs without inventing Drone labels.
    controls=read(RUN/'controls.json')
    for r in controls:
        assert sha256(ROOT/r['path'])==r['sha256']
    for r in controls[:20]:
        x,rate=sf.read(ROOT/r['path'],dtype='float32',always_2d=True); m,_=patches(x,rate)
        for i,mel in enumerate(m):
            features.append(mel); freshwindows.append(dict(corpus='old_class_controls',path=r['path'],patch=i,label=None))
    features=np.asarray(features,dtype=np.float32)
    write('corpus.json',dict(windows=freshwindows,legacy_sources=sources,public_sources=records,
        controls_all_sha256_checked=len(controls),controls_in_fresh_inference=controls[:20],
        legacy_clips=[dict(recording_id=c['row']['recording_id'],split=c['row']['split'],patches=len(c['features'])) for c in clips],
        mel_sha256=hashlib.sha256(features.tobytes()).hexdigest()))
    np.savez_compressed(OUT/'fresh_features.npz',mel=features)
    scores={}; results={}; clipresults={}; comparisons={}; cachechecks={}
    for (version,precision),a in adapters.items():
        key=version+'_'+precision
        values=np.array([a.infer(m[None]) for m in features],dtype=np.float32); scores[key]=values
        threshold=a.metadata['drone_threshold']; results[key]={}
        for corpus in ('public_validation','legacy_windows'):
            for split in ('validation','test'):
                mask=np.array([w['corpus']==corpus and w.get('split')==split for w in freshwindows])
                if mask.any(): results[key][corpus+'_'+split]=stat_metrics([w['label'] for w,k in zip(freshwindows,mask) if k],values[mask,521],threshold)
        clipscores=np.array([a.infer(c['features']) for c in clips],dtype=np.float32)
        scores[key+'_clips']=clipscores
        clipresults[key]={}
        for split in ('validation','test'):
            ix=[i for i,c in enumerate(clips) if c['row']['split']==split]
            clipresults[key][split]=stat_metrics([clips[i]['row']['labels']=='Drone' for i in ix],clipscores[ix,521],threshold)
        cachepath=RUN/('baseline_scores.npz' if version=='baseline' else f'candidates/{version}/scores.npz')
        original=np.load(cachepath)[precision]
        stats={s:stat_metrics([w['label'] for w in oldwindows if w['split']==s],original[[w['split']==s for w in oldwindows],521],threshold) for s in ('train','validation')}
        cachechecks[key]=dict(fresh_validation_max_abs_error=float(np.max(np.abs(values[:npublic]-original[validation_indices]))),recalculated_metrics=stats)
        if version!='baseline':
            base=scores['baseline_'+precision]; delta=np.abs(values[:,:521]-base[:,:521])
            comparisons[key]=dict(old_classes_max_abs_error=float(delta.max()),old_classes_mae=float(delta.mean()),
                old_classes_different_scores=int(np.count_nonzero(delta)),top1_old_class_agreement=float(np.mean(values[:,:521].argmax(1)==base[:,:521].argmax(1))),
                class_03_decision_flips=int(np.count_nonzero((values[:,:521]>=.3)!=(base[:,:521]>=.3))))
        print(key,'public',results[key]['public_validation_validation'],'legacy clip test',clipresults[key]['test'],flush=True)
        write('metrics.json',dict(window=results,clip=clipresults,old_classes=comparisons,cache_checks=cachechecks))
    np.savez_compressed(OUT/'fresh_scores.npz',**scores)
    # Independently recompute correlation at previously reported lags on local PCM.
    overlaps=[]
    for pair in read(ROOT/'reports/yamnet_extended/v2/shifted_matches.json'):
        arrays=[]
        for name in ('a','b'):
            x,rate=sf.read(ROOT/'research/yamnet_extended/datasets/processed'/(pair[name]+'.wav'),dtype='float32',always_2d=True)
            arrays.append(x.mean(axis=1))
        lag=round(pair['processed']['lag_samples']); a,b=arrays
        if lag>=0: a,b=a[lag:],b[:len(a)-lag]
        else: a,b=a[:len(b)+lag],b[-lag:]
        overlaps.append(dict(a=pair['a'],b=pair['b'],split_a=pair['split_a'],split_b=pair['split_b'],
            lag_samples=lag,rate=rate,overlap_seconds=len(a)/rate,correlation=float(np.corrcoef(a,b)[0,1])))
    write('legacy_overlap_recheck.json',overlaps)
    previous=read(ROOT/'reports/yamnet_extended/drone_results.json')
    legacycache=np.load(ROOT/'reports/yamnet_extended/drone_scores.npz')
    oldmetriccheck={}
    for p in ('fp32','int8'):
        ix=[i for i,r in enumerate(legacy) if r['split']=='test']
        oldmetriccheck[p]=dict(recalculated=stat_metrics([legacy[i]['labels']=='Drone' for i in ix],legacycache[p][ix,521],previous[p]['threshold']),
            recorded=previous[p]['test'],fresh_clip_max_abs_error=float(np.max(np.abs(scores['baseline_'+p+'_clips']-legacycache[p][[i for i,r in enumerate(legacy) if r['split'] in ('validation','test')]]))))
    write('legacy_metric_check.json',oldmetriccheck)
    after=snapshot(protected)
    write('integrity_after.json',dict(checked=len(before),changed=[p for p,h in before.items() if after.get(p)!=h],sha256=after))
    print('DONE; existing protected files changed:',[p for p,h in before.items() if after.get(p)!=h],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); args=parser.parse_args()
    OUT=Path(args.output).resolve(); OUT.mkdir(parents=True,exist_ok=False)
    main()
