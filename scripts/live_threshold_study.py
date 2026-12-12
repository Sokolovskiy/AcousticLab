"""Temporal ground truth, production live windows, validation-only threshold selection."""
import os,sys,csv,json,io,time,hashlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
from src.audio import AudioBlock,WindowBuffer
from src.dsp import resample
from src.models.manager import sha256
from src.models.base import load_labels
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.efficientat import EfficientATAdapter
from scripts.select_fsd50k_thresholds import choose_threshold
from scripts.evaluate_fsd50k import metrics
from scripts.evaluate_fsd50k_thresholds import independent_binary_metrics
from scripts.prepare_live_threshold_data import DATA

OUT=ROOT/'reports/live-thresholds'
MODELS=('YAMNet FP32','EfficientAT MN04')
RATE=48000
SECONDS=.975
HOP=.5


def ancestors(ontology):
    parents=defaultdict(set)
    for node in ontology:
        for child in node['child_ids']:parents[child].add(node['id'])
    cache={}
    def visit(mid):
        if mid not in cache:
            cache[mid]={mid}
            for parent in parents[mid]:cache[mid]|=visit(parent)
        return cache[mid]
    return visit


def window_truth(start,end,events,classes,closure):
    present=set()
    for event in events:
        # Window-presence labels: an audible event intersects this actual PCM context.
        if min(end,event['end'])-max(start,event['start'])>1e-9:
            present|=closure(event['mid'])
    return [c['mid'] in present for c in classes]


def prepare():
    OUT.mkdir(exist_ok=True)
    source=json.loads((DATA/'source-manifest.json').read_text())
    for a in source['assets']:assert sha256(DATA/a['file'])==a['sha256'],a['file']
    ontology=json.loads((DATA/'ontology.json').read_text())
    closure=ancestors(ontology)
    native=[load_labels(ROOT/'models/yamnet_class_map.csv',521),
            load_labels(ROOT/'vendor/efficientat/metadata/class_labels_indices.csv',527)]
    shared={c.mid for c in native[0]}&{c.mid for c in native[1]}
    names={n['id']:n['name'] for n in ontology}
    files={'validation':'train-00000-of-00216.parquet','test':'test-00000-of-00039.parquet'}
    meta={s:pq.read_table(DATA/p,columns=['video_id','labels','events']).to_pylist() for s,p in files.items()}
    ids={s:{r['video_id'] for r in rows} for s,rows in meta.items()}
    assert not ids['validation']&ids['test']
    by_split={};vocabulary=set()
    for split,annotation in [('validation','audioset_train_strong.tsv'),('test','audioset_eval_strong.tsv')]:
        grouped=defaultdict(lambda:defaultdict(list))
        with (DATA/annotation).open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                if split=='validation':vocabulary|=closure(r['label'])
                video=r['segment_id'].rsplit('_',1)[0]
                if video in ids[split]:
                    grouped[video][r['segment_id']].append(dict(start=float(r['start_time_seconds']),
                                                              end=float(r['end_time_seconds']),mid=r['label']))
        by_split[split]=grouped
    # The strong task intentionally does not annotate musical detail.
    musical={mid for mid in shared if mid!='/m/04rlf' and '/m/04rlf' in closure(mid)}
    mids=sorted((vocabulary&shared)-musical)
    classes=[dict(mid=m,name=names.get(m,next((c.name for c in native[0] if c.mid==m),m))) for m in mids]
    dataset={};exclusions=[]
    for split,path in files.items():
        records=[]
        parquet=pq.ParquetFile(DATA/path)
        audio_dir=DATA/split
        audio_dir.mkdir(exist_ok=True)
        for group in range(parquet.metadata.num_row_groups):
            for r in parquet.read_row_group(group).to_pylist():
                candidates=by_split[split].get(r['video_id'],{})
                valid=[]
                for segment,events in candidates.items():
                    times=sorted((round(e['start'],6),round(e['end'],6)) for e in events)
                    mirror_times=sorted((round(e['start'],6),round(e['end'],6)) for e in r['events'])
                    # The mirror's `labels` column contains the old weak labels.
                    # Use only Google's original strong MIDs, verified against the
                    # mirror's event timing and unique original segment identity.
                    if times==mirror_times:valid.append((segment,events))
                if len(valid)!=1:
                    exclusions.append(dict(split=split,video=r['video_id'],reason='Original temporal annotation identity mismatch'))
                    continue
                segment,events=valid[0]
                raw=r['audio']['bytes'];checksum=hashlib.sha256(raw).hexdigest()
                audio_path=audio_dir/(r['video_id']+'.flac')
                if not audio_path.exists() or sha256(audio_path)!=checksum:audio_path.write_bytes(raw)
                info=sf.info(io.BytesIO(raw))
                frames=int(np.ceil(info.frames*RATE/info.samplerate))
                length=round(SECONDS*RATE);hop=round(HOP*RATE)
                intervals=[(start/RATE,(start+length)/RATE) for start in range(0,frames-length+1,hop)]
                records.append(dict(video_id=r['video_id'],segment_id=segment,path=str(audio_path),
                                    sha256=checksum,source_rate=info.samplerate,duration=info.duration,
                                    intervals=intervals,events=events))
        dataset[split]=records
    assert len(dataset['validation'])>=300 and len(dataset['test'])>=300
    assert not {r['sha256'] for r in dataset['validation']}&{r['sha256'] for r in dataset['test']}
    truths={};windows={}
    for split,records in dataset.items():
        truth=[];index=[]
        for r in records:
            for start,end in r['intervals']:
                truth.append(window_truth(start,end,r['events'],classes,closure))
                index.append(dict(video_id=r['video_id'],start=start,end=end))
        truths[split]=np.array(truth,dtype=bool)
        windows[split]=index
    # Scope is selected from validation labels alone, before looking at predictions.
    supporting_videos=[set() for _ in classes]
    for row,y in zip(windows['validation'],truths['validation']):
        for j in np.flatnonzero(y):supporting_videos[j].add(row['video_id'])
    calibrated=[j for j,v in enumerate(supporting_videos) if len(v)>=3 and truths['validation'][:,j].sum()>=10]
    reference=json.loads((ROOT/'reports/fsd50k/evaluation-plan.json').read_text(encoding='utf-8'))
    for name,h in reference['model_weights_sha256'].items():assert sha256(ROOT/'models'/name)==h
    plan=dict(version=1,source=source,selected_shards=files,
              sampling='All usable rows in shard 00000 for each original split, fixed before predictions; not the full AudioSet benchmark.',
              capture_rate=RATE,window_seconds=SECONDS,hop_seconds=HOP,
              target='Any positive-duration intersection between actual source window and an original temporal event; ancestor propagation.',
              partial_tail='Excluded: live calibration uses complete windows only.',classes=classes,
              calibrated_indices=calibrated,scope_rule='At least 3 distinct validation videos and 10 positive validation windows per class.',
              search='One global threshold per model; max micro-F1 on validation calibrated classes; grid 0..1 step .001; highest threshold on ties.',
              models=list(MODELS),model_weights_sha256=reference['model_weights_sha256'],
              adapter_source_sha256=reference['adapter_source_sha256'],
              file_counts={s:len(r) for s,r in dataset.items()},window_counts={s:len(t) for s,t in truths.items()},
              shared_video_ids=0,shared_audio_sha256=0,exclusions=exclusions,script_sha256=sha256(Path(__file__)))
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==plan,'Live study configuration changed'
    else:path.write_text(json.dumps(plan,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'dataset.json').write_text(json.dumps(dataset,indent=2),encoding='utf-8')
    for s in truths:
        np.save(OUT/f'{s}-truth.npy',truths[s])
        (OUT/f'{s}-windows.json').write_text(json.dumps(windows[s]),encoding='utf-8')
    print(f"Prepared: {plan['file_counts']}, windows {plan['window_counts']}, {len(classes)} annotated classes; {len(calibrated)} calibrated classes",flush=True)
    return plan,dataset,truths


def infer(split,records,adapters,n):
    arrays=[]
    for i,a in enumerate(adapters):
        path=OUT/f'{split}-scores-{i}.npy'
        if path.exists():x=np.load(path,mmap_mode='r+')
        else:
            x=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(n,len(a.labels)))
            x[:]=np.nan;x.flush()
        assert x.shape==(n,len(a.labels))
        arrays.append(x)
    at=0;started=time.monotonic()
    for k,r in enumerate(records):
        assert sha256(r['path'])==r['sha256']
        audio,sr=sf.read(r['path'],dtype='float32',always_2d=True)
        pcm=resample(audio,sr,RATE)
        windows,_=WindowBuffer(SECONDS,HOP).push(AudioBlock(pcm,RATE,0))
        assert len(windows)==len(r['intervals'])
        for w,expected in zip(windows,r['intervals']):
            assert abs(w.start-expected[0])<1e-9 and abs(w.end-expected[1])<1e-9
            for a,x in zip(adapters,arrays):
                if not np.isfinite(x[at]).all():x[at]=a.predict(w).scores
            at+=1
        if (k+1)%20==0 or k+1==len(records):
            for x in arrays:x.flush()
            elapsed=time.monotonic()-started
            print(f'{split}: {k+1}/{len(records)} clips, {at}/{n} windows; {elapsed/60:.1f} min, ETA {elapsed*(n-at)/max(1,at)/60:.1f} min',flush=True)
    assert at==n and all(np.isfinite(x).all() for x in arrays)
    return arrays


def main():
    plan,data,truth=prepare()
    adapters=[YamnetFP32Adapter(ROOT/'models'),EfficientATAdapter(ROOT/'models')]
    for name,h in plan['adapter_source_sha256'].items():assert sha256(ROOT/name)==h
    native=[[dict(index=c.index,mid=c.mid,name=c.name) for c in a.labels] for a in adapters]
    (OUT/'native-labels.json').write_text(json.dumps(native,indent=2),encoding='utf-8')
    indices=[[{c.mid:c.index for c in a.labels}[c['mid']] for c in plan['classes']] for a in adapters]
    scope=plan['calibrated_indices']
    val=infer('validation',data['validation'],adapters,len(truth['validation']))
    grid=np.arange(1001)/1000
    frozen=dict(created_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=sha256(OUT/'plan.json'),
                validation_truth_sha256=sha256(OUT/'validation-truth.npy'),models={})
    for i,a in enumerate(adapters):
        scores=val[i][:,indices[i]][:,scope]
        best,curve=choose_threshold(truth['validation'][:,scope],scores,grid)
        frozen['models'][a.name]=dict(threshold=float(grid[best]),validation_f1=float(curve['f1'][best]),
                                     validation_scores_sha256=sha256(OUT/f'validation-scores-{i}.npy'))
    path=OUT/'frozen-thresholds.json'
    if path.exists():
        old=json.loads(path.read_text());frozen['created_utc']=old['created_utc'];assert frozen==old
    else:path.write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    print('Frozen validation thresholds: '+json.dumps(frozen['models']),flush=True)
    test=infer('test',data['test'],adapters,len(truth['test']))
    results=dict(plan_sha256=sha256(OUT/'plan.json'),frozen_sha256=sha256(path),models={})
    for i,a in enumerate(adapters):
        scores=test[i][:,indices[i]][:,scope];y=truth['test'][:,scope]
        threshold=frozen['models'][a.name]['threshold']
        thresholds={'baseline_0.3':.3,'whole_clip':(.09,.072)[i],'live':threshold}
        values={k:metrics(y,scores,t) for k,t in thresholds.items()}
        direct=independent_binary_metrics(y,scores,threshold)
        for k in ('precision','recall','f1'):
            np.testing.assert_allclose(direct['micro'][k],values['live']['micro'][k],atol=1e-12,rtol=0)
        assert values['live']['mAP']==values['baseline_0.3']['mAP']
        results['models'][a.name]=dict(threshold=threshold,metrics=values,independent_counts=direct,
                                      test_scores_sha256=sha256(OUT/f'test-scores-{i}.npy'))
    assert frozen==json.loads(path.read_text())
    for name,h in plan['model_weights_sha256'].items():assert sha256(ROOT/'models'/name)==h
    (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({n:{'threshold':v['threshold'],**{k:r['micro'] for k,r in v['metrics'].items()}}
                      for n,v in results['models'].items()},indent=2),flush=True)


if __name__=='__main__':main()
