"""Compare the frozen verified INT8 artifact with FP32 on identical temporal labels."""
import os,sys,json,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import soundfile as sf
from src.audio import AudioBlock,WindowBuffer
from src.dsp import resample
from src.models.yamnet import YamnetAdapter
from src.models.manager import sha256
from scripts.select_fsd50k_thresholds import choose_threshold
from scripts.evaluate_fsd50k import metrics
from scripts.evaluate_fsd50k_thresholds import independent_binary_metrics

SOURCE=ROOT/'reports/live-thresholds'
OUT=ROOT/'reports/yamnet-int8-fp32-live'


def paired_video_bootstrap(truth,left,right,left_threshold,right_threshold,video_ids,repetitions=2000,seed=20261211):
    """Paired cluster bootstrap; correlated windows remain with their parent video."""
    videos=sorted(set(video_ids));index={v:i for i,v in enumerate(videos)}
    group=np.array([index[v] for v in video_ids])
    counts=[]
    for scores,threshold in [(left,left_threshold),(right,right_threshold)]:
        detected=scores>=threshold
        rows=np.column_stack([np.count_nonzero(detected&truth,axis=1),
                              np.count_nonzero(detected&~truth,axis=1),
                              np.count_nonzero(~detected&truth,axis=1)])
        grouped=np.zeros((len(videos),3),dtype=np.int64)
        np.add.at(grouped,group,rows)
        counts.append(grouped)
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(videos),size=(repetitions,len(videos)))
    boot=[]
    for grouped in counts:
        sampled=grouped[draws].sum(axis=1)
        tp,fp,fn=sampled.T
        boot.append(np.divide(2*tp,2*tp+fp+fn,out=np.zeros(repetitions),where=(2*tp+fp+fn)!=0))
    delta=boot[1]-boot[0]
    return dict(method='Paired bootstrap by source video, all windows retained in each sampled video',
                videos=len(videos),repetitions=repetitions,seed=seed,
                f1_difference='right (FP32) minus left (INT8)',
                ci95=np.percentile(delta,[2.5,97.5]).tolist())


def infer(adapter,split,records,count,protocol):
    path=OUT/f'{split}-int8-scores.npy'
    if path.exists():scores=np.load(path,mmap_mode='r+')
    else:
        scores=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(count,521))
        scores[:]=np.nan;scores.flush()
    assert scores.shape==(count,521)
    at=0;started=time.monotonic()
    for j,r in enumerate(records):
        assert sha256(r['path'])==r['sha256']
        pcm,sr=sf.read(r['path'],dtype='float32',always_2d=True)
        pcm=resample(pcm,sr,protocol['capture_rate'])
        windows,_=WindowBuffer(protocol['window_seconds'],protocol['hop_seconds']).push(
            AudioBlock(pcm,protocol['capture_rate'],0))
        assert len(windows)==len(r['intervals'])
        for w,(start,end) in zip(windows,r['intervals']):
            assert abs(w.start-start)<1e-9 and abs(w.end-end)<1e-9
            if not np.isfinite(scores[at]).all():scores[at]=adapter.predict(w).scores
            at+=1
        if (j+1)%20==0 or j+1==len(records):
            scores.flush();elapsed=time.monotonic()-started
            print(f'{split} INT8: {j+1}/{len(records)} clips; {at}/{count} windows; '
                  f'{elapsed/60:.1f} min, ETA {elapsed*(count-at)/max(1,at)/60:.1f} min',flush=True)
    assert at==count and np.isfinite(scores).all()
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    source=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    dataset=json.loads((SOURCE/'dataset.json').read_text())
    prior_frozen=json.loads((SOURCE/'frozen-thresholds.json').read_text())
    prior_result=json.loads((SOURCE/'results.json').read_text())
    assert sha256(SOURCE/'plan.json')==prior_frozen['plan_sha256']==prior_result['plan_sha256']
    assert sha256(SOURCE/'frozen-thresholds.json')==prior_result['frozen_sha256']
    native=json.loads((SOURCE/'native-labels.json').read_text())[0]
    adapter=YamnetAdapter(ROOT/'models',threads=2,variant='verified')
    assert [c.mid for c in adapter.labels]==[c['mid'] for c in native]
    manifest=json.loads((ROOT/'models/yamnet-google-verified-int8.json').read_text())
    assert manifest['source_sha256']==source['model_weights_sha256']['yamnet-reference.h5']
    tensors=adapter.interpreter.get_tensor_details()
    assert all(t['dtype'] not in (np.float16,np.float32,np.float64) for t in tensors)
    assert not any(op['op_name']=='DELEGATE' for op in adapter.interpreter._get_ops_details())
    fp32_files={'validation':SOURCE/'validation-scores-0.npy','test':SOURCE/'test-scores-0.npy'}
    expected={'validation':prior_frozen['models']['YAMNet FP32']['validation_scores_sha256'],
              'test':prior_result['models']['YAMNet FP32']['test_scores_sha256']}
    for s,p in fp32_files.items():assert sha256(p)==expected[s]
    for n,h in source['model_weights_sha256'].items():assert sha256(ROOT/'models'/n)==h
    scope=source['calibrated_indices']
    classes=[source['classes'][j] for j in scope]
    ix=[{c.mid:c.index for c in adapter.labels}[c['mid']] for c in classes]
    truth={s:np.load(SOURCE/f'{s}-truth.npy')[:,scope] for s in ('validation','test')}
    plan=dict(protocol={k:source[k] for k in ('capture_rate','window_seconds','hop_seconds')},
              classes=classes,scope='Unchanged 103-class scope from the prior validation-only eligibility rule.',
              validation_files=source['file_counts']['validation'],test_files=source['file_counts']['test'],
              window_counts=source['window_counts'],source_plan_sha256=sha256(SOURCE/'plan.json'),
              source_dataset_sha256=sha256(SOURCE/'dataset.json'),
              source_truth_sha256={s:sha256(SOURCE/f'{s}-truth.npy') for s in truth},
              fp32_scores_sha256=expected,
              int8_weights_sha256=sha256(ROOT/'models/yamnet-google-verified-int8.tflite'),
              fp32_weights_sha256=sha256(ROOT/'models/yamnet-reference.h5'),
              int8_manifest=manifest,int8_metadata=adapter.metadata,
              model_bytes=dict(INT8=(ROOT/'models/yamnet-google-verified-int8.tflite').stat().st_size,
                               FP32_HDF5=(ROOT/'models/yamnet-reference.h5').stat().st_size),
              threshold_search='Same for both: max validation micro-F1, grid 0..1 step .001, highest threshold on ties.',
              bootstrap=dict(unit='video',repetitions=2000,seed=20261211),
              target_board='ESP32-S3 N16R8: 16 MB Flash / 8 MB PSRAM',
              script_sha256=sha256(Path(__file__)))
    plan_path=OUT/'plan.json'
    if plan_path.exists():assert json.loads(plan_path.read_text(encoding='utf-8'))==plan
    else:plan_path.write_text(json.dumps(plan,indent=2,ensure_ascii=False),encoding='utf-8')
    int8_val=infer(adapter,'validation',dataset['validation'],len(truth['validation']),plan['protocol'])
    fp32_val=np.load(fp32_files['validation'],mmap_mode='r')
    grid=np.arange(1001)/1000
    selected={}
    for name,scores in [('INT8',int8_val[:,ix]),('FP32',fp32_val[:,ix])]:
        best,curve=choose_threshold(truth['validation'],scores,grid)
        selected[name]=dict(threshold=float(grid[best]),validation_f1=float(curve['f1'][best]))
    assert selected['FP32']['threshold']==prior_frozen['models']['YAMNet FP32']['threshold']
    frozen=dict(created_utc=datetime.now(timezone.utc).isoformat(),models=selected,
                plan_sha256=sha256(plan_path),validation_int8_scores_sha256=sha256(OUT/'validation-int8-scores.npy'))
    frozen_path=OUT/'frozen-thresholds.json'
    if frozen_path.exists():
        old=json.loads(frozen_path.read_text());frozen['created_utc']=old['created_utc'];assert frozen==old
    else:frozen_path.write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    print('Validation thresholds frozen: '+json.dumps(selected),flush=True)
    int8_test=infer(adapter,'test',dataset['test'],len(truth['test']),plan['protocol'])
    fp32_test=np.load(fp32_files['test'],mmap_mode='r')
    results=dict(models={},frozen_sha256=sha256(frozen_path),
                 int8_test_scores_sha256=sha256(OUT/'test-int8-scores.npy'))
    speech=next(i for i,c in enumerate(classes) if c['mid']=='/m/09x0r')
    for name,raw in [('INT8',int8_test),('FP32',fp32_test)]:
        scores=raw[:,ix]
        threshold=selected[name]['threshold']
        variants={str(t):metrics(truth['test'],scores,t) for t in sorted(set([.3,.049,threshold]))}
        primary=variants[str(threshold)]
        direct=independent_binary_metrics(truth['test'],scores,threshold)
        for k in ('precision','recall','f1'):
            np.testing.assert_allclose(primary['micro'][k],direct['micro'][k],atol=1e-12,rtol=0)
        results['models'][name]=dict(threshold=threshold,primary=primary,thresholds=variants,
                                     counts=direct,independently_verified=True,
                                     speech=dict(**primary['per_class'][speech],AP=primary['AP'][speech],support=primary['support'][speech]))
    np.testing.assert_allclose(results['models']['FP32']['primary']['micro']['f1'],
                               prior_result['models']['YAMNet FP32']['metrics']['live']['micro']['f1'],rtol=0,atol=1e-12)
    windows=json.loads((SOURCE/'test-windows.json').read_text())
    results['paired_bootstrap']=paired_video_bootstrap(truth['test'],int8_test[:,ix],fp32_test[:,ix],
                        selected['INT8']['threshold'],selected['FP32']['threshold'],[w['video_id'] for w in windows])
    results['f1_delta_fp32_minus_int8']=results['models']['FP32']['primary']['micro']['f1']-results['models']['INT8']['primary']['micro']['f1']
    for s,p in fp32_files.items():assert sha256(p)==expected[s]
    assert sha256(ROOT/'models/yamnet-google-verified-int8.tflite')==plan['int8_weights_sha256']
    assert sha256(ROOT/'models/yamnet-reference.h5')==plan['fp32_weights_sha256']
    assert frozen==json.loads(frozen_path.read_text())
    (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({n:dict(threshold=v['threshold'],micro=v['primary']['micro'],macro=v['primary']['macro'],
                            speech=v['speech']) for n,v in results['models'].items()},indent=2),flush=True)
    print(json.dumps(results['paired_bootstrap'],indent=2),flush=True)


if __name__=='__main__':main()
