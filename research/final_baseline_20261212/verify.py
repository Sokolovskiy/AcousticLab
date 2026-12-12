"""Audit exact historical PCM overlaps and independently recheck final arithmetic."""
import sys
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
from evaluate import HERE, ROOT, MODELS, read, write, sha256, pcm_hash, protected

OUT = HERE/'run-01'

def audit_audio():
    plan=read(OUT/'plan.json')
    targets={r['decoded_pcm_sha256']:r['source_id'] for r in plan['records']}
    byte_targets={r['sha256']:r['source_id'] for r in plan['records']}
    paths=[]
    for folder in ('models/validation', 'research/quantization_formats_20261212/runs'):
        for extension in ('*.wav','*.flac'):
            paths.extend((ROOT/folder).rglob(extension))
    seen=set(); overlaps=[]; decoded=0
    for i,p in enumerate(sorted(set(paths))):
        h=sha256(p)
        if h in seen:
            continue
        seen.add(h)
        x,rate=sf.read(p,dtype='float32',always_2d=True)
        fingerprint=pcm_hash(x,rate)
        decoded+=1
        if fingerprint in targets or h in byte_targets:
            overlaps.append(dict(path=str(p),selected_source_id=targets.get(fingerprint,byte_targets.get(h))))
        if i%500==0:
            print(f'Historical audio: {i+1}/{len(paths)} paths',flush=True)
    result=dict(historical_paths=len(paths),unique_audio_decoded=decoded,exact_overlap=overlaps,
                scope='All local WAV/FLAC under models/validation and prior format-study runs; exact same-rate/channel PCM only. No acoustic near-duplicate or resampled/shifted search.',
                selected_sources=len(plan['records']),plan_sha256=sha256(OUT/'plan.json'))
    write(OUT/'historical-pcm-audit.json',result)
    assert not overlaps,overlaps
    print(f'Historical PCM audit passed: {decoded} unique recordings',flush=True)

def verify():
    plan=read(OUT/'plan.json')
    result=read(OUT/'metrics.json')
    assert sha256(HERE/'analyze.py')==read(OUT/'analysis-correction.json')['corrected_analysis_sha256']
    z=np.load(OUT/'clip-scores.npz')
    truth=np.load(OUT/'fsd-truth.npy')
    bootstrap=np.load(OUT/'bootstrap-prf-samples.npz')
    initial=read(OUT/'analysis-review-01/metrics.json')
    fsd=[i for i,r in enumerate(plan['records']) if r['dataset']=='FSD50K']
    esc=[i for i,r in enumerate(plan['records']) if r['dataset']=='ESC-50']
    indices=[r['index'] for r in plan['vocabulary']]
    recomputed=[]
    lock=read(ROOT/'assets.lock.json')
    assert sha256(ROOT/'models/yamnet_class_map.csv')==lock['yamnet_class_map.csv']['sha256']
    assert sha256(ROOT/'models/yamnet-reference.h5')==lock['yamnet-reference.h5']['sha256']
    training=read(ROOT/'research/qat_household_20261212/runs/pilot-03/training-result.json')
    assert training['training_performed'] and training['optimizer_steps']==180 and training['trainable_tensors_changed']>0
    assert sha256(Path(plan['models']['QAT_trained_INT8']['path']))==read(ROOT/'research/qat_household_20261212/runs/pilot-03/verification.json')['graphs']['QAT-trained-INT8.tflite']['sha256']
    for n in MODELS:
        for key in ('fsd','esc','numerical_clip','numerical_window','paired_vs_fp32'):
            assert result['models'][n][key]==initial['models'][n][key]
        error_sum,error_count,error_max=0.,0,0.
        for i,r in enumerate(plan['records']):
            w=np.load(OUT/'windows'/f'{i:04d}.npz')
            np.testing.assert_array_equal(z[n][i],w[n].mean(0))
            errors=np.abs(w[n]-w['Original_FP32'])
            error_sum+=float(errors.sum(dtype=np.float64))
            error_count+=errors.size
            error_max=max(error_max,float(errors.max()))
        numeric=result['models'][n]['numerical_window']
        assert abs(error_sum/error_count-numeric['mae'])<1e-7
        assert error_max==numeric['max_abs']
        scores=z[n]
        assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
        order=np.argsort(-scores,axis=1,kind='stable')
        for split,subset in [('fsd',fsd),('esc',esc)]:
            for k in (1,5):
                count=sum(bool(set(order[i,:k])&set(plan['records'][i]['expected'])) for i in subset)
                assert count==result['models'][n][split][f'top{k}']['count']
        for dataset,split,expected_categories,category_size in [('FSD50K','fsd',10,40),('ESC-50','esc',20,5)]:
            groups=[g for g in result['models'][n]['categories'].values() if g['dataset']==dataset]
            assert len(groups)==expected_categories and all(g['n']==category_size for g in groups)
            for k in ('top1','top5'):
                assert sum(g[k]['count'] for g in groups)==result['models'][n][split][k]['count']
        assert np.array_equal(truth,np.array([[j in plan['records'][i]['expected'] for j in indices] for i in fsd]))
        prediction=scores[fsd][:,indices]>=plan['settings_snapshot']['threshold']
        tp=int(np.count_nonzero(prediction&truth))
        fp=int(np.count_nonzero(prediction&~truth))
        fn=int(np.count_nonzero(~prediction&truth))
        f=result['models'][n]['fsd']
        assert (tp,fp,fn)==(f['tp'],f['fp'],f['fn'])
        assert abs(2*tp/(2*tp+fp+fn)-f['micro']['f1'])<1e-12
        class_f1=[]
        for j in range(truth.shape[1]):
            a=int(np.count_nonzero(prediction[:,j]&truth[:,j]))
            b=int(np.count_nonzero(prediction[:,j]&~truth[:,j]))
            c=int(np.count_nonzero(~prediction[:,j]&truth[:,j]))
            class_f1.append(2*a/(2*a+b+c) if 2*a+b+c else 0.)
        assert abs(np.mean(class_f1)-f['macro']['f1'])<1e-12
        for key in ('micro_f1','macro_f1'):
            delta=bootstrap[n+'__'+key]-bootstrap['Original_FP32__'+key]
            np.testing.assert_allclose(np.percentile(delta,[2.5,97.5]),result['models'][n]['paired_vs_fp32'][key]['ci95'],rtol=0,atol=1e-12)
        assert sha256(Path(plan['models'][n]['path']))==plan['models'][n]['sha256']
        recomputed.append(n)
    assert read(OUT/'historical-pcm-audit.json')['exact_overlap']==[]
    assert read(OUT/'research-pcm-audit.json')['exact_overlap']==[]
    assert read(OUT/'integrity-result.json')['unchanged']
    assert protected()==read(OUT/'integrity-before.json')
    evidence={str(p.relative_to(HERE)):sha256(p) for p in sorted(HERE.rglob('*'))
              if p.is_file() and p.suffix not in ('.wav','.pyc') and p.name not in ('verification.json','evidence-sha256.json','inference.log')}
    write(OUT/'verification.json',dict(passed=True,models=recomputed,source_means_recomputed=True,
          topk_and_confusion_counts_recomputed=True,protected_files_unchanged=True,
          window_numerical_mae_and_max_recomputed=True,
          initial_primary_metrics_unchanged=True,category_counts_match_dataset_totals=True,
          class_map_matches_asset_lock=True,qat_existing_training_provenance_checked=True,
          sources=len(plan['records']),script_sha256=sha256(Path(__file__))))
    write(OUT/'evidence-sha256.json',evidence)
    print('Verification passed: 500 source means, all model Top-k, confusion counts, model/settings hashes.',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='audit-audio':
        audit_audio()
    else:
        verify()
