"""Independently verify frozen evidence, label counts and numerical arithmetic."""
import hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from study import ROOT,HERE,OUT,read,write,sha256,snapshot

def main():
    plan=read(OUT/'plan.json'); result=read(OUT/'metrics.json'); names=list(plan['models'])
    assert sha256(HERE/'study.py')==plan['script_sha256']
    assert snapshot()==read(OUT/'integrity-before.json')
    assert read(OUT/'inference-complete.json')['protected_files_unchanged']
    audit=read(OUT/'historical-audio-audit.json')
    assert not audit['unexpected_fsd_esc_exact_overlaps']
    assert audit['strong_sources_verified_against_original_and_pinned_mirror']==30
    sources=plan['records']; ids=[r['source_id'] for r in sources]
    amendment=read(OUT/'eligibility-amendment.json');excluded=set(amendment['excluded_source_indices'])
    assert amendment['excluded_before_source_predictions'] and len(excluded)==5
    assert all((OUT/'eligibility-amendment.json').stat().st_mtime<(OUT/'windows'/f'{i:04d}.npz').stat().st_mtime for i in excluded)
    assert len(ids)==len(set(ids))==610
    assert len({r['decoded_pcm_sha256'] for r in sources})==610
    fsd=np.array([i for i,r in enumerate(sources) if r['dataset']=='FSD50K'])
    esc=np.array([i for i,r in enumerate(sources) if r['dataset']=='ESC-50' and i not in excluded])
    assert len(fsd)==520 and len(esc)==55
    assert len({sources[i]['uploader'] for i in fsd})==520
    assert not {sources[i]['source_id'] for i in np.r_[fsd,esc]}&set(plan['historical_excluded_source_ids'])
    old=read(ROOT/'reports/yamnet_extended/v2/integrity_before.json')
    for key in ('fp32','int8'):
        r=plan['models']['extended_'+key]
        assert r['sha256']==old['research\\yamnet_extended\\models\\yamnet_extended_'+key+'.tflite']
    ext=read(ROOT/'research/yamnet_extended/models/model_metadata.json')
    fmt=read(ROOT/'research/extended_formats_20261212/runs/extended-04/artifact_manifest.json')
    for key in ('fp32','int8'):assert plan['models']['extended_'+key]['sha256']==ext['exports'][key]['sha256']
    for key,export in [('fp16','Extended_FP16'),('int16x8','Extended_INT16x8'),('qat_int8','Extended_QAT_INT8')]:
        assert plan['models']['extended_'+key]['sha256']==fmt['exports'][export]['sha256']
    assert fmt['exports']['Extended_QAT_INT8']['training_performed'] and fmt['exports']['Extended_QAT_INT8']['selected_optimizer_steps']>0
    clips=np.load(OUT/'clip-scores.npz'); truth=np.load(OUT/'truth-mask.npz'); boot=np.load(OUT/'bootstrap-metrics.npz')
    ix=truth['fsd_known_classes']; y=truth['positive'][fsd][:,ix]
    assert np.array_equal(y,np.array([[j in sources[i]['expected'] for j in ix] for i in fsd]))
    aggregate={n:dict(total=0.,squared=0.,count=0,max=0.,agree=0,windows=0) for n in names}
    native_models={n:None for n in names if any(s in n.lower() for s in ('int8','int16'))}
    import tensorflow as tf
    for n in native_models:
        obj=tf.lite.Interpreter(model_path=plan['models'][n]['path']);obj.allocate_tensors()
        native_models[n]=obj.get_output_details()[0]['quantization']
    for i,r in enumerate(sources):
        with np.load(OUT/'windows'/f'{i:04d}.npz') as z:
            assert z['plan_sha256'].item()==sha256(OUT/'plan.json')
            assert z['mel_sha256'].item()==hashlib.sha256(z['mel'].tobytes()).hexdigest()
            if len(z['starts'])>1:np.testing.assert_allclose(np.diff(z['starts']),.5,atol=1e-12)
            assert z['mel'].shape==(len(z['starts']),96,64)
            for n in names:
                v=z[n];np.testing.assert_array_equal(v.mean(0),clips[n][i])
                assert v.shape[1]==(522 if n.startswith('extended') else 521)
                assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
                if n in native_models:
                    scale,zero=native_models[n]
                    np.testing.assert_array_equal((z['native_'+n].astype(np.float32)-zero)*scale,v)
                base='extended_fp32' if n.startswith('extended') else 'Original_FP32'
                d=v[:,:521].astype(np.float64)-z[base][:,:521].astype(np.float64)
                if i not in excluded:
                    a=aggregate[n];a['total']+=abs(d).sum();a['squared']+=(d*d).sum();a['count']+=d.size;a['max']=max(a['max'],float(abs(d).max()))
                    a['agree']+=int((v[:,:521].argmax(1)==z[base][:,:521].argmax(1)).sum());a['windows']+=len(v)
    for n in names:
        assert sha256(plan['models'][n]['path'])==plan['models'][n]['sha256']
        s=clips[n];rank=np.argsort(-s,axis=1,kind='stable')
        for width in ((521,522) if s.shape[1]==522 else (521,)):
            order=np.argsort(-s[:,:width],axis=1,kind='stable')
            for k in (1,3,5):
                count=sum(bool(set(order[i,:k])&set(sources[i]['expected'])) for i in fsd)
                assert abs(count/len(fsd)-result['models'][n][f'top{k}_{width}']['value'])<1e-12
        pred=s[fsd][:,ix]>=plan['protocol']['threshold']
        tp=(pred&y).sum(0);fp=(pred&~y).sum(0);fn=(~pred&y).sum(0)
        f=2*tp.sum()/(2*tp.sum()+fp.sum()+fn.sum())
        assert abs(f-result['models'][n]['micro_f1']['value'])<1e-12
        aps=[average_precision_score(y[:,j],s[fsd][:,ix][:,j]) for j in np.flatnonzero(y.any(0))]
        assert abs(np.mean(aps)-result['models'][n]['mAP']['value'])<1e-12
        a=aggregate[n];v=result['models'][n]['window_numerical_vs_fp32']
        assert abs(a['total']/a['count']-v['mae'])<1e-7
        assert abs(np.sqrt(a['squared']/a['count'])-v['rmse'])<1e-7
        assert abs(a['max']-v['max_abs'])<1e-7
        assert abs(a['agree']/a['windows']-v['top1_agreement'])<1e-12
    pairs={'extended_fp32':'Original_FP32','extended_fp16':'FP16','extended_int8':'Improved_PTQ_INT8','extended_int16x8':'INT16x8','extended_qat_int8':'QAT_trained_INT8'}
    for n,b in pairs.items():
        for key in ('top1_521','top3_521','top5_521','precision','recall','micro_f1','macro_f1','mAP'):
            d=boot[n+'__'+key]-boot[b+'__'+key]
            np.testing.assert_allclose(np.percentile(d[1:],[2.5,97.5]),result['paired_extension'][n][key]['ci95'],atol=1e-12)
        for key in ('top1_522','micro_f1','mAP'):
            d=boot[n+'__'+key]-boot['extended_fp32__'+key]
            np.testing.assert_allclose(np.percentile(d[1:],[2.5,97.5]),result['paired_formats_vs_extended_fp32'][n][key]['ci95'],atol=1e-12)
    assert result['evaluated_sources']==605 and result['evaluated_windows']==aggregate[names[0]]['windows']
    write(OUT/'verification.json',dict(passed=True,raw_sources=len(sources),evaluated_sources=605,excluded_sources=5,windows=aggregate[names[0]]['windows'],models=len(names),
        immutable_model_and_source_hashes=True,source_unique_and_known_history_excluded_for_fsd_esc=True,
        all_clip_means_recomputed=True,all_native_dequantizations_recomputed=True,topk_and_micro_f1_and_mAP_recomputed=True,
        window_MAE_RMSE_max_agreement_recomputed=True,paired_CIs_recomputed=True,protected_files_unchanged=True))
    evidence={str(p.relative_to(HERE)):sha256(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.suffix not in ('.wav','.pyc','.log') and p.name!='evidence-sha256.json'}
    write(OUT/'evidence-sha256.json',evidence)
    print('All independent verification checks passed',flush=True)

if __name__=='__main__':main()
