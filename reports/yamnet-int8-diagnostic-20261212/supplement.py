"""Check provenance, frontend sensitivity, cached scores and threshold effects."""
from diagnose import *

def binary(y,p):
    tp=int(np.count_nonzero(y&p));fp=int(np.count_nonzero(~y&p));fn=int(np.count_nonzero(y&~p))
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1))

def main():
    inputs=json.loads((OUT/'inputs.json').read_text()); scores=np.load(OUT/'scores.npz')
    x=np.load(OUT/'identical-mel.npy'); adapter=YamnetFP32Adapter(ROOT/'models')
    it=interpreter(ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite')
    qofficial=[]
    for r in inputs:
        audio,sr=sf.read(r['path'],dtype='float32',always_2d=True);audio=resample(audio,sr,48000)
        start=r['start']; chunk=audio[round(start*48000):round((start+.975)*48000)]
        mel=adapter.preprocess(chunk,48000)[0].numpy()
        qofficial.append(run(it,mel))
    qofficial=np.array(qofficial);np.save(OUT/'int8-official-frontend-scores.npy',qofficial)
    f=np.load(ROOT/'reports/live-thresholds/test-scores-0.npy')
    q=np.load(ROOT/'reports/yamnet-int8-improved/final-test/test-int8-scores.npy')
    plan=json.loads((ROOT/'reports/live-thresholds/plan.json').read_text(encoding='utf-8'))
    labels=list(csv.DictReader((ROOT/'models/yamnet_class_map.csv').open(encoding='utf-8')))
    ix=[next(int(l['index']) for l in labels if l['mid']==plan['classes'][j]['mid']) for j in plan['calibrated_indices']]
    truth=np.load(ROOT/'reports/live-thresholds/test-truth.npy')[:,plan['calibrated_indices']].astype(bool)
    threshold_metrics={str(t):{n:binary(truth,s[:,ix]>=t) for n,s in [('FP32',f),('INT8',q)]} for t in [.049,.085,.3]}
    policy=dict(fp32_vs_int8_own_thresholds=int(np.count_nonzero((f[:,ix]>=.049)!=(q[:,ix]>=.085))),
        fp32_vs_int8_same_0049=int(np.count_nonzero((f[:,ix]>=.049)!=(q[:,ix]>=.049))),
        int8_threshold_only_0049_to_0085=int(np.count_nonzero((q[:,ix]>=.049)!=(q[:,ix]>=.085))))
    cached=[]
    for j,r in enumerate(inputs):
        if 'test_window' in r:
            k=r['test_window'];cached.append(dict(test_window=k,
                fp32_max_abs=float(np.abs(f[k]-scores['fp32'][j]).max()),
                int8_max_abs=float(np.abs(q[k]-scores['int8'][j]).max())))
    checks={}
    def check(label,path,expected):
        actual=sha(ROOT/path);checks[label]=dict(path=path,expected=expected,actual=actual,match=actual==expected)
    release=json.loads((ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.json').read_text())
    check('release','models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite',release['sha256'])
    check('source','models/yamnet-reference.h5',release['source_sha256'])
    check('calibration_manifest','reports/yamnet-int8-improved/calibration.json',release['calibration_sha256'])
    cal=json.loads((ROOT/'reports/yamnet-int8-improved/calibration.json').read_text())
    check('calibration_mel','models/validation/yamnet-live-calibration/mel.npy',cal['mel_sha256'])
    dev=json.loads((ROOT/'reports/yamnet-int8-improved/development-plan.json').read_text())
    check('builder','scripts/build_live_ptq_candidates.py',dev['script_sha256'])
    frozen=json.loads((ROOT/'reports/yamnet-int8-improved/frozen-candidate.json').read_text())
    check('finalizer','scripts/finalize_live_int8_candidate.py',frozen['script_sha256'])
    res=json.loads((ROOT/'reports/yamnet-int8-improved/results.json').read_text())
    check('cached_int8','reports/yamnet-int8-improved/final-test/test-int8-scores.npy',res['new_test_scores_sha256'])
    prior=json.loads((ROOT/'reports/live-thresholds/results.json').read_text())
    check('cached_fp32','reports/live-thresholds/test-scores-0.npy',prior['models']['YAMNet FP32']['test_scores_sha256'])
    data=json.loads((ROOT/'reports/live-thresholds/dataset.json').read_text())
    allreserved=[r for rows in data.values() for r in rows]
    overlap=dict(video_ids=len({r['video_id'] for r in cal['records']}&{r['video_id'] for r in allreserved}),
        exact_audio_hashes=len({r['sha256'] for r in cal['records']}&{r['sha256'] for r in allreserved}))
    groups={}
    for name in set(r['source'] for r in inputs):
        mask=np.array([r['source']==name for r in inputs]);groups[name]=dict(patches=int(mask.sum()),
            files=len({r['path'] for r in inputs if r['source']==name}),metrics=stats(scores['fp32'][mask],scores['int8'][mask]))
    calmel=np.load(ROOT/'models/validation/yamnet-live-calibration/mel.npy',mmap_mode='r')
    cscale,czero=it.get_input_details()[0]['quantization'];clo=(-128-czero)*cscale;chi=(127-czero)*cscale
    save('supplement.json',dict(frontend_effect_int8=stats(scores['int8'],qofficial),
        official_identical_mel_fp32_vs_int8=stats(scores['official_fp32'],qofficial),
        groups=groups,threshold_metrics=threshold_metrics,policy=policy,cached_replay=cached,
        provenance_checks=checks,calibration_overlap=overlap,
        calibration_input_min=float(calmel.min()),calibration_input_max=float(calmel.max()),
        calibration_input_outside_range_fraction=float(np.mean((calmel<clo)|(calmel>chi)))))
    assert all(c['match'] for c in checks.values())
    before=json.loads((OUT/'integrity-before.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in before.items())
    print('Supplement complete; provenance and protected-file checks passed.',flush=True)

if __name__=='__main__':main()
