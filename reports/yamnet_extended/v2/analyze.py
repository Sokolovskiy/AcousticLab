"""Offline, read-only audit. Writes diagnostics here; never exports a model."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import csv
import hashlib
import json
import warnings
import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags, resample_poly
from scipy.special import expit
from scipy.stats import beta, fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from research.yamnet_extended.scripts import run_experiment as old

OUT = Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def protected():
    files = []
    for folder in ('src', 'scripts', 'vendor', 'tests', 'research/yamnet_extended', 'models'):
        files.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and 'validation' not in p.parts)
    files.extend(p for p in (ROOT / 'reports/yamnet_extended').rglob('*')
                 if p.is_file() and 'v2' not in p.parts)
    return {str(p.relative_to(ROOT)): sha(p) for p in files}
def metrics(y, s, t):
    y = np.asarray(y, bool); pred = np.asarray(s) >= t
    tp = int(sum(y & pred)); fp = int(sum(~y & pred))
    fn = int(sum(y & ~pred)); tn = int(sum(~y & ~pred))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn),
                ap=float(average_precision_score(y,s)))
def cp(k,n):
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]

before = protected()
save('integrity_before.json', before)
rows = list(csv.DictReader((old.DATA/'datasets_manifest.csv').open(encoding='utf-8')))
assert sha(old.DATA/'datasets_manifest.csv') == json.loads((old.MODELS/'model_metadata.json').read_text())['manifest_sha256']
cache = np.load(old.OUT/'drone_scores.npz')
result = {'files':len(rows), 'cache_shapes':{k:list(cache[k].shape) for k in cache.files}}
truth = np.array([r['labels']=='Drone' for r in rows])
splits = {s: np.array([r['split']==s for r in rows]) for s in ('train','validation','test')}
raw_hashes = {}; pcm_hashes = {}; quality=[]; waves=[]
features=[]; embeddings=[]
_, extractor = old.build_reference()
for i,r in enumerate(rows):
    path = old.DATA/'original'/r['original_filename']
    assert sha(path)==r['checksum']
    raw_hashes.setdefault(sha(path),[]).append(r['recording_id'])
    a,rate=sf.read(path,dtype='float32',always_2d=True)
    pcm_hashes.setdefault(hashlib.sha256(a.tobytes()).hexdigest(),[]).append(r['recording_id'])
    x,sr=sf.read(old.DATA/'processed'/r['original_filename'],dtype='float32')
    assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
    expected=old.resample(a,rate,16000)
    np.testing.assert_array_equal(x,expected)
    mel,_=old.patches(x,sr)
    features.append(mel)
    embeddings.append(extractor(mel,training=False).numpy())
    z=resample_poly(x,1,8).astype('float64'); z-=z.mean(); waves.append(z)
    quality.append(dict(id=r['recording_id'],split=r['split'],label=r['labels'],
        rms=float(np.sqrt(np.mean(x*x))),peak=float(np.abs(x).max()),
        source_clip_fraction=float(np.mean(np.abs(a)>=.999)),patches=len(mel)))
    if (i+1)%15==0: print(f'Embeddings/PCM checked: {i+1}/{len(rows)}',flush=True)
save('audio_quality.json',quality)
result['duplicates']={'raw':[v for v in raw_hashes.values() if len(v)>1],
                      'pcm':[v for v in pcm_hashes.values() if len(v)>1]}

# Offset correlation screen, diagnostic downsampling only. Overlap >=2s.
near=[]; best=[]
for i,a in enumerate(waves):
    ea=np.r_[0,np.cumsum(a*a)]
    for j in range(i):
        b=waves[j]; eb=np.r_[0,np.cumsum(b*b)]
        lags=correlation_lags(len(a),len(b))
        lo=np.maximum(0,lags); hi=np.minimum(len(a),len(b)+lags)
        keep=hi-lo>=4000
        lag=lags[keep]; lo=lo[keep]; hi=hi[keep]
        denom=np.sqrt((ea[hi]-ea[lo])*(eb[hi-lag]-eb[lo-lag]))
        scores=np.abs(correlate(a,b,method='fft')[keep])/np.maximum(denom,1e-30)
        k=int(scores.argmax())
        item=dict(a=rows[i]['recording_id'],b=rows[j]['recording_id'],
                  split_a=rows[i]['split'],split_b=rows[j]['split'],
                  abs_correlation=float(scores[k]),lag_seconds=float(lag[k]/2000),
                  overlap_seconds=float((hi[k]-lo[k])/2000))
        best.append(item)
        if scores[k]>=.95: near.append(item)
result['near_duplicate_screen']={'threshold':.95,'rate':2000,'min_overlap_seconds':2,
    'pairs_screened':len(best),'flagged':near,'top20':sorted(best,key=lambda v:-v['abs_correlation'])[:20]}
print('Correlation screen complete',flush=True)

previous=json.loads((old.OUT/'drone_results.json').read_text())
result['scores']={}
for precision in cache.files:
    s=cache[precision][:,521]; t=previous[precision]['threshold']
    ti=splits['test']; vi=splits['validation']
    assert [r['recording_id'] for r in rows if r['split']=='test']==previous[precision]['test_files']
    np.testing.assert_array_equal(s[ti],previous[precision]['test_scores'])
    groups={}
    for split,mask in splits.items():
        groups[split]={'metrics':metrics(truth[mask],s[mask],t),'labels':{}}
        for label in ('Drone','Background','Helicopter'):
            v=s[mask & np.array([r['labels']==label for r in rows])]
            groups[split]['labels'][label]={'n':len(v),'min':float(v.min()),
                'median':float(np.median(v)),'max':float(v.max())}
    result['scores'][precision]={'threshold':t,'groups':groups,
        'validation_perfect_threshold_interval':{'lower_exclusive':float(s[vi & ~truth].max()),
                                                'upper_inclusive':float(s[vi & truth].min())},
        'test_ranking':[dict(id=rows[i]['recording_id'],positive=bool(truth[i]),score=float(s[i]))
                        for i in sorted(np.flatnonzero(ti),key=lambda i:-s[i])]}
    for split,mask in splits.items():
        with (OUT/f'{precision}_{split}_scores.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['id','label','score','threshold','prediction'])
            w.writerows([r['recording_id'],r['labels'],float(s[i]),t,bool(s[i]>=t)] for i,r in enumerate(rows) if mask[i])

# Exact original fitting configuration, in memory only; no tuning on test.
ti=splits['train']; vi=splits['validation']
x=np.concatenate([v for v,m in zip(embeddings,ti) if m])
y=np.concatenate([np.full(len(v),label) for v,label,m in zip(embeddings,truth,ti) if m])
column=np.load(old.MODELS/'drone_column.npz')
fits=[]
for C,tol,max_iter in ((.01,1e-8,2000),(.1,1e-8,2000),(1.,1e-8,2000),(.01,1e-10,4000)):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        clf=LogisticRegression(C=C,class_weight='balanced',max_iter=max_iter,solver='lbfgs',
                               random_state=20261211,tol=tol).fit(x,y)
    s=np.array([clf.predict_proba(e)[:,1].mean() for e in embeddings])
    threshold=old.select_threshold(truth[vi],s[vi])
    weights=np.where(y,len(y)/(2*sum(y)),len(y)/(2*sum(~y)))
    residual=weights*(clf.predict_proba(x)[:,1]-y)
    grad=np.r_[x.T@residual+clf.coef_[0]/C,residual.sum()]/weights.sum()
    objective=float(np.dot(weights,np.logaddexp(0,clf.decision_function(x))-y*clf.decision_function(x))
                    +np.sum(clf.coef_**2)/(2*C))
    fits.append(dict(C=C,tol=tol,max_iter=max_iter,n_iter=clf.n_iter_.tolist(),
        warnings=[str(w.message) for w in ws],objective_weighted_sum=objective,
        normalized_gradient_inf=float(np.abs(grad).max()),
        kernel_float32_matches_saved=bool(np.array_equal(clf.coef_[0].astype('float32'),column['kernel'])),
        bias_float32_matches_saved=bool(np.array_equal(clf.intercept_.astype('float32')[0],column['bias'])),
        max_coef_abs_difference_from_saved=float(np.max(np.abs(clf.coef_[0]-column['kernel']))),
        threshold_from_validation=threshold,
        train_clip=metrics(truth[ti],s[ti],threshold),validation_clip=metrics(truth[vi],s[vi],threshold),
        patch_log_loss_train=float(log_loss(y,clf.predict_proba(x)[:,1])),
        patch_log_loss_validation=float(log_loss(np.concatenate([np.full(len(e),l) for e,l,m in zip(embeddings,truth,vi) if m]),
                              np.concatenate([clf.predict_proba(e)[:,1] for e,m in zip(embeddings,vi) if m])))))
result['convergence_diagnostics']=fits
fp=cache['fp32'][:,521]; iq=cache['int8'][:,521]; mask=splits['test']
delta=iq[mask]-fp[mask]
result['quantization_test']={'mean_signed_delta':float(delta.mean()),'mae':float(np.abs(delta).mean()),
    'max_abs_delta':float(np.abs(delta).max()),
    'by_label':{label:float((iq-fp)[mask & np.array([r['labels']==label for r in rows])].mean())
                for label in ('Drone','Background','Helicopter')}}
rng=np.random.default_rng(20261211); pos=np.flatnonzero(mask & truth); neg=np.flatnonzero(mask & ~truth)
aps=[]; diffs=[]; f1s=[]
for _ in range(10000):
    ix=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
    ap=average_precision_score(truth[ix],fp[ix]); aq=average_precision_score(truth[ix],iq[ix])
    aps.append(ap);diffs.append(aq-ap)
    f1s.append(metrics(truth[ix],fp[ix],.781)['f1'])
result['uncertainty']={'method':'CP exact 95%; stratified paired clip bootstrap 10000, seed 20261211; conditional on IID clips and fixed trained model',
    'test_recall_2_of_6':cp(2,6),'test_precision_2_of_2':cp(2,2),'test_specificity_11_of_11':cp(11,11),
    'validation_recall_6_of_6_naive':cp(6,6),'test_fp32_ap_bootstrap':np.quantile(aps,[.025,.975]).tolist(),
    'test_fp32_f1_bootstrap':np.quantile(f1s,[.025,.975]).tolist(),
    'test_ap_delta_int8_minus_fp32_bootstrap':np.quantile(diffs,[.025,.975]).tolist(),
    'validation_test_recall_fisher_two_sided_descriptive':float(fisher_exact([[6,0],[2,4]]).pvalue)}
save('diagnostics.json',result)
after=protected()
save('integrity.json',{'checked_files':len(before),'unchanged':before==after,
    'changed':[p for p in before if before[p]!=after.get(p)],'added':sorted(set(after)-set(before))})
assert before==after
print(json.dumps({'integrity_unchanged':True,'files':len(before),'fits':fits,
                  'near_duplicates':near,'uncertainty':result['uncertainty']},indent=2),flush=True)
