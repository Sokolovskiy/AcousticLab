"""Isolated sequential desktop benchmark on deterministic allowed audio windows."""
import time
import numpy as np
import soundfile as sf
from evaluate import HERE, SOURCE, MODELS, load_inputs, windows, write, sha, _load_model, Settings, patches, mono


def benchmark():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1,user_api='blas')
    _,records,_=load_inputs()
    indices=__import__('evaluate').read(HERE/'evaluated-records.json')['original_indices']
    assert len(list((HERE/'raw').glob('[0-9][0-9][0-9][0-9].npz')))==len(indices)
    adapters=[_load_model(key,Settings(),manual_selection=True) for key in MODELS]
    record_indices={r['record_id']:i for i,r in enumerate(records)}
    records=[records[i] for i in indices]
    selected=[]
    # Balance source datasets rather than allowing the long meeting recordings to dominate timing.
    for dataset in sorted({r['dataset'] for r in records}):
        candidates=sorted([r for r in records if r['dataset']==dataset],key=lambda r:r['record_id'])[:8]
        for r in candidates:
            assert sha(SOURCE/r['path'])==r['sha256']
            x,rate=sf.read(SOURCE/r['path'],dtype='float32',always_2d=True)
            x=mono(x)
            size=round(.975*rate)
            hop=round(.5*rate)
            with np.load(HERE/'raw'/f"{record_indices[r['record_id']]:04d}.npz") as data:
                starts=data['starts']; hashes=data['feature_sha256']; stored=data['scores']
            for fraction in (0.,.5):
                start=(int(max(0,len(x)-size)*fraction)//hop)*hop
                match=np.flatnonzero(np.abs(starts-start/rate)<1e-9)
                assert len(match)==1
                selected.append((r['record_id'],start/rate,x[start:start+size].copy(),rate,str(hashes[match[0]]),stored[match[0]].copy()))
    for adapter in adapters:
        for _ in range(3):
            adapter.infer(np.zeros((1,96,64),np.float32))
    rows=[]
    for j,(rid,start,window,rate,expected_hash,expected_scores) in enumerate(selected):
        checksums=[]
        for m in np.roll(np.arange(5),j%5):
            begin=time.perf_counter()
            features,_=patches(window,rate)
            ready=time.perf_counter()
            score=adapters[m].infer(features)
            end=time.perf_counter()
            checksums.append(__import__('hashlib').sha256(features.tobytes()).hexdigest())
            assert checksums[-1]==expected_hash
            np.testing.assert_allclose(score,expected_scores[m],atol=1e-6,rtol=0)
            rows.append(dict(record_id=rid,start=start,model=MODELS[m],preprocessing_ms=(ready-begin)*1000,
                             inference_ms=(end-ready)*1000,end_to_end_ms=(end-begin)*1000))
        assert len(set(checksums))==1
    summaries=[]
    for key in MODELS:
        values=[r for r in rows if r['model']==key]
        summaries.append(dict(model=key,windows=len(values),**{metric:dict(
            median_ms=float(np.median([r[metric+'_ms'] for r in values])),
            p95_ms=float(np.percentile([r[metric+'_ms'] for r in values],95)))
            for metric in ('preprocessing','inference','end_to_end')}))
    write('isolated-desktop-benchmark.json',dict(protocol='Sequential after offline inference and regression finish; 2 threads; 3 warmups; rotated model order; no decode/loading/UI in latency',
        selection='First up to 8 sorted records per dataset; start and middle native-rate .975s windows snapped to .5s production grid; feature hashes and all scores checked against raw',
        summaries=summaries,measurements=rows,esp32_measurement=False))


if __name__=='__main__':
    benchmark()
