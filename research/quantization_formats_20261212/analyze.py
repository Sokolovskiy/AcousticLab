"""Verify saved scores independently and benchmark exported deployment graphs."""
import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs/household-fold5-01'


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-name',default='analysis-01')
    args=parser.parse_args()
    from run_study import interpreter, invoke, graph_stats, write
    out=HERE/args.output_name
    out.mkdir(exist_ok=False)
    plan=json.loads((RUN/'plan.json').read_text(encoding='utf-8'))
    amendment=json.loads((HERE/'mapping-amendment-before-results.json').read_text(encoding='utf-8-sig'))
    mapping=dict(plan['class_mapping'],**amendment['mapping_overrides'])
    scores=np.load(RUN/'clip-scores.npz')
    windows=np.load(RUN/'window-scores.npz')
    metadata=json.loads((RUN/'windows.json').read_text())
    rng=np.random.default_rng(20261212)
    draws=rng.integers(0,40,size=(10000,40))
    results={}
    correct={}
    rows=[]
    for name in scores.files:
        values=scores[name]
        assert values.shape==(40,521) and np.isfinite(values).all()
        assert windows[name].shape==(360,521)
        hits={k:[] for k in ('top1','top5','threshold')}
        per_class={}
        for i,record in enumerate(plan['test']):
            ix=mapping[record['category']]
            rank=np.argsort(-values[i],kind='stable')
            expected_mean=windows[name][[j for j,w in enumerate(metadata) if w['filename']==record['filename']]].mean(0)
            np.testing.assert_allclose(values[i],expected_mean,rtol=0,atol=1e-7)
            item=dict(top1=bool(rank[0] in ix),top5=bool(set(rank[:5]) & set(ix)),
                      threshold=bool(np.max(values[i,ix])>=plan['threshold']))
            for k,v in item.items():hits[k].append(v)
            cat=per_class.setdefault(record['category'],dict(n=0,top1=0,top5=0,threshold=0))
            cat['n']+=1
            for k,v in item.items():cat[k]+=int(v)
            rows.append(dict(filename=record['filename'],category=record['category'],model=name,**item))
        correct[name]=np.array(hits['top1'],dtype=np.int8)
        results[name]=dict(counts={k:int(sum(v)) for k,v in hits.items()},per_class=per_class)
    for name in scores.files:
        diff=correct[name]-correct['Improved_INT8']
        results[name]['paired_top1_delta_vs_improved_int8']=dict(delta=float(diff.mean()),
            ci95=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist(),bootstrap_repeats=10000,seed=20261212,
            unit='Source clip (40 distinct source IDs), all windows remain grouped')
    write(out/'classification.json',dict(mapping=mapping,models=results,amendment=amendment,
        note='Independent metrics from saved scores; weak clip labels, no multilabel false-positive metric'))
    with (out/'classification.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Benchmark after the main study and QAT probes have stopped.
    benchmark={}
    for name in ('Improved_INT8','FP32_TFLite','FP16','INT16x8'):
        path=Path(plan['settings_snapshot']['cache_dir'])/'yamnet-live-improved-int8/yamnet-google-verified-int8.tflite' if name=='Improved_INT8' else RUN/f'{name}.tflite'
        obj=interpreter(path)
        # Use an actual calibration mel patch, not output scores, as the input.
        import soundfile as sf
        from run_study import official
        pcm,rate=sf.read(plan['calibration'][0]['path'],dtype='float32',always_2d=True)
        mel=official(pcm,rate)[:1]
        for _ in range(10):invoke(obj,mel)
        times=[]
        for _ in range(100):
            t=time.perf_counter();invoke(obj,mel);times.append((time.perf_counter()-t)*1000)
        benchmark[name]=dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
            min_ms=min(times),repeats=100,warmup=10,raw_ms=times)
    write(out/'benchmark.json',dict(models=benchmark,threads=2,delegates=False,
        includes='Input quantization, set_tensor, invoke, get_tensor, output dequantization and one-patch mean; excludes frontend, loading and allocation',
        hardware='Intel Core i7-10850H 2.70 GHz; Windows x64; host only',
        note='Sequential single-process run after study; no ESP32 extrapolation'))
    print(json.dumps({n:r['counts'] for n,r in results.items()},indent=2))


if __name__=='__main__':main()
