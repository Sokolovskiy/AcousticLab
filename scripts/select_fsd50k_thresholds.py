"""Select and freeze global micro-F1 thresholds using validation data only."""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.models.manager import sha256

OUT=ROOT/'reports/fsd50k-thresholds'
MODELS=('YAMNet FP32','EfficientAT MN04')


def threshold_curve(truth,scores,grid):
    truth=np.asarray(truth,dtype=bool)
    scores=np.asarray(scores)
    # Match NumPy's score >= scalar comparison precision (native scores are FP32).
    grid=np.asarray(grid,dtype=scores.dtype if np.issubdtype(scores.dtype,np.floating) else np.float64)
    if (truth.shape!=scores.shape or not truth.size or not truth.any()
            or not np.isfinite(scores).all() or np.min(scores)<0 or np.max(scores)>1):
        raise ValueError('Invalid or incomplete validation scores/targets')
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):
        raise ValueError('Threshold grid must be finite and strictly increasing')
    flat=scores.reshape(-1)
    order=np.argsort(flat,kind='stable')
    positives=np.r_[0,np.cumsum(truth.reshape(-1)[order],dtype=np.int64)]
    boundary=np.searchsorted(flat[order],grid,side='left')
    predicted=len(flat)-boundary
    tp=positives[-1]-positives[boundary]
    fp=predicted-tp
    fn=positives[-1]-tp
    precision=np.divide(tp,predicted,out=np.zeros(len(grid)),where=predicted!=0)
    recall=tp/positives[-1]
    f1=2*tp/(predicted+positives[-1])
    return dict(threshold=grid,precision=precision,recall=recall,f1=f1,TP=tp,FP=fp,FN=fn)


def choose_threshold(truth,scores,grid):
    curve=threshold_curve(truth,scores,grid)
    best=int(np.flatnonzero(curve['f1']==curve['f1'].max())[-1])
    return best,curve


def main():
    plan=json.loads((OUT/'validation-plan.json').read_text(encoding='utf-8'))
    completion=json.loads((OUT/'validation-inference.json').read_text())
    assert completion['files']==plan['files']==4170
    assert completion['plan_sha256']==sha256(OUT/'validation-plan.json')
    assert plan['search']['grid_step']==.001 and plan['search']['tie_break']=='highest threshold'
    truth=np.load(OUT/'val-truth.npy')
    assert sha256(OUT/'val-truth.npy')==completion['truth_sha256']
    native=json.loads((OUT/'native-labels.json').read_text())
    grid=np.arange(1001,dtype=np.float64)/1000
    selected={}
    curves=[]
    for i,name in enumerate(MODELS):
        path=OUT/f'val-scores-{i}.npy'
        assert sha256(path)==completion['scores_sha256'][i]
        scores=np.load(path,mmap_mode='r')
        mapping={c['mid']:c['index'] for c in native[i]}
        ix=[mapping[c['mid']] for c in plan['classes']]
        best,curve=choose_threshold(truth,scores[:,ix],grid)
        def row(j):
            return dict(threshold=float(grid[j]),precision=float(curve['precision'][j]),
                        recall=float(curve['recall'][j]),f1=float(curve['f1'][j]),
                        TP=int(curve['TP'][j]),FP=int(curve['FP'][j]),FN=int(curve['FN'][j]))
        selected[name]=dict(threshold=float(grid[best]),validation=row(best),baseline_validation=row(300))
        curves.extend(dict(model=name,**row(j)) for j in range(len(grid)))
    frozen=dict(created_utc=datetime.now(timezone.utc).isoformat(),
                objective=plan['search'],models=selected,
                validation_files=4170,shared_classes=len(plan['classes']),
                validation_plan_sha256=sha256(OUT/'validation-plan.json'),
                validation_inference_sha256=sha256(OUT/'validation-inference.json'),
                native_labels_sha256=sha256(OUT/'native-labels.json'),
                selector_sha256=sha256(Path(__file__)),
                note='Only validation targets and scores used. No eval scores/metrics loaded by this script.')
    target=OUT/'frozen-thresholds.json'
    if target.exists():
        existing=json.loads(target.read_text())
        frozen['created_utc']=existing['created_utc']
        assert frozen==existing,'Previously frozen thresholds differ; do not overwrite'
    else:target.write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    with (OUT/'validation-threshold-curve.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    print(json.dumps(selected,indent=2),flush=True)
    print('Thresholds frozen before test evaluation',flush=True)


if __name__=='__main__':main()
