"""Check validation threshold optimality by direct enumeration, without sorted curves."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.models.manager import sha256

OUT=ROOT/'reports/fsd50k-thresholds'


def main():
    frozen=json.loads((OUT/'frozen-thresholds.json').read_text())
    plan=json.loads((OUT/'validation-plan.json').read_text(encoding='utf-8'))
    source=json.loads((OUT/'validation-data.json').read_text())
    inference=json.loads((OUT/'validation-inference.json').read_text())
    assert source['records']==inference['audio']
    assert len({r['fname'] for r in source['records']})==4170
    assert [r['fname'] for r in source['records']]==plan['file_order']
    truth=np.load(OUT/'val-truth.npy')
    native=json.loads((OUT/'native-labels.json').read_text())
    assert sha256(OUT/'val-truth.npy')==inference['truth_sha256']
    report=dict(validation_files=4170,classes=188,
                positive_labels=int(truth.sum()),
                positive_classes=int(np.count_nonzero(truth.sum(0))),
                method='Directly apply all 1001 thresholds to all validation pairs; no sorting/searchsorted.',
                frozen_thresholds_sha256=sha256(OUT/'frozen-thresholds.json'),models={})
    for i,(name,selection) in enumerate(frozen['models'].items()):
        path=OUT/f'val-scores-{i}.npy'
        assert sha256(path)==inference['scores_sha256'][i]
        a=np.load(path,mmap_mode='r')
        mapping={c['mid']:c['index'] for c in native[i]}
        scores=a[:,[mapping[c['mid']] for c in plan['classes']]]
        assert scores.shape==truth.shape and np.isfinite(scores).all()
        f1=[]
        for j in range(1001):
            predicted=scores>=j/1000
            tp=int(np.count_nonzero(predicted&truth))
            f1.append(2*tp/(int(predicted.sum())+int(truth.sum())))
        best=max(j for j in range(1001) if f1[j]==max(f1))
        assert best/1000==selection['threshold']
        np.testing.assert_allclose(f1[best],selection['validation']['f1'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(f1[300],selection['baseline_validation']['f1'],rtol=0,atol=1e-12)
        report['models'][name]=dict(threshold=best/1000,validation_f1=f1[best],
                                   full_grid_optimality_verified=True)
    (OUT/'threshold-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
