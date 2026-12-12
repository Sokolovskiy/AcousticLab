"""Independently reconstruct targets and verify final metrics from native scores."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/fsd50k'


def ap_from_ranking(target, score):
    order = np.argsort(-score, kind='stable')
    target, score = target[order], score[order]
    ends = np.r_[np.flatnonzero(np.diff(score)), len(score)-1]
    tp = np.cumsum(target)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp/(ends+1)) / target.sum())


def main():
    plan = json.loads((OUT/'evaluation-plan.json').read_text(encoding='utf-8'))
    result = json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    native = json.loads((OUT/'native-labels.json').read_text(encoding='utf-8'))
    with (ROOT/'models/validation/fsd50k/FSD50K.ground_truth/eval.csv').open() as f:
        annotations = {r['fname']:set(r['mids'].split(',')) for r in csv.DictReader(f)}
    truth = np.array([[c['mid'] in annotations[name] for c in plan['classes']]
                      for name in plan['file_order']], dtype=bool)
    np.testing.assert_array_equal(truth, np.load(OUT/'truth.npy'))
    assert len(truth) == result['files'] == 10231
    report = {'files': len(truth), 'classes': truth.shape[1], 'models': {}}
    for i, name in enumerate(plan['metadata']):
        a = np.load(OUT/f'scores-{i}.npy', mmap_mode='r')
        assert a.shape == (len(truth),len(native[i]))
        assert np.isfinite(a).all() and np.min(a)>=0 and np.max(a)<=1
        ix = {c['mid']:c['index'] for c in native[i]}
        scores = a[:, [ix[c['mid']] for c in plan['classes']]]
        aps = [ap_from_ranking(truth[:,j], scores[:,j]) for j in range(truth.shape[1])]
        expected = result['results'][name]['0.3']
        np.testing.assert_allclose(aps, expected['AP'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.mean(aps), expected['mAP'], rtol=0, atol=1e-12)
        counts = {}
        for t in ('0.1','0.2','0.3','0.5'):
            detected = scores >= float(t)
            tp = np.count_nonzero(detected & truth, axis=0)
            fp = np.count_nonzero(detected & ~truth, axis=0)
            fn = np.count_nonzero(~detected & truth, axis=0)
            ratio = lambda a,b:np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
            micro = dict(precision=float(ratio(tp.sum(),(tp+fp).sum())),
                         recall=float(ratio(tp.sum(),(tp+fn).sum())),
                         f1=float(ratio(2*tp.sum(),(2*tp+fp+fn).sum())))
            macro = dict(precision=float(np.mean(ratio(tp,tp+fp))),
                         recall=float(np.mean(ratio(tp,tp+fn))),
                         f1=float(np.mean(ratio(2*tp,2*tp+fp+fn))))
            for average, independent in [('micro',micro),('macro',macro)]:
                for metric, value in independent.items():
                    np.testing.assert_allclose(value,result['results'][name][t][average][metric],rtol=0,atol=1e-12)
            counts[t] = dict(TP=int(tp.sum()),FP=int(fp.sum()),FN=int(fn.sum()))
        report['models'][name] = dict(counts=counts, mAP=float(np.mean(aps)),
                                     independently_verified=True)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
