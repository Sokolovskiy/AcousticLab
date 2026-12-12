"""Apply frozen validation thresholds to the unchanged cached full eval scores."""
import csv
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.evaluate_fsd50k import metrics
from scripts.audit_fsd50k import ap_from_ranking
from src.models.manager import sha256

OUT=ROOT/'reports/fsd50k-thresholds'
TEST=ROOT/'reports/fsd50k'


def independent_binary_metrics(truth,scores,threshold):
    prediction=scores>=threshold
    tp=np.count_nonzero(prediction&truth,axis=0)
    fp=np.count_nonzero(prediction&~truth,axis=0)
    fn=np.count_nonzero(~prediction&truth,axis=0)
    def divide(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    return dict(micro=dict(precision=float(divide(tp.sum(),(tp+fp).sum())),
                           recall=float(divide(tp.sum(),(tp+fn).sum())),
                           f1=float(divide(2*tp.sum(),(2*tp+fp+fn).sum()))),
                macro=dict(precision=float(np.mean(divide(tp,tp+fp))),
                           recall=float(np.mean(divide(tp,tp+fn))),
                           f1=float(np.mean(divide(2*tp,2*tp+fp+fn)))),
                TP=int(tp.sum()),FP=int(fp.sum()),FN=int(fn.sum()))


def main():
    frozen_path=OUT/'frozen-thresholds.json'
    frozen=json.loads(frozen_path.read_text())
    frozen_hash=sha256(frozen_path)
    plan=json.loads((OUT/'validation-plan.json').read_text(encoding='utf-8'))
    test_plan=json.loads((TEST/'evaluation-plan.json').read_text(encoding='utf-8'))
    original=json.loads((TEST/'results.json').read_text())
    assert sha256(OUT/'validation-plan.json')==frozen['validation_plan_sha256']
    assert sha256(OUT/'validation-inference.json')==frozen['validation_inference_sha256']
    assert plan['classes']==test_plan['classes']
    assert plan['model_weights_sha256']==test_plan['model_weights_sha256']
    for name,checksum in plan['model_weights_sha256'].items():assert sha256(ROOT/'models'/name)==checksum
    for name,checksum in plan['adapter_source_sha256'].items():assert sha256(ROOT/name)==checksum
    assert not (set(plan['file_order'])&set(test_plan['file_order']))
    native=json.loads((TEST/'native-labels.json').read_text())
    with (ROOT/'models/validation/fsd50k/FSD50K.ground_truth/eval.csv').open() as f:
        annotation={r['fname']:set(r['mids'].split(',')) for r in csv.DictReader(f)}
    truth=np.array([[c['mid'] in annotation[name] for c in test_plan['classes']]
                    for name in test_plan['file_order']],dtype=bool)
    np.testing.assert_array_equal(truth,np.load(TEST/'truth.npy'))
    assert len(truth)==10231 and truth.shape[1]==188
    result=dict(test_files=len(truth),shared_classes=188,validation_files=4170,
                frozen_thresholds_sha256=frozen_hash,test_plan_sha256=sha256(TEST/'evaluation-plan.json'),
                test_truth_sha256=sha256(TEST/'truth.npy'),test_scores_sha256={},
                method='Same immutable whole-clip eval scores. Validation-selected global thresholds; no test optimization.',
                models={})
    class_rows=[]
    for i,name in enumerate(test_plan['metadata']):
        path=TEST/f'scores-{i}.npy'
        result['test_scores_sha256'][name]=sha256(path)
        a=np.load(path,mmap_mode='r')
        mapping={c['mid']:c['index'] for c in native[i]}
        scores=a[:,[mapping[c['mid']] for c in test_plan['classes']]]
        baseline=metrics(truth,scores,.3)
        for average in ('micro','macro'):
            for key in ('precision','recall','f1'):
                np.testing.assert_allclose(baseline[average][key],original['results'][name]['0.3'][average][key],rtol=0,atol=1e-12)
        threshold=frozen['models'][name]['threshold']
        calibrated=metrics(truth,scores,threshold)
        independent=independent_binary_metrics(truth,scores,threshold)
        for average in ('micro','macro'):
            for key in ('precision','recall','f1'):
                np.testing.assert_allclose(calibrated[average][key],independent[average][key],rtol=0,atol=1e-12)
        aps=[ap_from_ranking(truth[:,j],scores[:,j]) for j in range(truth.shape[1])]
        np.testing.assert_allclose(aps,calibrated['AP'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(aps,original['results'][name]['0.3']['AP'],rtol=0,atol=1e-12)
        result['models'][name]=dict(threshold=threshold,baseline=baseline,selected=calibrated,
                                   independent_counts=independent,independently_verified=True,
                                   f1_micro_delta=calibrated['micro']['f1']-baseline['micro']['f1'],
                                   f1_macro_delta=calibrated['macro']['f1']-baseline['macro']['f1'])
        for j,c in enumerate(test_plan['classes']):
            class_rows.append(dict(model=name,mid=c['mid'],name=c['name'],support=calibrated['support'][j],
                                   threshold=threshold,AP=calibrated['AP'][j],
                                   baseline_f1=baseline['per_class'][j]['f1'],**calibrated['per_class'][j]))
    assert sha256(frozen_path)==frozen_hash
    assert all(sha256(TEST/f'scores-{i}.npy')==result['test_scores_sha256'][name]
               for i,name in enumerate(test_plan['metadata']))
    (OUT/'test-results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (OUT/'test-per-class.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(class_rows[0]));w.writeheader();w.writerows(class_rows)
    print(json.dumps({name:{k:r[k] for k in ('threshold','f1_micro_delta','f1_macro_delta')}
                      |dict(micro=r['selected']['micro'],macro=r['selected']['macro'],mAP=r['selected']['mAP'])
                      for name,r in result['models'].items()},indent=2),flush=True)


if __name__=='__main__':main()
