"""Cross-check scientific metric edge cases against independent definitions."""
import numpy as np
from sklearn.metrics import average_precision_score
from analyze import weighted_ap,metrics,hits,numerical

def test_weighted_ap_ties_and_resampled_absent_positives():
    y=np.array([1,0,1,0,0],bool);s=np.array([.5,.5,.2,.2,.1])
    weights=np.array([[1,1,1,1,1],[2,0,3,1,0],[0,1,0,1,3]],float)
    actual=weighted_ap(y,s,weights)
    for i,w in enumerate(weights[:2]):
        assert abs(actual[i]-average_precision_score(y,s,sample_weight=w))<1e-12
    assert actual[2]==0

def test_masking_excludes_unknown_high_scores():
    # An unannotated third category must have no effect on restricted P/R/F1/AP.
    y=np.array([[1,0],[0,1]],bool);s=np.array([[.8,.1,.99],[.4,.7,.99]])
    m,_=metrics(y,s[:,:2],np.ones((1,2)),.3)
    assert abs(m['precision'][0]-2/3)<1e-12
    assert m['recall'][0]==1
    assert abs(m['micro_f1'][0]-.8)<1e-12
    assert m['mAP'][0]==1

def test_topk_stable_ties_and_extra_output_competition():
    s=np.array([[.5,.5,.9]]);y=np.array([[1,0,0]],bool)
    assert not hits(s,y,1)[0]
    assert hits(s[:,:2],y[:,:2],1)[0]
    assert hits(s,y,2)[0]

def test_numerical_union_does_not_hide_active_errors():
    a=np.zeros((1,12));b=a.copy();a[0,0]=1;b[0,11]=1
    m=numerical(a,b)
    assert m['max_abs']==1 and m['top1_agreement']==0
    assert abs(m['mae']-1/6)<1e-12
    assert m['top5_union_mae']>m['mae']
