import numpy as np
from scripts.compare_yamnet_live_precision import paired_video_bootstrap


def test_cluster_bootstrap_identical_predictions_has_exact_zero_difference():
    truth=np.array([[1,0],[0,1],[1,1]],dtype=bool)
    scores=np.array([[.9,.1],[.4,.6],[.8,.2]])
    r=paired_video_bootstrap(truth,scores,scores,.5,.5,['a','a','b'],repetitions=100)
    assert r['videos']==2
    assert r['ci95']==[0,0]


def test_cluster_bootstrap_perfect_vs_missing_detections_has_unit_difference():
    truth=np.array([[1,0],[0,1],[1,1],[1,0]],dtype=bool)
    left=np.zeros_like(truth,dtype=float)
    right=np.where(truth,.9,.1)
    r=paired_video_bootstrap(truth,left,right,.5,.5,['a','a','b','b'],repetitions=100)
    assert r['ci95']==[1,1]
    swapped=paired_video_bootstrap(truth,right,left,.5,.5,['a','a','b','b'],repetitions=100)
    assert swapped['ci95']==[-1,-1]
