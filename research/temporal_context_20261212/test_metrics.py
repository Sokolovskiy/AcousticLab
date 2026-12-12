"""Counterexamples for startup leakage, temporal boundaries and label masks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from analyze import hold, event_measure, evaluate, hit


def test_causal_hold_never_uses_future_prediction():
    scores=np.array([[.9,.1],[.2,.8]])
    held,available=hold(np.array([1.,2.]),scores,np.array([.9,1.,1.9,2.]))
    np.testing.assert_array_equal(available,[False,True,True,True])
    np.testing.assert_allclose(held,[[0,0],[.9,.1],[.9,.1],[.2,.8]])


def test_short_event_before_first_prediction_is_missed():
    event=dict(index=0,start=.1,end=.3)
    detected,delay,offset,censored=event_measure(event,np.array([.98,1.48]),np.array([[.9],[.9]]),2.)
    assert (detected,delay,offset,censored)==(False,None,None,False)


def test_event_end_is_exclusive_and_offset_is_observed():
    event=dict(index=0,start=.5,end=1.)
    assert not event_measure(event,np.array([1.]),np.array([[.9]]),2.)[0]
    detected,delay,offset,censored=event_measure(event,np.array([.75,1.25,1.75]),np.array([[.9],[.9],[.1]]),2.)
    assert detected and delay==.25 and offset==.75 and not censored


def test_offset_censoring_is_not_zero_delay():
    result=event_measure(dict(index=0,start=.5,end=1.),np.array([.75,1.25]),np.array([[.9],[.9]]),1.5)
    assert result==(True,.25,None,True)


def test_unknown_classes_are_not_false_positives():
    truth=np.array([[True,False],[False,False]])
    scores=np.array([[.9,.99],[.1,.99]])
    mask=np.array([[True,False],[True,False]])
    metrics,per=evaluate(truth,scores,mask)
    assert metrics['precision']==metrics['recall']==metrics['f1']==metrics['mAP']==1
    assert per[1]['known']==0 and per[1]['AP'] is None


def test_no_prediction_is_not_a_topk_hit():
    truth=np.array([[True,False]])
    assert not hit(truth,np.zeros((1,2)),1,np.array([False]))[0]


def test_ap_groups_ties():
    metrics,_=evaluate(np.array([[True],[False]]),np.array([[.5],[.5]]))
    assert metrics['mAP']==.5
