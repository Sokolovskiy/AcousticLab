"""Causal state and event/exposure tests on explicit hand-computed sequences."""
import numpy as np
import pytest

from research.drone_false_alarms_20261214.temporal import Confirmation, decisions
from research.drone_false_alarms_20261214.analysis import Evaluation, paired, eligible, rank, bootstrap


def rows(labels, group='source:session', recording='recording', family='speech'):
    return [dict(recording_id=recording, interval_id=0, interval_start=0., start=i*.5,
                 end=i*.5+.975, label=label, group_id=group, family=family) for i,label in enumerate(labels)]


@pytest.mark.parametrize('rule,expected',[
    ('single',[True,True,False,True,True]),
    ('2_consecutive',[False,True,False,False,True]),
    ('3_consecutive',[False,False,False,False,False]),
    ('2_of_3',[False,False,True,True,True]),
])
def test_confirmation(rule,expected):
    scores=np.array([.9,.9,.1,.9,.9])
    original=scores.copy()
    assert decisions(rows([0]*5),scores,.8,rule)==expected
    np.testing.assert_array_equal(scores,original)


def test_hysteresis_release_requires_fresh_confirmation():
    assert decisions(rows([0]*7),[.9,.9,.75,.69,.9,.9,.75],.8,'2_consecutive',.1)==[
        False,True,True,False,False,True,True]


@pytest.mark.parametrize('boundary',['stop','source','model','generation','epoch','gap','skipped'])
def test_reset_boundaries(boundary):
    state=Confirmation(.8,'2_consecutive')
    context=('capture','source','model',0,0)
    assert state.update(.9,0,context) is False
    if boundary=='stop':
        state.reset()
    current=list(context)
    if boundary in ('source','model','generation','epoch'):
        current[{'source':1,'model':2,'generation':3,'epoch':4}[boundary]]='new'
    start=1. if boundary=='skipped' else .5
    assert state.update(.9,start,tuple(current),gap=boundary=='gap') is False
    assert state.update(.9,start+.5,tuple(current)) is True


def test_duplicate_and_older_results_never_advance():
    state=Confirmation(.8,'2_consecutive')
    assert state.update(.9,0,'source') is False
    assert state.update(.9,0,'source') is None
    assert state.update(.9,-.5,'source') is None
    assert state.update(.9,.5,'source') is True


def test_interval_recording_boundaries_reset():
    data=rows([0]*3)
    data[1]['interval_id']=1
    data[2]['recording_id']='another'
    assert decisions(data,[.9]*3,.8,'2_consecutive')==[False]*3


def test_raw_score_below_threshold_is_not_false_alarm():
    data=rows([0]*4)
    metric=Evaluation(data).metric(decisions(data,[.78,.77,.781,.2],float(np.float32(.781))))
    assert metric['fp']==0
    assert metric['false_events']==0
    assert metric['negative_seconds']==pytest.approx(2.475)


def test_exposure_is_union_and_events_are_runs():
    metric=Evaluation(rows([0]*5)).metric([True,True,False,True,True])
    assert metric['false_events']==2
    assert metric['negative_seconds']==pytest.approx(2.975)
    assert metric['fa_per_hour']==pytest.approx(7200/2.975)
    assert metric['positive_negative_window_fraction']==.8


def test_gap_splits_false_events():
    data=rows([0,0])
    data[1].update(start=2.,end=2.975)
    metric=Evaluation(data).metric([True,True])
    assert metric['false_events']==2
    assert metric['negative_seconds']==pytest.approx(1.95)


def test_joint_latency_and_new_misses_are_separate():
    data=rows([1,1,1])+rows([1],recording='second')
    ev=Evaluation(data)
    base=ev.metric([True,True,True,True])
    candidate=ev.metric([False,False,True,False])
    comparison=paired(base,candidate)
    assert comparison['median_additional_delay_seconds']==pytest.approx(1.)
    assert comparison['new_misses']==['second::0']
    candidate['paired']=comparison
    assert not eligible(candidate,base)


def test_unknown_is_rejected():
    with pytest.raises(ValueError):
        Evaluation(rows([None]))


def test_paired_bootstrap_identical_has_zero_deltas():
    data=rows([0,0],group='source:a')+rows([1,1],group='source:b',recording='positive')
    pred=np.array([False,True,True,True])
    result=bootstrap(data,pred,pred,repeats=100)
    for value in result['intervals'].values():
        assert value['ci95']==[0.,0.]
    assert result['intervals']['fa_per_hour_delta']['undefined_replicates']>0


def test_selection_uses_latency_then_simplicity():
    common=dict(fa_per_hour=0.,paired={'median_additional_delay_seconds':0.},head='baseline',
                rule='single',offset=0.,C=None,threshold=.8)
    complex_rule=dict(common,rule='2_consecutive')
    delayed=dict(common,paired={'median_additional_delay_seconds':.5})
    assert rank(common)<rank(complex_rule)<rank(delayed)


def test_extraction_uses_production_fixed_sample_windows(tmp_path):
    import soundfile as sf
    from types import SimpleNamespace
    from src.audio import AudioBlock, WindowBuffer
    from research.drone_false_alarms_20261214.study import extract, digest
    rate=44100
    pcm=np.zeros((rate*5,1),dtype=np.float32)
    path=tmp_path/'source.wav'
    sf.write(path,pcm,rate,subtype='FLOAT')
    expected,_=WindowBuffer(.975,.5).push(AudioBlock(pcm,rate,0))
    seen=[]
    class Adapter:
        def predict(self,window):
            seen.append(window)
            return SimpleNamespace(scores=np.zeros(522,dtype=np.float32))
    class Extractor:
        def __call__(self,mel,training=False):
            return SimpleNamespace(numpy=lambda:np.ones((len(mel),1024),dtype=np.float32))
    record=dict(path=str(path),sha256=digest(path),id='fixed',group_id='source:session',split='validation',family='speech',
                intervals=[dict(start=0.,end=5.,verified=True,label=0)])
    actual,*_=extract([record],Adapter(),Extractor(),tmp_path)
    assert len(actual)==len(expected)==9
    for window,reference,row in zip(seen,expected,actual):
        assert len(window.samples)==round(.975*rate)==42998
        assert window.key==reference.key
        assert row['start']==reference.start and row['end']==reference.end


@pytest.mark.parametrize('diagnostic',[False,True])
def test_selection_rejects_unfinished_or_diagnostic_runs(tmp_path,monkeypatch,diagnostic):
    from research.drone_false_alarms_20261214 import analysis
    monkeypatch.setattr(analysis,'LAB',tmp_path)
    run=tmp_path/'runs'/'blocked'
    run.mkdir(parents=True)
    if diagnostic:
        (run/'diagnostic-status.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError):
        analysis.analyze('blocked')
    assert not (run/'analysis').exists()
