import json
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from src.audio import AudioWindow
from src.config import Settings
from src.models.base import ClassLabel,Prediction
from src.models.manager import sha256
from src.live_thresholds import LiveThresholdPolicy


def policy_fixture(tmp_path):
    weights=tmp_path/'yamnet-reference.h5';weights.write_bytes(b'fixed-weights')
    data=dict(version=1,capture_rate=48000,window_seconds=.975,hop_seconds=.5,classes=['/m/a'],
              models={'YAMNet FP32':dict(threshold=.08,holdout_improved=True,weights_sha256=sha256(weights))})
    profile=tmp_path/'profile.json';profile.write_text(json.dumps(data))
    settings=Settings(cache_dir=str(tmp_path))
    adapter=SimpleNamespace(name='YAMNet FP32',labels=[ClassLabel(0,'/m/a','Calibrated'),ClassLabel(1,'/m/b','Other')],
                            metadata=dict(precision='FP32',bytes=13,parameters=1,input='test',output='test'))
    return LiveThresholdPolicy(settings,profile),settings,adapter


def test_live_policy_filters_by_mid_preserves_scores_and_uses_manual_for_other_classes(tmp_path):
    policy,_,adapter=policy_fixture(tmp_path)
    w=AudioWindow(np.zeros(46800),48000,0,.975)
    decision=policy.decide(adapter,w)
    scores=np.array([.08,.29],dtype=np.float32);before=scores.copy()
    assert decision.profile_active
    assert decision.accepted(scores).tolist()==[True,False]
    assert decision.calibrated.tolist()==[True,False]
    np.testing.assert_array_equal(scores,before)


@pytest.mark.parametrize('change',[dict(rate=16000),dict(end=.5),dict(end=2)])
def test_incompatible_or_partial_window_does_not_reuse_live_threshold(tmp_path,change):
    policy,_,adapter=policy_fixture(tmp_path)
    w=replace(AudioWindow(np.zeros(46800),48000,0,.975),**change)
    d=policy.decide(adapter,w)
    assert not d.profile_active and not d.calibrated.any()
    np.testing.assert_allclose(d.thresholds,.3)


def test_disabled_profile_changed_hop_or_different_weights_uses_manual(tmp_path):
    policy,settings,adapter=policy_fixture(tmp_path)
    w=AudioWindow(np.zeros(46800),48000,0,.975)
    settings.live_calibration=False
    assert not policy.decide(adapter,w).profile_active
    settings.live_calibration=True;settings.hop_seconds=.25
    assert not policy.decide(adapter,w).profile_active
    settings.hop_seconds=.5
    (tmp_path/'yamnet-reference.h5').write_bytes(b'different')
    assert not policy.decide(adapter,w).profile_active


def test_panel_reports_actual_detections_and_keeps_raw_scores_available(app,tmp_path):
    from src.ui.widgets import ModelPanel
    policy,settings,adapter=policy_fixture(tmp_path)
    panel=ModelPanel('YAMNet FP32','#439eff',settings)
    panel.detection_policy=policy
    panel.set_adapter(adapter)
    w=AudioWindow(np.zeros(46800),48000,0,.975)
    scores=np.array([.1,.29],dtype=np.float32)
    p=Prediction(adapter.name,w,scores,1,1,1,np.zeros((2,2)))
    panel.set_prediction(p)
    assert panel.top1.text().startswith('Calibrated')
    assert panel.results.rowCount()==1
    panel.show_below.setChecked(True)
    assert panel.results.rowCount()==2
    assert panel.results.item(0,2).text()=='Below threshold'
    assert panel.results.item(1,2).text()=='Above threshold'
    panel.show_below.setChecked(False)
    panel.set_prediction(replace(p,scores=np.array([.01,.02],dtype=np.float32),completed=2))
    assert panel.top1.text()=='No score above threshold'
    assert panel.results.rowCount()==0
    np.testing.assert_array_equal(scores,np.array([.1,.29],dtype=np.float32))
    panel.close()


def test_temporal_targets_use_intersections_and_ancestors_not_entire_clip_labels():
    pytest.importorskip('pyarrow')
    from scripts.live_threshold_study import ancestors,window_truth
    closure=ancestors([dict(id='child',child_ids=[]),dict(id='parent',child_ids=['child'])])
    classes=[dict(mid='child'),dict(mid='parent')]
    events=[dict(start=1,end=1.1,mid='child')]
    assert window_truth(0,.975,events,classes,closure)==[False,False]
    assert window_truth(.5,1.475,events,classes,closure)==[True,True]
    assert window_truth(1.1,2.075,events,classes,closure)==[False,False]


def test_new_live_settings_roundtrip_without_overwriting_evaluation_threshold(tmp_path):
    s=Settings(yamnet_live_threshold=.08,efficientat_live_threshold=.12,threshold=.6)
    path=tmp_path/'settings.json';s.save(path)
    assert Settings.load(path)==s
    with pytest.raises(ValueError):Settings(yamnet_live_threshold=0).validate()
