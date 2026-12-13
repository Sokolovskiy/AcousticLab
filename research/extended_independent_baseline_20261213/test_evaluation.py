"""Boundary, partial-label and production integration checks."""
import builtins
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev
from summarize import quality, interval


def test_unknown_is_neither_negative_nor_complete_accuracy():
    classes = [dict(mid=str(i),display_name=str(i)) for i in range(522)]
    scores = np.zeros((3,522))
    scores[:,0] = [.8,.9,.4]
    scores[:,1] = [.99,.1,.99]
    mask = np.zeros((3,522),np.int8)
    mask[:,0] = [1,-1,0]
    result = quality(scores,mask,np.arange(3),classes)
    assert result['positive'] == result['negative'] == 1
    assert result['unknown'] == 1564
    assert result['micro']['precision'] == .5
    assert result['micro']['recall'] == 1
    assert result['mAP'] == .5
    assert result['ranking']['top1']['value'] == 0
    assert result['ranking']['top3']['value'] == 1
    assert result['ranking']['top1']['records'] == 1
    assert result['ranking']['top1']['ci95'] is None


def test_positive_only_precision_ap_are_unavailable():
    classes = [dict(mid=str(i),display_name=str(i)) for i in range(522)]
    scores = np.ones((2,522))*.5
    mask = np.zeros((2,522),np.int8); mask[:,0] = 1
    result = quality(scores,mask,np.arange(2),classes)
    assert result['mAP'] is None and result['micro']['f1'] is None
    assert result['positive_only_recall'] == 1


def test_transitive_dependence_groups():
    rows = [dict(related_group='a',parent_recording_id='one',group_keys=['x']),
            dict(related_group='b',parent_recording_id='two',group_keys=['x','y']),
            dict(related_group='c',parent_recording_id='three',group_keys=['y']),
            dict(related_group='d',parent_recording_id='four',group_keys=[])]
    groups = ev.group_ids(rows)
    assert groups[0] == groups[1] == groups[2] and groups[3] != groups[0]
    assert interval(np.ones(20),np.ones(20),np.zeros(20)) is None
    denominator=np.zeros(100); denominator[:3]=1
    assert interval(denominator,denominator,np.arange(100)) is None


def test_scoped_overlay_and_event_quarantine():
    _, rows, annotations = ev.load_inputs()
    eligibility={r['record_id']:r for r in ev.read(ev.AUDIT/'annotation-eligibility.json')['records']}
    source,human,excluded=ev.masks(rows,annotations,eligibility)
    assert np.sum(human==1) == 94 and np.sum(human==-1) == 19
    assert len(excluded) == 23
    for j,r in enumerate(rows):
        scope=annotations.get(r['record_id'],{}).get('review_scope',[])
        assert np.all(human[j,[i for i in range(522) if i not in scope]]==0)
    assert np.all(source[:,521]==0)
    groups=ev.group_ids(rows)
    for group in np.unique(groups):
        assert len({r['split'] for j,r in enumerate(rows) if groups[j]==group})==1


def test_production_window_preprocessing_and_tail_policy():
    from src.models.catalog import _load_model
    from src.config import Settings
    adapter=_load_model('extended_fp32',Settings(),manual_selection=True)
    rng=np.random.default_rng(77)
    audio=rng.normal(0,.02,48000*2).astype(np.float32)
    chunks=list(ev.windows(audio,48000))
    assert [t for t,_ in chunks] == [0,.5,1.]
    for _,window in chunks:
        actual,padding=adapter.preprocess(window,48000)
        expected,other=ev.patches(window,48000)
        np.testing.assert_array_equal(actual,expected)
        assert actual.shape==(1,96,64) and padding==other==0


def test_blas_threading_preserves_numerical_frontend_contract():
    from threadpoolctl import threadpool_limits
    x=np.random.default_rng(4).normal(0,.03,46800).astype(np.float32)
    with threadpool_limits(limits=12,user_api='blas'):
        reference,_=ev.patches(x,48000)
    with threadpool_limits(limits=1,user_api='blas'):
        actual,_=ev.patches(x,48000)
    np.testing.assert_allclose(actual,reference,atol=1e-6,rtol=0)


@pytest.mark.parametrize('rate',[16000,44100,48000])
def test_native_windows_match_production_buffer(rate):
    from src.audio import AudioBlock,WindowBuffer
    x=np.random.default_rng(rate).normal(0,.02,rate*2).astype(np.float32)
    actual=list(ev.windows(x,rate))
    expected,_=WindowBuffer(.975,.5).push(AudioBlock(x,rate,0))
    assert len(actual)==len(expected)
    for (start,window),reference in zip(actual,expected):
        assert start==reference.start
        np.testing.assert_array_equal(window,reference.samples)
        mel,_=ev.patches(window,rate)
        # Native 44.1 kHz rounding produces 15601 resampled samples and two patches in production.
        assert mel.shape==(2 if rate==44100 else 1,96,64)


def test_inputs_never_open_final_holdout(monkeypatch):
    original=Path.open
    def guarded(path,*args,**kwargs):
        assert 'holdout' not in str(path).lower()
        assert path.name != 'dataset-manifest.json'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)
    _,rows,_=ev.load_inputs()
    assert len(rows)==820


def test_stored_scores_match_fresh_five_model_inference():
    import hashlib
    import soundfile as sf
    from threadpoolctl import threadpool_limits
    _,rows,_=ev.load_inputs()
    x,rate=sf.read(ev.SOURCE/rows[0]['path'],dtype='float32',always_2d=True)
    _,window=next(ev.windows(ev.mono(x),rate))
    with threadpool_limits(limits=1,user_api='blas'):
        features,_=ev.patches(window,rate)
        with np.load(HERE/'raw/0000.npz') as raw:
            assert hashlib.sha256(features.tobytes()).hexdigest()==str(raw['feature_sha256'][0])
            for m,key in enumerate(ev.MODELS):
                adapter=ev._load_model(key,ev.Settings(),manual_selection=True)
                actual=adapter.infer(features)
                np.testing.assert_allclose(actual,raw['scores'][0,m],atol=1e-6,rtol=0)


def test_all_five_raw_outputs_and_locked_inputs():
    _,rows,_=ev.load_inputs()
    for name,digest in ev.read(HERE/'input-locks.json').items():
        assert ev.sha(ev.ROOT/name)==digest
    for j in ev.read(HERE/'evaluated-records.json')['original_indices']:
        r=rows[j]
        with np.load(HERE/'raw'/f'{j:04d}.npz') as data:
            assert data['scores'].shape[1:]==(5,522)
            assert np.isfinite(data['scores']).all()
            assert str(data['record_id'])==r['record_id']
            assert len(data['feature_sha256'])==len(data['scores'])
    manifests=ev.read(HERE/'model-manifest.json')
    assert len(manifests)==5
    for m in manifests:
        assert m['output']['shape']==[1,522]
        assert ev.sha(ev.ROOT/m['model_path'])==m['sha256']
