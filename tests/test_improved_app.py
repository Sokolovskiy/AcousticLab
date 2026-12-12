import time
from pathlib import Path
import numpy as np
import pytest
from src.config import ROOT,Settings
from src.audio import AudioWindow
from src.models.yamnet_improved import ImprovedYamnetAdapter,MODEL_SHA256,ensure_improved_cache,DIRECTORY,MODEL
from src.models.manager import sha256


def test_custom_cache_gets_the_pinned_improved_model_and_rejects_corruption(tmp_path,monkeypatch):
    folder=ensure_improved_cache(tmp_path)
    assert folder==tmp_path/DIRECTORY
    assert sha256(folder/MODEL)==MODEL_SHA256
    adapter=ImprovedYamnetAdapter(tmp_path)
    assert adapter.name=='YAMNet INT8'
    assert adapter.metadata['precision']=='INT8' and adapter.metadata['bytes']==4044176
    assert adapter.metadata['sha256']==MODEL_SHA256
    monkeypatch.setattr('src.models.yamnet_improved.MODEL_SHA256','0'*64)
    with pytest.raises(ValueError,match='checksum'):
        ensure_improved_cache(ROOT/'models')


def test_gui_loads_improved_int8_without_initializing_fp32(app,monkeypatch,tmp_path):
    from src.ui.main_window import MainWindow
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    from src.models.efficientat import EfficientATAdapter
    def forbid(*args,**kwargs):raise AssertionError('FP32 YAMNet must not initialize in the application')
    monkeypatch.setattr(YamnetFP32Adapter,'__init__',forbid)
    monkeypatch.setattr(EfficientATAdapter,'__init__',forbid)
    settings=Settings(yamnet_live_threshold=.085)
    window=MainWindow(settings,auto_load=False)
    window.model_choice.setCurrentIndex(window.model_choice.findData('improved'))
    errors=[];monkeypatch.setattr(window,'show_error',errors.append)
    window.load_models()
    deadline=time.monotonic()+25
    while window.tasks and time.monotonic()<deadline:
        app.processEvents();time.sleep(.01)
    try:
        assert not errors and not window.tasks
        assert len(window.adapters)==1
        adapter=window.adapters[0]
        assert isinstance(adapter,ImprovedYamnetAdapter)
        assert adapter.metadata['sha256']==MODEL_SHA256
        assert 'Live threshold 0.085' in window.panels[0].threshold_note.text()
        w=AudioWindow(np.zeros(46800,dtype=np.float32),48000,0,.975)
        prediction=adapter.predict(w)
        window.receive(window.session,prediction)
        assert window.latest[0] is prediction
        d=window.panels[0].detection_policy.decide(adapter,w)
        np.testing.assert_allclose(d.thresholds,.085)
        assert d.profile_active and d.calibrated.sum()==103
        assert window.panels[0].results.rowCount()==min(5,int(np.count_nonzero(prediction.scores>=.085)))
        assert len(window.panels)==len(window.mel_images)==1
        assert 'Comparison' not in [window.tabs.tabText(i) for i in range(window.tabs.count())]
        assert window.bench_table.columnCount()==2
        assert window.ready_for_research()
        from src.research import benchmark,evaluate
        measured=benchmark(window.adapters,w,repeats=3,warmup=1)
        window.show_benchmark(measured)
        assert list(measured['models'])==['YAMNet INT8']
        import json,soundfile as sf
        sf.write(tmp_path/'silence.wav',np.zeros(15600,dtype=np.float32),16000)
        silence=next(c.mid for c in adapter.labels if c.name=='Silence')
        annotation=tmp_path/'annotations.json'
        annotation.write_text(json.dumps([dict(file='silence.wav',mids=[silence])]))
        evaluated=evaluate(window.adapters,annotation)
        window.show_evaluation(evaluated)
        assert list(evaluated['models'])==['YAMNet INT8']
        assert window.eval_metrics.rowCount()==521
        from src.ui.settings_dialog import SettingsDialog
        from PySide6.QtWidgets import QTabWidget,QLabel
        dialog=SettingsDialog(settings)
        tabs=dialog.findChild(QTabWidget)
        assert 'EfficientAT' not in [tabs.tabText(i) for i in range(tabs.count())]
        assert 'torch_threads' not in dialog.fields
        assert 'efficientat_live_threshold' not in dialog.fields
        assert all('EfficientAT' not in label.text() and 'MN04' not in label.text() for label in window.findChildren(QLabel))
        dialog.close()
    finally:
        window.close();app.processEvents()
