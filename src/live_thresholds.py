"""Apply a validated live threshold only to its supported classes and protocol."""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.config import ROOT
from src.models.manager import sha256

PROFILE_PATH=ROOT/'profiles/live-thresholds.json'
WEIGHTS={'YAMNet FP32':'yamnet-reference.h5',
         'YAMNet INT8':'yamnet-live-improved-int8/yamnet-google-verified-int8.tflite',
         'EfficientAT MN04':'mn04_as_mAP_432.pt'}


@dataclass
class DetectionDecision:
    thresholds: np.ndarray
    calibrated: np.ndarray
    profile_active: bool
    note: str
    sources: tuple[str, ...] = ()

    def threshold_source(self, index):
        if self.sources:
            return self.sources[index]
        return "Validated live" if self.calibrated[index] else "Manual"

    def accepted(self,scores):
        return np.asarray(scores)>=self.thresholds


class LiveThresholdPolicy:
    def __init__(self,settings,profile_path=PROFILE_PATH):
        self.settings=settings
        self.profile=None
        self.verified={}
        try:
            data=json.loads(Path(profile_path).read_text(encoding='utf-8'))
            if data['version']!=1 or not data['classes'] or not data['models']:
                raise ValueError('Invalid live threshold profile')
            if (data['capture_rate']<=0 or data['window_seconds']<=0 or data['hop_seconds']<=0
                    or not all(isinstance(mid,str) for mid in data['classes'])):
                raise ValueError('Invalid live protocol')
            for name,model in data['models'].items():
                if name not in WEIGHTS or not 0<model['threshold']<1 or not model['holdout_improved']:
                    raise ValueError('Unverified model threshold')
                if len(model['weights_sha256'])!=64:
                    raise ValueError('Missing weight fingerprint')
                int(model['weights_sha256'],16)
            self.profile=data
        except (OSError,ValueError,KeyError,TypeError):
            pass

    def configured_note(self,adapter):
        context=SimpleNamespace(rate=self.settings.sample_rate,start=0,end=self.settings.window_seconds)
        return self.decide(adapter,context).note

    def decide(self,adapter,window):
        metadata = getattr(adapter, 'metadata', {})
        if metadata.get('offline_only') or metadata.get('drone_threshold') is not None:
            thresholds = np.full(len(adapter.labels), 0.3, dtype=np.float32)
            for label in adapter.labels:
                if label.mid == 'custom:drone':
                    thresholds[label.index] = adapter.metadata.get('drone_threshold') or 0.5
            return DetectionDecision(thresholds, np.zeros(len(adapter.labels), dtype=bool), False,
                f"Experimental Drone threshold {metadata.get('drone_threshold') or 0.5:.3f} · clip validation; short-window/live quality unvalidated",
                tuple("Experimental clip validation" if label.mid == 'custom:drone' else
                      "Experimental default" for label in adapter.labels))
        setting='yamnet_live_threshold' if adapter.name.startswith('YAMNet') else 'efficientat_live_threshold'
        manual=float(getattr(self.settings,setting))
        thresholds=np.full(len(adapter.labels),manual,dtype=np.float32)
        calibrated=np.zeros(len(adapter.labels),dtype=bool)
        base=f'Manual threshold {manual:.3f}'
        p=self.profile
        if not self.settings.live_calibration or p is None or adapter.name not in p['models']:
            return DetectionDecision(thresholds,calibrated,False,base)
        valid=(window.rate==p['capture_rate'] and
               abs((window.end-window.start)-p['window_seconds'])<=1/window.rate and
               abs(self.settings.window_seconds-p['window_seconds'])<1e-9 and
               abs(self.settings.hop_seconds-p['hop_seconds'])<1e-9)
        if not valid:
            return DetectionDecision(thresholds,calibrated,False,
                base+f" · live profile needs {p['window_seconds']:g} s / {p['hop_seconds']:g} s / {p['capture_rate']} Hz")
        if adapter.name not in self.verified:
            path=Path(self.settings.cache_dir)/WEIGHTS[adapter.name]
            expected=p['models'][adapter.name]['weights_sha256']
            self.verified[adapter.name]=path.exists() and sha256(path)==expected
            loaded_sha=getattr(adapter,'metadata',{}).get('sha256')
            if loaded_sha is not None:
                self.verified[adapter.name] &= loaded_sha==expected
        if not self.verified[adapter.name]:
            return DetectionDecision(thresholds,calibrated,False,base+' · live profile weights do not match')
        scope=set(p['classes'])
        calibrated=np.array([c.mid in scope for c in adapter.labels],dtype=bool)
        threshold=p['models'][adapter.name]['threshold']
        thresholds[calibrated]=threshold
        return DetectionDecision(thresholds,calibrated,True,
            f'Live threshold {threshold:.3f} · {int(calibrated.sum())} validated classes · other classes {manual:.3f}')
