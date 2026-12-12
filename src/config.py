from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    sample_rate: int = 48000
    window_seconds: float = 0.975
    hop_seconds: float = 0.5
    plot_fps: int = 20
    torch_threads: int = 2
    tflite_threads: int = 2
    queue_size: int = 1
    threshold: float = 0.3
    live_calibration: bool = True
    yamnet_live_threshold: float = 0.3
    efficientat_live_threshold: float = 0.3
    playback: bool = True
    cache_dir: str = str(ROOT / "models")
    yamnet_variant: str = "improved"

    def validate(self):
        if self.yamnet_variant not in ("improved", "fp32", "verified", "published"):
            raise ValueError("Unknown YAMNet variant")
        if self.sample_rate not in (16000, 32000, 44100, 48000, 96000):
            raise ValueError("Unsupported capture sample rate")
        if not 0.975 <= self.window_seconds <= 30 or not 0.1 <= self.hop_seconds <= self.window_seconds:
            raise ValueError("Window must be 0.975–30 seconds; hop must be 0.1 seconds to window length")
        if not 1 <= self.queue_size <= 8 or not 1 <= self.plot_fps <= 60:
            raise ValueError("Queue size must be 1–8; plot FPS must be 1–60")
        if not 1 <= self.torch_threads <= 32 or not 1 <= self.tflite_threads <= 32:
            raise ValueError("Thread counts must be 1–32")
        if not 0 < self.threshold < 1:
            raise ValueError("Threshold must be between zero and one")
        if not isinstance(self.live_calibration, bool):
            raise ValueError("Live calibration must be enabled or disabled")
        if not all(0 < t < 1 for t in (self.yamnet_live_threshold, self.efficientat_live_threshold)):
            raise ValueError("Live thresholds must be between zero and one")

    @staticmethod
    def default_path():
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AcousticModelLab" / "settings.json"

    @classmethod
    def load(cls, path=None):
        path = Path(path or cls.default_path())
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        result = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        result.yamnet_variant = "improved"
        result.validate()
        return result

    def save(self, path=None):
        self.validate()
        path = Path(path or self.default_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        temp.replace(path)
