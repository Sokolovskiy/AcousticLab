"""Replay existing reference recordings through the application prediction contract."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
import numpy as np
import soundfile as sf
from src.audio import AudioWindow
from src.models.catalog import EXTENDED_DIRECTORY
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.models.manager import sha256

adapters = {p: ExtendedYamnetAdapter(EXTENDED_DIRECTORY, p) for p in ("fp32", "int8")}
paths = sorted((ROOT / "models").glob("*.wav"))
paths += sorted((ROOT / "reports/yamnet_extended/offline_comparison").glob("*.wav"))
records = []
for path in paths:
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    item = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha256(path),
                drone_ground_truth="unknown", models={})
    for precision, adapter in adapters.items():
        clip = adapter.predict(AudioWindow(x, rate, 0, len(x)/rate))
        windows = []
        for start in np.arange(0, len(x)/rate-.975+1e-8, .5):
            prediction = adapter.predict(AudioWindow(x[round(start*rate):round((start+.975)*rate)],
                                                     rate, float(start), float(start+.975)))
            windows.append(dict(start=float(start), end=float(start+.975), score=float(prediction.scores[521])))
        item["models"][precision] = dict(clip_score=float(clip.scores[521]), app_windows=windows,
                                        app_max=max(w["score"] for w in windows))
    records.append(item)
out = Path(__file__).resolve().parent / "reference_records.json"
out.write_text(json.dumps(records, indent=2), encoding="utf-8")
print(json.dumps([{**r, "models": {p: {k:v for k,v in m.items() if k != "app_windows"}
                 for p,m in r["models"].items()}} for r in records], indent=2))
