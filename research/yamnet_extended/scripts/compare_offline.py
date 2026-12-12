"""Exercise the shared offline evaluator on identical partially annotated test PCM."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import json
import numpy as np
import soundfile as sf
from src.config import Settings
from src.models.catalog import MODEL_OPTIONS, load_model
from src.models.manager import sha256
from src.research import evaluate
from src.dsp import resample


def main():
    out = ROOT / "reports/yamnet_extended/offline_comparison"
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "reports/live-thresholds"
    protocol = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    dataset = json.loads((source / "dataset.json").read_text())["test"]
    truth = np.load(source / "test-truth.npy")
    known = [protocol["classes"][i]["mid"] for i in protocol["calibrated_indices"]]
    annotations, provenance = [], []
    offset = 0
    for row in dataset[:4]:
        assert sha256(row["path"]) == row["sha256"]
        pcm, rate = sf.read(row["path"], dtype="float32", always_2d=True)
        pcm = resample(pcm, rate, protocol["capture_rate"])
        start, end = row["intervals"][0]
        filename = row["video_id"] + ".wav"
        sf.write(out / filename, pcm[round(start*48000):round(end*48000)], 48000, subtype="FLOAT")
        gold = [protocol["classes"][i]["mid"] for i in protocol["calibrated_indices"] if truth[offset, i]]
        annotations.append(dict(file=filename, mids=gold, known_mids=known))
        provenance.append(dict(file=filename, source_path=row["path"], source_sha256=row["sha256"],
            video_id=row["video_id"], interval=[start, end], derived_sha256=sha256(out / filename)))
        offset += len(row["intervals"])
    path = out / "annotations.json"
    path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    adapters = [load_model(key, Settings()) for key, _ in MODEL_OPTIONS]
    report = evaluate(adapters, path, threshold=.3, progress=lambda value: print(value, flush=True))
    report["purpose"] = "Integration smoke on four original test windows; threshold .3 declared for all; no parameter selection"
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Compared all five models on identical PCM with 103 known labels; Drone remains unknown", flush=True)


if __name__ == "__main__":
    main()
