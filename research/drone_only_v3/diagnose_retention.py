"""Audit legacy Drone retention separately from public-data development metrics."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import csv
import json
import numpy as np
import soundfile as sf
from scipy.special import expit
from src.models.yamnet import patches
from src.models.yamnet_extended import ExtendedYamnetAdapter
from research.drone_only_v3.protocol import LAB, CONFIG, digest, write_json
from research.drone_only_v3.train import build_reference, BASE


def main():
    out = LAB / "retention"
    out.mkdir(exist_ok=True)
    manifest = list(csv.DictReader((ROOT / "research/yamnet_extended/datasets/datasets_manifest.csv").open(encoding="utf-8")))
    inputs = [dict(path="research/yamnet_extended/datasets/processed/" + r["original_filename"],
                   category=r["labels"], split=r["split"], semantics="legacy weak source-category label; not independently timed")
              for r in manifest]
    inputs += [dict(path="models/" + name, category="reference", split="development", semantics="Drone ground truth unknown")
               for name in ("speech_whistling2.wav", "metro_station-paris.wav")]
    mel, windows = [], []
    for row in inputs:
        x, rate = sf.read(ROOT / row["path"], dtype="float32", always_2d=True)
        row["sha256"] = digest(ROOT / row["path"])
        for i in range(max(0, int(np.floor((len(x)/rate-.975+1e-9)/.5))+1)):
            start, end = i*.5, i*.5+.975
            features, _ = patches(x[round(start*rate):round(end*rate)], rate)
            assert len(features) == 1
            mel.append(features[0])
            windows.append(dict(path=row["path"], category=row["category"], start=start, end=end, original_split=row["split"]))
    mel = np.asarray(mel)
    _, extractor = build_reference()
    embeddings = np.concatenate([extractor(mel[i:i+32], training=False).numpy() for i in range(0, len(mel), 32)])
    bundles = dict(baseline=BASE, candidate=LAB / "runs/public-20261212/candidates/C-0.01")
    scores, checks = {}, {}
    for name, bundle in bundles.items():
        column = np.load(bundle / "drone_column.npz")
        scores[name] = expit(embeddings @ column["kernel"] + column["bias"])
        adapter = ExtendedYamnetAdapter(bundle, "fp32")
        indices = np.unique(np.linspace(0, len(mel)-1, 30).astype(int))
        actual = np.array([adapter.infer(mel[i:i+1])[521] for i in indices])
        error = float(np.max(np.abs(actual-scores[name][indices])))
        assert error < 1e-5
        checks[name] = error
    summary = dict(threshold=CONFIG["thresholds"]["fp32"], semantics="Development retention audit; legacy labels remain weak; no independent test",
                   head_verification_max_abs_error=checks, categories={})
    for category in sorted({w["category"] for w in windows}):
        mask = np.array([w["category"] == category for w in windows])
        summary["categories"][category] = dict(windows=int(mask.sum()), **{
            name: dict(above_threshold=int(sum(values[mask] >= .781)), mean=float(values[mask].mean()),
                       maximum=float(values[mask].max())) for name, values in scores.items()})
    np.savez_compressed(out / "features.npz", mel=mel, embeddings=embeddings, **scores)
    write_json(out / "windows.json", windows)
    write_json(out / "sources.json", inputs)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
