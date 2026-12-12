"""Real-audio PTQ with a source-disjoint, frozen held-out comparison."""
import os
import sys
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import soundfile as sf
import tensorflow as tf
from src.audio import AudioWindow
from src.dsp import resample
from src.models.manager import sha256, verify_asset
from src.models.yamnet import YamnetAdapter
from scripts.prepare_yamnet import write_verified_model
from scripts.validate_yamnet_real_audio import download_subset, summarize, row_metrics
from vendor.yamnet import params, features, yamnet


def main():
    out=ROOT/'reports/yamnet-real-ptq-final'
    out.mkdir(parents=True,exist_ok=True)
    calibration=download_subset(ROOT/'models/validation/calibration-fold2',fold=2,per_category=2)
    holdout=download_subset(ROOT/'models/validation/holdout-fold4',fold=4)
    assert not ({r['src_file'] for r in calibration}&{r['src_file'] for r in holdout})
    assert not ({r['sha256'] for r in calibration}&{r['sha256'] for r in holdout})
    (out/'plan.json').write_text(json.dumps({'calibration':calibration,'holdout':holdout,'holdout_fold':4,'candidate_frozen_sha256':sha256(ROOT/'models/candidate-real-ptq-smooth/yamnet-google-verified-int8.tflite'),'selection':'Method selected on development fold 1; fold 4 unseen before this evaluation','promotion_rule':'Top1 and Top5 improve in both modes; top5-union MAE at least 20 percent lower; max errors not higher'},indent=2))
    baseline_hash=sha256(ROOT/'models/yamnet-google-verified-int8.tflite')
    baseline=YamnetAdapter(ROOT/'models')
    p=params.Params()
    ref=yamnet.yamnet_frames_model(p)
    ref.load_weights(str(ROOT/'models/yamnet-reference.h5'))
    candidate_dir=ROOT/'models/candidate-real-ptq-smooth'
    dest=candidate_dir/'yamnet-google-verified-int8.tflite'
    candidate = YamnetAdapter(candidate_dir)
    arrays = {k: [] for k in ("fp_clip", "old_clip", "new_clip", "fp_live", "old_live", "new_live")}
    rows = []
    for number, row in enumerate(holdout, 1):
        x, sr = sf.read(row["path"], dtype="float32")
        wave = resample(x, sr, 16000)
        for mode, windows in [("clip", [(0, wave)]),
                              ("live", [(s, wave[s:s + 15600]) for s in range(0, len(wave) - 15599, 8000)])]:
            for start, chunk in windows:
                f = ref(chunk, training=False)[0].numpy().mean(0)
                w = AudioWindow(chunk, 16000, start / 16000, (start + len(chunk)) / 16000)
                old, new = baseline.predict(w).scores, candidate.predict(w).scores
                for key, value in (("fp", f), ("old", old), ("new", new)):
                    arrays[f"{key}_{mode}"].append(value)
                rows.append({"file": row["filename"], "category": row["category"], "mode": mode,
                             "start": start / 16000, "baseline": row_metrics(f, old), "candidate": row_metrics(f, new)})
        if number % 5 == 0:
            print(f"Held-out evaluation {number}/50", flush=True)
    summary = {}
    for mode in ("clip", "live"):
        summary[mode] = {"baseline": summarize(arrays[f"fp_{mode}"], arrays[f"old_{mode}"]),
                         "candidate": summarize(arrays[f"fp_{mode}"], arrays[f"new_{mode}"])}
    improved = all(
        s["candidate"]["top1_agreement"] > s["baseline"]["top1_agreement"] and
        s["candidate"]["top5_mean_overlap"] > s["baseline"]["top5_mean_overlap"] and
        s["candidate"]["top5_union_mae"] <= s["baseline"]["top5_union_mae"] * 0.8 and
        s["candidate"]["max_abs_error"] <= s["baseline"]["max_abs_error"]
        for s in summary.values())
    assert sha256(ROOT / "models/yamnet-google-verified-int8.tflite") == baseline_hash
    report = {"summary": summary, "improved_under_predeclared_rule": improved,
              "baseline_sha256": baseline_hash, "candidate_sha256": sha256(dest),
              "calibration_patches": 500, "source_disjoint": True, "rows": rows}
    np.savez_compressed(out / "scores.npz", **{k: np.array(v) for k, v in arrays.items()})
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


if __name__=="__main__": main()
