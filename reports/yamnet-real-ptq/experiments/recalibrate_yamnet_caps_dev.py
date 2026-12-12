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
    out = ROOT / "reports/yamnet-real-ptq-caps-dev"
    out.mkdir(parents=True, exist_ok=True)
    calibration = download_subset(ROOT / "models/validation/calibration-fold2", fold=2, per_category=2)
    holdout = download_subset(ROOT / "models/validation/development-fold1", fold=1)
    assert not ({r["src_file"] for r in calibration} & {r["src_file"] for r in holdout})
    plan = {"calibration": calibration, "holdout": holdout,
            "selection": "Fold 2: first two filenames per class; fold 3: first one per class; fixed before inference",
            "source_disjoint": True, "live_seconds": 0.975, "hop_seconds": 0.5,
            "promotion_rule": "Both clip/live Top1 and Top5 improve; both top5-union MAEs at least 20% lower; max errors do not increase",
            "test_set_used_for_calibration": False}
    (out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    baseline_hash = sha256(ROOT / "models/yamnet-google-verified-int8.tflite")
    baseline = YamnetAdapter(ROOT / "models")
    p = params.Params()
    ref = yamnet.yamnet_frames_model(p)
    original = verify_asset(ROOT / "models", "yamnet-reference.h5")
    ref.load_weights(str(original))
    from scripts.yamnet_activation_caps import capped_head as equalized_head
    from src.models.yamnet import patches
    observer=tf.lite.Interpreter(model_path=str(ROOT/'reports/yamnet-float-debug.tflite'),experimental_preserve_all_tensors=True)
    observer.allocate_tensors()
    ops=observer._get_ops_details()
    maxima=[None]*27
    for row in calibration:
        audio,sr=sf.read(row['path'],dtype='float32')
        values,_=patches(audio,sr)
        for pos in [0,2,4,6,9]:
            observer.set_tensor(observer.get_input_details()[0]['index'],values[pos:pos+1]);observer.invoke()
            for index in range(27):
                value=observer.get_tensor(ops[index+1]['outputs'][0]); maximum=np.max(abs(value),axis=(0,1,2))
                maxima[index]=maximum if maxima[index] is None else np.maximum(maxima[index],maximum)
    head = equalized_head(ref,maxima)
    check_input = tf.keras.Input(batch_size=1, shape=(96,64))
    check_output, _ = yamnet.yamnet(check_input,p)
    check_head = tf.keras.Model(check_input,check_output)
    check_head.set_weights(ref.get_weights())
    data = []
    for row in calibration:
        x, sr = sf.read(row["path"], dtype="float32")
        x = resample(x, sr, 16000)
        _, mel = features.waveform_to_log_mel_spectrogram_patches(features.pad_waveform(x, p), p)
        mel = mel.numpy()
        for index in np.unique(np.linspace(0, len(mel) - 1, 5).astype(int)):
            data.append(mel[index:index + 1])
    errors = [float(np.max(np.abs(head(v,training=False).numpy()-check_head(v,training=False).numpy()))) for v in data[::50]]
    print('FP32 equalization max error',max(errors),flush=True)
    assert max(errors)<0.0001
    print(f"Converting with {len(data)} real calibration patches; no held-out data", flush=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(head)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([patch] for patch in data)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    raw = converter.convert()
    (out / "raw-real.tflite").write_bytes(raw)
    candidate_dir = ROOT / "models/candidate-real-ptq-caps"
    candidate_dir.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "models/yamnet_class_map.csv", candidate_dir / "yamnet_class_map.csv")
    dest = candidate_dir / "yamnet-google-verified-int8.tflite"
    manifest = write_verified_model(dest, raw, {
        "source_sha256": sha256(original), "parameters": head.count_params(),
        "calibration": f"{len(data)} Google Mel patches from 100 ESC-50 fold-2 recordings",
        "calibration_manifest": str(out / "plan.json"), "license": "Apache-2.0 weights",
        "weight_transfer": "Exact array equality before PTQ; no training",
        "tensorflow": tf.__version__})
    manifest.update(name="Google YAMNet Mel INT8 · real-audio PTQ v3", conversion_version=3)
    dest.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "raw-real.tflite").replace(dest)
    manifest["sha256"] = sha256(dest)
    dest.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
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
              "calibration_patches": len(data), "source_disjoint": True, "rows": rows}
    np.savez_compressed(out / "scores.npz", **{k: np.array(v) for k, v in arrays.items()})
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


def promote_validated():
    """Install only the frozen candidate that passed the recorded held-out rule."""
    report = json.loads((ROOT / "reports/yamnet-real-ptq/results.json").read_text())
    if not report["improved_under_predeclared_rule"] or not report["source_disjoint"]:
        raise ValueError("Candidate did not pass held-out promotion criteria")
    cache = ROOT / "models"
    candidate = cache / "candidate-real-ptq-caps/yamnet-google-verified-int8.tflite"
    if sha256(candidate) != report["candidate_sha256"]:
        raise ValueError("Candidate changed since held-out validation")
    destination = cache / candidate.name
    if sha256(destination) == report["candidate_sha256"]:
        print("Validated v3 is already installed")
        return
    if sha256(destination) != report["baseline_sha256"]:
        raise ValueError("Production baseline changed; refusing to overwrite another model")
    archive = cache / "archive" / report["baseline_sha256"][:12]
    archive.mkdir(parents=True, exist_ok=True)
    for path in (destination, destination.with_suffix(".json")):
        shutil.copy2(path, archive / path.name)
    for source in (candidate, candidate.with_suffix(".json")):
        temporary = cache / (source.name + ".pending")
        shutil.copy2(source, temporary)
        temporary.replace(cache / source.name)
    print("Installed validated real-audio PTQ v3; previous model archived", flush=True)


if __name__ == "__main__":
    if "--promote-validated" in sys.argv:
        promote_validated()
    else:
        main()
