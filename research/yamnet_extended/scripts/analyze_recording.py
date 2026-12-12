"""Evaluate a user-supplied recording without training or threshold adjustment."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
import csv
import json
import numpy as np
import soundfile as sf
from src.audio import AudioWindow, AudioBlock, WindowBuffer
from src.dsp import resample
from src.models.catalog import EXTENDED_DIRECTORY
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.models.yamnet_improved import ImprovedYamnetAdapter
from src.models.manager import sha256


def top(scores, labels, count=5):
    return [dict(index=int(i), name=labels[i].name, score=float(scores[i]))
        for i in np.argsort(-scores, kind="stable")[:count]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--source-url", required=True)
    args = parser.parse_args()
    out = args.audio.parent
    pcm, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    pcm48 = resample(pcm, rate, 48000)
    windows, _ = WindowBuffer(.975, .5).push(AudioBlock(pcm48, 48000, 0))
    result = dict(source_url=args.source_url, audio_path=str(args.audio.resolve()),
        decoded_sha256=sha256(args.audio), duration=len(pcm)/rate, rate=rate, channels=pcm.shape[1],
        window_seconds=.975, hop_seconds=.5, windows=len(windows),
        label_source="User describes continuous FPV audio; drone subtype not independently verified",
        license="Not established; user-requested inference only; excluded from training/calibration and dataset redistribution",
        model_selection="Frozen experiment models and thresholds; no training or tuning on this recording", models={})
    records = []
    arrays = {}
    for precision in ("fp32", "int8"):
        adapter = ExtendedYamnetAdapter(EXTENDED_DIRECTORY, precision)
        threshold = adapter.metadata["drone_threshold"]
        clip = adapter.predict(AudioWindow(pcm, rate, 0, len(pcm)/rate)).scores
        scores = np.stack([adapter.predict(window).scores for window in windows])
        arrays[precision] = scores
        drone = scores[:, 521]
        chunks = []
        for start in range(0, len(pcm48), 480000):
            end = min(start+480000, len(pcm48))
            prediction = adapter.predict(AudioWindow(pcm48[start:end], 48000, start/48000, end/48000))
            chunks.append(dict(start=start/48000, end=end/48000, drone_score=float(prediction.scores[521]),
                top5=top(prediction.scores, adapter.labels)))
        result["models"][precision] = dict(sha256=adapter.metadata["sha256"], drone_threshold=threshold,
            full_clip_drone_score=float(clip[521]), full_clip_top5=top(clip, adapter.labels),
            live_window_drone=dict(min=float(drone.min()), mean=float(drone.mean()), median=float(np.median(drone)),
                max=float(drone.max()), p05=float(np.percentile(drone, 5)), p95=float(np.percentile(drone, 95)),
                above_frozen_threshold=int(np.sum(drone >= threshold)),
                fraction_above_threshold=float(np.mean(drone >= threshold))), chunks_10s=chunks)
        for window, vector in zip(windows, scores):
            indices = np.argsort(-vector, kind="stable")
            records.append(dict(model=precision, start=window.start, end=window.end,
                drone_score=float(vector[521]), threshold=threshold,
                above_threshold=bool(vector[521] >= threshold), drone_rank=int(np.flatnonzero(indices == 521)[0])+1,
                top_class=adapter.labels[indices[0]].name, top_score=float(vector[indices[0]])))
        print(precision, json.dumps({k:v for k,v in result["models"][precision].items() if k!='chunks_10s'}), flush=True)
    baseline = ImprovedYamnetAdapter(ROOT / "models")
    clip = baseline.predict(AudioWindow(pcm, rate, 0, len(pcm)/rate)).scores
    result["original_improved_int8"] = dict(classes=len(baseline.labels), contains_drone=any(c.mid == "custom:drone" for c in baseline.labels),
        top5=top(clip, baseline.labels))
    with (out / "window_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(out / "all_scores.npz", **arrays)
    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    lines = ["# Перевірка запису з YouTube", "", f"Джерело: {args.source_url}",
        f"Тривалість: {result['duration']:.3f} с. Проаналізовано {len(windows)} вікон 0.975 с із кроком 0.5 с.",
        "Виконано лише інференс заморожених моделей. Навчання й підбір порогів не проводилися.",
        "Ліцензія запису не встановлена; його не включено до навчальних даних і не перевидано як датасет.", "",
        "| Модель | Drone, весь запис | Мін. / середня / макс. оцінка вікна | Поріг | Вікна понад порогом |",
        "|---|---:|---:|---:|---:|"]
    for precision in ("fp32", "int8"):
        entry = result['models'][precision]
        live = entry['live_window_drone']
        lines.append(f"| {precision.upper()} | {entry['full_clip_drone_score']:.6f} | {live['min']:.6f} / {live['mean']:.6f} / {live['max']:.6f} | {entry['drone_threshold']} | {live['above_frozen_threshold']}/{len(windows)} |")
    lines += ["", "Оцінки sigmoid не є перевіреними ймовірностями. Частка вікон понад порогом не є оцінкою якості на незалежному розміченому наборі.",
        "Оригінальна Improved INT8 має 521 категорію й не містить custom:drone.",
        "Деталі: results.json; усі вікна, ранг Drone й провідні класи: window_scores.csv; повні вектори: all_scores.npz."]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
