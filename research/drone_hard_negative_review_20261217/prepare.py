"""Score short development recordings and prepare a blinded Drone review queue."""

import argparse
import csv
import importlib.metadata
from pathlib import Path
import shutil
import sys

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.drone_manual_review_20261213.review import (
    PROTOCOL, QtWidgets, ReviewWindow, read, sha, verify, write,
)
from src.audio import AudioBlock, WindowBuffer
from src.config import Settings
from src.models.yamnet_extended import ExtendedYamnetAdapter

QUEUE = ROOT / "research/drone_fp32_readiness_20261216/runs/audit-02/negative-review-queue.csv"
PILOT = ROOT / "research/drone_speech_fp32_pilot_20261217/data-01/development-manifest.json"
MAPPING = ROOT / "research/drone_manual_review_20261213/class-mapping.json"
MODELS = ROOT / "research/yamnet_extended/models"
CANONICAL = MODELS / "yamnet_extended_class_map.csv"
DEFAULT = ROOT / "output/drone-hard-negative-review-20261217"
LOCK = Path(__file__).with_name("selection.json")
INDEX = 521
MIN_SCORE = 0.5


def eligible_sources():
    prior = read(PILOT)
    used_ids = {row["id"] for row in prior}
    used_hashes = {row["sha256"] for row in prior}
    validation_origins = {
        row[key]
        for row in prior if row["split"] == "validation"
        for key in ("group_id", "original_group_id", "previous_group_id", "session_id", "source_recording_id")
        if row.get(key)
    }
    with QUEUE.open(encoding="utf-8", newline="") as stream:
        return [
            row for row in csv.DictReader(stream)
            if row["state"] == "Unknown" and row["admitted"] == "False"
            and float(row["seconds"]) <= 30
            and row["id"] not in used_ids and row["sha256"] not in used_hashes
            and validation_origins.isdisjoint(row[key] for key in ("group", "session", "parent"))
        ]


def score_source(row, adapter):
    source = ROOT / row["path"]
    if sha(source) != row["sha256"]:
        raise ValueError(f"Source audio changed: {row['id']}")
    pcm, rate = sf.read(source, dtype="float32", always_2d=True)
    buffer = WindowBuffer(0.975, 0.5)
    best = None
    for offset in range(0, len(pcm), rate):
        windows, _ = buffer.push(AudioBlock(pcm[offset:offset + rate], rate, offset))
        for window in windows:
            score = float(adapter.predict(window).scores[INDEX])
            if best is None or score > best["score"]:
                best = dict(start=window.start, end=window.end, score=score)
    return best


def measure():
    import tensorflow as tf

    adapter = ExtendedYamnetAdapter(MODELS, "fp32", Settings().tflite_threads)
    if adapter.metadata["model_id"] != "extended_fp32" or len(adapter.labels) != 522 or adapter.labels[INDEX].mid != "custom:drone":
        raise ValueError("Unexpected model or class map")
    sources = eligible_sources()
    selected = []
    for row in sources:
        peak = score_source(row, adapter)
        if peak is not None and peak["score"] >= MIN_SCORE:
            selected.append(dict(record_id=row["id"], **peak))
    if not selected:
        raise ValueError("No eligible recordings reached the minimum score")
    inputs = (QUEUE, PILOT, MAPPING, CANONICAL, MODELS / "model_metadata.json", MODELS / "yamnet_extended_fp32.tflite")
    return dict(model_id="extended_fp32", min_score=MIN_SCORE, scored_recordings=len(sources),
                input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
                dependencies=dict(tensorflow=tf.__version__, **{
                    name: importlib.metadata.version(name) for name in ("numpy", "soundfile", "PySide6")
                }), selected=selected)


def prepare(directory, selection_path):
    if (directory / "queue-lock.json").exists():
        verify(directory)
        return
    selection = read(selection_path)
    for path, expected in selection["input_sha256"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Replay input changed: {path}")
    sources = {row["id"]: row for row in eligible_sources()}
    audio = directory / "audio"
    audio.mkdir(parents=True, exist_ok=False)
    records = []
    for index, peak in enumerate(selection["selected"], 1):
        row = sources[peak["record_id"]]
        source = ROOT / row["path"]
        if peak["score"] < MIN_SCORE or sha(source) != row["sha256"]:
            raise ValueError(f"Unexpected selection or audio: {row['id']}")
        target = audio / f"{index:02d}{source.suffix.lower()}"
        shutil.copy2(source, target)
        info = sf.info(target)
        records.append(dict(
            record_id=row["id"], split="development", source_split="development",
            kind="negative", path=target.relative_to(directory).as_posix(), source_path=row["path"],
            sha256=row["sha256"], source_category="Перевірка присутності Drone",
            family=row["source_hint"], source_group=row["group"], source_session=row["session"],
            source_parent=row["parent"], license=row["license"], source_url=row["source_url"],
            quarantined=False, physical_onset_known=False,
            acoustics=dict(duration_seconds=info.duration, sample_rate=info.samplerate, channels=info.channels),
            original_annotation=dict(clip_states=["Unknown"] * 522, events=[],
                                     provenance="Unreviewed development candidate"),
        ))
    shutil.copy2(MAPPING, directory / "class-mapping.json")
    for split in ("development", "validation"):
        write(directory / f"{split}-manifest.json", dict(
            class_map_sha256=sha(CANONICAL), records=records if split == "development" else [],
        ))
    write(directory / "queue-lock.json", dict(
        protocol=PROTOCOL, records=len(records), negatives=len(records), fpv=0,
        parents={p.relative_to(ROOT).as_posix(): sha(p) for p in (QUEUE, PILOT, MAPPING, CANONICAL)},
        files={name: sha(directory / name) for name in ("development-manifest.json", "validation-manifest.json", "class-mapping.json")},
    ))
    verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--measure", type=Path, metavar="NEW_SELECTION_JSON")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.measure is not None:
        write(args.measure, measure())
        return
    prepare(args.directory, LOCK)
    if not args.prepare:
        app = QtWidgets.QApplication(sys.argv[:1])
        window = ReviewWindow(directory=args.directory)
        window.setWindowTitle("AcousticLab — Drone — ручна перевірка кандидатів")
        window.show()
        sys.exit(app.exec())


if __name__ == "__main__":
    main()
