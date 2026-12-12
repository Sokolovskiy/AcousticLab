from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.audio import AudioWindow


@dataclass(frozen=True)
class ClassLabel:
    index: int
    mid: str
    name: str


def load_labels(path, count=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        labels = [ClassLabel(int(r["index"]), r["mid"], r["display_name"]) for r in csv.DictReader(f)]
    count = len(labels) if count is None else count
    if count == 0 or len(labels) != count or [c.index for c in labels] != list(range(count)):
        raise ValueError("Class map is incomplete or out of order")
    if len({c.mid for c in labels}) != count:
        raise ValueError("Duplicate AudioSet MID")
    return labels


@dataclass
class Prediction:
    model: str
    window: AudioWindow
    scores: np.ndarray
    preprocessing_ms: float
    inference_ms: float
    completed: float
    mel: np.ndarray
    padding_seconds: float = 0.0
    queue_ms: float = 0.0
    generation: int = 0

    @property
    def total_ms(self):
        return self.preprocessing_ms + self.inference_ms

    def top(self, k=5):
        return np.argsort(-self.scores, kind="stable")[:k]


class Adapter:
    name: str
    labels: list[ClassLabel]
    metadata: dict

    def predict(self, window: AudioWindow):
        started = time.monotonic()
        begin = time.perf_counter()
        features, padding = self.preprocess(window.samples, window.rate)
        prepared = time.perf_counter()
        scores = np.asarray(self.infer(features), dtype=np.float32)
        end = time.perf_counter()
        if scores.shape != (len(self.labels),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid output from {self.name}")
        if np.min(scores) < -1e-5 or np.max(scores) > 1 + 1e-5:
            raise ValueError("Expected independent sigmoid scores")
        mel = self.mel_image(features)
        return Prediction(self.name, window, scores, (prepared - begin) * 1000,
                          (end - prepared) * 1000, time.monotonic(), mel, padding,
                          max(0, (started - window.captured_at) * 1000) if window.captured_at is not None else 0.0)
