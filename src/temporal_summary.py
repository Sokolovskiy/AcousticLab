"""Experimental score summary, independent of model adapters and raw predictions."""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Summary:
    count: int
    preliminary: bool
    index: int | None
    means: np.ndarray
    support: np.ndarray


class TemporalSummary:
    seconds = 3.0

    def __init__(self, labels):
        self.labels = tuple(labels)
        self.clear()

    def clear(self):
        self.entries = deque()
        self.context = None
        self.first_end = self.last_end = None

    def accepts(self, prediction):
        context = (prediction.window.epoch, prediction.generation)
        if self.context is None:
            return True
        if context != self.context:
            return all(new >= old for new, old in zip(context, self.context))
        return prediction.window.end > self.last_end

    def add(self, prediction):
        if not self.accepts(prediction):
            return False
        scores = np.array(prediction.scores, copy=True)
        if scores.shape != (len(self.labels),) or not np.isfinite(scores).all():
            raise ValueError("Invalid summary scores")
        context = (prediction.window.epoch, prediction.generation)
        if context != self.context:
            self.clear()
            self.context = context
        end = prediction.window.end
        if self.first_end is None:
            self.first_end = end
        self.last_end = end
        scores.setflags(write=False)
        self.entries.append((end, scores))
        while self.entries and self.entries[0][0] <= end - self.seconds:
            self.entries.popleft()
        return True

    def result(self, thresholds):
        count = len(self.entries)
        if not count:
            return Summary(0, True, None, np.zeros(len(self.labels)), np.zeros(len(self.labels), dtype=int))
        scores = np.stack([scores for _, scores in self.entries])
        means = scores.mean(axis=0, dtype=np.float64)
        support = (scores >= thresholds).sum(axis=0)
        confirmed = np.flatnonzero((means >= thresholds) & (support >= max(2, (count + 1) // 2)))
        index = int(confirmed[np.argmax(means[confirmed])]) if len(confirmed) else None
        return Summary(count, self.last_end - self.first_end < self.seconds, index, means, support)
