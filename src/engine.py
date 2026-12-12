from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import replace

import numpy as np

from src.audio import CAPTURE_IDLE_SECONDS, LatestQueue, WindowBuffer
from src.dsp import mono


class InferenceWorker:
    def __init__(self, adapter, on_result, on_error, queue_size=2):
        self.adapter, self.on_result, self.on_error = adapter, on_result, on_error
        self.queue = LatestQueue(queue_size)
        self._context_lock = threading.Lock()
        self._enabled = True
        self.generation = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name=adapter.name, daemon=False)
        self.latencies = deque(maxlen=1000)
        self.thread.start()

    def submit(self, window):
        with self._context_lock:
            if self._enabled:
                self.queue.put((self.generation, window))

    @property
    def enabled(self):
        with self._context_lock:
            return self._enabled

    @enabled.setter
    def enabled(self, enabled):
        with self._context_lock:
            if enabled != self._enabled:
                self.generation += 1
                self._enabled = enabled
                self.queue.clear()

    def run(self):
        while not self.stop_event.is_set():
            try:
                generation, window = self.queue.get()
            except queue.Empty:
                continue
            if not self.enabled:
                self.queue.queue.task_done()
                continue
            try:
                result = replace(self.adapter.predict(window), generation=generation)
                self.latencies.append(result.total_ms)
                if self.enabled and generation == self.generation and not self.stop_event.is_set():
                    self.on_result(result)
            except Exception as exc:
                with self._context_lock:
                    current = generation == self.generation
                    if current:
                        self._enabled = False
                        self.queue.clear()
                if current:
                    self.on_error(f"{self.adapter.name}: {exc}")
            finally:
                self.queue.queue.task_done()

    def close(self):
        self.stop_event.set()
        self.queue.clear()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError(f"Worker did not stop: {self.adapter.name}")


class Engine:
    """One capture queue fans immutable windows out to independent model workers."""

    def __init__(self, adapters, settings, on_result, on_error):
        self.input = LatestQueue(64)
        self.buffer = WindowBuffer(settings.window_seconds, settings.hop_seconds)
        self.workers = [InferenceWorker(a, on_result, on_error, settings.queue_size) for a in adapters]
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.visual = (np.zeros(512, dtype=np.float32), settings.sample_rate, 1)
        self.started_at = time.monotonic()
        self.last_audio_at = None
        self.last_audio_epoch = None
        self.discontinuities = 0
        self.dropped_audio_frames = 0
        self.finish_requested = threading.Event()
        self.capture_finished = threading.Event()
        self.thread = threading.Thread(target=self.run, name="audio-dispatch", daemon=False)
        self.thread.start()

    def push(self, block):
        received = time.monotonic()
        block = replace(block, received_at=received)
        with self.lock:
            self.last_audio_at = received
            self.last_audio_epoch = block.epoch
        self.input.put(block)

    def source_activity(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            received, epoch = self.last_audio_at, self.last_audio_epoch
        if received is None:
            return ("idle" if now - self.started_at >= CAPTURE_IDLE_SECONDS else "waiting"), epoch
        return ("idle" if now - received >= CAPTURE_IDLE_SECONDS else "live"), epoch

    def run(self):
        tail = np.empty(0, dtype=np.float32)
        previous_rate = None
        previous_epoch = None
        while not self.stop_event.is_set():
            try:
                block = self.input.get()
            except queue.Empty:
                if self.finish_requested.is_set():
                    for window in self.buffer.finish():
                        for worker in self.workers:
                            worker.submit(window)
                    self.capture_finished.set()
                    return
                continue
            windows, gap = self.buffer.push(block)
            if gap:
                if previous_rate is not None:
                    self.discontinuities += 1
                self.dropped_audio_frames = self.input.dropped_samples
                tail = np.empty(0, dtype=np.float32)
            self.last_end = block.start_sample + len(block.samples)
            previous_rate, previous_epoch = block.rate, block.epoch
            tail = np.concatenate((tail, mono(block.samples)))[-2 * block.rate:]
            channels = block.samples.shape[1] if block.samples.ndim == 2 else 1
            with self.lock:
                self.visual = tail.copy(), block.rate, channels
            for window in windows:
                for worker in self.workers:
                    worker.submit(window)
            self.input.queue.task_done()

    def snapshot(self):
        with self.lock:
            return self.visual

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("Dispatcher did not stop")
        for worker in self.workers:
            worker.close()
