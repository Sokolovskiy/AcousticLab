from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from src.dsp import mono

CAPTURE_IDLE_SECONDS = 0.5


@dataclass(frozen=True)
class AudioBlock:
    samples: np.ndarray
    rate: int
    start_sample: int
    epoch: int = 0
    discontinuity: bool = False
    received_at: float | None = None


@dataclass(frozen=True)
class AudioWindow:
    samples: np.ndarray
    rate: int
    start: float
    end: float
    epoch: int = 0
    captured_at: float | None = None

    @property
    def key(self):
        return self.epoch, round(self.start, 6), round(self.end, 6)


class LatestQueue:
    """Bounded nonblocking queue which discards the oldest item on overflow."""

    def __init__(self, size=2):
        self.queue = queue.Queue(maxsize=size)
        self.dropped = 0
        self.dropped_samples = 0
        self.lock = threading.Lock()

    def put(self, item):
        with self.lock:
            if self.queue.full():
                discarded = self.queue.get_nowait()
                if isinstance(discarded, AudioBlock):
                    self.dropped_samples += len(discarded.samples)
                self.queue.task_done()
                self.dropped += 1
            self.queue.put_nowait(item)

    def get(self, timeout=0.1):
        return self.queue.get(timeout=timeout)

    def clear(self):
        with self.lock:
            while not self.queue.empty():
                self.queue.get_nowait()
                self.queue.task_done()


class WindowBuffer:
    """Single-owner ring accumulator, reset whenever the source timeline breaks."""

    def __init__(self, seconds=10.0, hop=1.0):
        self.seconds, self.hop = seconds, hop
        self.reset()

    def reset(self):
        self.data = np.empty(0, dtype=np.float32)
        self.rate = self.epoch = self.origin = self.expected = None
        self.next_end = None
        self.last_emitted_end = None
        self.last_received_at = None

    def push(self, block: AudioBlock):
        x = mono(block.samples)
        gap = (self.rate != block.rate or self.epoch != block.epoch or
               self.expected != block.start_sample or block.discontinuity)
        if gap:
            self.reset()
            self.rate, self.epoch, self.origin = block.rate, block.epoch, block.start_sample
            self.next_end = self.origin + round(self.seconds * self.rate)
        self.expected = block.start_sample + len(x)
        self.last_received_at = block.received_at
        self.data = np.concatenate((self.data, x))
        windows = []
        length, hop = round(self.seconds * self.rate), round(self.hop * self.rate)
        while self.next_end <= self.expected:
            start = self.next_end - length
            offset = start - self.origin
            samples = self.data[offset:offset + length].copy()
            samples.flags.writeable = False
            windows.append(AudioWindow(samples, self.rate, start / self.rate,
                                       self.next_end / self.rate, self.epoch,
                                       None if block.received_at is None else
                                       block.received_at - (self.expected - self.next_end) / self.rate))
            self.last_emitted_end = self.next_end
            self.next_end += hop
        keep_from = max(self.origin, self.next_end - length)
        self.data = self.data[keep_from - self.origin:]
        self.origin = keep_from
        return windows, gap

    def finish(self):
        if self.rate is None or not len(self.data):
            return []
        if self.expected == self.last_emitted_end:
            return []
        samples = self.data.copy()
        samples.flags.writeable = False
        return [AudioWindow(samples, self.rate, self.origin / self.rate,
                            self.expected / self.rate, self.epoch, self.last_received_at)]


def input_devices(loopback=False):
    if loopback:
        import pyaudiowpatch as pyaudio
        with pyaudio.PyAudio() as p:
            default = p.get_default_wasapi_loopback() if hasattr(p, "get_default_wasapi_loopback") else None
            return [(int(d["index"]), d["name"], int(d["defaultSampleRate"]),
                     int(d["maxInputChannels"]), bool(default and d["index"] == default["index"]))
                    for d in p.get_loopback_device_info_generator()]
    default = sd.default.device[0]
    return [(i, f'{d["name"]} [{sd.query_hostapis(d["hostapi"])["name"]}]',
             int(d["default_samplerate"]), int(d["max_input_channels"]), i == default)
            for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


class CaptureSource:
    def __init__(self, callback: Callable, device=None, rate=48000, loopback=False, channels=1):
        self.callback, self.device, self.rate = callback, device, rate
        self.loopback, self.channels = loopback, channels
        self.position = 0
        self.stream = self.pa = None
        self.dropped_frames = 0
        self.overflow_events = 0
        self.epoch = 0
        self._last_delivery = None

    def _deliver(self, samples, overflow=False):
        now = time.monotonic()
        resumed = (self.loopback and self._last_delivery is not None and
                   now - self._last_delivery >= CAPTURE_IDLE_SECONDS)
        self._last_delivery = now
        if overflow:
            self.overflow_events += 1
        if overflow or resumed:
            self.epoch += 1
        self.callback(AudioBlock(samples.copy(), self.rate, self.position, self.epoch,
                                 discontinuity=overflow or resumed))
        self.position += len(samples)

    def start(self):
        if self.loopback:
            import pyaudiowpatch as pyaudio
            self.pa = pyaudio.PyAudio()

            def callback(data, count, info, status):
                samples = np.frombuffer(data, dtype=np.float32).reshape(-1, self.channels)
                self._deliver(samples, bool(status))
                return None, pyaudio.paContinue

            try:
                self.stream = self.pa.open(format=pyaudio.paFloat32, channels=self.channels,
                                           rate=self.rate, input=True, input_device_index=self.device,
                                           frames_per_buffer=round(self.rate * 0.05), stream_callback=callback)
            except Exception:
                self.close()
                raise
        else:
            self.stream = sd.InputStream(device=self.device, samplerate=self.rate, channels=1,
                                         dtype="float32", blocksize=round(self.rate * 0.05),
                                         callback=lambda data, n, t, s: self._deliver(data, bool(s)))
            self.stream.start()

    def close(self):
        if self.stream:
            if self.loopback:
                self.stream.stop_stream()
            else:
                self.stream.stop()
            self.stream.close()
            self.stream = None
        if self.pa:
            self.pa.terminate()
            self.pa = None


class FileSource:
    """Paced file decoding with playback, pause, seek, and timeline epochs."""

    def __init__(self, path, callback, playback=True, on_error=None):
        self.path, self.callback, self.playback = str(path), callback, playback
        self.on_error = on_error or (lambda error: None)
        with sf.SoundFile(self.path) as f:
            self.rate, self.channels, self.frames = f.samplerate, f.channels, len(f)
        self.duration, self.position = self.frames / self.rate, 0.0
        self.paused, self.finished = False, False
        self.dropped_frames = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._seek = None
        self.epoch = 0
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="audio-file", daemon=False)
        self.thread.start()

    def seek(self, seconds):
        with self._lock:
            self._seek = min(max(0, int(seconds * self.rate)), self.frames)
            self.epoch += 1

    def _run(self):
        output = None
        try:
            if self.playback:
                output = sd.OutputStream(samplerate=self.rate, channels=self.channels, dtype="float32")
                output.start()
            epoch = 0
            with sf.SoundFile(self.path) as f:
                while not self._stop.is_set():
                    with self._lock:
                        seek, self._seek = self._seek, None
                        if seek is not None:
                            epoch = self.epoch
                    if seek is not None:
                        f.seek(seek)
                        self.position = seek / self.rate
                        if output:
                            output.abort()
                            output.start()
                    if self.paused:
                        self._stop.wait(0.03)
                        continue
                    start = f.tell()
                    data = f.read(round(self.rate * 0.05), dtype="float32", always_2d=True)
                    if not len(data):
                        self.finished = True
                        break
                    before = time.perf_counter()
                    self.callback(AudioBlock(data, self.rate, start, epoch))
                    if output:
                        output.write(data)
                    self.position = f.tell() / self.rate
                    self._stop.wait(max(0, len(data) / self.rate - (time.perf_counter() - before)))
        except Exception as exc:
            self.on_error(str(exc))
        finally:
            if output:
                output.stop()
                output.close()
            self.finished = True

    def close(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Audio file thread did not stop")
