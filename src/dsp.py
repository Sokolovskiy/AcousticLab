from __future__ import annotations

from math import gcd
import numpy as np
from scipy.signal import resample_poly, stft


def mono(samples):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Audio must be finite mono or frames × channels PCM")
    return np.ascontiguousarray(samples)


def resample(samples, source_rate, target_rate):
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    x = mono(samples)
    if source_rate == target_rate:
        return x.copy()
    factor = gcd(int(source_rate), int(target_rate))
    return resample_poly(x, target_rate // factor, source_rate // factor).astype(np.float32)


def levels(samples):
    x = mono(samples)
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2)) if x.size else 0.0
    peak = np.max(np.abs(x)) if x.size else 0.0
    return float(20 * np.log10(max(rms, 1e-8))), float(20 * np.log10(max(peak, 1e-8)))


def spectrum(samples, rate):
    x = mono(samples)[-8192:]
    if len(x) < 2:
        return np.array([0.0]), np.array([-160.0])
    w = np.hanning(len(x))
    magnitude = np.abs(np.fft.rfft(x * w)) * 2 / max(w.sum(), 1)
    return np.fft.rfftfreq(len(x), 1 / rate), 20 * np.log10(np.maximum(magnitude, 1e-8))


def spectrogram(samples, rate):
    x = mono(samples)
    if len(x) < 512:
        x = np.pad(x, (0, 512 - len(x)))
    f, t, z = stft(x, fs=rate, nperseg=512, noverlap=384, boundary=None)
    return f, t, (20 * np.log10(np.maximum(np.abs(z), 1e-8))).astype(np.float32)
