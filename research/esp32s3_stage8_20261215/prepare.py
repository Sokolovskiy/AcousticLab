"""Deterministic PCM16 fixtures and canonical TensorFlow intermediate reference."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'vendor' / 'yamnet'))
import features
from params import Params
SEED = 20261215
SAMPLES = 15600


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def signals():
    rng = np.random.Generator(np.random.PCG64(SEED))
    t = np.arange(SAMPLES, dtype=np.float64) / 16000
    values = {'silence': np.zeros(SAMPLES)}
    for frequency in [50, 125, 440, 1000, 7490, 7990]:
        values[f'sine_{frequency}'] = .5 * np.sin(2 * np.pi * frequency * t)
    values['mixture'] = sum(.2 * np.sin(2 * np.pi * f * t) for f in [250, 1000, 3500])
    values['white'] = rng.uniform(-.8, .8, SAMPLES)
    white = rng.normal(size=SAMPLES)
    bins = np.fft.rfftfreq(SAMPLES)
    scale = np.zeros_like(bins)
    scale[1:] = 1 / np.sqrt(bins[1:])
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=SAMPLES)
    values['pink'] = .8 * pink / np.max(np.abs(pink))
    impulse = np.zeros(SAMPLES)
    impulse[[0, 199, 399, 8000, 15599]] = [1, -1, 1, -1, 1]
    values['impulse'] = impulse
    values['sweep'] = .8 * np.sin(2 * np.pi * (20 * t + (7900 - 20) / (2 * .975) * t*t))
    for amplitude in [1/32768, .001, .99]:
        values[f'amplitude_{amplitude:g}'] = amplitude * np.sin(2 * np.pi * 997 * t)
    values['dc_positive'] = np.ones(SAMPLES)
    values['dc_negative'] = -np.ones(SAMPLES)
    values['alternating_limits'] = np.tile([-1., 1.], SAMPLES // 2)
    return {name: np.clip(np.rint(x * 32768), -32768, 32767).astype('<i2') for name, x in values.items()}


def reference(pcm):
    x = tf.cast(pcm, tf.float32) / 32768.
    frames = tf.signal.frame(x, 400, 160)
    windowed = frames * tf.signal.hann_window(400, periodic=True)
    fft = tf.signal.rfft(windowed, [512])
    magnitude = tf.abs(fft)
    weights = tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 125., 7500.)
    mel = tf.matmul(magnitude, weights)
    logmel = tf.math.log(mel + .001)
    return dict(normalization=x.numpy(), windowing=windowed.numpy(), fft=tf.stack([tf.math.real(fft), tf.math.imag(fft)], -1).numpy(), magnitude=magnitude.numpy(), mel=mel.numpy(), logmel=logmel.numpy())


def main():
    output = HERE / 'prepared'
    output.mkdir(exist_ok=False)
    inputs = signals()
    manifest = dict(seed=SEED, generator='numpy PCG64', pcm='signed little-endian int16, mono, 16000 Hz, 15600 samples', quantization='rint(x*32768), clip[-32768,32767]', signals={})
    for index, (name, pcm) in enumerate(inputs.items()):
        path = output / f'{index:02d}-{name}.pcm'
        pcm.tofile(path)
        stages = reference(pcm)
        canonical, patches = features.waveform_to_log_mel_spectrogram_patches(tf.cast(pcm, tf.float32)/32768., Params())
        np.testing.assert_array_equal(canonical.numpy(), stages['logmel'])
        assert patches.shape == (1, 96, 64)
        np.savez(output / f'{index:02d}-reference.npz', **stages)
        manifest['signals'][name] = dict(index=index, path=path.name, sha256=sha(path), bytes=path.stat().st_size)
    weights = tf.signal.linear_to_mel_weight_matrix(64,257,16000,125.,7500.).numpy()
    hann = tf.signal.hann_window(400, periodic=True).numpy()
    def array(name, x, dtype='float'):
        data = ','.join(float(v).hex()+'f' if dtype=='float' else str(int(v)) for v in x.ravel())
        return f'static const {dtype} {name}[{x.size}] = {{{data}}};\n'
    header = '#include <stdint.h>\n' + array('hann',hann) + array('mel_weights',weights)
    # Inputs are embedded in flash; no UART transfer occurs inside timed regions.
    offsets=[0]
    bins=[]
    values=[]
    for band in range(64):
        for k in range(257):
            if weights[k,band]!=0:
                bins.append(k)
                values.append(weights[k,band])
        offsets.append(len(bins))
    header += array('pcm_inputs', np.stack(list(inputs.values())), 'int16_t')
    header += f'#define INPUT_COUNT {len(inputs)}\n'
    header += array('mel_offsets',np.array(offsets),'uint16_t')
    header += array('mel_bins',np.array(bins),'uint16_t')
    header += array('mel_values',np.array(values,dtype=np.float32))
    (output/'fixture.h').write_text(header, encoding='ascii')
    save_json(HERE/'input-manifest.json',manifest)
    save_json(HERE/'reference-config.json',dict(samples=SAMPLES, sample_rate=16000, frames=96, frame_length=400, frame_step=160, fft_length=512, mel_bins=64, lower_hz=125, upper_hz=7500, log_offset=.001, window='periodic Hann', spectrum='magnitude', padding='right zero-pad each FFT frame 400->512; no centered framing; no waveform padding for exact 15600', shape=[96,64], order='row-major [time,mel]', application_hop_samples=8000, internal_patch_hop_frames=48, tensorflow=tf.__version__, numpy=np.__version__, sources={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'vendor/yamnet/features.py',ROOT/'vendor/yamnet/params.py']}))
    print(f'Prepared {len(inputs)} deterministic inputs and all reference stages')

if __name__ == '__main__':
    main()
