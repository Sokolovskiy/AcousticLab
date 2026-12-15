"""Analyze raw I2S slots; export unamplified left-channel PCM16."""
import argparse
import hashlib
import json
from pathlib import Path
import wave
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from capture import decode


def pcm24(words):
    """MSB-first 24-bit two's complement occupies bits 31:8 of a 32-bit slot.

    Bottom 8 bits are outside microphone data (SD becomes high impedance).
    Convert via unsigned extraction and explicit sign extension, not a guessed gain.
    """
    unsigned = (np.asarray(words, dtype=np.uint32).astype(np.uint64) // 256).astype(np.int64)
    return np.where(unsigned >= 2**23, unsigned-2**24, unsigned).astype(np.int32)


def pcm16(values):
    """Drop eight least significant PCM24 bits, without gain or normalization."""
    return np.floor_divide(values, 256).astype('<i2')


def metrics(values, scale):
    normalized = values.astype(np.float64)/scale
    return dict(samples=len(values), peak=float(np.max(np.abs(normalized))),
                rms=float(np.sqrt(np.mean(normalized**2))), dc_offset=float(normalized.mean()),
                zero_fraction=float(np.mean(values == 0)),
                clipping_fraction=float(np.mean((values == -scale) | (values == scale-1))))


def analyze(folder):
    # New output directory required: completed research is never overwritten.
    output = folder/'analysis'
    capture = json.loads((folder/'capture.json').read_text())
    raw = (folder/'stereo.s32le').read_bytes()
    wire = (folder/'stream.uart').read_bytes()
    decoded, transport = decode(wire)
    if (hashlib.sha256(raw).hexdigest() != capture['raw_sha256'] or
        hashlib.sha256(wire).hexdigest() != capture['uart_sha256'] or
        decoded != raw or not transport['transport_ok']):
        raise ValueError('Audio evidence integrity failed; original artifacts retained')
    words = np.fromfile(folder/'stereo.s32le', dtype='<u4').reshape(-1, 2)
    if len(words) < 512:
        raise ValueError('At least 512 frames required')
    output.mkdir(exist_ok=False)
    left, right = pcm24(words[:, 0]), pcm24(words[:, 1])
    result = dict(left_pcm24=metrics(left, 2**23), right_pcm24=metrics(right, 2**23),
                  left_pcm16=metrics(pcm16(left), 2**15), transport=capture['transport'],
                  format=dict(word_endianness='little', serial_order='MSB first, Philips one-bit delay',
                              useful_bits='31:8', signed='24-bit two complement',
                              conversion='sign_extend(word // 256); floor_divide(pcm24,256)',
                              authority='INMP441 datasheet + pinned ESP-IDF 32-bit Philips stereo configuration',
                              logic_analyzer_validation=False),
                  clock=dict(sample_rate_hz_configured=16000, ws_hz_calculated=16000,
                             bclk_hz_calculated=1024000, external_clock_measurement=False),
                  left_low_byte_zero_fraction=float(np.mean((words[:, 0] & 255) == 0)),
                  left_low_seven_bits_zero_fraction=float(np.mean((words[:, 0] & 127) == 0)),
                  left_bit7_equals_bit8_fraction=float(np.mean(((words[:, 0] >> 7) & 1) == ((words[:, 0] >> 8) & 1))),
                  left_negative_fraction=float(np.mean(left < 0)),
                  left_positive_fraction=float(np.mean(left > 0)),
                  per_bit_one_fraction=[float(np.mean((words[:,0] >> bit) & 1)) for bit in range(32)],
                  acoustic_test='Uncontrolled automatic capture; not microphone self-noise')
    with wave.open(str(output/'mono.pcm16.wav'), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm16(left).tobytes())
    x = left.astype(np.float64)/2**23
    time_axis = np.arange(len(x))/16000
    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft((x-x.mean())*window)) / (window.sum()/2)
    spectrum[0] /= 2
    if len(x) % 2 == 0:
        spectrum[-1] /= 2
    frequency = np.fft.rfftfreq(len(x), 1/16000)
    result['dominant_ac_frequency_hz'] = float(frequency[1+np.argmax(spectrum[1:])])
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    axes[0].plot(time_axis, x, linewidth=.4)
    axes[0].set(xlabel='Time (s)', ylabel='Amplitude (FS)', title=folder.name)
    axes[1].plot(frequency, 20*np.log10(np.maximum(spectrum, 1e-12)), linewidth=.6)
    axes[1].set(xlabel='Frequency (Hz)', ylabel='Hann FFT amplitude (dBFS)', xlim=(0, 8000))
    _, _, _, mesh = axes[2].specgram(x, NFFT=512, Fs=16000, noverlap=384, cmap='magma')
    fig.colorbar(mesh, ax=axes[2], label='PSD (dBFS/Hz)')
    axes[2].set(xlabel='Time (s)', ylabel='Frequency (Hz)', title='Spectrogram (PSD, dB/Hz)')
    fig.savefig(output/'audio.png', dpi=140)
    plt.close(fig)
    (output/'metrics.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    analyze(parser.parse_args().folder)
