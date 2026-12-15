"""Validate original Stage 9 transport and analyze unamplified signed PCM24."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STAGE9 = HERE.parent / 'esp32s3_stage9_20261215'
sys.path.insert(0, str(STAGE9))
from capture import decode
from analyze import pcm24

FS = 16000
SCALE = 2**23


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def load_capture(folder):
    """Fail closed on corrupt, incomplete, stopped or wrong-duration evidence."""
    meta = json.loads((folder/'capture.json').read_text(encoding='utf-8'))
    raw = (folder/'stereo.s32le').read_bytes()
    wire = (folder/'stream.uart').read_bytes()
    decoded, stats = decode(wire)
    if (sha(folder/'stereo.s32le') != meta['raw_sha256'] or
        sha(folder/'stream.uart') != meta['uart_sha256'] or decoded != raw or
        not stats['transport_ok'] or stats['stop_reason'] != 0 or
        stats['frames'] != 160000 or meta['requested_frames'] != 160000 or
        len(raw) != 160000*8):
        raise ValueError('Capture integrity or duration failed')
    words = np.frombuffer(raw, dtype='<u4').reshape(-1, 2)
    return pcm24(words[:, 0]), words, stats


def spectrum(values):
    x = np.asarray(values, dtype=np.float64)/SCALE
    window = np.hanning(len(x))
    transform = np.fft.rfft((x-x.mean())*window)
    amplitude = np.abs(transform)*2/window.sum()
    power = np.abs(transform)**2/(len(x)*np.sum(window**2))
    power[1:-1] *= 2
    amplitude[[0, -1]] /= 2
    return np.fft.rfftfreq(len(x), 1/FS), amplitude, power


def peak_frequency(frequency, amplitude):
    index = 1+int(np.argmax(amplitude[1:-1]))
    logs = np.log(np.maximum(amplitude[index-1:index+2], 1e-300))
    delta = .5*(logs[0]-logs[2])/(logs[0]-2*logs[1]+logs[2])
    return float(frequency[index]), float(frequency[index]+delta*(frequency[1]-frequency[0]))


def measure(values):
    values = np.asarray(values)
    if len(values) != 160000 or np.any(values < -SCALE) or np.any(values >= SCALE):
        raise ValueError('Expected ten nominal seconds of signed PCM24')
    x = values.astype(np.float64)/SCALE
    if np.std(x) == 0:
        raise ValueError('No AC signal')
    frequency, amplitude, power = spectrum(values)
    peak_bin, fundamental = peak_frequency(frequency, amplitude)
    harmonics = []
    for order in range(1, int((FS/2-2)//fundamental)+1):
        mask = np.abs(frequency-order*fundamental) <= 2
        band_power = float(power[mask].sum())
        harmonics.append(dict(order=order, center_hz=order*fundamental,
                              peak_bin_hz=float(frequency[mask][np.argmax(amplitude[mask])]),
                              band_rms_fs=band_power**.5, band_power_fs2=band_power))
    base = harmonics[0]['band_power_fs2']
    for row in harmonics:
        row['band_db_relative_fundamental'] = float(10*np.log10(max(row['band_power_fs2'], 1e-300)/base))
    peak = float(np.max(np.abs(x)))
    blocks = values.reshape(10, FS)
    result = dict(samples=len(x), nominal_rate_hz=FS, nominal_duration_s=len(x)/FS,
                  fft_bin_spacing_hz=FS/len(x), peak_bin_hz=peak_bin,
                  fundamental_log_parabolic_hz=fundamental,
                  dc_offset_counts=float(values.mean()), dc_offset_fs=float(x.mean()),
                  first_second_dc_fs=float(x[:FS].mean()),
                  seconds_1_to_10_dc_fs=float(x[FS:].mean()),
                  seconds_1_to_10_rms_fs=float(np.sqrt(np.mean(x[FS:]**2))),
                  rms_fs=float(np.sqrt(np.mean(x*x))), ac_rms_fs=float(np.std(x)),
                  minimum_counts=int(values.min()), maximum_counts=int(values.max()),
                  peak_fs=peak, peak_dbfs=float(20*np.log10(max(peak, 1e-300))),
                  rail_samples=int(np.count_nonzero((values == -SCALE) | (values == SCALE-1))),
                  near_rail_99_percent_samples=int(np.count_nonzero(np.abs(x) >= .99)),
                  zero_samples=int(np.count_nonzero(values == 0)),
                  adjacent_equal_pairs=int(np.count_nonzero(np.diff(values) == 0)),
                  longest_constant_run=int(np.diff(np.r_[0, np.flatnonzero(np.diff(values))+1, len(values)]).max()),
                  unique_sample_values=int(len(np.unique(values))),
                  per_second=[dict(second=i, rms_fs=float(np.sqrt(np.mean((block.astype(float)/SCALE)**2))),
                                   dominant_bin_hz=peak_frequency(*spectrum(block)[:2])[0])
                              for i, block in enumerate(blocks)],
                  harmonics=harmonics,
                  harmonic_band_ratio_percent=100*(sum(r['band_power_fs2'] for r in harmonics[1:])/base)**.5,
                  harmonic_band_half_width_hz=2,
                  method='Full-record Hann FFT after mean subtraction; integrated one-sided power in +/-2 Hz harmonic bands; log-parabolic peak estimate; no gain, filtering or resampling')
    return result, (frequency, amplitude, power)


def run(folder, output):
    values, words, transport = load_capture(folder)
    result, (frequency, amplitude, power) = measure(values)
    output.mkdir(parents=True, exist_ok=False)
    result['transport'] = transport
    result['slots'] = dict(right_nonzero_words=int(np.count_nonzero(words[:, 1])),
                           left_low_byte_zero_fraction=float(np.mean((words[:, 0] & 255) == 0)),
                           left_low_seven_bits_zero_fraction=float(np.mean((words[:, 0] & 127) == 0)))
    # Exact packed PCM24: no amplitude adjustment, no PCM16 truncation.
    unsigned = (values.astype(np.int64) & 0xffffff).astype(np.uint32)
    packed = np.column_stack([unsigned & 255, (unsigned >> 8) & 255, (unsigned >> 16) & 255]).astype('u1')
    (output/'mono.pcm24le').write_bytes(packed.tobytes())
    save(output/'metrics.json', result)
    x = values.astype(float)/SCALE
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
    axes[0].plot(np.arange(len(x))/FS, x, linewidth=.35)
    axes[0].set(xlabel='Nominal time (s)', ylabel='Raw amplitude (FS)', title='INMP441, attempt 02: unamplified PCM24')
    start = 5*FS
    axes[1].plot(np.arange(160)/FS*1000, x[start:start+160], '.-', markersize=3)
    axes[1].set(xlabel='Nominal time from 5 s (ms)', ylabel='Raw amplitude (FS)', title='10 ms waveform detail')
    axes[2].plot(frequency, 20*np.log10(np.maximum(amplitude, 1e-12)), linewidth=.5)
    axes[2].set(xlabel='Nominal frequency (Hz)', ylabel='Hann bin amplitude (dBFS)', xlim=(0, 8000), ylim=(-120, 0))
    for row in result['harmonics']:
        axes[2].axvline(row['center_hz'], color='red', alpha=.25)
    axes[3].bar([r['order'] for r in result['harmonics']],
                [r['band_db_relative_fundamental'] for r in result['harmonics']], bottom=0)
    axes[3].set(xlabel='Harmonic order', ylabel='Band power relative to H1 (dB)', ylim=(-100, 5),
                title='Integrated +/-2 Hz bands, including noise and interference')
    fig.savefig(output/'signal.png', dpi=150)
    plt.close(fig)
    save(output/'environment.json', dict(python=sys.version, platform=platform.platform(),
                                        numpy=np.__version__, matplotlib=matplotlib.__version__))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, default=HERE/'tone-1000hz-10s-02')
    parser.add_argument('--output', type=Path, default=HERE/'analysis-02')
    args = parser.parse_args()
    run(args.capture, args.output)
