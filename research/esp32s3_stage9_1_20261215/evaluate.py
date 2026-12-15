"""Offline PCM24 gain study; never accesses hardware or inference engines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import wave

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE9 = ROOT / 'research/esp32s3_stage9_20261215'
sys.path.insert(0, str(STAGE9))
from capture import decode
from analyze import pcm24

FS = 16000
SCALE = 2**23
GAINS = (1, 2, 4, 8, 16, 32, 64)
BLOCK = 16
CEILING = 0x00100000
RELEASE = 4
SOURCES = {
    'automatic-10s': STAGE9 / 'automatic-10s-01',
    'automatic-30s': STAGE9 / 'automatic-30s-01',
    'automatic-stop': STAGE9 / 'automatic-stop-01',
    'speech-10s': ROOT / 'research/esp32s3_stage9_speech_20261215_01',
}
REFERENCE = Path('C:/Projects/ESP_FiberDroneAudio_TX')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def load_source(folder):
    """Verify capture hashes and transport, then extract the active left slot."""
    meta = json.loads((folder / 'capture.json').read_text(encoding='utf-8'))
    raw = (folder / 'stereo.s32le').read_bytes()
    wire = (folder / 'stream.uart').read_bytes()
    decoded, transport = decode(wire)
    if (hashlib.sha256(raw).hexdigest() != meta['raw_sha256'] or
            hashlib.sha256(wire).hexdigest() != meta['uart_sha256'] or
            decoded != raw or not transport['transport_ok'] or len(raw) % 8):
        raise ValueError('Source evidence integrity failed')
    if meta['sample_rate_hz_nominal'] != FS:
        raise ValueError('Unexpected source rate')
    values = pcm24(np.frombuffer(raw, dtype='<u4').reshape(-1, 2)[:, 0])
    if not len(values):
        raise ValueError('Empty capture')
    return values, transport


def process(values, gain, limited):
    """Q8 block gain: immediate attack, linear release, final PCM24 saturation."""
    values = np.asarray(values, dtype=np.int64)
    if gain not in GAINS or not len(values) or np.any(values < -SCALE) or np.any(values >= SCALE):
        raise ValueError('Invalid gain or PCM24 input')
    gains = np.full(len(values), gain * 256, dtype=np.int64)
    state = gain * 256
    if limited:
        for start in range(0, len(values), BLOCK):
            block = values[start:start+BLOCK]
            peak = int(np.max(np.abs(block)))
            target = min(gain*256, CEILING*256//peak) if peak else gain*256
            state = target if target < state else min(state+RELEASE, target)
            gains[start:start+len(block)] = state
    scaled = values*gains//256
    overload = (scaled < -SCALE) | (scaled >= SCALE)
    output = np.clip(scaled, -SCALE, SCALE-1).astype(np.int32)
    return output, gains/256.0, overload


def write_wav(path, values):
    """Store exact signed PCM24 little endian, mono at the original rate."""
    unsigned = np.asarray(values, dtype=np.int64) & 0xffffff
    packed = np.column_stack([unsigned & 255, (unsigned >> 8) & 255, (unsigned >> 16) & 255]).astype('u1')
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 3, FS, len(values), 'NONE', 'not compressed'))
        stream.writeframes(packed.tobytes())


def db(value):
    return float(20*np.log10(value)) if value > 0 else None


def metrics(values, source, gain, gains, overload):
    x = values.astype(np.float64)/SCALE
    rms = float(np.sqrt(np.mean(x*x)))
    input_rms = float(np.sqrt(np.mean((source.astype(np.float64)/SCALE)**2)))
    return dict(peak_dbfs=db(float(np.max(np.abs(x)))), rms_dbfs=db(rms),
                clipped_samples=int(overload.sum()), clipping_pct=float(100*overload.mean()),
                rail_samples=int(np.count_nonzero((values == -SCALE) | (values == SCALE-1))),
                limiter_active_pct=float(100*np.mean(gains < gain)),
                actual_rms_gain=rms/input_rms if input_rms else None,
                gain_min=float(gains.min()), gain_mean=float(gains.mean()), gain_max=float(gains.max()))


def plot_comparison(path, source, fixed, limited, gains, title):
    signals = [source, fixed, limited]
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), constrained_layout=True)
    for row, (label, values) in enumerate(zip(('Original', 'Fixed Gain', 'Gain + Limiter'), signals)):
        x = values.astype(np.float64)/SCALE
        # Min/max bins retain brief peaks without plotting every sample.
        edges = np.linspace(0, len(x), min(2500, len(x))+1, dtype=int)
        low = [x[a:b].min() for a, b in zip(edges[:-1], edges[1:])]
        high = [x[a:b].max() for a, b in zip(edges[:-1], edges[1:])]
        axes[row, 0].fill_between(edges[:-1]/FS, low, high, linewidth=.2)
        axes[row, 0].set(ylim=(-1, 1), ylabel=label+' (FS)', xlabel='Time (s)')
        _, _, _, mesh = axes[row, 1].specgram(x, NFFT=512, Fs=FS, noverlap=384,
                                            cmap='magma', vmin=-120, vmax=-30)
        axes[row, 1].set(xlabel='Time (s)', ylabel='Frequency (Hz)')
        fig.colorbar(mesh, ax=axes[row, 1], label='PSD (dBFS/Hz)')
    peak_at = int(np.argmax(np.abs(source.astype(np.int64))))
    left, right = max(0, peak_at-160), min(len(source), peak_at+161)
    for row, values in enumerate(signals):
        axes[row, 2].plot(np.arange(left, right)/FS, values[left:right]/SCALE, linewidth=.7)
        axes[row, 2].set(ylim=(-1, 1), xlabel='Time (s)', ylabel='Peak detail (FS)')
    fig.suptitle(title+' | common waveform and PSD scales')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 2.5), constrained_layout=True)
    ax.plot(np.arange(len(gains))/FS, gains, linewidth=.6)
    ax.set(xlabel='Time (s)', ylabel='Applied gain (x)', title=title+' | limiter gain')
    fig.savefig(path.with_name(path.stem+'-gain.png'), dpi=110)
    plt.close(fig)


def run(output):
    # Require a fresh run directory; preserve completed evidence.
    output.mkdir(parents=True, exist_ok=False)
    config = dict(sample_rate_hz=FS, gains=list(GAINS), block_samples=BLOCK,
                  ceiling_pcm24=CEILING, ceiling_dbfs=db(CEILING/SCALE),
                  release_step_q8=RELEASE, initial_gain='requested gain',
                  output='mono PCM24; floor division; saturate to [-8388608,8388607]',
                  partial_block='use actual remaining samples; activity weighted by samples',
                  source_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  reference_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REFERENCE, text=True).strip())
    save_json(output/'config.json', config)
    locks = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    (output/'pip-lock.txt').write_text(locks, encoding='utf-8', newline='\n')
    save_json(output/'environment.json', dict(python=sys.version, platform=platform.platform(),
                                             numpy=np.__version__, matplotlib=matplotlib.__version__))
    # Record reference hashes and the relevant algorithm in ALGORITHM.uk.md;
    # do not redistribute external source code without a confirmed license.
    references = {str(REFERENCE/p): sha(REFERENCE/p) for p in
                  ('main/audio_processing.c', 'main/audio_config.h', 'main/main.c', 'README.md')}
    save_json(output/'reference-sha256.json', references)
    input_manifest, rows = [], []
    for name, folder in SOURCES.items():
        source, transport = load_source(folder)
        for filename in ('stereo.s32le', 'stream.uart', 'capture.json'):
            path = folder/filename
            input_manifest.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                                       sha256=sha(path), purpose='Original physical capture evidence',
                                       restore='Preserve exact original bytes; a new capture is not equivalent. See Stage 9 manifests.',
                                       backup_status='Local only; independent backup not confirmed'))
        target = output/name
        target.mkdir()
        write_wav(target/'original.wav', source)
        base = metrics(source, source, 1, np.ones(len(source)), np.zeros(len(source), dtype=bool))
        rows.append(dict(recording=name, mode='original', requested_gain=1, seconds=len(source)/FS, **base))
        save_json(target/'source.json', dict(samples=len(source), seconds=len(source)/FS, transport=transport))
        for gain in GAINS:
            fixed, fixed_gains, fixed_over = process(source, gain, False)
            limited, gains, over = process(source, gain, True)
            for mode, values, applied, clipped in (
                    ('fixed', fixed, fixed_gains, fixed_over), ('limiter', limited, gains, over)):
                write_wav(target/f'{mode}-x{gain:02d}.wav', values)
                rows.append(dict(recording=name, mode=mode, requested_gain=gain, seconds=len(source)/FS,
                                 **metrics(values, source, gain, applied, clipped)))
            plot_comparison(target/f'x{gain:02d}.png', source, fixed, limited, gains, f'{name} x{gain}')
    save_json(output/'inputs.json', input_manifest)
    with (output/'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save_json(output/'comparison.json', rows)
    # Verify the immutable input bytes again after processing.
    for entry in input_manifest:
        if sha(ROOT/entry['path']) != entry['sha256']:
            raise ValueError('Input changed during processing')
    print(f'Generated {len(rows)} metric rows in {output}')


def seal(output):
    if (output/'manifest.json').exists():
        raise FileExistsError('Completed manifest must not be overwritten')
    entries = []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.name == 'manifest.json':
            continue
        entries.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path),
                            purpose=('Original generated text before LF normalization' if path.suffix == '.raw'
                                     else 'Listening derivative' if path.suffix == '.wav' else 'Study evidence/code'),
                            restore=('Preserve exact local bytes; normalized counterpart is in Git' if path.suffix == '.raw'
                                     else 'Run evaluate.py into a fresh directory with exact inputs and pinned environment'),
                            backup_status='Local only; independent backup not confirmed' if path.suffix in {'.wav', '.raw'} else 'Git'))
    save_json(output/'manifest.json', entries)


def verify(output):
    entries = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    for entry in entries:
        path = ROOT/entry['path']
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise ValueError(f'Artifact mismatch: {path}')
    print(f'PASS: {len(entries)} artifact sizes and SHA-256 hashes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE/'results')
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.seal and args.verify:
        parser.error('Choose seal or verify')
    if args.verify:
        verify(args.output)
    elif args.seal:
        seal(args.output)
    else:
        run(args.output)
