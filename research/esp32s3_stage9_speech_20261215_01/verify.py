"""Verify this physical recording and seal local artifacts without neural inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / 'esp32s3_stage9_20261215'
sys.path.insert(0, str(STAGE))
from capture import decode
from analyze import pcm24, pcm16, metrics


def fingerprint(path):
    data = path.read_bytes()
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def verify_recording():
    metadata = json.loads((HERE / 'capture.json').read_text())
    raw = (HERE / 'stereo.s32le').read_bytes()
    wire = (HERE / 'stream.uart').read_bytes()
    decoded, transport = decode(wire)
    assert decoded == raw
    assert hashlib.sha256(raw).hexdigest() == metadata['raw_sha256']
    assert hashlib.sha256(wire).hexdigest() == metadata['uart_sha256']
    assert transport['transport_ok'] and transport['stop_reason'] == 0
    assert transport['frames'] == metadata['requested_frames'] == 160000
    assert metadata['transport']['capture_ok'] and metadata['exception'] is None
    assert len(raw) == 160000 * 8
    words = np.frombuffer(raw, dtype='<u4').reshape(-1, 2)
    left = pcm24(words[:, 0])
    expected = pcm16(left)
    with wave.open(str(HERE / 'analysis/mono.pcm16.wav'), 'rb') as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                wav.getnframes(), wav.getcomptype()) == (1, 2, 16000, 160000, 'NONE')
        assert wav.readframes(160001) == expected.tobytes()
    saved = json.loads((HERE / 'analysis/metrics.json').read_text())
    assert saved['left_pcm24'] == metrics(left, 2**23)
    assert saved['left_pcm16'] == metrics(expected, 2**15)
    assert np.any(left > 0) and np.any(left < 0)
    return dict(duration_seconds=10.0, frames=160000, wav_matches_raw=True,
                transport=transport, peak_dbfs=20*math.log10(saved['left_pcm24']['peak']),
                rms_dbfs=20*math.log10(saved['left_pcm24']['rms']),
                clipping_samples_pcm24=int(np.count_nonzero((left == -2**23) | (left == 2**23-1))),
                clipping_samples_pcm16=int(np.count_nonzero((expected == -32768) | (expected == 32767))),
                initial_head='8e713d16af2b647f50b41740225adb58f4ffb16a',
                initial_tree_clean=True, firmware_flashed=False, neural_inference_run=False,
                playback='Opened WAV with Windows default file association; listening not independently assessed',
                python_analysis=sys.version, platform=platform.platform())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    result = verify_recording()
    if args.seal:
        summary = HERE / 'verification.json'
        manifest = HERE / 'manifest.json'
        if summary.exists() or manifest.exists():
            raise FileExistsError('Completed evidence must not be overwritten')
        summary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        entries = {p.relative_to(HERE).as_posix(): fingerprint(p)
                   for p in sorted(HERE.rglob('*')) if p.is_file()
                   and '__pycache__' not in p.parts}
        sources = {p.relative_to(HERE.parent.parent).as_posix(): fingerprint(p)
                   for p in [STAGE / 'capture.py', STAGE / 'analyze.py',
                             STAGE / 'test_capture.py', STAGE / 'test_evidence.py']}
        manifest.write_text(json.dumps(dict(files=entries, sources=sources,
            excluded_artifacts={name: dict(purpose=purpose,
                recovery='Exact bytes require copying this local artifact; a new recording is not equivalent',
                backup_status='Independent backup not confirmed') for name, purpose in {
                    'stream.uart': 'Original CRC-protected UART evidence',
                    'stereo.s32le': 'Original stereo DMA slots',
                    'analysis/mono.pcm16.wav': 'Unamplified mono PCM16 listening export; reproducible from raw slots'
                }.items()}), indent=2) + '\n', encoding='utf-8')
    manifest = json.loads((HERE / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        assert fingerprint(HERE / name) == expected, name
    for name, expected in manifest['sources'].items():
        assert fingerprint(HERE.parent.parent / name) == expected, name
    print(json.dumps(result, indent=2))
    print(f"PASS: exact WAV/raw match and {len(manifest['files'])} artifact hashes")


if __name__ == '__main__':
    main()
