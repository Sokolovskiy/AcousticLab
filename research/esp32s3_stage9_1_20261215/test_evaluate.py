"""Independent scalar reference, boundary, recovery and evidence checks."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave

import numpy as np
import evaluate as study


def read_pcm24(path):
    with wave.open(str(path), 'rb') as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 3, 16000)
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype='u1').reshape(-1, 3).astype(np.int64)
    codes = data[:, 0]+256*data[:, 1]+65536*data[:, 2]
    return np.where(codes >= 8388608, codes-16777216, codes)


class ProcessingTests(unittest.TestCase):
    def test_fixed_extremes_and_overload(self):
        source = np.array([-8388608, -4194304, -1, 0, 1, 4194303, 8388607])
        actual, _, clips = study.process(source, 2, False)
        np.testing.assert_array_equal(actual, [-8388608, -8388608, -2, 0, 2, 8388606, 8388607])
        np.testing.assert_array_equal(clips, [True, False, False, False, False, False, True])

    def test_unity_exact(self):
        source = np.random.default_rng(12).integers(-8388608, 8388608, 10001)
        actual, _, clips = study.process(source, 1, False)
        np.testing.assert_array_equal(actual, source)
        self.assertFalse(clips.any())

    def test_scalar_reference_all_gains(self):
        rng = np.random.default_rng(91)
        source = np.concatenate([rng.integers(-8388608, 8388608, 1600), np.zeros(70000, dtype=np.int64),
                                 np.array([-17, 17, -8388608])])
        for gain in study.GAINS:
            state, expected, applied = gain*256, [], []
            for offset in range(0, len(source), 16):
                block = [int(x) for x in source[offset:offset+16]]
                peak = max(abs(x) for x in block)
                target = min(gain*256, (1048576 << 8)//peak) if peak else gain*256
                state = target if target < state else min(state+4, target)
                expected.extend(x*state//256 for x in block)
                applied.extend([state/256]*len(block))
            actual, gains, clips = study.process(source, gain, True)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(gains, applied)
            self.assertFalse(clips.any())
            self.assertLessEqual(abs(actual.astype(np.int64)).max(), 1048576)
            self.assertEqual(gains[-4], gain)

    def test_attack_release_and_partial_block(self):
        source = np.array([8388607]*16+[0]*16+[1]*3)
        actual, gains, _ = study.process(source, 64, True)
        self.assertEqual(gains[0], 32/256)
        self.assertEqual(gains[16], 36/256)
        self.assertEqual(gains[32], 40/256)
        self.assertEqual(len(actual), 35)

    def test_silence_and_invalid_input(self):
        values, gains, clips = study.process(np.zeros(19, dtype=int), 64, True)
        self.assertFalse(values.any() or clips.any())
        self.assertTrue(np.all(gains == 64))
        row = study.metrics(values, values, 64, gains, clips)
        self.assertIsNone(row['rms_dbfs'])
        self.assertIsNone(row['actual_rms_gain'])
        for values, gain in (([], 1), ([8388608], 1), ([-8388609], 1), ([0], 3)):
            with self.assertRaises(ValueError):
                study.process(values, gain, True)

    def test_wav_roundtrip(self):
        source = np.array([-8388608, -65537, -256, -1, 0, 1, 255, 256, 8388607])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.wav'
            study.write_wav(path, source)
            np.testing.assert_array_equal(read_pcm24(path), source)

    def test_corrupted_source_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ('capture.json', 'stereo.s32le', 'stream.uart'):
                shutil.copyfile(study.SOURCES['speech-10s']/name, folder/name)
            raw = bytearray((folder/'stereo.s32le').read_bytes())
            raw[0] ^= 1
            (folder/'stereo.s32le').write_bytes(raw)
            with self.assertRaises(ValueError):
                study.load_source(folder)


class EvidenceTests(unittest.TestCase):
    def test_all_outputs_and_metrics(self):
        output = study.HERE/'results'
        rows = json.loads((output/'comparison.json').read_text())
        self.assertEqual(len(rows), 60)
        for name, folder in study.SOURCES.items():
            source, _ = study.load_source(folder)
            np.testing.assert_array_equal(read_pcm24(output/name/'original.wav'), source)
            for gain in study.GAINS:
                for mode in ('fixed', 'limiter'):
                    expected, gains, clips = study.process(source, gain, mode == 'limiter')
                    actual = read_pcm24(output/name/f'{mode}-x{gain:02d}.wav')
                    np.testing.assert_array_equal(actual, expected)
                    row = next(r for r in rows if r['recording'] == name and r['mode'] == mode and r['requested_gain'] == gain)
                    for key, value in study.metrics(actual, source, gain, gains, clips).items():
                        self.assertEqual(row[key], value)
                    if mode == 'limiter':
                        self.assertEqual(row['clipped_samples'], 0)

    def test_original_hashes_preserved(self):
        for entry in json.loads((study.HERE/'results/inputs.json').read_text()):
            self.assertEqual(study.sha(study.ROOT/entry['path']), entry['sha256'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
