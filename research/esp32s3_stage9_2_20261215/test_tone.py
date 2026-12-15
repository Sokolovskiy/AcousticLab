"""Independent analytic signals and physical evidence integrity checks."""
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
from analyze_tone import HERE, FS, SCALE, load_capture, measure, pcm24, sha


class ToneTests(unittest.TestCase):
    def test_known_tone_dc_and_harmonic_power(self):
        time = np.arange(160000)/FS
        values = np.rint(SCALE*(.02+.1*np.sin(2*np.pi*1000*time)+.01*np.sin(2*np.pi*2000*time))).astype(np.int32)
        result, _ = measure(values)
        self.assertAlmostEqual(result['fundamental_log_parabolic_hz'], 1000, places=5)
        self.assertAlmostEqual(result['dc_offset_fs'], .02, places=6)
        self.assertAlmostEqual(result['harmonics'][0]['band_rms_fs'], .1/2**.5, places=6)
        self.assertAlmostEqual(result['harmonics'][1]['band_db_relative_fundamental'], -20, places=3)
        self.assertAlmostEqual(result['harmonic_band_ratio_percent'], 10, places=3)
        self.assertEqual(result['rail_samples'], 0)

    def test_off_bin_frequency(self):
        values = np.rint(SCALE*.2*np.sin(2*np.pi*999.973*np.arange(160000)/FS)).astype(np.int32)
        result, _ = measure(values)
        self.assertLess(abs(result['fundamental_log_parabolic_hz']-999.973), .003)

    def test_rails_and_rejection(self):
        values = np.tile(np.array([-SCALE, 0, SCALE-1, 0], dtype=np.int32), 40000)
        self.assertEqual(measure(values)[0]['rail_samples'], 80000)
        for invalid in (values[:-1], values.astype(np.int64)+2*SCALE, np.zeros(160000, dtype=np.int32)):
            with self.assertRaises(ValueError):
                measure(invalid)

    def test_actual_capture_and_exact_pcm24_export(self):
        values, words, stats = load_capture(HERE/'tone-1000hz-10s-02')
        self.assertTrue(stats['transport_ok'])
        saved = json.loads((HERE/'analysis-02/metrics.json').read_text())
        self.assertEqual(measure(values)[0]['harmonics'], saved['harmonics'])
        self.assertEqual(saved['samples'], 160000)
        packed = np.frombuffer((HERE/'analysis-02/mono.pcm24le').read_bytes(), dtype='u1').reshape(-1, 3).astype(np.uint32)
        decoded = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        np.testing.assert_array_equal(pcm24(decoded << 8), values)
        np.testing.assert_array_equal(pcm24(words[:, 0] & np.uint32(0xffffff00)), values)

    def test_corruption_and_truncation_rejected(self):
        original = HERE/'tone-1000hz-10s-02'
        for filename in ('stereo.s32le', 'stream.uart'):
            with tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                for name in ('capture.json', 'stereo.s32le', 'stream.uart'):
                    (folder/name).write_bytes((original/name).read_bytes())
                damaged = bytearray((folder/filename).read_bytes())
                damaged[40] ^= 1
                (folder/filename).write_bytes(damaged)
                with self.assertRaises(ValueError):
                    load_capture(folder)

    def test_manifest_hashes(self):
        records = json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
        for row in records['files']:
            path = HERE/row['path']
            self.assertEqual(path.stat().st_size, row['bytes'], row['path'])
            self.assertEqual(sha(path), row['sha256'], row['path'])


if __name__ == '__main__':
    unittest.main()
