"""Cross-check physical UART, original slots, exported WAV and Flash evidence."""
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
import wave
import numpy as np
from analyze import analyze, pcm24, pcm16, metrics
from capture import decode

HERE = Path(__file__).resolve().parent
RUNS = ['automatic-10s-01', 'automatic-30s-01', 'automatic-stop-01']


class EvidenceTests(unittest.TestCase):
    def test_analyzer_rejects_disk_tampering_before_export(self):
        original = HERE/RUNS[0]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for name in ['capture.json', 'stream.uart', 'stereo.s32le']:
                (folder/name).write_bytes((original/name).read_bytes())
            raw = bytearray((folder/'stereo.s32le').read_bytes())
            raw[0] ^= 1
            (folder/'stereo.s32le').write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'integrity'):
                analyze(folder)
            self.assertFalse((folder/'analysis').exists())

    def test_actual_captures_crc_counts_and_raw_identity(self):
        for name in RUNS:
            folder = HERE/name
            metadata = json.loads((folder/'capture.json').read_text())
            raw, stats = decode((folder/'stream.uart').read_bytes())
            self.assertTrue(stats['transport_ok'], name)
            self.assertEqual(raw, (folder/'stereo.s32le').read_bytes())
            self.assertEqual(hashlib.sha256(raw).hexdigest(), metadata['raw_sha256'])
            self.assertEqual(stats['frames'], metadata['transport']['frames'])
            if 'stop' in name:
                self.assertEqual(stats['stop_reason'], 1)
                self.assertLess(stats['frames'], metadata['requested_frames'])
                self.assertFalse(metadata['transport']['capture_ok'])
            else:
                self.assertEqual(stats['frames'], metadata['requested_frames'])
                self.assertTrue(metadata['transport']['capture_ok'])

    def test_wav_matches_unamplified_original_and_metrics(self):
        for name in RUNS:
            folder = HERE/name
            words = np.fromfile(folder/'stereo.s32le', dtype='<u4').reshape(-1, 2)
            left = pcm24(words[:, 0])
            expected = pcm16(left)
            with wave.open(str(folder/'analysis/mono.pcm16.wav'), 'rb') as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
                self.assertEqual(wav.getnframes(), len(left))
                self.assertEqual(wav.readframes(len(left)), expected.tobytes())
            saved = json.loads((folder/'analysis/metrics.json').read_text())
            self.assertEqual(saved['left_pcm24'], metrics(left, 2**23))
            self.assertEqual(saved['left_pcm16'], metrics(expected, 2**15))
            self.assertTrue(np.any(left > 0) and np.any(left < 0))
            self.assertGreater(saved['left_pcm24']['rms'], 0)

    def test_raw_low_bits_are_observed_not_assumed_zero(self):
        words = np.fromfile(HERE/RUNS[0]/'stereo.s32le', dtype='<u4').reshape(-1, 2)
        # This measured board duplicates the final useful bit in bit 7;
        # conversion must exclude all eight non-payload bits.
        self.assertTrue(np.any(words[:, 0] & 128))
        np.testing.assert_array_equal(pcm24(words[:,0]), pcm24(words[:,0] & np.uint32(0xffffff00)))

    def test_flash_backup_and_final_state(self):
        state = json.loads((HERE/'final-device-state.json').read_text())
        self.assertTrue(state['all_flashed_sections_byte_exact'])
        self.assertFalse(state['previous_firmware_restored'])
        for filename, record in [('pre-stage9-flash.bin', state['backup']),
                                 ('post-stage9-flash.bin', state['flash'])]:
            data = (HERE/filename).read_bytes()
            self.assertEqual(len(data), 16777216)
            self.assertEqual(hashlib.sha256(data).hexdigest(), record['sha256'])
        self.assertEqual(state['backup'], json.loads((HERE/'backup-manifest.json').read_text()))


if __name__ == '__main__':
    unittest.main()
