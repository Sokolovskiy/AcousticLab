"""Synthetic protocol tests only; these are never hardware measurements."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from collect import analyze

class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        folder = self.root/'synthetic'
        folder.mkdir()
        (folder/'model.tflite').write_bytes(b'SYNTHETIC TEST FIXTURE')
        (folder/'inputs.bin').write_bytes(bytes(10))
        np.save(folder/'desktop-outputs.npy', np.zeros((1,1,3), dtype=np.int8))
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        self.spec = dict(sha256=sha(folder/'model.tflite'), inputs_sha256=sha(folder/'inputs.bin'),
                         model_bytes=22, desktop_outputs_sha256=sha(folder/'desktop-outputs.npy'),
                         output=dict(dtype='int8', scale=0.01, zero=0))
        (self.root/'manifest.json').write_text(json.dumps(dict(samples=[{}], models=dict(synthetic=self.spec))))
        self.events = [dict(event='start', model='synthetic', model_sha256=self.spec['sha256'],
                            inputs_sha256=self.spec['inputs_sha256'], model_bytes=22),
                       dict(event='allocated', arena_used=123),
                       *[dict(event='invoke', sample=0, iteration=i, us=10+i, ok=True) for i in range(10)],
                       dict(event='output', sample=0, hex='000100'), dict(event='complete', samples=1)]

    def call(self):
        log = self.root/'capture.log'
        log.write_text('\n'.join('BENCH '+json.dumps(e) for e in self.events))
        return analyze(self.root, 'synthetic', log)

    def test_complete_and_lsb_error(self):
        result = self.call()
        self.assertTrue(result['complete'])
        self.assertEqual(result['numerical']['max_lsb'], 1)
        self.assertAlmostEqual(result['numerical']['max_abs'], 0.01)
        self.assertEqual(result['latency']['calls'], 10)

    def test_partial_capture_not_complete(self):
        self.events.pop()
        self.assertFalse(self.call()['complete'])

    def test_wrong_model_hash_rejected(self):
        self.events[0]['model_sha256'] = 'wrong'
        with self.assertRaises(AssertionError): self.call()

    def test_missing_timing_rejected(self):
        self.events.pop(3)
        with self.assertRaises(AssertionError): self.call()

    def test_failure_not_success(self):
        self.events.insert(2, dict(event='failure', stage='Invoke'))
        self.assertFalse(self.call()['complete'])

    def test_heap_peaks_keep_memory_groups_separate(self):
        self.events.insert(1, dict(event='memory', stage='baseline',
            internal_total=1000, internal_free=900, internal_min_free=900,
            psram_total=8000, psram_free=7900, psram_min_free=7900))
        self.events.insert(-1, dict(event='memory', stage='complete',
            internal_total=1000, internal_free=850, internal_min_free=700,
            psram_total=8000, psram_free=5000, psram_min_free=4000))
        result = self.call()
        self.assertEqual(result['heap_peak_used_bytes'], dict(internal=300, psram=4000))
        self.assertEqual(result['heap_peak_delta_bytes'], dict(internal=200, psram=3900))

if __name__ == '__main__':
    unittest.main()
