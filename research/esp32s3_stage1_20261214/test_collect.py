"""Synthetic log validation tests; never evidence of device execution."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from collect import analyze, HERE


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        self.prepared = HERE / 'prepared-05'
        manifest = json.loads((self.prepared / 'manifest.json').read_text(encoding='utf-8'))
        spec = manifest['models']['Extended_INT16x8']
        self.events = [dict(event='start', model='Extended_INT16x8', model_sha256=spec['sha256'],
                            inputs_sha256=spec['inputs_sha256'], model_bytes=spec['model_bytes'],
                            flash_total=16777216, psram_total=8388608, reset_reason=1),
                       dict(event='allocated', input_type=7, output_type=7, arena_used=100),
                       dict(event='contract', init_us=100, input_scale=spec['input']['scale'], input_zero=0,
                            output_scale=spec['output']['scale'], output_zero=0)]
        memory = dict(internal_total=1000, internal_free=900, internal_min_free=900,
                      psram_total=8000, psram_free=7900, psram_min_free=7900)
        self.events.append(dict(event='memory', stage='baseline', **memory))
        for i, output in enumerate(np.load(self.prepared / 'Extended_INT16x8/desktop-outputs.npy')):
            self.events.extend(dict(event='invoke', sample=i, iteration=j, us=10+j, ok=True) for j in range(manifest['iterations']))
            self.events.append(dict(event='output', sample=i, hex=output.tobytes().hex()))
            self.events.append(dict(event='memory', stage='invoked', **memory))
        self.events.append(dict(event='complete', samples=len(manifest['samples'])))

    def call(self, suffix=''):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.log'
            path.write_text('\n'.join('BENCH '+json.dumps(event) for event in self.events)+suffix, encoding='utf-8')
            return analyze(self.prepared, path)

    def test_complete(self):
        result = self.call()
        self.assertTrue(result['numerical']['bit_exact'])
        self.assertEqual(result['latency']['calls'], 18)
        self.assertEqual(result['memory_drift_bytes'], dict(internal=0, psram=0))

    def test_wrong_quantization(self):
        self.events[2]['output_scale'] *= 2
        with self.assertRaises(AssertionError): self.call()

    def test_wrong_type(self):
        self.events[1]['output_type'] = 9
        with self.assertRaises(AssertionError): self.call()

    def test_watchdog_after_complete(self):
        with self.assertRaises(ValueError): self.call('\nTask watchdog got triggered')

    def test_duplicate_boot(self):
        self.events.append(self.events[0])
        with self.assertRaises(ValueError): self.call()

    def test_truncated(self):
        self.events.pop()
        self.assertFalse(self.call()['complete'])

    def test_missing_timing(self):
        self.events.pop(5)
        with self.assertRaises(AssertionError): self.call()


if __name__ == '__main__':
    unittest.main()
