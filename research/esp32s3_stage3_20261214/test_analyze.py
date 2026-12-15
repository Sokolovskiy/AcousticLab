"""Negative tests ensure incomplete or stale-input UART evidence is rejected."""
import json
import unittest
from analyze import collect


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.reference = dict(name='unit-fixture', model_sha256='model', inputs_sha256='inputs', samples=1,
                              iterations=2, input_bytes=2, output_bytes=2, expected=[[1, 2]], fp32=[[0.5, 1.]],
                              output_scale=0.5, output_zero=0, output_dtype='int8')
        self.events = [dict(event='start', name='unit-fixture', model_sha256='model', inputs_sha256='inputs',
                            flash_bytes=16*1024**2, psram_bytes=8*1024**2, cpu_mhz=240),
                       dict(event='allocated', init_us=100), dict(event='buffers', input_bytes=2, output_bytes=2)]
        for stage in ['baseline', 'initialized']:
            self.events.append(dict(event='memory', stage=stage, internal_free=1000, psram_free=2000,
                                    internal_min=900, psram_min=1800))
        self.events += [dict(event='invoke', sample=0, repeat=r, us=10+10*r, refilled=True, output=[1, 2]) for r in range(2)]
        self.events += [dict(event='memory', stage='complete', internal_free=1000, psram_free=2000, internal_min=900, psram_min=1800),
                        dict(event='complete', samples=1, iterations=2)]

    def capture(self, events=None):
        return '\n'.join('BENCH ' + json.dumps(x) for x in (self.events if events is None else events))

    def test_statistics(self):
        result = collect(self.reference, self.capture())
        self.assertEqual(result['latency_us'], dict(mean=15., min=10, max=20, p95=19.5))
        self.assertEqual(result['max_error_lsb'], 0)

    def test_missing_completion(self):
        with self.assertRaises(ValueError): collect(self.reference, self.capture(self.events[:-1]))

    def test_duplicate_invocation(self):
        with self.assertRaises(ValueError): collect(self.reference, self.capture(self.events + [self.events[5]]))

    def test_stale_input(self):
        self.events[5]['refilled'] = False
        with self.assertRaises(ValueError): collect(self.reference, self.capture())

    def test_payload_mismatch(self):
        self.events[0]['model_sha256'] = 'wrong'
        with self.assertRaises(ValueError): collect(self.reference, self.capture())

    def test_wrong_board(self):
        self.events[0]['psram_bytes'] = 0
        with self.assertRaises(ValueError): collect(self.reference, self.capture())

    def test_panic(self):
        with self.assertRaises(ValueError): collect(self.reference, self.capture() + '\nGuru Meditation Error')

    def test_numerical_mismatch_is_reported(self):
        self.events[5]['output'] = [2, 2]
        result = collect(self.reference, self.capture())
        self.assertEqual(result['max_error_lsb'], 1)
        self.assertFalse(result['repeatable'])

    def test_wrong_output_size(self):
        self.events[5]['output'] = [1]
        with self.assertRaises(ValueError): collect(self.reference, self.capture())


if __name__ == '__main__':
    unittest.main()
