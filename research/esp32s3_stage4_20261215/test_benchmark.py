"""Regression tests for evidence validation and sparse-label metrics."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from analyze import classification, parse_capture, score_metrics


class EvidenceTests(unittest.TestCase):
    def fixture(self):
        ref = dict(samples=1, iterations=1, name='espdl-w8a8', model_sha256='a', inputs_sha256='b')
        events = [dict(event='start', **{k: ref[k] for k in ['name', 'model_sha256', 'inputs_sha256']}),
                  dict(event='allocated'), dict(event='buffers'),
                  dict(event='invoke', sample=0, repeat=0, us=1, refilled=True, output=[0]*521),
                  dict(event='complete')]
        return ref, events

    def parse(self, events, ref):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'uart.txt'
            path.write_text('\n'.join('BENCH ' + json.dumps(e) for e in events), encoding='utf-8')
            return parse_capture(path, ref)

    def test_complete(self):
        ref, events = self.fixture()
        self.assertEqual(len(self.parse(events, ref)), 5)

    def test_reject_duplicate(self):
        ref, events = self.fixture()
        events.append(events[3])
        with self.assertRaises(ValueError):
            self.parse(events, ref)

    def test_reject_stale_input(self):
        ref, events = self.fixture()
        events[3]['refilled'] = False
        with self.assertRaises(ValueError):
            self.parse(events, ref)

    def test_reject_short_output(self):
        ref, events = self.fixture()
        events[3]['output'].pop()
        with self.assertRaises(ValueError):
            self.parse(events, ref)

    def test_reject_incomplete_or_wrong_model(self):
        ref, events = self.fixture()
        with self.assertRaises(ValueError):
            self.parse(events[:-1], ref)
        events[0]['model_sha256'] = 'other'
        with self.assertRaises(ValueError):
            self.parse(events, ref)

    def test_top5_is_set_overlap(self):
        ref = np.array([[6, 5, 4, 3, 2, 1.]])
        out = np.array([[1, 6, 5, 4, 3, 2.]])
        result = score_metrics(ref, out)
        self.assertEqual(result['top1_agreement'], 0)
        self.assertEqual(result['top5_set_agreement'], .8)

    def test_unknown_is_not_negative(self):
        row = dict(patch_indices=[0], original_annotation=dict(clip_states=['Positive', 'Unknown', 'Negative']))
        result = classification(np.array([[.9, .9, .1]]), [row])
        self.assertEqual(result['known_entries'], 2)
        self.assertEqual(result['masked_fp'], 0)
        self.assertEqual(result['masked_f1'], 1)


if __name__ == '__main__':
    unittest.main()
