"""Regression checks over independently captured hardware evidence."""
import tempfile
import math
import unittest
from pathlib import Path
from unittest.mock import patch
from analyze import events, baseline, audit
from common import HERE, read


class AuditTests(unittest.TestCase):
    def test_frozen_baseline(self):
        for scheme in ['w8a8','w8a16','w16a16']:
            with self.subTest(scheme=scheme):
                self.assertTrue(baseline(scheme)['same_as_stage4'])

    def test_complete_neutral_captures(self):
        for scheme in ['w8a8','w8a16','w16a16']:
            with self.subTest(scheme=scheme):
                self.assertEqual(len(audit(scheme)),4)

    def test_all_tensors_match_wide_reference(self):
        for scheme in ['w8a8','w8a16','w16a16']:
            refs = {(r['sample'],r['layer']):r for r in read(HERE / f'precision-all-{scheme}.json')}
            rows = [r for r in events(HERE / f'audit-{scheme}.txt','AUDIT ') if r['event']=='tensor']
            self.assertEqual(len(rows),240)
            for row in rows:
                key = 'local_sha256' if row['isolated'] else 'full_sha256'
                self.assertEqual(row['sha256'],refs[row['sample'],row['layer']][key])

    def test_scalar_integer_witnesses(self):
        for scheme in ['w8a16','w16a16']:
            for row in read(HERE / f'witness-verified-{scheme}.json'):
                accumulator = sum(a*b for a,b in row['terms']) + row['bias']
                self.assertEqual(accumulator,row['accumulator'])
                exact = (accumulator+(1 << (row['shift']-1))) >> row['shift']
                self.assertEqual(exact,row['device'])
                self.assertNotEqual(row['desktop'],row['device'])
                self.assertEqual(math.floor(row['fp32_accumulator'] / (1 << row['shift']) + .5),row['desktop'])

    def test_independent_control(self):
        rows = events(HERE / 'audit-minimal-fixed.txt','MINIMAL ')
        self.assertEqual(len(rows),7)
        self.assertEqual(rows[-1]['event'],'complete')
        for row in rows:
            if row['event']=='conv':
                self.assertEqual(row['actual'],[row['exact']]*8)
                self.assertEqual(row['float32'],row['exact']+1)
            elif row['event']=='lut':
                self.assertEqual(row['mismatches'],0)
        for row in read(HERE / 'minimal-desktop.json'):
            self.assertEqual(row['fp64'],[row['exact']]*8)
            self.assertEqual(row['fp32'],[row['exact']+1]*8)

    def test_incomplete_capture_rejected(self):
        with patch('analyze.events',return_value=[]):
            with self.assertRaises(AssertionError):
                audit('w8a16')

    def test_duplicate_completion_rejected(self):
        with patch('analyze.events',return_value=[{'event':'complete'}]*2):
            with self.assertRaises(AssertionError):
                audit('w8a16')

    def test_serial_noise_preserved_outside_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'capture.txt'
            path.write_bytes(b'\xff boot\nAUDIT {"event":"complete"}\n')
            self.assertEqual(events(path,'AUDIT '),[{'event':'complete'}])
            path.write_bytes(b'AUDIT {"event":"\xff"}\n')
            with self.assertRaises(UnicodeDecodeError):
                events(path,'AUDIT ')


if __name__ == '__main__':
    unittest.main()
