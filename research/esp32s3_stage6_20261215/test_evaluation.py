"""Validate corrected results against full captured hardware vectors and labels."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from evaluate import (HERE, BASE, STAGE5, SCHEMES, read, metrics, restore,
                      TargetPlatform, mismatch, parse_physical_capture)


class EvaluationTests(unittest.TestCase):
    def test_all_physical_outputs_exact(self):
        summary = read(HERE / 'summary.json')
        self.assertEqual(read(HERE / 'residuals.json'), [])
        for scheme in SCHEMES:
            result = summary['formats'][scheme]
            self.assertEqual(len(result['hardware']), 4)
            for run in result['hardware']:
                self.assertEqual(run['calls'], 40)
                self.assertEqual(run['corrected']['elements'], 40 * 521)
                self.assertTrue(run['corrected']['bit_exact'])

    def test_metrics_recomputed_from_saved_outputs(self):
        summary = read(HERE / 'summary.json')
        fp32 = np.load(BASE / 'prepared/fp32.npy')
        records = [r for r in read(BASE / 'data-manifest.json')['records'] if r['split'] == 'evaluation']
        for scheme in SCHEMES:
            row = summary['formats'][scheme]
            wide = np.load(HERE / f'prepared/{scheme}-outputs.npy')
            old = np.load(BASE / f'prepared/espdl-{scheme}/outputs.npy')
            self.assertEqual(wide.shape, (144, 521))
            self.assertEqual(mismatch(old, wide), row['previous_vs_corrected'])
            scores = wide.astype(np.float64) * row['output_scale']
            self.assertEqual(metrics.score_metrics(fp32, scores), row['corrected']['comparison'])
            self.assertEqual(metrics.classification(scores, records), row['corrected']['classification'])

    def test_original_metrics_preserved(self):
        before = read(BASE / 'summary.json')['desktop']
        after = read(HERE / 'summary.json')
        self.assertEqual(before['fp32']['classification'], after['fp32_classification'])
        for scheme in SCHEMES:
            for key in ['comparison', 'classification']:
                self.assertEqual(before[f'espdl-{scheme}'][key], after['formats'][scheme]['previous'][key])

    def test_no_passive_boundary_loses_fp64(self):
        torch.set_num_threads(1)
        for scheme in SCHEMES:
            graph, executor, audit = restore(scheme)
            configs = [(c.num_of_bits, float(c.scale), float(c.offset), c.rounding, c.quant_min, c.quant_max)
                       for op in graph.operations.values() for c in op.input_quant_config + op.output_quant_config]
            for op in graph.operations.values():
                op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
            ref = read(BASE / f'references/espdl-{scheme}.json')
            x = np.load(BASE / f'prepared/espdl-{scheme}/inputs.npy')[:1].astype(np.float64) * ref['input_scale']
            outputs = [r['tensors'][-1]['name'] for r in audit]
            with torch.no_grad():
                ys = executor.forward(torch.from_numpy(x), output_names=outputs)
            self.assertTrue(all(y.dtype == torch.float64 for y in ys))
            after = [(c.num_of_bits, float(c.scale), float(c.offset), c.rounding, c.quant_min, c.quant_max)
                     for op in graph.operations.values() for c in op.input_quant_config + op.output_quant_config]
            self.assertEqual(configs, after)

    def test_raw_noise_and_corrupt_measurement(self):
        ref = read(BASE / 'references/espdl-w8a8.json')
        original = BASE / 'runs/espdl-w8a8/device-01.txt'
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'uart.txt'
            path.write_bytes(b'\xff boot\n' + original.read_bytes())
            self.assertEqual(len(parse_physical_capture(path, ref)), len(parse_physical_capture(original, ref)))
            path.write_bytes(b'BENCH {"event":"\xff"}\n')
            with self.assertRaises(UnicodeDecodeError):
                parse_physical_capture(path, ref)

    def test_one_lsb_is_never_accepted(self):
        expected = np.zeros((8, 521), dtype=np.int16)
        actual = expected.copy()
        actual[7, 520] = 1
        result = mismatch(expected, actual)
        self.assertFalse(result['bit_exact'])
        self.assertEqual(result['mismatching_elements'], 1)
        self.assertEqual(result['maximum_lsb'], 1)


if __name__ == '__main__':
    unittest.main()
