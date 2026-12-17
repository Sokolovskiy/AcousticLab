"""Check exposure accounting and frozen split protection."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('readiness_audit', Path(__file__).with_name('audit.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReadinessTests(unittest.TestCase):
    def test_union_does_not_double_count(self):
        self.assertAlmostEqual(audit.union_seconds([(0, .975), (.5, 1.475), (2, 3)]), 2.475)

    def test_group_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError, 'leakage'):
            audit.coverage([dict(group_id='same', split=s) for s in ('train', 'validation')], [])

    def test_reserved_split_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Reserved'):
            audit.coverage([dict(group_id='test', split='test')], [])

    def test_unknown_excluded(self):
        record = dict(id='r', group_id='g', split='train', family='speech',
                      intervals=[dict(start=0, end=3, label=None, verified=True),
                                 dict(start=3, end=4, label=0, verified=False)])
        result = audit.coverage([record], [])[0]
        self.assertEqual(result['negative_annotated_seconds'], 0)

    def test_historical_exposure_reproduced(self):
        rows = audit.coverage(audit.read(audit.OLD/'manifest.json'),
                              audit.read(audit.OLD/'runs/run-02/windows.json'))
        self.assertAlmostEqual(sum(r['negative_evaluated_seconds'] for r in rows
                                   if r['split'] == 'validation'), 1102.8)
        speech = next(r for r in rows if r['split'] == 'validation' and r['family'] == 'speech')
        self.assertAlmostEqual(speech['negative_evaluated_seconds'], 14.475)


if __name__ == '__main__':
    unittest.main()
