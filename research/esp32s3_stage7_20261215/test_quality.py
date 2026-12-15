"""Regression tests for unknown masking, AP ties and source-group sampling."""
import unittest
import numpy as np
from metrics import average_precision, classification, comparison, evaluate


class QualityTests(unittest.TestCase):
    def test_unknown_is_never_negative(self):
        scores = np.zeros((2, 521))
        states = np.full((2, 521), -1)
        scores[:, 1] = .9
        states[:, 0] = [1, 0]
        scores[:, 0] = [.5, .7]
        result = classification(scores, states, [0])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 0))
        self.assertEqual(result['unknown_predictions'], 2)
        self.assertEqual(result['precision'], .5)
        self.assertEqual(result['recall'], 1)

    def test_ap_ties_and_unknown_support(self):
        self.assertEqual(average_precision(np.array([1, 0]), np.array([.5, .5])), .5)
        self.assertEqual(average_precision(np.array([0, 1]), np.array([.5, .5])), .5)
        self.assertAlmostEqual(average_precision(np.array([1, 0, 1]), np.array([.9, .8, .7])), 5 / 6)
        self.assertIsNone(average_precision(np.array([1]), np.array([.9])))

    def test_ap_matches_independent_sklearn_implementation(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(7)
        for _ in range(20):
            truth = rng.integers(0, 2, 40)
            scores = rng.integers(0, 6, 40) / 5
            self.assertAlmostEqual(average_precision(truth, scores), average_precision_score(truth, scores), places=14)

    def test_numeric_metrics_all_521_outputs(self):
        a = np.zeros((1, 521))
        b = a.copy()
        b[0, 520] = 1
        result = comparison(a, b)
        self.assertEqual(result['mae'], 1 / 521)
        self.assertEqual(result['rmse'], np.sqrt(1 / 521))
        self.assertEqual(result['top1'], 0)
        self.assertEqual(result['top5'], .8)

    def test_cluster_bootstrap_paired_and_reproducible(self):
        scores = np.zeros((6, 521))
        scores[:, 0] = [.9, .8, .1, .2, .95, .05]
        states = np.full((6, 521), -1)
        states[:, 0] = [1, 1, 0, 0, 1, 0]
        models = {name: scores.copy() for name in ['fp32', 'w8a16', 'w16a16']}
        groups = ['a', 'a', 'b', 'b', 'c', 'c']
        result = evaluate(models, states, [0], groups, repeats=50)
        self.assertEqual(result, evaluate(models, states, [0], groups, repeats=50))
        self.assertEqual(result['bootstrap']['groups'], 3)
        for row in result['paired_differences'].values():
            self.assertEqual(row['f1']['low'], 0)
            self.assertEqual(row['f1']['high'], 0)
        self.assertLess(result['ci95']['fp32']['map']['valid'], 50)

    def test_invalid_states_rejected(self):
        with self.assertRaises(AssertionError):
            classification(np.zeros((1, 521)), np.full((1, 521), -2), [0])


if __name__ == '__main__':
    unittest.main()
