"""Validate complete new evidence independently of the inference process."""
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from metrics import classification, comparison
from summarize import HERE, ROOT, read, load


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.mapping, cls.patches, cls.models, cls.states, cls.groups = load()
        cls.summary = read(HERE / 'summary.json')

    def test_unknown_and_exact_projection(self):
        self.assertEqual(self.states.shape, (580, 521))
        self.assertEqual(sorted(self.mapping.values()), [0, 69, 76, 361, 363, 371])
        outside = sorted(set(range(521)) - set(self.mapping.values()))
        self.assertTrue(np.all(self.states[:, outside] == -1))
        self.assertTrue(np.all(self.states[:, list(self.mapping.values())] >= 0))
        for r in self.records:
            present = {e['event_label'] for e in r['events']}
            for label, index in self.mapping.items():
                self.assertEqual(r['states'][index], int(label in present))

    def test_all_audio_bytes_and_annotations(self):
        labels = read(HERE / 'data-manifest.json')
        self.assertFalse(labels['final_holdout_used'])
        self.assertEqual(labels['threshold'], .5)
        self.assertEqual(labels['class_count'], 521)
        self.assertEqual(digest(HERE / 'public.tsv'), labels['labels_sha256'])
        for r in self.records:
            self.assertEqual(digest(ROOT / r['path']), r['sha256'])
            self.assertEqual(r['license'], 'Creative Commons Attribution license (reuse allowed)')
            self.assertEqual(r['starts_samples'], list(range(0, round(r['duration'] * 16000) - 15600 + 1, 8000)))
            self.assertTrue(all(float(e['offset']) <= r['duration'] + .001 for e in r['events']))

    def test_original_sources_stay_together(self):
        source_groups = {}
        for r in self.records:
            source_groups.setdefault(r['source_id'], set()).add(r['group'])
        self.assertTrue(all(len(g) == 1 for g in source_groups.values()))
        self.assertEqual(len(set(self.groups)), 411)
        self.assertEqual(read(HERE / 'creator-audit.json')['overlapping_clips'], [])
        pcm = read(HERE / 'pcm-audit.json')
        self.assertEqual(len(pcm['records']), len(self.records))
        self.assertEqual(pcm['historical_matches'], [])
        self.assertEqual(pcm['cross_author_duplicates'], [])

    def test_predictions_and_point_metrics_recompute(self):
        for name in self.models:
            scores = self.patches[name]
            self.assertTrue(np.isfinite(scores).all())
            self.assertTrue(((scores >= 0) & (scores <= 1)).all())
            result = classification(self.models[name], self.states, list(self.mapping.values()))
            result.update(comparison(self.models['fp32'], self.models[name]))
            self.assertEqual(result, self.summary['points'][name])
            self.assertEqual(comparison(self.patches['fp32'], scores), self.summary['patch_comparison'][name])
            np.testing.assert_array_equal(np.load(HERE / f'prepared/{name}-clip.npy'), self.models[name])
        for name in ['w8a16', 'w16a16']:
            self.assertEqual(digest(HERE / f'prepared/{name}.npy'), read(HERE / f'{name}-inference.json')['output_sha256'])

    def test_ci_metadata_and_support(self):
        self.assertEqual(self.summary['bootstrap']['groups'], 411)
        self.assertEqual(self.summary['bootstrap']['repeats'], 2000)
        for model, row in self.summary['ci95'].items():
            for key, interval in row.items():
                self.assertEqual(interval['valid'], 2000)
                self.assertLessEqual(interval['low'], interval['high'])
        for row in self.summary['support'].values():
            self.assertGreaterEqual(row['positive_groups'], 10)
            self.assertGreaterEqual(row['negative_groups'], 10)

    def test_quality_matches_independent_sklearn_implementation(self):
        from sklearn.metrics import average_precision_score, precision_recall_fscore_support
        indices = list(self.mapping.values())
        truth = self.states[:, indices]
        for name, scores in self.models.items():
            values = scores[:, indices]
            expected = precision_recall_fscore_support(truth, values >= .5, average='micro')
            actual = self.summary['points'][name]
            for key, value in zip(['precision', 'recall', 'f1'], expected[:3]):
                self.assertAlmostEqual(actual[key], value, places=14)
            self.assertAlmostEqual(actual['map'], average_precision_score(truth, values, average='macro'), places=14)

    def test_stage6_evidence_and_arrays_unchanged(self):
        stage6 = ROOT / 'research/esp32s3_stage6_20261215'
        for name, meta in read(stage6 / 'evidence-manifest.json').items():
            self.assertEqual(digest(stage6 / name), meta['sha256'])
        for meta in read(stage6 / 'excluded-artifacts.json'):
            self.assertEqual(digest(ROOT / meta['path']), meta['sha256'])

    def test_fp32_matches_canonical_waveform_model(self):
        import soundfile as sf
        import tensorflow as tf
        from scipy.signal import resample_poly
        sys.path.insert(0, str(ROOT))
        from vendor.yamnet import params, yamnet
        original = yamnet.yamnet_frames_model(params.Params())
        original.load_weights(str(ROOT / 'models/yamnet-reference.h5'))
        # End-to-end raw waveform inference checks preprocessing and classifier.
        for position in np.linspace(0, len(self.records) - 1, 16).astype(int):
            record = self.records[position]
            audio, rate = sf.read(ROOT / record['path'], dtype='float32', always_2d=True)
            divisor = math.gcd(rate, 16000)
            waveform = resample_poly(audio.mean(1), 16000 // divisor, rate // divisor).astype(np.float32)
            offset = record['starts_samples'][0]
            expected = original(tf.constant(waveform[offset:offset + 15600]), training=False)[0].numpy()
            self.assertEqual(expected.shape, (1, 521))
            np.testing.assert_allclose(expected[0], self.patches['fp32'][record['patch_indices'][0]], rtol=0, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
