"""Tests for the intervention, aggregation, masks and completed evidence."""
import unittest

import numpy as np

from experiment import HERE, STAGE7, GAINS, read, scale_pcm, audio_stats
from summarize import aggregate_audio, clip_scores, metrics


class MethodTests(unittest.TestCase):
    def test_gain_changes_only_amplitude(self):
        audio = np.array([-.2, 0, .1, .3], dtype=np.float32)
        for gain in GAINS.values():
            actual = scale_pcm(audio, gain)
            np.testing.assert_array_equal(actual, audio * np.float32(gain))
            self.assertEqual(actual.shape, audio.shape)
            self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(scale_pcm(audio, 1), audio)

    def test_no_saturation_or_normalization(self):
        audio = np.array([-1.2, 0, .6], dtype=np.float32)
        np.testing.assert_array_equal(scale_pcm(audio, 2), np.array([-2.4, 0, 1.2], dtype=np.float32))

    def test_silence_and_rails(self):
        self.assertEqual(audio_stats(np.zeros(10, dtype=np.float32))['rms'], 0)
        stats = audio_stats(np.array([-1, -.5, 0, 1, 1.1]))
        self.assertEqual(stats['clipping_fraction'], .6)
        self.assertEqual(stats['peak'], 1.1)

    def test_audio_rms_is_sample_weighted(self):
        short, long = np.ones(2), np.zeros(8)
        combined = aggregate_audio([audio_stats(short), audio_stats(long)])
        self.assertAlmostEqual(combined['rms'], np.sqrt(.2))
        self.assertEqual(combined['clipping_fraction'], .2)

    def test_clip_mean_not_max(self):
        patches = np.array([[0, .8], [1, .4], [.2, .2]], dtype=np.float32)
        actual = clip_scores(patches, [[0, 1], [2]])
        np.testing.assert_allclose(actual, [[.5, .6], [.2, .2]])

    def test_threshold_unknowns_and_ties(self):
        scores = np.zeros((3, 521))
        states = np.full((3, 521), -1)
        states[:, 0] = [1, 0, 1]
        scores[:, 0] = [.5, .5, .49]
        scores[:, 50] = 1
        result = metrics.classification(scores, states, [0])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 1))
        self.assertEqual(result['f1'], .5)
        self.assertAlmostEqual(result['map'], 7 / 12)
        agreement = metrics.comparison(scores, scores.copy())
        self.assertEqual(agreement['top1'], 1)
        self.assertEqual(agreement['top5'], 1)
        self.assertEqual(agreement['rmse'], 0)


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = read(HERE / 'inputs.json')
        cls.source = read(STAGE7 / 'data-manifest.json')

    def test_all_source_records_and_windows_preserved(self):
        self.assertEqual(len(self.inputs['records']), len(self.source['records']))
        for new, old in zip(self.inputs['records'], self.source['records']):
            self.assertEqual(new['filename'], old['filename'])
            self.assertEqual(new['levels']['g100']['patch_indices'], old['patch_indices'])
            for key, level in new['levels'].items():
                self.assertEqual(len(level['patch_indices']), len(old['patch_indices']))
                self.assertEqual(level['samples'], new['levels']['g100']['samples'])
                gain = GAINS[key]
                self.assertAlmostEqual(level['rms'], new['levels']['g100']['rms'] * gain, places=7)
                self.assertAlmostEqual(level['peak'], new['levels']['g100']['peak'] * gain, places=6)

    def test_boost_is_exactly_headroom_subset(self):
        for record in self.inputs['records']:
            eligible = record['levels']['g100']['peak'] < .5
            self.assertEqual(record['boost_eligible'], eligible)
            self.assertEqual('g200' in record['levels'], eligible)
            if eligible:
                self.assertEqual(record['levels']['g200']['rail_samples'], 0)
                self.assertLess(record['levels']['g200']['peak'], 1)

    def test_baseline_reproduction(self):
        self.assertLessEqual(self.inputs['baseline_max_mel_error'], 1e-5)
        self.assertLessEqual(self.inputs['baseline_max_score_error'], 1e-5)

    def test_measured_frontend_matches_pcm_gain_law(self):
        baseline = np.load(STAGE7 / 'prepared/mel.npy', mmap_mode='r')
        for key in ['g010', 'g050', 'g200']:
            altered = np.load(HERE / f'prepared/{key}-mel.npy', mmap_mode='r')
            for record in self.inputs['records'][::97]:
                if key not in record['levels']:
                    continue
                original = baseline[record['levels']['g100']['patch_indices'][0], 0].astype(np.float64)
                actual = altered[record['levels'][key]['patch_indices'][0], 0]
                expected = np.log(GAINS[key] * np.maximum(np.exp(original) - .001, 0) + .001)
                # Bound FP32 STFT cancellation error; this is a check, never an inference input.
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)

    def test_patch_inventory_and_all_probability_outputs(self):
        for key in ['g010', 'g050', 'g200']:
            indices = [i for record in self.inputs['records'] if key in record['levels']
                       for i in record['levels'][key]['patch_indices']]
            self.assertEqual(indices, list(range(len(indices))))
            for model in ['fp32', 'w8a16', 'w16a16']:
                values = np.load(HERE / f'prepared/{key}-{model}.npy', mmap_mode='r')
                self.assertEqual(values.shape, (len(indices), 521))
                scale = 1 if model == 'fp32' else read(HERE / f'{key}-{model}.json')['output_scale']
                self.assertTrue(np.isfinite(values).all())
                self.assertGreaterEqual(float(values.min()) * scale, 0)
                self.assertLessEqual(float(values.max()) * scale, 1)

    def test_completed_metrics_reference_own_baseline(self):
        result = read(HERE / 'metrics.json')
        original = read(STAGE7 / 'summary.json')
        for cohort, row in result['cohorts'].items():
            for model, entry in row['levels']['g100']['models'].items():
                point = entry['point']
                self.assertEqual(point['top1'], 1)
                self.assertEqual(point['top5'], 1)
                self.assertEqual(point['rmse'], 0)
                if cohort == 'full':
                    for metric in ['precision', 'recall', 'f1', 'map']:
                        self.assertEqual(point[metric], original['points'][model][metric])
                        self.assertEqual(entry['ci95'][metric], original['ci95'][model][metric])
        self.assertEqual(result['cohorts']['boost_headroom']['levels']['g200']['audio']['clipping_fraction'], 0)
        self.assertEqual(result['cohorts']['full']['source_indices'], list(range(len(self.source['records']))))
        self.assertEqual(result['cohorts']['boost_headroom']['source_indices'],
                         [i for i, record in enumerate(self.inputs['records']) if record['boost_eligible']])


if __name__ == '__main__':
    unittest.main()
