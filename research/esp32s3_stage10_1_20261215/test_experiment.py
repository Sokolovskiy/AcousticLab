"""Check paired definitions and independently recompute completed evidence."""
import unittest
import sys

import numpy as np
import soundfile as sf

from experiment import HERE, ROOT, FILES, FORMATS, WINDOW, HOP, starts, rank, comparison, read, sha
from summarize import load_scores


class MethodTests(unittest.TestCase):
    def test_complete_windows_without_padding(self):
        self.assertEqual(starts(160000), list(range(0, 144001, 8000)))
        self.assertEqual(starts(WINDOW - 1), [])
        self.assertEqual(starts(WINDOW), [0])
        self.assertEqual(starts(WINDOW + HOP), [0, HOP])

    def test_ties_use_canonical_index(self):
        np.testing.assert_array_equal(rank(np.zeros(521)), np.arange(5))

    def test_partial_overlap_and_global_rmse(self):
        baseline = np.array([[6., 5, 4, 3, 2, 1]])
        actual = np.array([[1., 6, 5, 4, 3, 2]])
        result = comparison(baseline, actual)
        self.assertEqual(result['top1_agreement'], 0)
        self.assertEqual(result['top5_agreement'], .8)
        self.assertEqual(result['top5_exact_set_agreement'], 0)
        self.assertAlmostEqual(result['rmse'], np.sqrt(5))


class EvidenceTests(unittest.TestCase):
    def test_saved_mel_matches_unprocessed_pcm_windows(self):
        import tensorflow as tf
        sys.path.insert(0, str(ROOT))
        from vendor.yamnet import features, params
        p = params.Params()
        self.assertEqual((p.patch_hop_seconds, p.mel_bands), (.48, 64))
        for filename in FILES:
            path = ROOT / 'research/esp32s3_stage9_1_20261215/results/speech-10s' / filename
            audio, _ = sf.read(path, dtype='float32')
            saved = np.load(HERE / f'prepared/{filename[:-4]}-mel.npy')
            self.assertEqual(saved.shape, (19, 1, 96, 64))
            for index in [0, 18]:
                start = starts(len(audio))[index]
                _, patches = features.waveform_to_log_mel_spectrogram_patches(
                    tf.constant(audio[start:start + WINDOW]), p)
                np.testing.assert_allclose(saved[index, 0], patches.numpy()[0], rtol=0, atol=1e-5)

    def test_input_hashes_and_unmodified_pcm_levels(self):
        for row in read(HERE / 'inputs.json')['records']:
            path = ROOT / row['path']
            self.assertEqual(sha(path), row['sha256'])
            info = sf.info(path)
            self.assertEqual((info.samplerate, info.channels, info.frames, info.subtype), (16000, 1, 160000, 'PCM_24'))
            audio, _ = sf.read(path, dtype='float32')
            self.assertEqual(float(np.abs(audio).max()), row['peak'])
            self.assertEqual(float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))), row['rms'])

    def test_every_window_and_class_preserved(self):
        windows = read(HERE / 'per-window.json')
        self.assertEqual(len(windows), 3 * 4 * 19)
        classes = read(HERE / 'class-map.json')
        self.assertEqual(len(classes), 521)
        self.assertEqual(classes[0]['display_name'], 'Speech')
        for scheme in FORMATS:
            for filename in FILES:
                values = load_scores(filename, scheme)
                selected = [row for row in windows if row['format'] == scheme and row['filename'] == filename]
                self.assertEqual([row['start_sample'] for row in selected], starts(160000))
                np.testing.assert_array_equal([row['speech_score'] for row in selected], values[:, 0])
                for row, vector in zip(selected, values):
                    self.assertEqual([item['index'] for item in row['top5']], rank(vector).tolist())

    def test_summary_recomputed_from_all_outputs(self):
        rows = read(HERE / 'metrics.json')['records']
        self.assertEqual(len(rows), 12)
        for row in rows:
            actual = load_scores(row['filename'], row['format'])
            baseline = load_scores(FILES[0], row['format'])
            self.assertEqual(row['speech_mean'], float(actual[:, 0].mean()))
            self.assertEqual(row['speech_min'], float(actual[:, 0].min()))
            self.assertEqual(row['speech_max'], float(actual[:, 0].max()))
            left, right = rank(baseline), rank(actual)
            self.assertEqual(row['top1_agreement'], float(np.mean(left[:, 0] == right[:, 0])))
            self.assertAlmostEqual(row['top5_agreement'], sum(len(set(a) & set(b)) for a, b in zip(left, right)) / 95)
            self.assertEqual(row['rmse'], float(np.sqrt(np.mean((actual - baseline) ** 2))))
            self.assertEqual([item['index'] for item in row['clip_top5']], rank(actual.mean(axis=0)).tolist())
            for item in row['clip_top5']:
                self.assertEqual(item['score'], float(actual.mean(axis=0)[item['index']]))

    def test_reference_probes_and_quantization_clipping(self):
        self.assertLessEqual(max(read(HERE / 'inputs.json')['fp32_archived_probe_max_errors']), 1e-5)
        for scheme in FORMATS[1:]:
            reference = read(HERE / f'{scheme}.json')
            self.assertTrue(reference['archived_probes_bit_exact'])
            for row in reference['records']:
                self.assertEqual(row['mel_input_clipped'], 0)
                self.assertEqual(row['mel_input_elements'], 19 * 96 * 64)

    def test_shared_plot_scale(self):
        mel = np.load(HERE / 'prepared/spectrograms.npy')
        config = read(HERE / 'plot-config.json')
        self.assertEqual(mel.shape[0], 4)
        self.assertEqual(config['log_mel_vmin'], float(mel.min()))
        self.assertEqual(config['log_mel_vmax'], float(mel.max()))


if __name__ == '__main__':
    unittest.main()
