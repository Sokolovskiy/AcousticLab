"""Numerical invariants, corrupt-capture rejection and actual device evidence tests."""
import json
import unittest
import numpy as np
from analyze import HERE, SHAPES, decode, metrics, read_json
from prepare import signals, reference, features, tf, Params

class FrontendTests(unittest.TestCase):
    def test_pcm_determinism_and_bounds(self):
        a,b=signals(),signals()
        self.assertEqual(len(a),18)
        for name in a:
            np.testing.assert_array_equal(a[name],b[name])
            self.assertEqual(a[name].shape,(15600,))
            self.assertEqual(a[name].dtype,np.dtype('<i2'))
        self.assertEqual(a['dc_negative'].min(),-32768)
        self.assertEqual(a['dc_positive'].max(),32767)

    def test_silence_floor(self):
        output=reference(signals()['silence'])
        for stage in ['normalization','windowing','fft','magnitude','mel']:
            self.assertFalse(np.any(output[stage]))
        np.testing.assert_array_equal(output['logmel'],np.full((96,64),np.log(np.float32(.001)),dtype=np.float32))

    def test_canonical_padding_and_shapes(self):
        p=Params()
        self.assertEqual(features.pad_waveform(tf.zeros(15600),p).shape,(15600,))
        for size,expected in [(0,15600),(15599,15600),(15601,23280)]:
            padded=features.pad_waveform(tf.zeros(size),p)
            self.assertEqual(padded.shape,(expected,))
        for key,value in reference(signals()['impulse']).items():
            self.assertEqual(value.shape,SHAPES[key])

    def test_no_centered_framing(self):
        pcm=signals()['impulse']
        actual=reference(pcm)
        window=tf.signal.hann_window(400,periodic=True).numpy()
        expected=np.stack([pcm[f*160:f*160+400].astype(np.float32)/32768*window for f in range(96)])
        np.testing.assert_array_equal(actual['windowing'],expected)
        # An impulse at sample zero is suppressed by the first Hann coefficient.
        self.assertEqual(actual['windowing'][0,0],0)

    def test_relative_error_zero_policy(self):
        result=metrics(np.array([0.,2.]),np.array([1.,3.]))
        self.assertEqual(result['relative_zero_excluded'],1)
        self.assertEqual(result['relative_mae'],.5)
        self.assertIsNone(metrics(np.zeros(3),np.zeros(3))['relative_l2'])
        self.assertFalse(metrics(np.array([0.]),np.array([-0.]))['bit_exact'])
        with self.assertRaises(AssertionError): metrics([0],[float('nan')])

    def test_capture_rejects_incomplete_and_corrupt(self):
        with self.assertRaises(AssertionError): decode(b'READY stage8\nINIT 1\n')
        with self.assertRaises(AssertionError): decode(b'ARRAY 0 mel 5\n12345\n')
        with self.assertRaises(AssertionError): decode(b'ARRAY 0 logmel 24576\nshort')
        data=np.full((96,64),np.nan,dtype='<f4').tobytes()
        with self.assertRaises(AssertionError): decode(b'ARRAY 0 logmel 24576\n'+data+b'\n')

    def test_complete_physical_capture(self):
        a,capture=decode((HERE/'boot1.uart').read_bytes())
        self.assertEqual(len(a),18*6)
        self.assertEqual(len(capture['times']),180)
        # Removing or duplicating a valid record must be detected.
        raw=(HERE/'boot2.uart').read_bytes()
        start=raw.index(b'TIME ')
        end=raw.index(b'\n',start)+1
        for bad in [raw[:start]+raw[end:],raw[:end]+raw[start:end]+raw[end:]]:
            with self.assertRaises(AssertionError): decode(bad)

    def test_device_input_and_window_exact(self):
        arrays,_=decode((HERE/'boot1.uart').read_bytes())
        for index in range(18):
            expected=np.load(HERE/'prepared'/f'{index:02d}-reference.npz')
            for stage in ['normalization','windowing']:
                np.testing.assert_array_equal(arrays[index,stage],expected[stage])
                self.assertEqual(arrays[index,stage].tobytes(),expected[stage].tobytes())

    def test_error_propagation(self):
        # Bounds use observed upstream errors and standard FP32 gamma_n, not a fitted log-mel tolerance.
        u=2.**-24
        gamma=lambda n:n*u/(1-n*u)
        weights=tf.signal.linear_to_mel_weight_matrix(64,257,16000,125.,7500.).numpy().astype(np.float64)
        arrays,_=decode((HERE/'boot1.uart').read_bytes())
        for index in range(18):
            ref=np.load(HERE/'prepared'/f'{index:02d}-reference.npz')
            actual={stage:arrays[index,stage].astype(np.float64) for stage in SHAPES}
            fft_error=np.linalg.norm(actual['fft']-ref['fft'].astype(np.float64),axis=-1)
            mag_bound=fft_error+gamma(8)*(actual['magnitude']+ref['magnitude'])
            self.assertTrue(np.all(np.abs(actual['magnitude']-ref['magnitude'])<=mag_bound))
            mel_bound=np.abs(actual['magnitude']-ref['magnitude'])@weights+gamma(514)*(actual['magnitude']+ref['magnitude'])@weights
            self.assertTrue(np.all(np.abs(actual['mel']-ref['mel'])<=mel_bound))
            # Both implementations add offset and evaluate log in FP32; cancellation is conditioned by +0.001.
            low=np.minimum(actual['mel'],ref['mel'])+.001
            log_bound=np.abs(actual['mel']-ref['mel'])/low+gamma(8)*(1+np.abs(actual['logmel'])+np.abs(ref['logmel']))
            self.assertTrue(np.all(np.abs(actual['logmel']-ref['logmel'])<=log_bound))

    def test_full_flash_restored(self):
        import hashlib
        state=read_json(HERE/'final-device-state.json')
        self.assertTrue(state['restored'] and state['full_readback_match'])
        for name in ['pre-stage8-flash.bin','post-stage8-flash.bin']:
            path=HERE/name
            self.assertEqual(path.stat().st_size,16777216)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),state['before_sha256'])

    def test_summary_reproduces_errors(self):
        summary=read_json(HERE/'summary.json')
        self.assertEqual(summary['pooled_latency_us']['n'],540)
        manifest=read_json(HERE/'input-manifest.json')
        for name,spec in manifest['signals'].items():
            index=spec['index']
            ref=np.load(HERE/'prepared'/f'{index:02d}-reference.npz')
            device=np.load(HERE/'prepared'/f'{index:02d}-device.npz')
            for stage in SHAPES:
                self.assertEqual(metrics(ref[stage],device[stage]),summary['comparison'][name][stage])

if __name__=='__main__': unittest.main()
