"""Original Google pretrained YAMNet with its official FP32 front end."""
import numpy as np
from src.dsp import resample
from src.models.base import Adapter, load_labels
from src.models.manager import verify_asset, sha256


class YamnetFP32Adapter(Adapter):
    name = "YAMNet FP32"

    def __init__(self, cache):
        import tensorflow as tf
        from vendor.yamnet import yamnet, params, features
        self.tf, self.features = tf, features
        self.params = params.Params()
        path = verify_asset(cache, "yamnet-reference.h5")
        self.labels = load_labels(verify_asset(cache, "yamnet_class_map.csv"), 521)
        reference = yamnet.yamnet_frames_model(self.params)
        reference.load_weights(str(path))
        inputs = tf.keras.Input(shape=(96,64), dtype=tf.float32)
        scores, _ = yamnet.yamnet(inputs, self.params)
        self.model = tf.keras.Model(inputs, scores)
        self.model.set_weights(reference.get_weights())
        for a, b in zip(self.model.get_weights(), reference.get_weights()):
            np.testing.assert_array_equal(a, b)
        self.forward = tf.function(lambda x: self.model(x, training=False),
                                   input_signature=[tf.TensorSpec([None,96,64], tf.float32)])
        # Compile during background initialization, before the first captured window.
        self.forward(tf.zeros([1,96,64], dtype=tf.float32))
        self.metadata = {"checkpoint":"Original Google yamnet.h5", "precision":"FP32 CPU",
                         "bytes":path.stat().st_size, "parameters":reference.count_params(),
                         "input":"16 kHz mono → [N, 96, 64] float32 (official Google)",
                         "output":"[N, 521] independent sigmoid → mean patches",
                         "sample_rate":16000, "sha256":sha256(path), "backend":"TensorFlow CPU",
                         "quantization":"None"}

    def preprocess(self, samples, rate):
        x = resample(samples, rate, 16000)
        padded = self.features.pad_waveform(x, self.params)
        _, patches = self.features.waveform_to_log_mel_spectrogram_patches(padded, self.params)
        return patches, (int(padded.shape[0])-len(x))/16000

    def infer(self, features):
        return self.forward(features).numpy().mean(axis=0)

    def mel_image(self, features):
        return features[-1].numpy().T.copy()
