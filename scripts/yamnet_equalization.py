"""Algebraic cross-layer equalization of pretrained YAMNet, without training."""
import numpy as np
import tensorflow as tf


def equalized_head(reference, activation_maxima=None):
    layers = []
    for layer in reference.layers:
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            bn = reference.get_layer(layer.name + "/bn")
            weights = layer.get_weights()[0].astype(np.float64)
            beta, mean, variance = bn.get_weights()
            factor = 1 / np.sqrt(variance.astype(np.float64) + bn.epsilon)
            depthwise = isinstance(layer, tf.keras.layers.DepthwiseConv2D)
            weights *= factor.reshape((1, 1, -1, 1) if depthwise else (1, 1, 1, -1))
            bias = beta - mean * factor
            layers.append({"weights": weights, "bias": bias, "depthwise": depthwise, "source": layer})
    dense = next(l for l in reference.layers if isinstance(l, tf.keras.layers.Dense))
    kernel, bias = dense.get_weights()
    layers.append({"weights": kernel.astype(np.float64), "bias": bias.astype(np.float64), "dense": True})
    for _ in range(1 if activation_maxima is not None else 10):
        for index, (previous, following) in enumerate(zip(layers, layers[1:])):
            w, v = previous["weights"], following["weights"]
            p = np.max(np.abs(w), axis=(0, 1, 3) if previous["depthwise"] else (0, 1, 2))
            if activation_maxima is not None:
                p = np.maximum(activation_maxima[index], 1e-8)
            n = np.max(np.abs(v), axis=1 if following.get("dense") else (0, 1, 3))
            scale = np.ones_like(p)
            valid = (p > 1e-10) & (n > 1e-10)
            bounds = (0.1, 10)
            scale[valid] = np.clip(np.sqrt(n[valid] / p[valid]), *bounds)
            w *= scale.reshape((1, 1, -1, 1) if previous["depthwise"] else (1, 1, 1, -1))
            previous["bias"] *= scale
            v /= scale[:, None] if following.get("dense") else scale.reshape(1, 1, -1, 1)
    inp = tf.keras.Input(batch_size=1, shape=(96, 64))
    x = tf.keras.layers.Reshape((96, 64, 1))(inp)
    for index, entry in enumerate(layers[:-1]):
        source = entry["source"]
        cls = tf.keras.layers.DepthwiseConv2D if entry["depthwise"] else tf.keras.layers.Conv2D
        kwargs = {} if entry["depthwise"] else {"filters": source.filters}
        op = cls(kernel_size=source.kernel_size, strides=source.strides, padding=source.padding,
                 use_bias=True, activation="relu", name=f"equalized_{index}", **kwargs)
        x = op(x)
        op.set_weights([entry["weights"].astype(np.float32), entry["bias"].astype(np.float32)])
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    op = tf.keras.layers.Dense(kernel.shape[1], activation="sigmoid")
    y = op(x)
    op.set_weights([layers[-1]["weights"].astype(np.float32), layers[-1]["bias"].astype(np.float32)])
    return tf.keras.Model(inp, y)
