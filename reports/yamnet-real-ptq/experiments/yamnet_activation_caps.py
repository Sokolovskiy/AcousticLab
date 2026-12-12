"""Build calibrated per-channel ReLU bounds without training pretrained weights."""
import numpy as np
import tensorflow as tf


def capped_head(reference, maxima):
    inp = tf.keras.Input(batch_size=1, shape=(96,64))
    x = tf.keras.layers.Reshape((96,64,1))(inp)
    index = 0
    for layer in reference.layers:
        if not isinstance(layer,(tf.keras.layers.Conv2D,tf.keras.layers.DepthwiseConv2D)):
            continue
        depthwise=isinstance(layer,tf.keras.layers.DepthwiseConv2D)
        beta,mean,var=reference.get_layer(layer.name+'/bn').get_weights()
        factor=1/np.sqrt(var+reference.get_layer(layer.name+'/bn').epsilon)
        weight=layer.get_weights()[0]*factor.reshape((1,1,-1,1) if depthwise else (1,1,1,-1))
        bias=beta-mean*factor
        cls=tf.keras.layers.DepthwiseConv2D if depthwise else tf.keras.layers.Conv2D
        op=cls(kernel_size=layer.kernel_size,strides=layer.strides,padding=layer.padding,
               activation='relu',use_bias=True,**({} if depthwise else {'filters':layer.filters}))
        x=op(x);op.set_weights([weight,bias])
        caps=np.maximum(maxima[index]*1.5,0.02).astype(np.float32)
        x=tf.minimum(x,tf.constant(caps.reshape(1,1,1,-1)))
        index+=1
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    dense=next(l for l in reference.layers if isinstance(l,tf.keras.layers.Dense))
    op=tf.keras.layers.Dense(521,activation='sigmoid');y=op(x);op.set_weights(dense.get_weights())
    return tf.keras.Model(inp,y)
