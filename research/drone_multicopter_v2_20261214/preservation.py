"""Compare stored FP32 constants, including the initial classifier columns."""
from collections import Counter
import hashlib

import numpy as np


def constants(path):
    from tensorflow.lite.python import schema_py_generated as schema
    model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    values, head = Counter(), {}
    for index in range(graph.TensorsLength()):
        tensor = graph.Tensors(index)
        buffer = model.Buffers(tensor.Buffer())
        if buffer.DataLength() == 0:
            continue
        shape = tuple(tensor.ShapeAsNumpy().tolist())
        raw = buffer.DataAsNumpy().tobytes()
        if shape in ((522, 1024), (522,)) and tensor.Type() == schema.TensorType.FLOAT32:
            head[shape] = np.frombuffer(raw, dtype='<f4').reshape(shape)
        else:
            values[(shape, tensor.Type(), hashlib.sha256(raw).hexdigest())] += 1
    if set(head) != {(522, 1024), (522,)}:
        raise ValueError('Expected exactly one functional 522-class FP32 head')
    return values, head


def verify_weights(baseline, candidate):
    before, old = constants(baseline)
    after, new = constants(candidate)
    if before != after:
        raise ValueError('Backbone or other stored constants changed')
    for shape in old:
        if old[shape][:521].tobytes() != new[shape][:521].tobytes():
            raise ValueError('Initial 521 FP32 classifier columns changed')
    return dict(backbone_constants_bitwise_equal=True, initial_521_columns_bitwise_equal=True,
                compared_constant_tensors=sum(before.values()), trainable_parameters=1025)
