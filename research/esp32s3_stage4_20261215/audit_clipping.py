"""Measure parameter clipping against original fused FP32 ONNX initializers."""
import numpy as np
import onnx
from onnx.numpy_helper import to_array
from common import HERE, read, write

graph = onnx.load(str(HERE / 'prepared/yamnet.onnx'))
initializers = {t.name: to_array(t).astype(np.float64) for t in graph.graph.initializer}
for scheme in ['w8a8', 'w8a16', 'w16a16']:
    records = []
    for op in read(HERE / f'audit-{scheme}.json'):
        for tensor in op['tensors']:
            if not tensor['parameter'] or tensor['name'] not in initializers:
                continue
            values = initializers[tensor['name']]
            rounded = np.floor(values / tensor['scale'] + .5)
            low, high = tensor['minimum'], tensor['maximum']
            quantized = np.clip(rounded, low, high)
            records.append(dict(operation=op['name'], tensor=tensor['name'], bits=tensor['bits'],
                elements=int(values.size), clipped=int(((rounded < low) | (rounded > high)).sum()),
                boundary=int(((quantized == low) | (quantized == high)).sum())))
    assert len(records) == 56  # 27 Conv weights/biases plus Dense weights/bias.
    write(HERE / f'parameter-clipping-{scheme}.json', dict(parameters=records,
        elements=sum(r['elements'] for r in records), clipped=sum(r['clipped'] for r in records),
        boundary=sum(r['boundary'] for r in records)))
