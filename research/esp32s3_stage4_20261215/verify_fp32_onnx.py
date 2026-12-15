"""Compare exported ONNX FP32 against the original Keras scores before PTQ."""
import numpy as np
import onnx
import onnxruntime as ort
from collections import Counter
from common import HERE, sha, write

prepared = HERE / 'prepared'
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(str(prepared / 'yamnet.onnx'), options, providers=['CPUExecutionProvider'])
inputs = np.concatenate([np.load(prepared / f'{s}.npy') for s in ['calibration', 'evaluation']])
expected = np.concatenate([np.load(prepared / f'{s}fp32.npy') for s in ['cal-', '']])
actual = np.concatenate([session.run(None, {'mel': row[None]})[0] for row in inputs])
assert np.allclose(actual, expected, atol=2e-5, rtol=2e-4)
graph = onnx.load(str(prepared / 'yamnet.onnx'))
write(HERE / 'onnx-fp32-equivalence.json', dict(passed=True, samples=len(inputs),
    max_absolute_error=float(np.abs(actual - expected).max()), rmse=float(np.sqrt(np.mean((actual - expected) ** 2))),
    onnx_sha256=sha(prepared / 'yamnet.onnx'), operators=dict(Counter(n.op_type for n in graph.graph.node)),
    input_shape=[1, 1, 96, 64], output_shape=[1, 521], outputs=[v.name for v in graph.graph.output]))
