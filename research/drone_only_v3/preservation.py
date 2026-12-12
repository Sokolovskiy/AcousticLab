"""Compare integer graph contracts and frozen classifier slices without repairing exports."""
from pathlib import Path
import numpy as np


def integer_graph_audit(baseline_path, candidate_path):
    from tensorflow.lite.python import schema_py_generated as schema
    base = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(Path(baseline_path).read_bytes(), 0))
    candidate = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(Path(candidate_path).read_bytes(), 0))
    a, b = base.subgraphs[0], candidate.subgraphs[0]
    differences = []
    if len(a.operators) != len(b.operators) or len(a.tensors) != len(b.tensors):
        return dict(passed=False, differences=["Graph operator/tensor counts differ"], checked_tensors=0)
    for index, (left, right) in enumerate(zip(a.operators, b.operators)):
        ca = base.operatorCodes[left.opcodeIndex]
        cb = candidate.operatorCodes[right.opcodeIndex]
        if (ca.builtinCode != cb.builtinCode or ca.version != cb.version
                or not np.array_equal(left.inputs, right.inputs) or not np.array_equal(left.outputs, right.outputs)):
            differences.append(f"operator {index}: code/version/connectivity")
        if left.builtinOptionsType != right.builtinOptionsType:
            differences.append(f"operator {index}: options type")
        elif left.builtinOptions is not None:
            if vars(left.builtinOptions) != vars(right.builtinOptions):
                differences.append(f"operator {index}: options")
    fc = next(op for op in a.operators if base.operatorCodes[op.opcodeIndex].builtinCode == schema.BuiltinOperator.FULLY_CONNECTED)
    weights_index, bias_index = int(fc.inputs[1]), int(fc.inputs[2])
    for index, (left, right) in enumerate(zip(a.tensors, b.tensors)):
        if left.type != right.type or not np.array_equal(left.shape, right.shape):
            differences.append(f"tensor {index}: dtype/shape")
            continue
        qa, qb = left.quantization, right.quantization
        if (qa is None) != (qb is None):
            differences.append(f"tensor {index}: quantization presence")
        elif qa is not None:
            for field in ("scale", "zeroPoint"):
                va, vb = getattr(qa, field), getattr(qb, field)
                if index in (weights_index, bias_index) and va is not None and len(va) == 522:
                    va, vb = va[:521], vb[:521]
                if not np.array_equal(va, vb):
                    differences.append(f"tensor {index}: {field}")
            if qa.quantizedDimension != qb.quantizedDimension:
                differences.append(f"tensor {index}: quantizedDimension")
        da, db = base.buffers[left.buffer].data, candidate.buffers[right.buffer].data
        if index in (weights_index, bias_index) and da is not None and db is not None:
            dtype = np.int8 if index == weights_index else np.int32
            da = np.frombuffer(da.tobytes(), dtype=dtype).reshape(left.shape)[:521]
            db = np.frombuffer(db.tobytes(), dtype=dtype).reshape(right.shape)[:521]
        if not np.array_equal(da, db):
            differences.append(f"tensor {index}: frozen constant contents")
    return dict(passed=not differences, checked_tensors=len(a.tensors), differences=differences,
                classifier_weights_index=weights_index, classifier_bias_index=bias_index)
