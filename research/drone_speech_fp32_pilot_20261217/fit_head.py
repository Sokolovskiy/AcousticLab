"""Fit the Drone output against window loss and patch its FP32 TFLite buffers."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def head_layout(blob):
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.Model.GetRootAsModel(blob, 0)
    graph = model.Subgraphs(0)
    heads = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != schema.BuiltinOperator.FULLY_CONNECTED:
            continue
        inputs = [int(j) for j in op.InputsAsNumpy()]
        tensors = [graph.Tensors(j) for j in inputs]
        if [tuple(t.ShapeAsNumpy()) for t in tensors] == [(1, 1024), (522, 1024), (522,)]:
            heads.append((inputs[0], tensors[1:], int(op.Outputs(0))))
    (embedding, tensors, logits), = heads
    consumers = [graph.Operators(i) for i in range(graph.OperatorsLength())
                 if logits in graph.Operators(i).InputsAsNumpy()]
    (logistic,) = consumers
    if (model.OperatorCodes(logistic.OpcodeIndex()).BuiltinCode() != schema.BuiltinOperator.LOGISTIC
            or list(logistic.OutputsAsNumpy()) != list(graph.OutputsAsNumpy())):
        raise ValueError('Classifier is not the final independent sigmoid head')
    buffers = []
    for tensor in tensors:
        buffer = model.Buffers(tensor.Buffer())
        references = sum(graph.Tensors(i).Buffer() == tensor.Buffer() for i in range(graph.TensorsLength()))
        if tensor.Type() != schema.TensorType.FLOAT32 or references != 1:
            raise ValueError('Unexpected shared or non-FP32 classifier buffer')
        values = buffer.DataAsNumpy().view('<f4').reshape(tuple(tensor.ShapeAsNumpy()))
        buffers.append(values)
    return embedding, *buffers


def export(base, destination, params):
    raw = bytearray(base.read_bytes())
    _, weights, bias = head_layout(raw)
    weights[521] = params[:-1]
    bias[521] = params[-1]
    with destination.open('xb') as handle:
        handle.write(raw)


def window_scores(embedding, counts, params):
    offsets = np.r_[0, np.cumsum(counts[:-1])]
    return np.add.reduceat(expit(embedding @ params[:-1] + params[-1]), offsets) / counts


def window_loss(params, features, offsets, window_for_patch, signs, counts, weights, c):
    """Binary cross-entropy of the mean sigmoid, stable even for saturated logits."""
    logits = features @ params[:-1] + params[-1]
    signed_logits = signs[window_for_patch] * logits
    log_prob = -np.logaddexp(0., -signed_logits)
    log_sum = np.logaddexp.reduceat(log_prob, offsets)
    loss = weights @ (np.log(counts) - log_sum) + (params[:-1] @ params[:-1]) / (2 * c)
    slope = (-weights[window_for_patch] * signs[window_for_patch]
             * np.exp(log_prob - log_sum[window_for_patch]) * expit(-signed_logits))
    gradient = np.r_[features.T @ slope + params[:-1] / c, slope.sum()]
    return loss, gradient


def fit(features, counts, truth, weights, c, start):
    offsets = np.r_[0, np.cumsum(counts[:-1])]
    patch_window = np.repeat(np.arange(len(counts)), counts)
    result = minimize(window_loss, start, method='L-BFGS-B', jac=True,
                      args=(features, offsets, patch_window, 2 * truth - 1, counts, weights, c),
                      options={'maxiter': 5000, 'ftol': 1e-11, 'gtol': 1e-6})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f'L-BFGS-B failed at C={c}: {result.message}')
    return result.x, dict(iterations=int(result.nit), loss=float(result.fun), convergence=str(result.message))
