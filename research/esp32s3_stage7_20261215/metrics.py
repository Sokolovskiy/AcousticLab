"""Known-label metrics and paired source-cluster bootstrap, independent of runtimes."""
import numpy as np


def average_precision(labels, scores):
    """Integrate step precision-recall, treating equal scores as one threshold."""
    if not np.any(labels == 1) or not np.any(labels == 0):
        return None
    order = np.argsort(-scores, kind='stable')
    truth, values = labels[order], scores[order]
    end = np.r_[np.flatnonzero(np.diff(values)), len(values) - 1]
    tp = np.cumsum(truth)[end]
    recall = tp / np.sum(truth)
    precision = tp / (end + 1)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def ratios(tp, fp, fn):
    return dict(precision=float(tp / (tp + fp)) if tp + fp else None,
                recall=float(tp / (tp + fn)) if tp + fn else None,
                f1=float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None)


def classification(scores, states, targets):
    assert scores.shape == states.shape and scores.shape[1] == 521
    assert np.isin(states, [-1, 0, 1]).all() and np.isfinite(scores).all()
    predicted = scores >= .5
    tp = int(np.sum(predicted & (states == 1)))
    fp = int(np.sum(predicted & (states == 0)))
    fn = int(np.sum(~predicted & (states == 1)))
    per_class = {}
    for index in targets:
        known = states[:, index] >= 0
        truth, value = states[known, index], scores[known, index]
        estimate = value >= .5
        a, b, c = int(np.sum(estimate & (truth == 1))), int(np.sum(estimate & (truth == 0))), int(np.sum(~estimate & (truth == 1)))
        per_class[str(index)] = dict(positive=int(np.sum(truth == 1)), negative=int(np.sum(truth == 0)),
            tp=a, fp=b, fn=c, **ratios(a, b, c), ap=average_precision(truth, value))
    aps = [p['ap'] for p in per_class.values()]
    return dict(tp=tp, fp=fp, fn=fn, **ratios(tp, fp, fn),
        map=float(np.mean(aps)) if all(a is not None for a in aps) else None,
        unknown_predictions=int(np.sum(predicted & (states == -1))),
        total_predictions=int(predicted.sum()), per_class=per_class)


def comparison(reference, actual):
    delta = actual.astype(np.float64) - reference
    top_ref = np.argsort(-reference, axis=1, kind='stable')[:, :5]
    top_act = np.argsort(-actual, axis=1, kind='stable')[:, :5]
    return dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt(np.square(delta).mean())),
        top1=float(np.mean(top_ref[:, 0] == top_act[:, 0])),
        top5=float(np.mean([len(set(a) & set(b)) / 5 for a, b in zip(top_ref, top_act)])))


def evaluate(models, states, targets, groups, repeats=2000, seed=20261215):
    reference = models['fp32']
    points = {name: dict(**classification(value, states, targets), **comparison(reference, value))
              for name, value in models.items()}
    keys = ['precision', 'recall', 'f1', 'map', 'mae', 'rmse', 'top1', 'top5']
    unique = sorted(set(groups))
    blocks = [np.flatnonzero(np.asarray(groups) == group) for group in unique]
    rng = np.random.default_rng(seed)
    samples = {name: {key: [] for key in keys} for name in models}
    # Numeric sufficient statistics avoid repeatedly sorting all 521 outputs.
    terms = {}
    for name, value in models.items():
        delta = value.astype(np.float64) - reference
        a = np.argsort(-reference, axis=1, kind='stable')[:, :5]
        b = np.argsort(-value, axis=1, kind='stable')[:, :5]
        terms[name] = dict(mae=np.abs(delta).mean(1), mse=np.square(delta).mean(1),
            top1=(a[:, 0] == b[:, 0]), top5=np.array([len(set(x) & set(y)) / 5 for x, y in zip(a, b)]))
    for _ in range(repeats):
        indices = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        for name, value in models.items():
            result = classification(value[indices], states[indices], targets)
            result.update({key: float(terms[name][key][indices].mean()) for key in ['mae', 'top1', 'top5']})
            result['rmse'] = float(np.sqrt(terms[name]['mse'][indices].mean()))
            for key in keys:
                samples[name][key].append(result[key])

    def interval(values):
        valid = [v for v in values if v is not None]
        return dict(low=float(np.quantile(valid, .025)) if valid else None,
                    high=float(np.quantile(valid, .975)) if valid else None, valid=len(valid))

    intervals = {name: {key: interval(values) for key, values in row.items()} for name, row in samples.items()}
    differences = {}
    for name in ['w8a16', 'w16a16']:
        differences[name + '-fp32'] = {key: dict(estimate=points[name][key] - points['fp32'][key],
            **interval([a - b if a is not None and b is not None else None
                        for a, b in zip(samples[name][key], samples['fp32'][key])])) for key in keys}
    differences['w16a16-w8a16'] = {key: dict(estimate=points['w16a16'][key] - points['w8a16'][key],
        **interval([a - b if a is not None and b is not None else None for a, b in
                    zip(samples['w16a16'][key], samples['w8a16'][key])])) for key in keys}
    return dict(points=points, ci95=intervals, paired_differences=differences,
        bootstrap=dict(repeats=repeats, seed=seed, groups=len(unique), unit='YouTube uploader; all videos and clips retained',
                       method='paired percentile cluster bootstrap; all clips from sampled source retained'))
