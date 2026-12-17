"""Validation-only threshold selection and paired Drone event metrics."""
from collections import defaultdict

import numpy as np

from research.drone_false_alarms_20261214.analysis import Evaluation, paired
from research.drone_false_alarms_20261214.temporal import decisions


class WindowMetrics(Evaluation):
    def __init__(self, rows):
        super().__init__(rows)
        self.duration = np.zeros(len(rows))
        for indexes in self.intervals.values():
            for i, following in zip(indexes, indexes[1:]):
                a, b = rows[i], rows[following]
                if a['label'] == 0 and b['start'] <= a['end']:
                    self.duration[i] = min(.5, b['end'] - a['end'])

    def metric(self, pred):
        result = super().metric(pred)
        duration = float(self.duration[np.asarray(pred, dtype=bool)].sum())
        result['active_negative_seconds'] = duration
        exposure = result['negative_seconds']
        result['active_negative_fraction'] = duration / exposure if exposure else None
        return result


def scan(rows, all_scores, threshold):
    evaluator = WindowMetrics(rows)
    speech_indexes = np.array([i for i, row in enumerate(rows) if row['family'] == 'speech'])
    speech = WindowMetrics([rows[i] for i in speech_indexes])
    old_pred = all_scores['baseline'] >= threshold
    baseline = evaluator.metric(old_pred)
    baseline['speech'] = speech.metric(old_pred[speech_indexes])
    sweep = []
    reports = {}
    grid = sorted({float(np.float32(i/100)) for i in range(1, 100)} | {threshold})
    for name, scores in all_scores.items():
        for rule in ('single', '2_consecutive'):
            for value in grid:
                pred = active(rows, scores, value, rule)
                result = evaluator.metric(pred)
                info = paired(baseline, result)
                delay = info['median_additional_delay_seconds']
                accepted = (result['fa_per_hour'] <= baseline['fa_per_hour'] * .5
                            and result['active_negative_fraction'] <= baseline['active_negative_fraction']
                            and result['event_recall'] >= max(.9, baseline['event_recall'])
                            and delay is not None and delay <= 1.)
                speech_result = speech.metric(pred[speech_indexes])
                sweep.append(dict(model=name, rule=rule, threshold=value, passes=accepted,
                                  false_events=result['false_events'], fa_per_hour=result['fa_per_hour'],
                                  recall=result['event_recall'], detected_events=result['detected_events'],
                                  active_fraction=result['active_negative_fraction'], delay=delay,
                                  speech_false_events=speech_result['false_events'],
                                  speech_fa_per_hour=speech_result['fa_per_hour'],
                                  speech_active_fraction=speech_result['active_negative_fraction'],
                                  new_misses=info['new_misses']))
        items = [r for r in sweep if r['model'] == name]
        full_recall = [r for r in items if r['recall'] >= max(.9, baseline['event_recall'])]
        reports[name] = dict(passing=sum(r['passes'] for r in items),
                             at_current_threshold=[r for r in items if r['threshold'] == threshold],
                             lowest_fa_with_required_recall=min(full_recall, key=rank) if full_recall else None)
    winners = [item for item in sweep if item['passes']]
    # Keep a research comparison even if there is no eligible operating point.
    selected = min(winners, key=rank) if winners else None
    trained_with_recall = [r for r in sweep if r['model'] != 'baseline' and r['recall'] >= .9]
    diagnostic = selected or (min(trained_with_recall, key=rank) if trained_with_recall else None)
    detail = None
    if diagnostic:
        pred = active(rows, all_scores[diagnostic['model']], diagnostic['threshold'], diagnostic['rule'])
        detail = dict(point=diagnostic, paired=paired(baseline, evaluator.metric(pred)),
                      bootstrap=bootstrap(rows, old_pred, pred))
    return dict(baseline=baseline, reports=reports, selection=selected, diagnostic=detail), sweep


def active(rows, scores, threshold, rule):
    if rule == 'single':
        return scores >= threshold
    return np.asarray(decisions(rows, scores, threshold, rule), dtype=bool)


def rank(row):
    return (row['fa_per_hour'], row['active_fraction'], row['delay'] if row['delay'] is not None else float('inf'),
            row['rule'] != 'single', row['model'], -row['threshold'])


def bootstrap(rows, baseline, candidate):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['group_id']].append(i)
    terms = []
    delays = []
    for indices in groups.values():
        evaluator = WindowMetrics([rows[i] for i in indices])
        a, b = evaluator.metric(baseline[indices]), evaluator.metric(candidate[indices])
        terms.append((b['false_events']-a['false_events'], a['negative_seconds'],
                      b['active_negative_seconds']-a['active_negative_seconds'],
                      b['detected_events']-a['detected_events'], a['positive_events']))
        delays.append(list(paired(a, b)['additional_delays'].values()))
    rng = np.random.default_rng(20261217)
    samples = rng.integers(0, len(terms), (2000, len(terms)))
    sums = np.asarray(terms)[samples].sum(axis=1)
    stats = dict(fa_per_hour_delta=3600*sums[sums[:, 1] > 0, 0]/sums[sums[:, 1] > 0, 1],
                 active_fraction_delta=sums[sums[:, 1] > 0, 2]/sums[sums[:, 1] > 0, 1],
                 recall_delta=sums[sums[:, 4] > 0, 3]/sums[sums[:, 4] > 0, 4])
    joint = [[d for i in sample for d in delays[i]] for sample in samples]
    stats['paired_median_delay_seconds'] = [float(np.median(x)) for x in joint if x]
    return {key: dict(valid=len(values), ci95=np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None)
            for key, values in stats.items()}
