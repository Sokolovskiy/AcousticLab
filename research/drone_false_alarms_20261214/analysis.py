"""Validation-only selection, paired event analysis and source-group uncertainty."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_false_alarms_20261214.study import CONFIG, digest, read, save
from research.drone_false_alarms_20261214.temporal import decisions


class Evaluation:
    def __init__(self, rows):
        self.rows = rows
        self.truth = np.array([r['label'] == 1 for r in rows])
        self.intervals = defaultdict(list)
        for index, row in enumerate(rows):
            if row['label'] not in (0, 1):
                raise ValueError('Unknown cannot enter metrics')
            self.intervals[(row['recording_id'], row['interval_id'])].append(index)
        self.exposure = 0.
        for indexes in self.intervals.values():
            last_end = None
            for index in indexes:
                row = rows[index]
                if not row['label']:
                    self.exposure += row['end'] - max(row['start'], last_end if last_end is not None else row['start'])
                last_end = row['end']

    def metric(self, pred):
        pred = np.asarray(pred, dtype=bool)
        if pred.shape != self.truth.shape:
            raise ValueError('Prediction size mismatch')
        positives, negatives = int(sum(self.truth)), int(sum(~self.truth))
        tp, fp = int(sum(pred & self.truth)), int(sum(pred & ~self.truth))
        alarm_count, events, hits = 0, 0, {}
        for key, indexes in self.intervals.items():
            values = pred[indexes]
            if self.truth[indexes[0]]:
                events += 1
                detected = np.flatnonzero(values)
                if len(detected):
                    row = self.rows[indexes[detected[0]]]
                    hits[f'{key[0]}::{key[1]}'] = row['end'] - row['interval_start']
            else:
                for position, index in enumerate(indexes):
                    adjacent = position and abs(self.rows[index]['start'] - self.rows[indexes[position-1]]['start'] - .5) < 1e-8
                    alarm_count += int(pred[index] and not (adjacent and pred[indexes[position-1]]))
        return dict(windows=len(pred), positive_windows=positives, negative_windows=negatives,
            tp=tp, fp=fp, fn=positives-tp, tn=negatives-fp,
            window_precision=tp/(tp+fp) if tp+fp else None,
            window_recall=tp/positives if positives else None,
            positive_negative_window_fraction=fp/negatives if negatives else None,
            positive_positive_window_fraction=tp/positives if positives else None,
            false_events=alarm_count, negative_seconds=self.exposure,
            fa_per_hour=alarm_count*3600/self.exposure if self.exposure else None,
            positive_events=events, detected_events=len(hits), missed_events=events-len(hits),
            event_recall=len(hits)/events if events else None,
            median_latency_seconds=float(np.median(list(hits.values()))) if hits else None,
            event_latency=hits)


def paired(base, candidate):
    before, after = base['event_latency'], candidate['event_latency']
    common = sorted(before.keys() & after.keys())
    delays = [after[k]-before[k] for k in common]
    return dict(joint_events=len(common), median_additional_delay_seconds=float(np.median(delays)) if delays else None,
        additional_delays=dict(zip(common, delays)), new_misses=sorted(before.keys()-after.keys()),
        newly_detected=sorted(after.keys()-before.keys()))


def eligible(stats, base):
    delay = stats['paired']['median_additional_delay_seconds']
    return stats['event_recall'] >= base['event_recall'] and delay is not None and delay <= 2.


def rank(item):
    return (item['fa_per_hour'], item['paired']['median_additional_delay_seconds'],
        item['head'] != 'baseline', CONFIG['rules'].index(item['rule']), item['offset'] != 0,
        item['C'] or 0, -item['threshold'])


def compact(stats):
    result = {k:v for k,v in stats.items() if k not in ('event_latency', 'paired')}
    if 'paired' in stats:
        result.update(paired_median_additional_delay_seconds=stats['paired']['median_additional_delay_seconds'],
                      jointly_detected_events=stats['paired']['joint_events'],
                      new_misses=len(stats['paired']['new_misses']),newly_detected_events=len(stats['paired']['newly_detected']))
    return result


def bootstrap(rows, base_pred, new_pred, repeats=2000):
    groups = sorted({r['group_id'] for r in rows})
    sufficient = []
    for group in groups:
        indexes = np.array([i for i,r in enumerate(rows) if r['group_id'] == group])
        evaluator = Evaluation([rows[i] for i in indexes])
        a, b = evaluator.metric(base_pred[indexes]), evaluator.metric(new_pred[indexes])
        sufficient.append((a, b, list(paired(a,b)['additional_delays'].values())))
    rng = np.random.default_rng(CONFIG['seed'])
    values = defaultdict(list)
    for _ in range(repeats):
        sample = rng.integers(0, len(groups), len(groups))
        for key, numerator, denominator, scale in (
            ('fa_per_hour_delta','false_events','negative_seconds',3600),
            ('event_recall_delta','detected_events','positive_events',1),
            ('negative_window_fraction_delta','fp','negative_windows',1),
            ('window_recall_delta','tp','positive_windows',1)):
            den = sum(sufficient[i][0][denominator] for i in sample)
            if den:
                values[key].append(scale*sum(sufficient[i][1][numerator]-sufficient[i][0][numerator] for i in sample)/den)
        precision = []
        for side in (0,1):
            tp = sum(sufficient[i][side]['tp'] for i in sample)
            fp = sum(sufficient[i][side]['fp'] for i in sample)
            precision.append(tp/(tp+fp) if tp+fp else None)
        if None not in precision:
            values['window_precision_delta'].append(precision[1]-precision[0])
        delays = [d for i in sample for d in sufficient[i][2]]
        if delays:
            values['paired_median_additional_delay_seconds'].append(float(np.median(delays)))
    return dict(groups=groups, repeats=repeats, intervals={k:dict(valid_replicates=len(v), undefined_replicates=repeats-len(v),
        ci95=np.percentile(v,[2.5,97.5]).tolist() if v else None) for k,v in values.items()},
        limitation='Conditional on validation-selected parameters; few conservative groups, independence not established; no test inference')


def analyze(name):
    output = LAB / 'runs' / name
    if (output/'diagnostic-status.json').exists():
        raise ValueError('Diagnostic runs are excluded from candidate selection')
    if not (output/'inference-complete.json').exists() or read(output/'input-lock.json') != read(LAB/'input-lock.json'):
        raise ValueError('Inference must be complete and use the current frozen protocol')
    target = output / 'analysis'
    target.mkdir(exist_ok=False)
    save(target / 'code-lock.json', {p.name:digest(p) for p in LAB.glob('*.py')})
    rows_all = read(output / 'windows.json')
    mask = np.array([r['split'] == 'validation' for r in rows_all])
    rows = [r for r in rows_all if r['split'] == 'validation']
    heads = {'baseline':np.load(output/'features.npz')['baseline'][mask,521]}
    for value in CONFIG['C']:
        heads[f'C-{value:g}'] = np.load(output/f'C-{value:g}'/'scores.npz')['scores'][mask,521]
    evaluator = Evaluation(rows)
    threshold = read(output / 'runtime-baseline.json')['threshold']
    base_pred = heads['baseline'] >= threshold
    base = evaluator.metric(base_pred)
    choices, predictions = [], {}
    grid = sorted(set([float(np.float32(t)) for t in np.arange(.01,1,.01)] + [threshold]))
    for head, scores in heads.items():
        for rule in CONFIG['rules']:
            for offset in CONFIG['hysteresis_offsets']:
                for on in grid:
                    pred = np.array(decisions(rows, scores, on, rule, offset), dtype=bool)
                    stats = evaluator.metric(pred)
                    identity = f'{head}/{rule}/h{offset:g}/t{on:.9g}'
                    stats.update(id=identity, head=head, C=None if head=='baseline' else float(head[2:]), rule=rule, offset=offset, threshold=on)
                    stats['paired'] = paired(base, stats)
                    stats['eligible'] = eligible(stats, base)
                    choices.append(stats)
                    predictions[identity] = pred
        print('Swept', head, flush=True)
    best = min((s for s in choices if s['eligible']), key=rank)
    baseline = next(s for s in choices if s['head']=='baseline' and s['rule']=='single' and s['offset']==0 and s['threshold']==threshold)
    selectors = {
        'baseline':lambda s:s['id']==baseline['id'],
        'threshold_only':lambda s:s['head']=='baseline' and s['rule']=='single' and s['offset']==0,
        'temporal_current_threshold':lambda s:s['head']=='baseline' and s['rule']!='single' and s['offset']==0 and s['threshold']==threshold,
        'temporal_tuned_threshold':lambda s:s['head']=='baseline' and s['rule']!='single' and s['offset']==0,
        'hysteresis_baseline_head':lambda s:s['head']=='baseline' and s['offset']>0,
    }
    for value in CONFIG['C']:
        selectors[f'C-{value:g}_alone'] = lambda s,v=value:s['C']==v and s['rule']=='single' and s['offset']==0
        selectors[f'C-{value:g}_temporal'] = lambda s,v=value:s['C']==v and (s['rule']!='single' or s['offset']>0)
    summaries = {}
    for method, match in selectors.items():
        valid = [s for s in choices if match(s) and s['eligible']]
        if not valid:
            summaries[method] = dict(eligible=False)
            continue
        winner = min(valid, key=rank)
        pred = predictions[winner['id']]
        family = {}
        for family_name in sorted({r['family'] for r in rows}):
            indexes = np.array([i for i,r in enumerate(rows) if r['family']==family_name])
            ev = Evaluation([rows[i] for i in indexes])
            family[family_name] = dict(baseline=ev.metric(base_pred[indexes]), candidate=ev.metric(pred[indexes]))
        summaries[method] = dict(candidate=winner, families=family, uncertainty=bootstrap(rows,base_pred,pred))
    save(target/'methods.json', summaries)
    save(target/'baseline.json', base)
    save(target/'selected.json', dict(candidate=best, status='development_candidate', test_accessed=False,
        production_changed=False, strict_validation_fa_improvement=best['fa_per_hour'] < base['fa_per_hour']))
    with (target/'sweep.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(compact(choices[0])))
        writer.writeheader()
        writer.writerows(compact(s) for s in choices)
    np.savez_compressed(target/'decisions.npz', baseline=base_pred, selected=predictions[best['id']])
    save(target/'frozen.json', dict(selected_id=best['id'], selected_sha256=digest(target/'selected.json'),
        sweep_sha256=digest(target/'sweep.csv'), protocol_sha256=digest(LAB/'protocol.json'), test_accessed=False))
    print('SELECTED',json.dumps(best),flush=True)


def reproduce(name):
    output = LAB / 'runs' / name
    target = output / 'analysis'
    rows_all = read(output / 'windows.json')
    mask = np.array([r['split']=='validation' for r in rows_all])
    rows = [r for r in rows_all if r['split']=='validation']
    heads = {'baseline':np.load(output/'features.npz')['baseline'][mask,521]}
    for value in CONFIG['C']:
        heads[f'C-{value:g}'] = np.load(output/f'C-{value:g}'/'scores.npz')['scores'][mask,521]
    evaluator = Evaluation(rows)
    threshold = read(output/'runtime-baseline.json')['threshold']
    base = evaluator.metric(heads['baseline']>=threshold)
    assert base == read(target/'baseline.json')
    checked = 0
    with (target/'sweep.csv').open(encoding='utf-8',newline='') as stream:
        for item in csv.DictReader(stream):
            pred = decisions(rows, heads[item['head']],float(item['threshold']),item['rule'],float(item['offset']))
            stats = evaluator.metric(pred)
            for key in stats.keys()-{'event_latency'}:
                expected = None if item[key]=='' else float(item[key])
                assert stats[key] == expected, (item['id'],key)
            stats['paired']=paired(base,stats)
            for key in ('paired_median_additional_delay_seconds','jointly_detected_events','new_misses','newly_detected_events'):
                expected=None if item[key]=='' else float(item[key])
                assert compact(stats)[key]==expected,(item['id'],key)
            assert eligible(stats,base)==(item['eligible']=='True'),item['id']
            checked += 1
    methods = read(target/'methods.json')
    for method in methods.values():
        if 'candidate' not in method:
            continue
        chosen = method['candidate']
        pred = np.asarray(decisions(rows,heads[chosen['head']],chosen['threshold'],chosen['rule'],chosen['offset']))
        actual = evaluator.metric(pred)
        assert actual['event_latency'] == chosen['event_latency']
        assert paired(base,actual) == chosen['paired']
        assert bootstrap(rows,heads['baseline']>=threshold,pred) == method['uncertainty']
        for family, expected in method['families'].items():
            indexes = np.array([i for i,r in enumerate(rows) if r['family']==family])
            ev = Evaluation([rows[i] for i in indexes])
            assert ev.metric(pred[indexes]) == expected['candidate']
            assert ev.metric((heads['baseline']>=threshold)[indexes]) == expected['baseline']
    save(output/'metric-reproduction.json',dict(baseline_exact=True,sweep_rows=checked,
        families_and_paired_bootstrap_exact=True,passed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['analyze','reproduce'])
    parser.add_argument('--run-name',default='run-02')
    args = parser.parse_args()
    analyze(args.run_name) if args.command=='analyze' else reproduce(args.run_name)
