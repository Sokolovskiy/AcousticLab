"""Reject incomplete device captures and summarize measured full-size results."""
from collections import Counter
import numpy as np
from common import HERE, read, write


def score_metrics(expected, actual):
    delta = np.asarray(actual, dtype=np.float64) - expected
    first = np.argsort(-expected, axis=1, kind='stable')
    second = np.argsort(-actual, axis=1, kind='stable')
    return dict(mae=float(np.mean(np.abs(delta))), rmse=float(np.sqrt(np.mean(delta ** 2))),
        maximum_absolute_error=float(np.abs(delta).max()),
        top1_agreement=float(np.mean(first[:, 0] == second[:, 0])),
        top5_set_agreement=float(np.mean([len(set(a[:5]) & set(b[:5])) / 5 for a, b in zip(first, second)])),
        top5_exact_set_agreement=float(np.mean([set(a[:5]) == set(b[:5]) for a, b in zip(first, second)])))


def classification(scores, records):
    hits1, hits5 = [], []
    tp = fp = fn = known = 0
    for row in records:
        pooled = scores[row['patch_indices']].mean(axis=0)
        states = np.array(row['original_annotation']['clip_states'][:521])
        positive = np.flatnonzero(states == 'Positive')
        order = np.argsort(-pooled, kind='stable')
        if len(positive):
            hits1.append(bool(set(order[:1]) & set(positive)))
            hits5.append(bool(set(order[:5]) & set(positive)))
        mask = states != 'Unknown'
        prediction = pooled >= .5
        truth = states == 'Positive'
        known += int(mask.sum())
        tp += int((mask & prediction & truth).sum())
        fp += int((mask & prediction & ~truth).sum())
        fn += int((mask & ~prediction & truth).sum())
    return dict(clips=len(records), positive_label_clips=len(hits1), known_entries=known,
        positive_label_hit_at_1=float(np.mean(hits1)), positive_label_hit_at_5=float(np.mean(hits5)),
        threshold=.5, masked_tp=tp, masked_fp=fp, masked_fn=fn,
        masked_precision=None if tp + fp == 0 else tp / (tp + fp),
        masked_recall=None if tp + fn == 0 else tp / (tp + fn),
        masked_f1=None if 2*tp + fp + fn == 0 else 2*tp / (2*tp + fp + fn),
        label_scope='Publisher clip labels; Unknown excluded; sparse negatives. No event alignment or AcousticLab listening review.')


def parse_capture(path, reference):
    events = []
    import json
    for line in path.read_text(encoding='utf-8', errors='strict').splitlines():
        if line.startswith('BENCH '):
            events.append(json.loads(line[6:]))
    for kind in ['start', 'allocated', 'buffers', 'complete']:
        if sum(e['event'] == kind for e in events) != 1:
            raise ValueError(f'Missing/duplicate {kind}: {path}')
    start = next(e for e in events if e['event'] == 'start')
    for key in ['model_sha256', 'inputs_sha256', 'name']:
        if start[key] != reference[key]:
            raise ValueError(f'Identity mismatch: {key}')
    invokes = [e for e in events if e['event'] == 'invoke']
    wanted = {(s, r) for s in range(reference['samples']) for r in range(reference['iterations'])}
    actual = [(e['sample'], e['repeat']) for e in invokes]
    if set(actual) != wanted or len(actual) != len(wanted):
        raise ValueError('Incomplete/duplicate invoke series')
    for event in invokes:
        if event.get('refilled') is not True or event['us'] <= 0 or len(event['output']) != 521:
            raise ValueError('Invalid output/input restoration/timing')
    return events


def main():
    records = [r for r in read(HERE / 'data-manifest.json')['records'] if r['split'] == 'evaluation']
    fp32 = np.load(HERE / 'prepared/fp32.npy')
    desktop = {'fp32': dict(classification=classification(fp32, records))}
    hardware = {}
    for scheme in ['w8a8', 'w8a16', 'w16a16']:
        name = f'espdl-{scheme}'
        ref = read(HERE / 'references' / f'{name}.json')
        scores = np.load(HERE / 'prepared' / name / 'dequantized.npy')
        desktop[name] = dict(comparison=score_metrics(fp32, scores), classification=classification(scores, records),
                             saturation=read(HERE / f'saturation-{scheme}.json'),
                             parameter_clipping=read(HERE / f'parameter-clipping-{scheme}.json'),
                             score_boundary_0_1_fraction=float(np.mean((scores == 0) | (scores == 1))),
                             score_outside_0_1_fraction=float(np.mean((scores < 0) | (scores > 1))))
        run = HERE / 'runs' / name
        captures = [parse_capture(run / f'device-{i:02d}.txt', ref) for i in range(1, 4)]
        times, differences, device_outputs, device_expected, floating_expected = [], [], [], [], []
        repeated = {s: set() for s in range(ref['samples'])}
        boots = []
        for events in captures:
            for e in events:
                if e['event'] == 'invoke':
                    times.append(e['us'])
                    differences.extend((np.array(e['output'], dtype=np.int64) - ref['expected'][e['sample']]).tolist())
                    repeated[e['sample']].add(tuple(e['output']))
                    device_outputs.append(e['output'])
                    device_expected.append(ref['expected'][e['sample']])
                    floating_expected.append(fp32[ref['evaluation_indices'][e['sample']]])
            boots.append(dict(allocated=next(e for e in events if e['event'] == 'allocated'),
                              buffers=next(e for e in events if e['event'] == 'buffers'),
                              memory=[e for e in events if e['event'] == 'memory'],
                              profile=[e for e in events if e['event'] == 'profile']))
        hardware[name] = dict(model_bytes=ref['model_bytes'], firmware=read(run / 'build-summary.json'),
            boots=boots, timed_inferences=len(times), inference_us=dict(min=min(times), mean=float(np.mean(times)),
            median=float(np.median(times)), p95=float(np.percentile(times, 95)), max=max(times)),
            maximum_desktop_device_lsb=int(np.abs(differences).max()), energy='not measured: no measurement equipment established',
            desktop_device_bit_exact=bool(np.abs(differences).max() == 0),
            repeatable_across_resets=all(len(v) == 1 for v in repeated.values()),
            device_desktop_comparison=score_metrics(np.array(device_expected) * ref['output_scale'], np.array(device_outputs) * ref['output_scale']),
            device_fp32_comparison=score_metrics(np.array(floating_expected), np.array(device_outputs) * ref['output_scale']),
            static_sram_bytes=sum(part['used'] for part in read(run / 'size.json')['layout'] if part['name'] in {'DIRAM', 'IRAM'}),
            realtime_500ms_hop=bool(max(times) <= 500000))
    write(HERE / 'summary.json', dict(desktop=desktop, hardware=hardware))


if __name__ == '__main__':
    main()
