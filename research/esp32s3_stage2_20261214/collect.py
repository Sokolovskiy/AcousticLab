"""Validate a complete Stage 2 capture and aggregate measured node times."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def collect(reference, log):
    events = []
    for line in log.splitlines():
        if line.startswith('BENCH '):
            events.append(json.loads(line[6:]))
    assert not any(x['event'] == 'failure' or x.get('ok') is False for x in events), 'Device failure'
    assert not any(marker in log for marker in ['Guru Meditation', 'watchdog got triggered', 'Interrupt wdt']), 'Reset or watchdog failure'
    assert sum(x['event'] == 'start' for x in events) == 1, 'Expected one boot'
    start = next(x for x in events if x['event'] == 'start')
    assert start['model_sha256'] == reference['model_sha256'] and start['inputs_sha256'] == reference['inputs_sha256'], 'Payload mismatch'
    assert sum(x['event'] == 'complete' for x in events) == 1, 'Incomplete capture'
    assert next(x for x in events if x['event'] == 'complete')['samples'] == len(reference['samples'])
    invocations = [x for x in events if x['event'] == 'invoke']
    nodes = [x for x in events if x['event'] == 'node']
    outputs = [x for x in events if x['event'] == 'output']
    expected = {(s['sample'],r) for s in reference['samples'] for r in range(reference.get('iterations',2))}
    for series in [invocations, outputs]:
        assert len(series) == len(expected) and {(x['sample'],x['repeat']) for x in series} == expected, 'Missing/duplicate repetitions'
    grouped = defaultdict(list)
    for event in nodes:
        grouped[(event['sample'],event['repeat'])].append(event)
    assert set(grouped) == expected
    comparison = []
    totals = defaultdict(list)
    overhead = []
    for sample, repeat in sorted(expected):
        actual = sorted(grouped[(sample,repeat)], key=lambda x:x['node'])
        ref = reference['samples'][sample]['nodes']
        assert len(actual) == len(ref) and [x['node'] for x in actual] == [x['node'] for x in ref], 'Missing/duplicate nodes'
        mismatches = []
        per_type = defaultdict(int)
        for a,b in zip(actual,ref):
            assert a['tensor'] == b['tensor'] and a['us'] >= 0
            if a['hash'] != b['hash']:
                mismatches.append(a['node'])
            per_type[b['op']] += a['us']
        elapsed = next(x['us'] for x in invocations if (x['sample'],x['repeat']) == (sample,repeat))
        overhead.append(elapsed - sum(per_type.values()))
        assert overhead[-1] >= 0
        for name,us in per_type.items():
            totals[name].append(us)
        comparison.append(dict(sample=sample,repeat=repeat,first_divergent_node=mismatches[0] if mismatches else None, divergent_nodes=mismatches))
    repeatable = all([x['hash'] for x in sorted(grouped[(s,0)],key=lambda x:x['node'])] == [x['hash'] for x in sorted(grouped[(s,1)],key=lambda x:x['node'])] for s in range(len(reference['samples'])))
    output_repeatable = all(next(x['hex'] for x in outputs if (x['sample'],x['repeat']) == (s,0)) == next(x['hex'] for x in outputs if (x['sample'],x['repeat']) == (s,1)) for s in range(len(reference['samples'])))
    mean_kernel_total = sum(float(np.mean(t)) for t in totals.values())
    return dict(hardware_measured=True, invocations=len(invocations), node_observations=len(nodes), intermediate_hashes_repeatable=repeatable, outputs_bit_exact_between_repeats=output_repeatable,
        comparisons=comparison, operator_profile={k:dict(mean_us=float(np.mean(v)), min_us=min(v), max_us=max(v), share_of_kernel_time=float(np.mean(v))/mean_kernel_total, share_of_invoke=float(np.mean(v))/np.mean([x['us'] for x in invocations])) for k,v in totals.items()},
        mean_invoke_us=float(np.mean([x['us'] for x in invocations])), mean_kernel_sum_us=mean_kernel_total, mean_instrumentation_overhead_us=float(np.mean(overhead)), memory=[x for x in events if x['event'] in ['memory','allocated']], nodes=nodes)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = collect(json.loads(args.reference.read_text(encoding='utf-8-sig')), args.log.read_text(encoding='utf-8',errors='replace'))
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ['nodes','memory','comparisons']},indent=2))
