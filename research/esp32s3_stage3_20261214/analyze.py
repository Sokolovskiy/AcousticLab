"""Validate raw UART evidence and summarize hardware measurements without imputation."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def collect(reference, text):
    if any(marker in text.lower() for marker in ['guru meditation', 'watchdog got triggered', 'abort() was called', 'panic']):
        raise ValueError('Device failure in capture')
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith('BENCH ')]
    def single(name):
        values = [x for x in events if x['event'] == name]
        if len(values) != 1:
            raise ValueError(f'Expected exactly one {name}')
        return values[0]
    start, end, allocated, buffers = (single(name) for name in ['start', 'complete', 'allocated', 'buffers'])
    for name in ['name', 'model_sha256', 'inputs_sha256']:
        if start[name] != reference[name]:
            raise ValueError(f'Payload mismatch: {name}')
    if start['flash_bytes'] != 16 * 1024**2 or start['psram_bytes'] != 8 * 1024**2 or start['cpu_mhz'] != 240:
        raise ValueError('Wrong hardware/configuration')
    for name in ['samples', 'iterations']:
        if end[name] != reference[name]:
            raise ValueError(f'Completion mismatch: {name}')
    for name in ['input_bytes', 'output_bytes']:
        if buffers[name] != reference[name]:
            raise ValueError('Tensor contract mismatch')
    if 'input_exponent' in allocated:
        if 2.0**allocated['input_exponent'] != reference['input_scale'] or 2.0**allocated['output_exponent'] != reference['output_scale']:
            raise ValueError('ESP-DL exponent mismatch')
        if allocated['input_width'] != np.dtype(reference['input_dtype']).itemsize or allocated['output_width'] != np.dtype(reference['output_dtype']).itemsize:
            raise ValueError('ESP-DL dtype mismatch')
    invocations = [x for x in events if x['event'] == 'invoke']
    expected = {(sample, repeat) for sample in range(reference['samples']) for repeat in range(reference['iterations'])}
    if len(invocations) != len(expected) or {(x['sample'], x['repeat']) for x in invocations} != expected:
        raise ValueError('Missing, duplicate or unexpected invocation')
    if any(x.get('refilled') is not True or x['us'] <= 0 for x in invocations):
        raise ValueError('Missing refill or invalid latency')
    if any(len(x['output']) != len(reference['expected'][x['sample']]) for x in invocations):
        raise ValueError('Wrong output length')
    if any(x['event'] not in {'start', 'complete', 'allocated', 'buffers', 'invoke', 'memory'} for x in events):
        raise ValueError('Unexpected device event')
    actual = np.array([x['output'] for x in invocations], dtype=np.int64)
    expected_output = np.array([reference['expected'][x['sample']] for x in invocations], dtype=np.int64)
    fp32 = np.array([reference['fp32'][x['sample']] for x in invocations])
    dequantized = (actual - reference['output_zero']) * reference['output_scale']
    error = np.abs(actual - expected_output)
    times = np.array([x['us'] for x in invocations])
    memory = [x for x in events if x['event'] == 'memory']
    if [x['stage'] for x in memory] != ['baseline', 'initialized', 'complete']:
        raise ValueError('Incomplete memory measurements')
    deltas = {kind: memory[0][kind + '_free'] - memory[1][kind + '_free'] for kind in ['internal', 'psram']}
    peaks = {kind: memory[0][kind + '_free'] - memory[2][kind + '_min'] for kind in ['internal', 'psram']}
    limits = np.iinfo(reference['output_dtype'])
    per_sample = {}
    for sample in range(reference['samples']):
        indices = [i for i, event in enumerate(invocations) if event['sample'] == sample]
        per_sample[str(sample)] = dict(max_absolute_error_vs_fp32=float(np.abs(dequantized[indices] - fp32[indices]).max()),
                                       max_error_lsb=int(error[indices].max()), output=actual[indices[0]].tolist())
    return dict(hardware_measured=True, observations=len(invocations), init_us=allocated['init_us'],
                latency_us=dict(mean=float(times.mean()), min=int(times.min()), max=int(times.max()),
                                p95=float(np.percentile(times, 95, method='linear'))),
                max_error_lsb=int(error.max()), mean_error_lsb=float(error.mean()),
                exact_output_fraction=float(np.mean(np.all(error == 0, axis=1))),
                max_absolute_error_vs_desktop=float(error.max() * reference['output_scale']),
                max_absolute_error_vs_fp32=float(np.abs(dequantized - fp32).max()),
                rmse_vs_fp32=float(np.sqrt(np.mean((dequantized - fp32)**2))),
                output_at_dtype_limit_fraction=float(np.mean((actual == limits.min) | (actual == limits.max))),
                per_sample=per_sample,
                top1_agreement_vs_desktop=float(np.mean(actual.argmax(1) == expected_output.argmax(1))),
                repeatable=all(len({tuple(x['output']) for x in invocations if x['sample'] == s}) == 1 for s in range(reference['samples'])),
                heap_delta_initialized_bytes=deltas, heap_peak_from_baseline_bytes=peaks,
                memory=memory, allocated=allocated, buffers=buffers)


def main():
    summary = {}
    for reference_path in sorted((ROOT / 'references').glob('*.json')):
        reference = json.loads(reference_path.read_text())
        name = reference['name']
        run = ROOT / 'runs' / name
        captures = [run / f'device-{index:02d}.txt' for index in range(1, 4)]
        results = [collect(reference, path.read_text(errors='strict')) for path in captures]
        outputs = [[json.loads(line[6:])['output'] for line in path.read_text().splitlines()
                    if line.startswith('BENCH ') and json.loads(line[6:])['event'] == 'invoke'] for path in captures]
        result = dict(reference=reference_path.name, builds=json.loads((run / 'build-summary.json').read_text(encoding='utf-8-sig')),
                      cold_boots=results, outputs_equal_across_boots=outputs[0] == outputs[1] == outputs[2])
        (run / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', newline='\n')
        summary[name] = result
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', newline='\n')
    print(json.dumps({name:dict(mean_us=[r['latency_us']['mean'] for r in result['cold_boots']],
                               max_lsb=[r['max_error_lsb'] for r in result['cold_boots']],
                               repeatable=result['outputs_equal_across_boots']) for name,result in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
