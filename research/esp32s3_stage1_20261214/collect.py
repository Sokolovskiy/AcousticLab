"""Validate Stage 1 logs before reusing the established numerical collector."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('prior_collect', HERE / '../esp32s3_benchmark_20261212/collect.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def analyze(prepared, logfile):
    text = logfile.read_text(encoding='utf-8', errors='replace')
    for marker in ('Guru Meditation', 'Task watchdog got triggered', 'Interrupt wdt timeout', 'Brownout detector', 'Rebooting...'):
        if marker in text:
            raise ValueError(f'Runtime fault in capture: {marker}')
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    result = prior.analyze(prepared, 'Extended_INT16x8', logfile, iterations=manifest['iterations'])
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith('BENCH ')]
    if not result['complete']:
        return result
    contract = [event for event in events if event['event'] == 'contract']
    assert len(contract) == 1 and contract[0]['init_us'] > 0
    model = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))['models']['Extended_INT16x8']
    for label in ('input', 'output'):
        assert np.isclose(contract[0][label+'_scale'], model[label]['scale'], rtol=1e-9, atol=0)
        assert contract[0][label+'_zero'] == model[label]['zero']
        assert result['allocated'][0][label+'_type'] == 7
    assert result['start']['flash_total'] == 16*1024*1024
    assert result['start']['psram_total'] == 8*1024*1024
    assert events[-1]['event'] == 'complete'
    result['init_us'] = contract[0]['init_us']
    result['reset_reason'] = result['start']['reset_reason']
    result['memory_drift_bytes'] = {}
    for kind in ('internal', 'psram'):
        snapshots = [event[kind+'_free'] for event in result['memory_events'] if event['stage'] == 'invoked']
        assert len(snapshots) == len(json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))['samples'])
        result['memory_drift_bytes'][kind] = snapshots[0] - snapshots[-1]
    result['leak_interpretation'] = 'Short-run heap drift only; absence of long-term leaks is not established'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', type=Path, default=HERE / 'prepared-05')
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.prepared, args.log)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
