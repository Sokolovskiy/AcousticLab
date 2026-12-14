"""Validate a captured device log and compare raw tensors to desktop outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

def analyze(prepared, model, logfile, iterations=10):
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    spec = manifest['models'][model]
    events = []
    for line in logfile.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith('BENCH '):
            events.append(json.loads(line[6:]))
    starts = [e for e in events if e['event'] == 'start']
    if len(starts) != 1:
        raise ValueError('Capture exactly one boot per log')
    start = starts[0]
    assert start['model'] == model and start['model_sha256'] == spec['sha256']
    assert start['inputs_sha256'] == spec['inputs_sha256']
    assert start['model_bytes'] == spec['model_bytes']
    assert hashlib.sha256((prepared/model/'model.tflite').read_bytes()).hexdigest() == spec['sha256']
    assert hashlib.sha256((prepared/model/'inputs.bin').read_bytes()).hexdigest() == spec['inputs_sha256']
    reference_path = prepared/model/'desktop-outputs.npy'
    assert hashlib.sha256(reference_path.read_bytes()).hexdigest() == spec['desktop_outputs_sha256']
    failures = [e for e in events if e['event'] == 'failure' or e.get('ok') is False]
    result = dict(model=model, log_sha256=hashlib.sha256(logfile.read_bytes()).hexdigest(),
                  start=start, failures=failures, complete=False, numerical=None, latency=None)
    memory = [e for e in events if e['event'] == 'memory']
    result['memory_events'] = memory
    if memory:
        baseline = next(e for e in memory if e['stage'] == 'baseline')
        result['heap_peak_delta_bytes'] = {
            kind: baseline[kind+'_free']-min(e[kind+'_min_free'] for e in memory)
            for kind in ('internal', 'psram')}
        result['heap_peak_used_bytes'] = {
            kind: max(e[kind+'_total']-e[kind+'_min_free'] for e in memory)
            for kind in ('internal', 'psram')}
    allocated = [e for e in events if e['event'] == 'allocated']
    result['allocated'] = allocated
    if not any(e['event'] == 'complete' for e in events) or failures:
        return result
    reference = np.load(reference_path)
    outputs = [e for e in events if e['event'] == 'output']
    n = len(manifest['samples'])
    assert len(allocated) == 1
    assert [e['samples'] for e in events if e['event'] == 'complete'] == [n]
    assert sorted(e['sample'] for e in outputs) == list(range(n))
    raw = np.stack([np.frombuffer(bytes.fromhex(e['hex']), dtype=spec['output']['dtype']).reshape(reference.shape[1:])
                    for e in sorted(outputs, key=lambda e:e['sample'])])
    assert np.isfinite(raw).all() and np.isfinite(reference).all()
    expected, actual = reference.astype(np.float64), raw.astype(np.float64)
    scale, zero = spec['output']['scale'], spec['output']['zero']
    integer = np.issubdtype(raw.dtype, np.integer)
    if integer:
        expected = (expected-zero)*scale
        actual = (actual-zero)*scale
    error = actual-expected
    result['numerical'] = dict(bit_exact=bool(np.array_equal(raw, reference)),
        max_abs=float(np.abs(error).max()), mean_abs=float(np.abs(error).mean()),
        rmse=float(np.sqrt(np.mean(error**2))),
        max_lsb=float(np.abs(raw.astype(np.float64)-reference.astype(np.float64)).max()) if integer else None,
        top1_agreement=float(np.mean(actual.argmax(-1)==expected.argmax(-1))))
    timings = [e for e in events if e['event'] == 'invoke']
    assert sorted((e['sample'], e['iteration']) for e in timings) == [(s,i) for s in range(n) for i in range(iterations)]
    us = np.array([e['us'] for e in timings])
    assert (us > 0).all()
    result['latency'] = dict(calls=len(us), unit='us', mean=float(us.mean()),
                            median=float(np.median(us)), p95=float(np.percentile(us,95)),
                            min=int(us.min()), max=int(us.max()))
    result['complete'] = True
    return result

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepared', type=Path, required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--log', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    result = analyze(args.prepared, args.model, args.log)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ('memory_events', 'start')}, indent=2))
