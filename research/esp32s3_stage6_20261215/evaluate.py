"""Replay frozen Stage 4 inputs using the validated Stage 5 FP64 diagnostic."""
import importlib.metadata
import importlib.util
import subprocess
import sys
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE5 = ROOT / 'research/esp32s3_stage5_20261215'
sys.path.insert(0, str(STAGE5))
from common import BASE, read, sha, write
from prepare import restore, integer
from analyze import events, baseline
from esp_ppq.core import TargetPlatform

spec = importlib.util.spec_from_file_location('stage4_metrics', BASE / 'analyze.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
SCHEMES = ['w8a8', 'w8a16', 'w16a16']
INITIAL = '8ffc08a6313874f94439f70f13a27c94a3dbe7ed'


def verify_archives():
    """Validate all evidence and excluded artifacts before reading predictions."""
    counts = {}
    for directory in [BASE, STAGE5]:
        for name in ['evidence-manifest.json', 'excluded-artifacts.json']:
            rows = read(directory / name)
            entries = [(directory / key, meta) for key, meta in rows.items()] if isinstance(rows, dict) else [(ROOT / meta['path'], meta) for meta in rows]
            for path, meta in entries:
                assert path.stat().st_size == meta['bytes'] and sha(path) == meta['sha256'], path
            counts[f'{directory.name}/{name}'] = len(entries)
    return counts


def mismatch(expected, actual):
    delta = actual.astype(np.int64) - expected.astype(np.int64)
    return dict(elements=int(delta.size), mismatching_elements=int(np.count_nonzero(delta)),
                mismatching_patches=int(np.any(delta != 0, axis=1).sum()),
                maximum_lsb=int(np.abs(delta).max()), bit_exact=bool(np.all(delta == 0)))


def parse_physical_capture(path, ref):
    """Decode BENCH records strictly while preserving unrelated raw boot bytes."""
    rows = events(path, 'BENCH ')
    with tempfile.TemporaryDirectory() as temporary:
        clean = Path(temporary) / 'records.txt'
        clean.write_text('\n'.join('BENCH ' + json.dumps(row) for row in rows), encoding='utf-8')
        return metrics.parse_capture(clean, ref)


def main():
    assert not (HERE / 'summary.json').exists(), 'Use a new result directory'
    torch.set_num_threads(1)
    integrity = verify_archives()
    assert subprocess.check_output(['git', 'show', '-s', '--format=%s', INITIAL], text=True).strip() == 'research: audit ESP-DL numerical consistency on ESP32-S3'
    review = read(STAGE5 / 'source-review.json')
    import esp_ppq
    package = Path(esp_ppq.__file__).parent
    for key, meta in review['reviewed_files'].items():
        path = package / key.removeprefix('esp-ppq/') if key.startswith('esp-ppq/') else Path(meta['path'])
        assert sha(path) == meta['sha256'], path
    records = [r for r in read(BASE / 'data-manifest.json')['records'] if r['split'] == 'evaluation']
    fp32 = np.load(BASE / 'prepared/fp32.npy')
    assert fp32.shape == (144, 521)
    assert sorted(i for r in records for i in r['patch_indices']) == list(range(144))
    result = dict(initial_head=INITIAL, integrity=integrity,
                  fp32_classification=metrics.classification(fp32, records), formats={})
    provenance = dict(python=sys.version, packages={n: importlib.metadata.version(n) for n in ['numpy', 'torch', 'onnx', 'esp-ppq']},
                      source_review_sha256=sha(STAGE5 / 'source-review.json'),
                      method='Stage 5 restore; all operations use ESPDL_S3_H_PRE_INT16 diagnostic dispatch, including passive Relu; frozen quantization configs unchanged',
                      physical_evidence='Archived Stage 4 three boots and Stage 5 one boot; no new physical measurements in Stage 6')
    out = HERE / 'prepared'
    out.mkdir(exist_ok=True)
    residuals = []
    for scheme in SCHEMES:
        print(f'{scheme}: restoring frozen graph', flush=True)
        graph, executor, audit = restore(scheme)
        ref = read(BASE / f'references/espdl-{scheme}.json')
        dtype = np.int8 if scheme == 'w8a8' else np.int16
        inputs = np.load(BASE / f'prepared/espdl-{scheme}/inputs.npy')
        old = np.load(BASE / f'prepared/espdl-{scheme}/outputs.npy')
        assert inputs.shape == (144, 1, 96, 64) and old.shape == fp32.shape
        selected = ref['evaluation_indices']
        assert inputs[selected].transpose(0, 2, 3, 1).copy().tobytes() == (BASE / f'prepared/espdl-{scheme}/inputs.bin').read_bytes()
        for op in graph.operations.values():
            op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
        values = []
        with torch.no_grad():
            for index, row in enumerate(inputs):
                # The power-of-two input dequantization is exact even for INT16.
                x = torch.from_numpy(row[None].astype(np.float64) * ref['input_scale'])
                y = executor.forward(x)[0]
                assert y.dtype == torch.float64
                values.append(integer(y, ref['output_scale'], dtype)[0])
                if (index + 1) % 24 == 0:
                    print(f'{scheme}: {index + 1}/144', flush=True)
        wide = np.array(values, dtype=dtype)
        saved = out / f'{scheme}-outputs.npy'
        if saved.exists():
            assert np.array_equal(np.load(saved), wide), 'Existing partial run differs'
        else:
            np.save(saved, wide)
        old_scores = old.astype(np.float64) * ref['output_scale']
        wide_scores = wide.astype(np.float64) * ref['output_scale']
        assert np.array_equal(old_scores, np.load(BASE / f'prepared/espdl-{scheme}/dequantized.npy'))
        hardware = []
        captures = [BASE / f'runs/espdl-{scheme}/device-{i:02d}.txt' for i in range(1, 4)] + [STAGE5 / f'baseline-{scheme}.txt']
        for capture in captures:
            parsed = parse_physical_capture(capture, ref)
            calls = [e for e in parsed if e['event'] == 'invoke']
            actual = np.array([e['output'] for e in calls], dtype=dtype)
            indices = [selected[e['sample']] for e in calls]
            for e in calls:
                delta = np.array(e['output'], dtype=np.int64) - wide[selected[e['sample']]].astype(np.int64)
                for output in np.flatnonzero(delta):
                    residuals.append(dict(format=scheme, capture=str(capture.relative_to(ROOT)), sample=e['sample'],
                                          repeat=e['repeat'], evaluation_index=selected[e['sample']], output_index=int(output),
                                          reference=int(wide[selected[e['sample']], output]), device=e['output'][output], lsb=int(delta[output])))
            hardware.append(dict(capture=str(capture.relative_to(ROOT)), sha256=sha(capture), calls=len(calls),
                                 corrected=mismatch(wide[indices], actual), previous=mismatch(old[indices], actual),
                                 fp32_comparison=metrics.score_metrics(fp32[indices], actual.astype(np.float64) * ref['output_scale'])))
        baseline(scheme)
        result['formats'][scheme] = dict(model_sha256=ref['model_sha256'], input_scale=ref['input_scale'], output_scale=ref['output_scale'],
            evaluation_indices=selected, previous_vs_corrected=mismatch(old, wide),
            reference_correction=metrics.score_metrics(old_scores, wide_scores),
            previous=dict(comparison=metrics.score_metrics(fp32, old_scores), classification=metrics.classification(old_scores, records)),
            corrected=dict(comparison=metrics.score_metrics(fp32, wide_scores), classification=metrics.classification(wide_scores, records)),
            hardware=hardware)
    write(HERE / 'summary.json', result)
    write(HERE / 'residuals.json', residuals)
    write(HERE / 'provenance.json', provenance)
    print('Completed all 432 patch evaluations and archived hardware comparisons.', flush=True)


if __name__ == '__main__':
    main()
