"""Run the immutable Stage 6 FP64 executor on new mel patches."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/esp32s3_stage6_20261215'))
from evaluate import restore, integer, TargetPlatform, BASE, read, sha, verify_archives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scheme', choices=['w8a16', 'w16a16'])
    scheme = parser.parse_args().scheme
    destination = HERE / 'prepared' / f'{scheme}.npy'
    assert not destination.exists(), 'Never overwrite completed predictions'
    verify_archives()
    # Verify the validated implementation and all Stage 6 evidence before reuse.
    stage6 = ROOT / 'research/esp32s3_stage6_20261215'
    for name, meta in read(stage6 / 'evidence-manifest.json').items():
        assert sha(stage6 / name) == meta['sha256']
    review = read(ROOT / 'research/esp32s3_stage5_20261215/source-review.json')
    import esp_ppq
    package = Path(esp_ppq.__file__).parent
    for key, meta in review['reviewed_files'].items():
        path = package / key.removeprefix('esp-ppq/') if key.startswith('esp-ppq/') else Path(meta['path'])
        assert sha(path) == meta['sha256'], path
    torch.set_num_threads(1)
    graph, executor, audit = restore(scheme)
    for op in graph.operations.values():
        op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
    ref = read(BASE / f'references/espdl-{scheme}.json')
    values = np.load(HERE / 'prepared/mel.npy', mmap_mode='r')
    limits = np.iinfo(np.int16)
    output, clipped, total = [], 0, 0
    started = time.monotonic()
    with torch.no_grad():
        for index, row in enumerate(values):
            rounded = np.floor(row.astype(np.float64) / ref['input_scale'] + .5)
            clipped += int(((rounded < limits.min) | (rounded > limits.max)).sum())
            total += rounded.size
            quantized = np.clip(rounded, limits.min, limits.max).astype(np.int16)
            x = torch.from_numpy(quantized[None].astype(np.float64) * ref['input_scale'])
            y = executor.forward(x)[0]
            assert y.dtype == torch.float64
            output.append(integer(y, ref['output_scale'], np.int16)[0])
            if (index + 1) % 250 == 0:
                print(scheme, index + 1, '/', len(values), 'seconds', round(time.monotonic() - started), flush=True)
    np.save(destination, np.asarray(output, dtype=np.int16))
    with (HERE / f'{scheme}-inference.json').open('x', encoding='utf-8', newline='\n') as stream:
        import json
        json.dump(dict(format=scheme, patches=len(values), input_clipped=clipped, input_elements=total,
            output_scale=ref['output_scale'], output_sha256=sha(destination),
            model_sha256=ref['model_sha256'], audit_sha256=sha(BASE / f'audit-{scheme}.json'),
            method='Stage 6 FP64 desktop reference; no new hardware measurements'), stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
