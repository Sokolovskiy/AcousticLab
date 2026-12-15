"""Verify shard boundaries and archived baseline using sequential reference calls."""
import sys

import numpy as np

from experiment import HERE, ROOT, STAGE7, read, write


def main():
    sys.path.insert(0, str(ROOT / 'research/esp32s3_stage6_20261215'))
    from evaluate import restore, integer, TargetPlatform, BASE
    import torch
    torch.set_num_threads(1)
    results = []
    for scheme in ['w8a16', 'w16a16']:
        graph, executor, _ = restore(scheme)
        for op in graph.operations.values():
            op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
        ref = read(BASE / f'references/espdl-{scheme}.json')
        for key in ['g100', 'g010', 'g050', 'g200']:
            mel_path = STAGE7 / 'prepared/mel.npy' if key == 'g100' else HERE / f'prepared/{key}-mel.npy'
            score_path = STAGE7 / f'prepared/{scheme}.npy' if key == 'g100' else HERE / f'prepared/{key}-{scheme}.npy'
            patches, expected = np.load(mel_path, mmap_mode='r'), np.load(score_path, mmap_mode='r')
            indices = sorted({0, len(patches) - 1, len(patches) // 3 - 1, len(patches) // 3,
                              len(patches) * 2 // 3 - 1, len(patches) * 2 // 3})
            with torch.no_grad():
                for index in indices:
                    rounded = np.floor(patches[index].astype(np.float64) / ref['input_scale'] + .5)
                    quantized = np.clip(rounded, -32768, 32767).astype(np.int16)
                    y = executor.forward(torch.from_numpy(quantized[None].astype(np.float64) * ref['input_scale']))[0]
                    actual = integer(y, ref['output_scale'], np.int16)[0]
                    assert np.array_equal(actual, expected[index]), (scheme, key, index)
            results.append(dict(scheme=scheme, level=key, indices=indices, bit_exact=True))
    write(HERE / 'reference-check.json', results)
    print('All 48 sequential reference probes bit-exact, including archived baseline and shard boundaries')


if __name__ == '__main__':
    main()
