"""Verify frozen model identities, complete output contract and embedded ELF bytes."""
import hashlib
import subprocess
import numpy as np
from common import HERE, ROOT, read, sha, write


def main():
    data = read(HERE / 'data-manifest.json')
    groups = {split: {r['group'] for r in data['records'] if r['split'] == split} for split in ['calibration', 'evaluation']}
    assert not groups['calibration'] & groups['evaluation']
    hashes = {split: {r['sha256'] for r in data['records'] if r['split'] == split} for split in groups}
    assert not hashes['calibration'] & hashes['evaluation']
    assert data['final_holdout_used'] is False
    classes = read(HERE / 'classes.json')
    assert len(classes) == 521 and [int(r['index']) for r in classes] == list(range(521))
    corpus = ROOT / 'research/non_music_expansion_20261213'
    assert read(corpus / 'class-mapping.json')['classes'][:521] == classes
    original_rows = {r['record_id']: r for r in read(corpus / 'development-manifest.json')['records']}
    pcm = {split: set() for split in groups}
    for row in data['records']:
        assert sha(corpus / row['path']) == row['sha256']
        pcm[row['split']].add(original_rows[row['record_id']]['acoustics']['decoded_pcm_sha256'])
    assert not pcm['calibration'] & pcm['evaluation']
    assert read(HERE / 'fp32-equivalence.json')['passed']
    assert read(HERE / 'onnx-fp32-equivalence.json')['passed']
    summary = read(HERE / 'summary.json')
    checks = {}
    for scheme in ['w8a8', 'w8a16', 'w16a16']:
        name = f'espdl-{scheme}'
        reference = read(HERE / 'references' / f'{name}.json')
        assert np.array(reference['expected']).shape == (8, 521)
        binary = read(HERE / f'binary-audit-{scheme}.json')
        final_type = 'Sigmoid' if scheme == 'w8a8' else 'LUT'
        assert binary['operators'] == {'Conv': 27, 'ReduceMean': 1, 'Gemm': 1, final_type: 1}, binary['operators']
        assert not any(t['dtype'] in [1, 10, 11] for t in binary['initializers'])
        assert binary['sha256'] == reference['model_sha256']
        graph = read(HERE / f'audit-{scheme}.json')
        assert len([op for op in graph if op['type'] == 'Conv']) == 27
        expected_width = 8 if scheme == 'w8a8' else 16
        for op in graph:
            assert 'FP32' not in op['platform']
            tensors = op['tensors']
            for tensor in tensors:
                assert tensor['offset'] == 0
                assert tensor['scale'] > 0
                assert np.log2(tensor['scale']).is_integer()
                if not tensor['parameter']:
                    assert tensor['bits'] == expected_width
        prepared = HERE / 'prepared' / name
        assert sha(prepared / 'model.data') == reference['model_sha256']
        assert sha(prepared / 'inputs.bin') == reference['inputs_sha256']
        run = HERE / 'runs' / name
        embedded = read(run / 'embedded-integrity.json')
        assert embedded['model']['sha256'] == reference['model_sha256']
        assert embedded['inputs']['sha256'] == reference['inputs_sha256']
        assert summary['hardware'][name]['timed_inferences'] == 120
        # Numerical disagreement is a benchmark finding, never hidden by a tolerance.
        assert summary['hardware'][name]['desktop_device_bit_exact'] == (summary['hardware'][name]['maximum_desktop_device_lsb'] == 0)
        for boot in summary['hardware'][name]['boots']:
            assert boot['allocated']['input_width'] == expected_width // 8
            assert boot['allocated']['output_width'] == expected_width // 8
            assert 2.0 ** boot['allocated']['input_exponent'] == reference['input_scale']
            assert 2.0 ** boot['allocated']['output_exponent'] == reference['output_scale']
        checks[name] = dict(elf_payloads_verified=True, per_layer_quantization_verified=True, complete_521_outputs=True, no_fp32_graph=True,
                            desktop_device_bit_exact=summary['hardware'][name]['desktop_device_bit_exact'])
    write(HERE / 'integrity.json', dict(checks=checks, split_groups_disjoint=True, split_file_hashes_disjoint=True))


if __name__ == '__main__':
    main()
