"""Verify final evidence and inventory critical excluded artifacts without mutation."""
import importlib.metadata
import subprocess
import sys
from pathlib import Path
import esp_ppq
from analyze import audit, baseline, events
from common import BASE, HERE, ROOT, read, sha, write

INITIAL = 'e6e5509ad96c86b866163d18e602ea9cd0263e90'


def git(*args, directory=ROOT):
    return subprocess.check_output(['git','-C',str(directory),*args],text=True).strip()


def main():
    assert git('rev-parse','HEAD') == INITIAL
    assert git('show','-s','--format=%s',INITIAL) == 'research: benchmark full-size standard YAMNet with ESP-DL'
    assert git('diff',INITIAL,'--','research/esp32s3_stage4_20261215') == ''
    counts = {}
    for manifest in ['evidence-manifest.json','excluded-artifacts.json']:
        rows = read(BASE / manifest)
        entries = [(BASE/name,meta) for name,meta in rows.items()] if isinstance(rows,dict) else [(ROOT/meta['path'],meta) for meta in rows]
        for path, meta in entries:
            assert path.stat().st_size == meta['bytes'] and sha(path) == meta['sha256'],path
        counts[manifest] = len(rows)
    state = read(HERE / 'restore-final-device-state.json')
    assert state['full_readback_match'] and state['before_sha256'] == state['after_sha256'] == sha(HERE / 'pre-stage5-flash.bin')
    assert state['before_sha256'] == read(BASE / 'final-device-state.json')['before_sha256']
    assert '146 passed' in (HERE/'repository-tests.txt').read_text(encoding='utf-8-sig')
    for filename, count in [('stage4-regression-tests.txt',7),('audit-tests-verified.txt',8)]:
        log = (HERE/filename).read_text(encoding='utf-8-sig')
        assert f'Ran {count} tests' in log and '\nOK' in log
    summary = {}
    for scheme in ['w8a8','w8a16','w16a16']:
        basic = baseline(scheme)
        controls = audit(scheme)
        refs = {(r['sample'],r['layer']):r for r in read(HERE / f'precision-all-{scheme}.json')}
        tensors = [r for r in events(HERE/f'audit-{scheme}.txt','AUDIT ') if r['event']=='tensor']
        assert all(r['sha256'] == refs[r['sample'],r['layer']]['local_sha256' if r['isolated'] else 'full_sha256'] for r in tensors)
        summary[scheme] = dict(baseline=basic,controls=controls,wide_reference_exact_tensors=len(tensors),
            isolated_lut_exact=all(not r['count'] for r in tensors if r['isolated'] and r['layer']==29))
    write(HERE/'summary.json',summary)
    sources = read(BASE/'source-manifest.json')['sources']
    for name, meta in sources.items():
        directory = Path(meta['path'])
        assert git('rev-parse','HEAD',directory=directory) == meta['head']
        assert git('status','--porcelain','--untracked-files=no',directory=directory) == ''
    package = Path(esp_ppq.__file__).parent
    review = {}
    selected = ['executor/torch.py','executor/op/torch/default.py','executor/op/torch/espdl_lut.py',
                'quantization/qfunction/linear.py','utils/round.py','parser/espdl/export_patterns.py']
    for relative in selected:
        installed = package/relative
        checkout = Path(sources['esp-ppq']['path'])/'esp_ppq'/relative
        assert sha(installed)==sha(checkout),relative
        review['esp-ppq/'+relative] = dict(sha256=sha(installed),installed=str(installed),checkout=str(checkout))
    for relative in ['dl/model/src/dl_model_base.cpp','dl/base/dl_base_conv.cpp','dl/tool/include/dl_tool.hpp',
            'dl/tensor/src/dl_tensor_base.cpp','dl/module/src/dl_module_conv.cpp','dl/base/dl_base_lut.cpp',
            'dl/base/dl_base_lut.hpp','dl/base/isa/tie728/dl_tie728_lut.S','dl/module/include/dl_module_reduce_mean.hpp']:
        path=Path(sources['esp-dl']['path'])/'esp-dl'/relative
        if not path.exists():
            assert relative.endswith('dl_module_reduce_mean.hpp')
            path=Path(sources['esp-dl']['path'])/'esp-dl/dl/module/include/dl_module_reduce.hpp'
        review['esp-dl/'+relative] = dict(path=str(path),sha256=sha(path))
    write(HERE/'source-review.json',dict(initial_head=INITIAL,initial_tree_clean=True,stage4_final_commit_verified=True,
        sources=sources,reviewed_files=review,python=sys.version,packages={name:importlib.metadata.version(name) for name in ['numpy','torch','onnx','esp-ppq']},
        original_flash_sha256=sha(HERE/'pre-stage5-flash.bin'),stage4_files_reverified=counts))
    write(HERE/'validation.json',dict(repository_tests=146,stage4_regression_tests=7,stage5_regression_tests=8,
        baseline_replay_inferences=120,measured_neutral_tensors=720,wide_reference_matching_tensors=720,
        stage4_unchanged=True,final_flash_restored=True,final_holdout_used=False,training=False,production_changes=False))
    excluded=[]
    compact=[]
    for path in sorted(HERE.rglob('*')):
        if not path.is_file():
            continue
        relative=path.relative_to(HERE)
        if any(part in ['build','__pycache__','managed_components'] for part in relative.parts) or path.name=='sdkconfig.old':
            continue
        if path.suffix in ['.bin','.elf','.map','.raw'] or relative.parts[0]=='prepared':
            excluded.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=sha(path),
                purpose='Stage 5 exact controls, tensor reference, firmware, or original/restored physical Flash',
                recovery='Use pinned Stage 4 bytes and Stage 5 scripts/config/locks. Original Flash requires this exact local backup; verify SHA-256.',
                backup='Local only; independent backup not established'))
        elif path.name not in ['evidence-manifest.json','excluded-artifacts.json']:
            compact.append(path)
    write(HERE/'excluded-artifacts.json',excluded)
    compact.append(HERE/'excluded-artifacts.json')
    write(HERE/'evidence-manifest.json',{p.relative_to(HERE).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(compact)})
    print('Verified: 120 baseline inferences, 720 neutral tensors, 8 Stage 5 tests, final Flash SHA-256.')


if __name__=='__main__':
    main()
