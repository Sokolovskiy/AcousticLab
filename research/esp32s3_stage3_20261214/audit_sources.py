"""Freeze source versions and selected official implementation evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    out = ROOT / 'source-review'
    out.mkdir(exist_ok=True)
    records = []
    source_files = {
        'esp-dl': ['README.md', 'LICENSE', 'operator_support_state.md', 'esp-dl/idf_component.yml',
                   'esp-dl/Kconfig', 'esp-dl/dl/model/include/dl_model_base.hpp',
                   'esp-dl/dl/model/src/dl_model_base.cpp', 'esp-dl/dl/module/include/dl_module_conv.hpp',
                   'esp-dl/dl/module/src/dl_module_conv.cpp', 'esp-dl/dl/module/include/dl_module_gemm.hpp',
                   'esp-dl/dl/model/src/dl_memory_manager_greedy.cpp',
                   'esp-dl/fbs_loader/src/fbs_loader.cpp', 'esp-dl/fbs_loader/include/fbs_model.hpp',
                   'docs/en/tutorials/how_to_quantize_model.rst', 'docs/en/tutorials/how_to_run_model.rst',
                   'docs/en/tutorials/how_to_load_test_profile_model.rst'],
        'esp-ppq': ['LICENSE', 'pyproject.toml', 'esp_ppq/api/espdl_interface.py',
                    'esp_ppq/quantization/quantizer/EspdlQuantizer.py']}
    versions = {}
    for project, paths in source_files.items():
        repository = ROOT / 'deps' / project
        head = command('git', '-C', str(repository), 'rev-parse', 'HEAD')
        status = command('git', '-C', str(repository), 'status', '--porcelain')
        assert not status, status
        versions[project] = dict(head=head, commit=command('git', '-C', str(repository), 'log', '-1', '--format=%cI %s'))
        for name in paths:
            source = repository / name
            assert source.is_file(), source
            destination = out / project / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            snapshot = '\n'.join(line.rstrip() for line in source.read_text(encoding='utf-8').splitlines()).rstrip() + '\n'
            destination.write_text(snapshot, encoding='utf-8', newline='\n')
            records.append(dict(path=destination.relative_to(ROOT).as_posix(),
                                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                                upstream_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                snapshot_normalization='LF, trailing whitespace removed',
                                url=f'https://github.com/espressif/{project}/blob/{head}/{name}'))
    docs = ['https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html',
            'https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_run_model.html',
            'https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_load_test_profile_model.html']
    for url in docs:
        content = urllib.request.urlopen(url).read()
        destination = out / url.rsplit('/', 1)[-1]
        snapshot = '\n'.join(line.rstrip() for line in content.decode('utf-8').splitlines()).rstrip() + '\n'
        destination.write_text(snapshot, encoding='utf-8', newline='\n')
        records.append(dict(path=destination.relative_to(ROOT).as_posix(), url=url,
                            sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                            upstream_sha256=hashlib.sha256(content).hexdigest(),
                            snapshot_normalization='LF, trailing whitespace removed'))
    versions['initial_head'] = 'f1b3f28b99b806534b82b2146c9478970be3fa44'
    versions['initial_worktree_clean'] = True
    versions['idf_head'] = command('git', '-C', 'C:/esp/v6.1/esp-idf', 'rev-parse', 'HEAD')
    versions['idf_tracked_clean'] = not command('git', '-C', 'C:/esp/v6.1/esp-idf', 'status', '--porcelain', '--untracked-files=no')
    versions['access_date'] = '2026-12-14'
    (ROOT / 'source-manifest.json').write_text(json.dumps(dict(versions=versions, sources=records), indent=2) + '\n', newline='\n')


if __name__ == '__main__':
    main()
