"""Validate frozen evidence and generate manifests for the final Git review."""
import hashlib
import json
from pathlib import Path
import py_compile
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*arguments):
    return subprocess.check_output(arguments, cwd=REPO, text=True).strip()


def main():
    summary = json.loads((ROOT / 'summary.json').read_text())
    assert len(summary) == 5
    assert sum(r['observations'] for result in summary.values() for r in result['cold_boots']) == 2400
    assert all(result['outputs_equal_across_boots'] for result in summary.values())
    assert all(r['max_error_lsb'] == 0 and r['repeatable'] for result in summary.values() for r in result['cold_boots'])
    integrity = json.loads((ROOT / 'integrity.json').read_text())
    assert len(integrity) == 5
    for name, record in integrity.items():
        assert all(record[label]['aligned16'] for label in ['model', 'inputs'])
        if name.startswith('espdl'):
            assert record['no_float_graph'] is True
        else:
            assert not any('float' in t for t in record['tensor_dtypes'])
    final_state = json.loads((ROOT / 'final-device-state.json').read_text(encoding='utf-8-sig'))
    assert final_state['restored_exact_pre_stage3_flash'] is True
    assert final_state['before_sha256'] == sha(ROOT / 'pre-stage3-flash.bin') == sha(ROOT / 'post-restore-flash.bin')
    assert (ROOT / 'post-restore-flash.bin').stat().st_size == 16777216
    source_manifest = json.loads((ROOT / 'source-manifest.json').read_text())
    for record in source_manifest['sources']:
        assert sha(ROOT / record['path']) == record['sha256'], record['path']
    excluded = json.loads((ROOT / 'excluded-artifacts.json').read_text())
    for record in excluded:
        path = ROOT / record['path']
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], str(path)
    for path in ROOT.glob('*.py'):
        py_compile.compile(str(path), doraise=True)
    assert 'Ran 9 tests' in (ROOT / 'collector-tests.txt').read_text()
    assert (ROOT / 'collector-tests.txt').read_text().rstrip().endswith('OK')
    tests = (ROOT / 'repository-tests.txt').read_text()
    assert '146 passed, 66 warnings' in tests
    run('git', 'merge-base', '--is-ancestor', 'f1b3f28b99b806534b82b2146c9478970be3fa44', 'HEAD')
    diff_paths = run('git', 'diff', '--name-only', 'f1b3f28b99b806534b82b2146c9478970be3fa44').splitlines()
    assert all(name.startswith('research/esp32s3_stage3_20261214/') for name in diff_paths)
    run('git', 'diff', '--check')
    run('git', 'diff', '--cached', '--check')
    component_manifests = {}
    for name in ['esp-tflite-micro', 'esp-nn']:
        component = REPO / 'research/esp32s3_benchmark_20261212/firmware/managed_components' / ('espressif__' + name)
        files = [dict(path=path.relative_to(component).as_posix(), bytes=path.stat().st_size, sha256=sha(path))
                 for path in sorted(component.rglob('*')) if path.is_file()]
        component_manifests[name] = dict(path=component.relative_to(REPO).as_posix(), files=files)
    (ROOT / 'component-source-manifest.json').write_text(json.dumps(component_manifests, indent=2) + '\n', newline='\n')
    validation = dict(initial_head='f1b3f28b99b806534b82b2146c9478970be3fa44',
                      scope='research/esp32s3_stage3_20261214 only', measurements_date='2026-12-14',
                      finalized_date='2026-12-15', physical_series=15, timed_invocations=2400,
                      max_device_desktop_error_lsb=0, repeatable_all_variants=True,
                      elf_and_graph_integrity='PASS', full_flash_restore_and_readback='PASS',
                      source_and_excluded_artifact_hashes='PASS', python_compile='PASS',
                      collector_tests=dict(stage3=9, stage2=8, stage1=7, earlier_benchmark=6, exit_code=0),
                      repository_pytest=dict(passed=146, warnings=66, seconds=157.09, exit_code=0),
                      git_diff_check=0, git_cached_diff_check=0, prior_research_and_production_unchanged=True,
                      independent_artifact_backup_confirmed=False, push_performed=False)
    (ROOT / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n', newline='\n')
    files = run('git', 'ls-files', '--cached', '--others', '--exclude-standard', '--', 'research/esp32s3_stage3_20261214').splitlines()
    records = []
    for name in sorted(set(files)):
        path = REPO / name
        if path.name == 'evidence-manifest.json' or not path.is_file():
            continue
        records.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path)))
    (ROOT / 'evidence-manifest.json').write_text(json.dumps(dict(self_excluded=True, files=records), indent=2) + '\n', newline='\n')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
