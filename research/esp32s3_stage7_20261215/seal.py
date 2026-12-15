"""Freeze reproducibility records without touching completed earlier stages."""
import hashlib
import csv
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INITIAL = 'd3e2df590fb466e7c88f5003398ac7536e515da5'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    if Path(path).exists():
        assert json.loads(Path(path).read_text(encoding='utf-8')) == value, path
        return
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    assert not (HERE / 'evidence-manifest.json').exists(), 'Already sealed'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == INITIAL
    assert subprocess.check_output(['git', 'show', '-s', '--format=%s', INITIAL], text=True).strip() == 'research: reevaluate ESP-DL YAMNet with corrected FP64 reference'
    subprocess.run(['git', 'diff', '--exit-code'], check=True)
    subprocess.run(['git', 'diff', '--cached', '--exit-code'], check=True)
    checks = json.loads((HERE / 'checks.json').read_text(encoding='utf-8'))
    assert all(c['exit_code'] == 0 for c in checks['tests'])
    for c in checks['tests']:
        log = (HERE / c['log']).read_text(encoding='utf-8-sig')
        assert ('OK' in log if 'unittest' in c['command'] else '146 passed' in log)
    footer = '\nФактичні успішні перевірки: ' + '; '.join(f'{c["suite"]}: {c["passed"]}' for c in checks['tests']) + '.\n'
    footer += 'Разом ' + str(sum(c['passed'] for c in checks['tests'])) + ' пройдених тестів. Repository suite має 66 наявних warnings. Нові тести звіряють AP/Precision/Recall/F1 з scikit-learn, 16 реальних waveform inference з canonical FP32, усі нові аудіохеші, source grouping, Unknown masking і метрики з dense outputs.\n'
    if footer not in (HERE / 'REPORT.uk.md').read_text(encoding='utf-8'):
        with (HERE / 'REPORT.uk.md').open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(footer)
    normalization = {}
    for path in HERE.glob('*.raw'):
        target = path.with_suffix('.txt')
        raw = path.read_bytes()
        text = raw.decode('utf-8-sig').replace('\r\n', '\n')
        text = '\n'.join(line.rstrip() for line in text.splitlines()).rstrip() + '\n' if text.strip() else ''
        if target.exists():
            assert target.read_text(encoding='utf-8') == text
        else:
            with target.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(text)
        normalization[path.name] = dict(raw_sha256=sha(path), normalized_sha256=sha(target),
                                       transformation='UTF-8 BOM removed; CRLF to LF; trailing whitespace removed')
    write(HERE / 'normalization-provenance.json', normalization)
    license_source = HERE / 'data/license_public_eval.tsv'
    with license_source.open(encoding='utf-8', newline='') as stream:
        license_rows = list(csv.reader(stream, delimiter='\t'))
    license_target = HERE / 'license_public_eval.tsv'
    if not license_target.exists():
        with license_target.open('x', encoding='utf-8', newline='') as stream:
            csv.writer(stream, delimiter='\t', quoting=csv.QUOTE_ALL, lineterminator='\n').writerows(license_rows)
    with license_target.open(encoding='utf-8', newline='') as stream:
        assert list(csv.reader(stream, delimiter='\t')) == license_rows
    write(HERE / 'license-normalization.json', dict(source_sha256=sha(license_source),
        review_sha256=sha(license_target), transformation='Quote all TSV fields and use LF; all parsed cells identical; original bytes retained in excluded data'))
    class_source = ROOT / 'research/esp32s3_stage4_20261215/classes.json'
    if (HERE / 'classes-521.json').exists():
        assert sha(HERE / 'classes-521.json') == sha(class_source)
    else:
        shutil.copyfile(class_source, HERE / 'classes-521.json')
    interpreters = dict(fp32=ROOT / '.venv/Scripts/python.exe',
        esp_ppq=ROOT / 'research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe')
    environments = {}
    for name, executable in interpreters.items():
        lock = subprocess.check_output([str(executable), '-m', 'pip', 'freeze'], text=True)
        lock_path = HERE / f'{name}-pip-lock.txt'
        if lock_path.exists():
            assert lock_path.read_text(encoding='utf-8') == lock.replace('\r\n', '\n')
        else:
            with lock_path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(lock.replace('\r\n', '\n'))
        code = 'import sys,importlib.metadata as m,json; print(json.dumps(dict(python=sys.version,packages={n:m.version(n) for n in ' + repr(['numpy', 'tensorflow-intel', 'scipy', 'soundfile', 'scikit-learn', 'requests'] if name == 'fp32' else ['numpy', 'torch', 'onnx', 'esp-ppq']) + '})))'
        environments[name] = json.loads(subprocess.check_output([str(executable), '-c', code], text=True))
    dependencies = []
    for stage in [4, 5, 6]:
        directory = ROOT / f'research/esp32s3_stage{stage}_20261215'
        dependencies.extend(directory / name for name in ['evidence-manifest.json', 'excluded-artifacts.json'])
    dependencies += [ROOT / name for name in ['AGENTS.md', 'requirements-lock.txt', 'models/yamnet-reference.h5']]
    dependencies += [ROOT / 'research/esp32s3_stage4_20261215' / name for name in ['classes.json', 'fp32-source.json', 'audit-w8a16.json', 'audit-w16a16.json', 'prepared/yamnet.onnx']]
    dependencies += [ROOT / 'research/esp32s3_stage5_20261215' / name for name in ['common.py', 'prepare.py', 'precision.py', 'source-review.json']]
    dependencies += [ROOT / 'research/esp32s3_stage6_20261215/evaluate.py']
    dependencies += list((ROOT / 'vendor/yamnet').glob('*.py'))
    write(HERE / 'input-manifests.json', {p.relative_to(ROOT).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in dependencies})
    write(HERE / 'provenance.json', dict(initial_head=INITIAL, initial_tree='clean',
        stage6_commit_verified=True, tracked_prior_files_unchanged=True, environments=environments,
        hardware_measurements='none; desktop outputs only', training=False, calibration=False,
        final_holdout_access=False, push=False, threshold=.5, bootstrap_seed=20261215))
    excluded = []
    paths = list((HERE / 'data').rglob('*')) + list((HERE / 'prepared').rglob('*')) + list(HERE.glob('*.raw'))
    for path in sorted(p for p in paths if p.is_file()):
        relative = path.relative_to(HERE).as_posix()
        purpose = 'Pinned original dataset archive/audio/metadata' if relative.startswith('data/') else 'Dense mel/prediction evidence' if relative.startswith('prepared/') else 'Original process output bytes'
        recovery = 'Download pinned Zenodo 4560759 archive; verify MD5 and SHA-256; extract exact members' if relative.startswith('data/') else 'Recompute with frozen inputs/code/environment; verify SHA-256' if relative.startswith('prepared/') else 'Original bytes retained locally; normalized UTF-8 review copy is versioned'
        if relative.startswith('data/original-text/'):
            purpose = 'Original pre-normalization local metadata representation'
            recovery = 'Convert LF in the versioned counterpart to CRLF; verify metadata-normalization.json SHA-256'
        excluded.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path),
            purpose=purpose, recovery=recovery, backup_status='Only local copy confirmed; no independent backup'))
    write(HERE / 'excluded-artifacts.json', excluded)
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix != '.raw' and p.name != 'evidence-manifest.json']
    write(HERE / 'evidence-manifest.json', {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)})


if __name__ == '__main__':
    main()
