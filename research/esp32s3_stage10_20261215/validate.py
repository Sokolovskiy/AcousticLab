"""Run checks independently, retaining commands, logs and actual exit codes."""
import argparse
import subprocess

from experiment import HERE, ROOT, write, read


def main(regressions_only=False):
    python = ROOT / '.venv/Scripts/python.exe'
    reference_python = ROOT / 'research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe'
    checks = read(HERE / 'preflight-checks.json') if (HERE / 'preflight-checks.json').exists() else []
    commands = [('reference-probes', [str(reference_python), str(HERE / 'verify_reference.py')]),
                ('repository', [str(python), '-m', 'pytest', '-q'])]
    for stage, pattern in [(1, 'test_collect.py'), (2, 'test_collect.py'), (3, 'test_analyze.py'),
                           (4, 'test_benchmark.py'), (5, 'test_audit.py'), (6, 'test_evaluation.py'),
                           (7, 'test_*.py'), (8, 'test_frontend.py'), (9, 'test_*.py')]:
        date = '20261214' if stage <= 3 else '20261215'
        # Stage 6 imports the frozen reference runtime; other tests use desktop environment.
        runtime = reference_python if stage == 6 else python
        commands.append((f'stage{stage}', [str(runtime), '-m', 'unittest', 'discover', '-s',
                         f'research/esp32s3_stage{stage}_{date}', '-p', pattern, '-v']))
    for name, directory in [('stage9-1', 'esp32s3_stage9_1_20261215'), ('stage9-2', 'esp32s3_stage9_2_20261215'),
                            ('stage10', HERE.name)]:
        commands.append((name, [str(python), '-m', 'unittest', 'discover', '-s', f'research/{directory}', '-p', 'test_*.py', '-v']))
    commands += [
        ('integrity-stage7', [str(python), 'research/esp32s3_stage7_20261215/verify.py']),
        ('integrity-stage8', [str(python), 'research/esp32s3_stage8_20261215/verify.py']),
        ('integrity-stage9', [str(python), 'research/esp32s3_stage9_20261215/seal.py', '--verify']),
        ('integrity-stage9-2', [str(python), 'research/esp32s3_stage9_2_20261215/seal.py', '--verify']),
        ('previous-tracked-unchanged', ['git', 'diff', '--exit-code', read_initial_head(), '--', '.',
                                     f':(exclude)research/{HERE.name}']),
        ('diff-check', ['git', 'diff', '--check'])]
    directory = HERE / 'validation'
    directory.mkdir(exist_ok=True)
    if not regressions_only and (HERE / 'regression-checks.json').exists():
        checks = read(HERE / 'regression-checks.json')
    completed = {row['name'] for row in checks}
    for name, command in commands:
        if name in completed:
            continue
        if regressions_only and name in ['reference-probes', 'stage10', 'previous-tracked-unchanged', 'diff-check']:
            continue
        result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        with (directory / f'{name}.txt').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(result.stdout.decode('utf-8', errors='replace').replace('\r\n', '\n').rstrip()
                         + f'\n\nexit_code={result.returncode}\n')
        checks.append(dict(name=name, command=command, exit_code=result.returncode))
        print(name, result.returncode, flush=True)
    write(HERE / ('regression-checks.json' if regressions_only else 'checks.json'), checks)
    assert all(row['exit_code'] == 0 for row in checks), 'Review failed checks; do not bypass'
    if not regressions_only:
        import re
        unit_count = 0
        for path in directory.glob('stage*.txt'):
            match = re.search(r'Ran (\d+) tests?', path.read_text(encoding='utf-8'))
            if match:
                unit_count += int(match.group(1))
        pytest_match = re.search(r'(\d+) passed', (directory / 'repository.txt').read_text(encoding='utf-8'))
        assert pytest_match, 'Missing repository pytest result'
        lines = ['# Перевірки Stage 10', '',
                 f'Repository pytest: {pytest_match.group(1)} passed. Окремі unittest Stage 1–10: {unit_count} passed.', '',
                 '48 послідовних FP64 reference probes збігаються побітово з архівним baseline '
                 'та виходами на межах shards. Попередні tracked файли збігаються з початковим HEAD; '
                 'архівні manifests перевірено за розмірами та SHA-256.', '',
                 '| Перевірка | Exit code |', '| --- | ---: |']
        lines.extend(f'| {row["name"]} | {row["exit_code"]} |' for row in checks)
        lines += ['', 'Точні команди та логи збережено у `checks.json` і `validation/`. '
                  'Після цього `seal.py --verify` перевіряє локальний manifest. '
                  'Фінальні Git diff, staged diff та commit перевіряються окремо.', '']
        with (HERE / 'VALIDATION.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(lines))


def read_initial_head():
    from experiment import read
    return read(HERE / 'run-context.json')['initial_head']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--regressions-only', action='store_true')
    main(parser.parse_args().regressions_only)
