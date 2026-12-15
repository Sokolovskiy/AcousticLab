"""Run relevant repository, prior-study and integrity checks without overwrites."""
import subprocess

from experiment import HERE, ROOT, STAGE10, STAGE9, read, write


def main():
    python = ROOT / '.venv/Scripts/python.exe'
    directory = HERE / 'validation'
    directory.mkdir(exist_ok=False)
    commands = [
        ('stage10-1', [str(python), '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_*.py', '-v']),
        ('stage10', [str(python), '-m', 'unittest', 'discover', '-s', str(STAGE10), '-p', 'test_*.py', '-v']),
        ('stage9-1', [str(python), '-m', 'unittest', 'discover', '-s', str(STAGE9), '-p', 'test_*.py', '-v']),
        ('repository', [str(python), '-m', 'pytest', '-q']),
        ('integrity-stage10', [str(python), str(STAGE10 / 'seal.py'), '--verify']),
        ('previous-unchanged', ['git', 'diff', '--exit-code', read(HERE / 'run-context.json')['initial_head'],
                                '--', '.', f':(exclude)research/{HERE.name}']),
        ('diff-check', ['git', 'diff', '--check'])]
    rows = []
    for name, command in commands:
        result = subprocess.run(command, cwd=ROOT, capture_output=True)
        with (directory / f'{name}.txt').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write((result.stdout + result.stderr).decode('utf-8', errors='replace').replace('\r\n', '\n').rstrip()
                         + f'\n\nexit_code={result.returncode}\n')
        rows.append(dict(name=name, command=command, exit_code=result.returncode))
        print(name, result.returncode, flush=True)
    write(HERE / 'checks.json', rows)
    assert all(row['exit_code'] == 0 for row in rows), 'Review failures; never bypass checks'


if __name__ == '__main__':
    main()
