"""Run offline tests and immutable previous-stage verification, preserving logs."""
import concurrent.futures
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMANDS = {
    'tests-stage9-1.txt': ['-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_evaluate.py', '-v'],
    'tests-stage9.txt': ['-m', 'unittest', 'discover', '-s', 'research/esp32s3_stage9_20261215', '-p', 'test_*.py', '-v'],
    'integrity-stage9.txt': ['research/esp32s3_stage9_20261215/seal.py', '--verify'],
    'integrity-speech.txt': ['research/esp32s3_stage9_speech_20261215_01/verify.py'],
}


def check(item):
    name, args = item
    path = HERE/'results'/name
    if path.exists():
        raise FileExistsError('Validation logs must not be overwritten')
    result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    path.write_text(result.stdout+result.stderr+f'\nexit_code={result.returncode}\n', encoding='utf-8', newline='\n')
    print(f'{name}: exit_code={result.returncode}')
    return result.returncode


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(check, COMMANDS.items()))
    sys.exit(1 if any(codes) else 0)
