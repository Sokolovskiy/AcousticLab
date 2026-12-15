"""Preserve validation logs and propagate every failed check."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JOBS = {
    'tests-stage9-2.txt': ['-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_tone.py', '-v'],
    'tests-stage9.txt': ['-m', 'unittest', 'discover', '-s', 'research/esp32s3_stage9_20261215', '-p', 'test_*.py', '-v'],
    'integrity-stage9.txt': ['research/esp32s3_stage9_20261215/seal.py', '--verify'],
    'integrity-stage9-2.txt': [str(HERE/'seal.py'), '--verify'],
}


def check(item):
    name, args = item
    # Exclusive creation prevents replacing a completed validation log.
    with (HERE/'validation'/name).open('x', encoding='utf-8', newline='\n') as log:
        result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
        log.write(result.stdout+result.stderr+f'\nexit_code={result.returncode}\n')
    print(f'{name}: exit_code={result.returncode}')
    return result.returncode


if __name__ == '__main__':
    (HERE/'validation').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(check, JOBS.items()))
    sys.exit(int(any(codes)))
