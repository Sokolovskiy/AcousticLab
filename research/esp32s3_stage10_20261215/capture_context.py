"""Record the initial revision, method and exact installed dependency versions."""
import os
import platform
import subprocess

from experiment import HERE, ROOT, GAINS, write, sha


def main():
    initial = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert not subprocess.check_output(['git', 'diff', '--name-only', initial], cwd=ROOT, text=True).strip()
    environments = {}
    for name, python in [('fp32', ROOT / '.venv/Scripts/python.exe'),
                         ('reference', ROOT / 'research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe')]:
        result = subprocess.run([str(python), '-m', 'pip', 'freeze'], check=True, cwd=ROOT, capture_output=True)
        with (HERE / f'{name}-pip-lock.txt').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(result.stdout.decode('utf-8').replace('\r\n', '\n').rstrip() + '\n')
        version = subprocess.check_output([str(python), '--version'], text=True).strip()
        environments[name] = dict(python=str(python), version=version)
    write(HERE / 'run-context.json', dict(initial_head=initial, initial_tree='clean; no unrelated changes',
        date='2026-12-15', platform=platform.platform(), processor=platform.processor(),
        logical_cpus=os.cpu_count(), environments=environments, gains=GAINS,
        intervention='Float32 PCM multiplication after canonical mono/resample, before canonical mel; no clipping operation',
        boost_policy='All Stage 7 clips whose resampled peak is strictly below 0.5; fixed gain 2, paired subset baseline',
        boost_policy_user_approved=True, final_holdout_used=False, device_access=False,
        source_manifest_sha256=sha(ROOT / 'research/esp32s3_stage7_20261215/data-manifest.json')))


if __name__ == '__main__':
    main()
