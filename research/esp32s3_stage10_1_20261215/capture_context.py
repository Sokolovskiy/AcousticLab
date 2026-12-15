"""Record interpreter environments and repository context without installing packages."""
import platform
import subprocess

from experiment import HERE, ROOT, write


def main():
    environments = {}
    runtimes = {'fp32': ROOT / '.venv/Scripts/python.exe',
                'reference': ROOT / 'research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe'}
    for name, python in runtimes.items():
        version = subprocess.check_output([str(python), '--version'], text=True).strip()
        lock = subprocess.check_output([str(python), '-m', 'pip', 'freeze'], text=True)
        with (HERE / f'{name}-pip-lock.txt').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(lock.replace('\r\n', '\n'))
        environments[name] = dict(python=str(python), version=version)
    write(HERE / 'run-context.json', dict(
        initial_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        initial_tree='Clean before creating this study; no unrelated changes',
        date='2026-12-15', platform=platform.platform(), environments=environments,
        final_holdout_used=False, device_access=False, models_changed=False,
        input_source='Stage 9.1 speech-10s; four derivatives of one physical INMP441 speech recording',
        reference='Stage 10 unchanged FP32 frontend/model and Stage 6/10 FP64 quantized diagnostic'))


if __name__ == '__main__':
    main()
