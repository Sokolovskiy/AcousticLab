"""Run immutable baseline or Stage 5 images on the physical board; preserve serial bytes."""
import argparse
import subprocess
import sys
import time
import serial
from esptool.reset import HardReset
from common import BASE, HERE, read, sha, write


def command(args, path):
    with path.open('xb') as log:
        subprocess.run([sys.executable, '-m', 'esptool', '--chip', 'esp32s3', '--port', 'COM42', '--baud', '921600', *args], stdout=log, stderr=subprocess.STDOUT, check=True)


def capture(path):
    with path.open('xb') as log, serial.Serial('COM42', 115200, timeout=.5) as port:
        port.setDTR(False)
        port.reset_input_buffer()
        HardReset(port).reset()
        deadline = time.monotonic() + 180
        complete = False
        while time.monotonic() < deadline:
            line = port.readline()
            if not line:
                continue
            log.write(line)
            log.flush()
            if b'"event":"complete"' in line:
                complete = True
                deadline = time.monotonic() + 2
            if b'Guru Meditation' in line or b'abort()' in line:
                raise RuntimeError(line)
        assert complete, 'Incomplete hardware capture'


def main(mode, scheme):
    backup = HERE / 'pre-stage5-flash.bin'
    assert backup.stat().st_size == 16777216
    if mode in ['restore', 'restore-final']:
        prefix = 'restore' if mode == 'restore' else 'restore-final'
        command(['write-flash', '--flash-mode', 'dio', '--flash-size', '16MB', '--flash-freq', '80m', '0', str(backup)], HERE / f'{prefix}.log')
        command(['verify-flash', '0', str(backup)], HERE / f'{prefix}-verify.log')
        target = HERE / f'post-{prefix}-flash.bin'
        command(['read-flash', '0', '0x1000000', str(target)], HERE / f'{prefix}-read.log')
        assert sha(backup) == sha(target)
        write(HERE / f'{prefix}-device-state.json', dict(restored=True, bytes=16777216, before_sha256=sha(backup), after_sha256=sha(target), full_readback_match=True))
        return
    directory = BASE / f'runs/espdl-{scheme}' if mode == 'baseline' else HERE / f'runs/{scheme}'
    project = 'stage4' if mode == 'baseline' else 'stage5'
    output = HERE / ('baseline-' + scheme if mode == 'baseline' else 'audit-' + scheme)
    command(['write-flash', '--flash-mode', 'dio', '--flash-size', '16MB', '--flash-freq', '80m',
             '0', str(directory / 'bootloader.bin'), '0x8000', str(directory / 'partition-table.bin'),
             '0x10000', str(directory / f'acousticlab_{project}.bin')], output.with_suffix('.flash.log'))
    capture(output.with_suffix('.txt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['baseline', 'audit', 'restore', 'restore-final'])
    parser.add_argument('scheme', nargs='?', choices=['w8a8', 'w8a16', 'w16a16', 'minimal', 'minimal-fixed'])
    args = parser.parse_args()
    main(args.mode, args.scheme)
