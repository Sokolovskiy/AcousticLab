"""Guard flash writes with a complete verified backup; retain Stage 9 on board."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def meta(path):
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def command(port, args, filename):
    with (HERE/filename).open('xb') as log:
        subprocess.run([sys.executable, '-m', 'esptool', '--chip', 'esp32s3',
                        '--port', port, '--baud', '921600', *map(str, args)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def backup(port):
    target = HERE/'pre-stage9-flash.bin'
    if target.exists():
        raise FileExistsError(target)
    command(port, ['read-flash', '0', '0x1000000', target], 'backup-read.txt')
    assert target.stat().st_size == 16777216
    command(port, ['verify-flash', '0', target], 'backup-verify.txt')
    (HERE/'backup-manifest.json').write_text(json.dumps(meta(target), indent=2)+'\n')


def flash(port):
    target = HERE/'pre-stage9-flash.bin'
    expected = json.loads((HERE/'backup-manifest.json').read_text())
    assert meta(target) == expected and expected['bytes'] == 16777216
    command(port, ['verify-flash', '0', target], 'pre-flash-backup-verify.txt')
    config = json.loads((HERE/'build/flasher_args.json').read_text())
    args = ['write-flash', '--flash-mode', 'dio', '--flash-size', '16MB', '--flash-freq', '80m']
    for offset, filename in config['flash_files'].items():
        args.extend([offset, HERE/'build'/filename])
    command(port, args, 'flash.txt')
    for offset, filename in config['flash_files'].items():
        command(port, ['verify-flash', offset, HERE/'build'/filename], f'flash-verify-{offset}.txt')


def final_read(port):
    target = HERE/'post-stage9-flash.bin'
    if target.exists():
        raise FileExistsError(target)
    command(port, ['read-flash', '0', '0x1000000', target], 'final-read.txt')
    command(port, ['verify-flash', '0', target], 'final-verify.txt')
    config = json.loads((HERE/'build/flasher_args.json').read_text())
    data = target.read_bytes()
    sections = {}
    for offset, filename in config['flash_files'].items():
        payload = (HERE/'build'/filename).read_bytes()
        # esptool may rewrite the bootloader SPI header; configured DIO/80MHz/16MB
        # match the build, so exact byte identity remains a required check.
        assert data[int(offset, 0):int(offset, 0)+len(payload)] == payload, filename
        sections[filename] = meta(HERE/'build'/filename)
    (HERE/'final-device-state.json').write_text(json.dumps(dict(
        firmware='Stage 9 INMP441 capture; idle until START command',
        flash=meta(target), all_flashed_sections_byte_exact=True,
        sections=sections, previous_firmware_restored=False,
        recovery_backup='pre-stage9-flash.bin', backup=meta(HERE/'pre-stage9-flash.bin')
    ), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['backup', 'flash', 'final-read'])
    parser.add_argument('--port', default='COM42')
    args = parser.parse_args()
    {'backup': backup, 'flash': flash, 'final-read': final_read}[args.action](args.port)
