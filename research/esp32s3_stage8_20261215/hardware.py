"""Flash only with verified complete backup; always restore and verify full readback."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import serial
from esptool.reset import HardReset
HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(port,args,name):
    with (HERE/name).open('xb') as log:
        subprocess.run([sys.executable,'-m','esptool','--chip','esp32s3','--port',port,'--baud','921600',*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)


def capture(port,boot):
    with (HERE/f'boot{boot}.uart').open('xb') as log, serial.Serial(port,921600,timeout=2) as stream:
        stream.setDTR(False)
        stream.reset_input_buffer()
        HardReset(stream).reset()
        deadline=time.monotonic()+600
        ready=False
        while time.monotonic()<deadline:
            line=stream.readline()
            if not line:
                continue
            log.write(line)
            log.flush()
            if b'READY stage8' in line:
                assert not ready
                ready=True
                stream.write(b'D' if boot==1 else b'B')
            if line.startswith(b'ARRAY '):
                size=int(line.split()[3])
                assert 0<size<=96*514*4
                remaining=size
                while remaining:
                    block=stream.read(min(remaining,65536))
                    if not block:
                        raise RuntimeError('Truncated UART array')
                    log.write(block)
                    remaining-=len(block)
                log.flush()
            if b'Guru Meditation' in line or b'abort()' in line or b'assert failed' in line:
                raise RuntimeError(repr(line))
            if line.startswith(b'DONE stage8'):
                assert ready
                return
        raise RuntimeError('Incomplete hardware capture')


def restore(port):
    backup=HERE/'pre-stage8-flash.bin'
    assert backup.stat().st_size==16777216
    command(port,['write-flash','--flash-mode','dio','--flash-size','16MB','--flash-freq','80m','0',backup],'restore-write.txt')
    command(port,['verify-flash','0',backup],'restore-verify.txt')
    target=HERE/'post-stage8-flash.bin'
    command(port,['read-flash','0','0x1000000',target],'restore-read.txt')
    assert sha(backup)==sha(target),'Full flash SHA-256 mismatch'
    (HERE/'final-device-state.json').write_text(json.dumps(dict(restored=True,bytes=16777216,before_sha256=sha(backup),after_sha256=sha(target),full_readback_match=True),indent=2)+'\n',encoding='utf-8')


def main(port,resume=False):
    backup=HERE/'pre-stage8-flash.bin'
    assert backup.stat().st_size==16777216
    if resume:
        saved=json.loads((HERE/'backup-manifest.json').read_text())
        assert saved['verified_against_device'] and saved['sha256']==sha(backup)
        assert b'Verification successful' in (HERE/'backup-verify.txt').read_bytes()
    else:
        command(port,['verify-flash','0',backup],'backup-verify.txt')
        (HERE/'backup-manifest.json').write_text(json.dumps(dict(path=backup.name,bytes=backup.stat().st_size,sha256=sha(backup),verified_against_device=True),indent=2)+'\n',encoding='utf-8')
    build=HERE/'build'
    args=json.loads((build/'flasher_args.json').read_text())
    pairs=[]
    for offset,name in args['flash_files'].items():
        pairs.extend([offset,build/name])
    try:
        command(port,['write-flash','--flash-mode','dio','--flash-size','16MB','--flash-freq','80m',*pairs],'benchmark-flash.txt')
        for boot in [1,2,3]:
            capture(port,boot)
            print(f'Captured hardware boot {boot}',flush=True)
    finally:
        restore(port)
        print('Restored full flash; SHA-256 readback matches',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',default='COM42')
    parser.add_argument('--restore-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Reuse original verified backup after an interrupted candidate capture')
    args=parser.parse_args()
    restore(args.port) if args.restore_only else main(args.port,args.resume)
