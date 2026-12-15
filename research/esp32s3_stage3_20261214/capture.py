"""Capture a complete physical reset on the configured serial port."""
import argparse
from pathlib import Path
import time
import serial
from esptool.reset import HardReset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM42')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    with args.out.open('xb') as log, serial.Serial(args.port, 115200, timeout=0.5) as port:
        port.setDTR(False)
        port.reset_input_buffer()
        HardReset(port).reset()
        deadline = time.monotonic() + args.timeout
        complete = False
        while time.monotonic() < deadline:
            line = port.readline()
            if not line:
                continue
            log.write(line)
            log.flush()
            if b'"event":"invoke"' not in line:
                print(line.decode('utf-8', errors='replace').rstrip(), flush=True)
            if b'"event":"complete"' in line:
                complete = True
                deadline = time.monotonic() + 2
            if any(marker in line for marker in [b'Guru Meditation', b'abort() was called', b'watchdog got triggered']):
                deadline = min(deadline, time.monotonic() + 2)
        if not complete:
            raise SystemExit('Incomplete hardware capture')


if __name__ == '__main__':
    main()
