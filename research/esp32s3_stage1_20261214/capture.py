"""Capture one cold-reset UART boot through the board's USB serial bridge."""
import argparse
from pathlib import Path
import time
import serial
from esptool.reset import HardReset

parser = argparse.ArgumentParser()
parser.add_argument('--port', required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--timeout', type=float, default=1200)
args = parser.parse_args()
with args.out.open('xb') as log, serial.Serial(args.port, 115200, timeout=0.5) as port:
    port.setDTR(False)
    port.reset_input_buffer()
    HardReset(port).reset()
    deadline = time.monotonic() + args.timeout
    completed = False
    while time.monotonic() < deadline:
        line = port.readline()
        if not line:
            continue
        log.write(line)
        log.flush()
        if b'"event":"output"' not in line:
            print(line.decode('utf-8', errors='replace').rstrip(), flush=True)
        if b'"event":"complete"' in line:
            completed = True
            deadline = time.monotonic() + 5
        if any(marker in line for marker in (b'"event":"failure"', b'"ok":false', b'Guru Meditation',
                                             b'Task watchdog got triggered', b'Interrupt wdt timeout')):
            deadline = min(deadline, time.monotonic() + 5)
    if not completed:
        raise SystemExit('Capture incomplete; inspect full log for initialization errors or resets')
