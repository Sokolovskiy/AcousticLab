"""Capture immutable raw UART evidence; decode CRC-protected stereo frames."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
import zlib

HEADER = struct.Struct('<7I')
MAGIC = b'IPM9'


def decode(data):
    """Never resynchronize inside damaged packets or hide transmission errors."""
    offset = sequence = 0
    payload = bytearray()
    stats = dict(crc_errors=0, missing_blocks=0, queue_overflows=0,
                 read_errors=0, packets=0, frames=0, complete=False,
                 truncated=False, sequence_errors=0, framing_errors=0)
    while offset < len(data):
        if len(data)-offset < HEADER.size:
            stats['truncated'] = True
            break
        header = data[offset:offset+HEADER.size]
        magic, seq, count, overflow, errors, elapsed, reason = HEADER.unpack(header)
        if header[:4] != MAGIC or count > 256:
            stats['framing_errors'] += 1
            break
        end = offset+HEADER.size+count*8
        if end+4 > len(data):
            stats['truncated'] = True
            break
        if zlib.crc32(data[offset:end]) != struct.unpack_from('<I', data, end)[0]:
            stats['crc_errors'] += 1
        else:
            if seq != sequence:
                stats['missing_blocks'] += max(0, seq-sequence)
                stats['sequence_errors'] += 1
            sequence = seq+1
            stats.update(queue_overflows=max(stats['queue_overflows'], overflow),
                         read_errors=max(stats['read_errors'], errors), elapsed_us=elapsed,
                         stop_reason=reason)
            if count:
                payload.extend(data[offset+HEADER.size:end])
                stats['packets'] += 1
                stats['frames'] += count
            else:
                stats['complete'] = end+4 == len(data)
                break
        offset = end+4
    stats['transport_ok'] = (stats['complete'] and not stats['truncated'] and
        not any(stats[k] for k in ('crc_errors', 'missing_blocks', 'queue_overflows',
                                  'read_errors', 'sequence_errors', 'framing_errors')))
    return bytes(payload), stats


def read_exact(stream, size, log, deadline):
    result = bytearray()
    while len(result) < size:
        if time.monotonic() > deadline:
            raise TimeoutError('UART deadline expired')
        block = stream.read(size-len(result))
        log.write(block)
        log.flush()
        result.extend(block)
    return bytes(result)


def capture(port, seconds, output, stop_after=None):
    import serial
    from esptool.reset import HardReset
    frames = round(seconds*16000)
    if not 1 <= frames <= 9600000:
        raise ValueError('Duration must represent 1..9600000 frames')
    if stop_after is not None and not 0 < stop_after < seconds:
        raise ValueError('stop_after must be positive and less than seconds')
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(port=port, baud=2000000, requested_frames=frames,
                    sample_rate_hz_nominal=16000, label=output.name,
                    acoustic_conditions='Uncontrolled; no sound identity inferred',
                    started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    error = None
    with (output/'stream.uart').open('xb') as log, serial.Serial(port, 2000000, timeout=.2) as stream:
        stream.setDTR(False)
        HardReset(stream).reset()
        time.sleep(2)
        metadata['boot_hex'] = stream.read_all().hex()
        stream.write(f'START {frames}\n'.encode())
        deadline = time.monotonic()+seconds+15
        stop_at = time.monotonic()+stop_after if stop_after else None
        try:
            while True:
                if stop_at is not None and time.monotonic() >= stop_at:
                    stream.write(b'S')
                    metadata['operator_stop'] = True
                    stop_at = None
                header = read_exact(stream, HEADER.size, log, deadline)
                fields = HEADER.unpack(header)
                if header[:4] != MAGIC or fields[2] > 256:
                    raise ValueError('Invalid wire header')
                read_exact(stream, fields[2]*8+4, log, deadline)
                if fields[2] == 0:
                    break
        except KeyboardInterrupt:
            stream.write(b'S')
            metadata['operator_stop'] = True
            # Drain complete packets until terminal frame; never discard partial bytes.
            try:
                while True:
                    block = stream.read(8192)
                    log.write(block)
                    log.flush()
                    if decode((output/'stream.uart').read_bytes())[1]['complete']:
                        break
                    if time.monotonic() > deadline:
                        break
            except Exception as exc:
                error = repr(exc)
        except Exception as exc:
            stream.write(b'S')
            error = repr(exc)
    data = (output/'stream.uart').read_bytes()
    payload, stats = decode(data)
    (output/'stereo.s32le').write_bytes(payload)
    stats['requested_frames_match'] = stats['frames'] == frames
    stats['capture_ok'] = stats['transport_ok'] and stats['requested_frames_match'] and stats['stop_reason'] == 0
    metadata.update(transport=stats, exception=error,
                    uart_sha256=hashlib.sha256(data).hexdigest(),
                    raw_sha256=hashlib.sha256(payload).hexdigest())
    (output/'capture.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metadata, indent=2))
    clean_stop = metadata.get('operator_stop') and stats['transport_ok'] and stats['stop_reason'] == 1
    return 0 if stats['capture_ok'] or clean_stop else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM42')
    parser.add_argument('--seconds', type=float, default=10)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stop-after', type=float, help='Send STOP after this many wall-clock seconds (includes startup)')
    args = parser.parse_args()
    raise SystemExit(capture(args.port, args.seconds, args.output, args.stop_after))
