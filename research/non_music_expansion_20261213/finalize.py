"""Lock only reviewable Git artifacts; never include audio, caches or the lock itself."""
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    relative = HERE.relative_to(ROOT).as_posix()
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--', relative], cwd=ROOT).decode().split('\0')
    new = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z', '--', relative], cwd=ROOT).decode().split('\0')
    inventory = {}
    for name in sorted(set(tracked + new)):
        if not name:
            continue
        path = ROOT / name
        if path.name == 'SHA256.json':
            continue
        assert path.suffix not in ('.wav', '.mp3', '.flac', '.npz', '.zip', '.tflite', '.h5', '.pt')
        assert path.stat().st_size < 25 * 1024 * 1024, path
        with path.open('rb') as stream:
            inventory[path.relative_to(HERE).as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
    with (HERE / 'SHA256.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(inventory, stream, indent=2)
        stream.write('\n')
    print('Locked Git artifacts:', len(inventory))


if __name__ == '__main__':
    main()
