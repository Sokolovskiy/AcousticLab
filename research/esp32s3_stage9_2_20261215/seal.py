"""Inventory immutable measurement bytes and reproducibility dependencies."""
import argparse
import json
from pathlib import Path

from analyze_tone import HERE, STAGE9, save, sha

ROOT = HERE.parents[1]


def create():
    files = []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or any(part in ('__pycache__', 'validation') for part in path.parts):
            continue
        if path.name == 'manifest.json':
            continue
        excluded = path.suffix in ('.uart', '.s32le', '.pcm24le')
        row = dict(path=path.relative_to(HERE).as_posix(), bytes=path.stat().st_size,
                   sha256=sha(path), excluded_from_git=excluded)
        if excluded:
            row.update(purpose='Original UART/slot evidence or exact unamplified left PCM24 extraction',
                       restore='Preserve these exact local bytes and verify SHA-256; a new recording is not equivalent. PCM24 extraction can be recreated from the original slots with analyze_tone.py.',
                       backup_status='Local workstation only; independent backup not confirmed',
                       distribution='Not reviewed; do not publish audio as part of this commit')
        files.append(row)
    dependencies = []
    for name in ('capture.py', 'analyze.py', 'firmware/main/main.c', 'sdkconfig', 'final-device-state.json'):
        path = STAGE9/name
        dependencies.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path)))
    save(HERE/'manifest.json', dict(files=files, upstream_dependencies=dependencies,
         scope='All research files except this self-referential manifest, Python caches and validation logs. Test logs are retained separately to avoid a test-log/hash cycle.'))


def verify():
    manifest = json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        path = HERE/row['path']
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError(f"Evidence mismatch: {row['path']}")
    for row in manifest['upstream_dependencies']:
        if sha(ROOT/row['path']) != row['sha256']:
            raise ValueError(f"Dependency mismatch: {row['path']}")
    print(f"Verified {len(manifest['files'])} research files and {len(manifest['upstream_dependencies'])} upstream dependencies")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    verify() if args.verify else create()
