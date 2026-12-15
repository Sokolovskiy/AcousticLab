"""Verify sealed local evidence and immutable dependencies without inference."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check(path, meta):
    assert path.is_file() and path.stat().st_size == meta['bytes'], path
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == meta['sha256'], path


def main():
    count = 0
    for name, meta in read(HERE / 'evidence-manifest.json').items():
        check(HERE / name, meta)
        count += 1
    for name, meta in read(HERE / 'input-manifests.json').items():
        check(ROOT / name, meta)
        count += 1
    for meta in read(HERE / 'excluded-artifacts.json'):
        check(ROOT / meta['path'], meta)
        count += 1
    for stage in [4, 5, 6]:
        directory = ROOT / f'research/esp32s3_stage{stage}_20261215'
        for name, meta in read(directory / 'evidence-manifest.json').items():
            check(directory / name, meta)
            count += 1
        for meta in read(directory / 'excluded-artifacts.json'):
            check(ROOT / meta['path'], meta)
            count += 1
    print(json.dumps(dict(verified_files=count, result='all sizes and SHA-256 match; no inference or holdout access')))


if __name__ == '__main__':
    main()
