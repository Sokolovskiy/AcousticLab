"""Seal local Stage 10 evidence and immutable upstream artifacts, or verify it."""
import argparse

from experiment import HERE, ROOT, STAGE7, read, write, sha


def meta(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def dependencies():
    paths = set()
    for stage in [4, 5, 6, 7]:
        directory = ROOT / f'research/esp32s3_stage{stage}_20261215'
        for name in ['evidence-manifest.json', 'excluded-artifacts.json']:
            paths.add(directory / name)
            rows = read(directory / name)
            if isinstance(rows, dict):
                paths.update(directory / key for key in rows)
            else:
                paths.update(ROOT / row['path'] for row in rows)
    paths.add(ROOT / 'models/yamnet-reference.h5')
    paths.update((ROOT / 'vendor/yamnet').glob('*.py'))
    return sorted(paths)


def create():
    assert all(row['exit_code'] == 0 for row in read(HERE / 'checks.json'))
    evidence, excluded = {}, []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.name == 'manifest.json':
            continue
        if path.suffix in ['.npy', '.log', '.raw'] or path.name == 'spectrogram-candidates.json':
            excluded.append(dict(path=path.relative_to(ROOT).as_posix(), **meta(path),
                purpose=('Exact original artifact before text or presentation normalization' if path.suffix == '.raw' else
                         'Measured derived mel/predictions, exact execution log or unused candidate example cache'),
                restore='Replay experiment.py with exact Stage 4/6/7 dependencies and pinned environments; logs contain execution-specific timing. Preserve current bytes for exact evidence.',
                backup_status='Local workstation only; independent external backup not confirmed'))
        else:
            evidence[path.relative_to(HERE).as_posix()] = meta(path)
    upstream = {path.relative_to(ROOT).as_posix(): meta(path) for path in dependencies()}
    write(HERE / 'manifest.json', dict(evidence=evidence, excluded=excluded, upstream=upstream,
          scope='All Stage 10 files except manifest itself and Python caches; prior Stage 4-7 evidence and excluded inputs; no Final Holdout access'))


def verify():
    manifest = read(HERE / 'manifest.json')
    count = 0
    for group in ['evidence', 'upstream']:
        for name, expected in manifest[group].items():
            path = (HERE if group == 'evidence' else ROOT) / name
            assert meta(path) == expected, path
            count += 1
    for row in manifest['excluded']:
        path = ROOT / row['path']
        assert meta(path) == {key: row[key] for key in ['bytes', 'sha256']}, path
        count += 1
    print(f'Verified {count} files: all sizes and SHA-256 match')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    verify() if parser.parse_args().verify else create()
