"""Seal all local evidence and exact upstream dependencies with SHA-256."""
import argparse

from experiment import HERE, ROOT, STAGE9, STAGE10, FILES, FORMATS, sha, read, write


def meta(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def create():
    assert all(row['exit_code'] == 0 for row in read(HERE / 'checks.json'))
    if (HERE / 'final-check.json').exists():
        assert read(HERE / 'final-check.json')['exit_code'] == 0
    upstream = {ROOT / name for name in read(STAGE10 / 'manifest.json')['upstream']}
    upstream.update([STAGE10 / 'manifest.json', STAGE10 / 'experiment.py',
                     STAGE9 / 'results/manifest.json', STAGE9 / 'results/speech-10s/source.json',
                     STAGE9 / 'ALGORITHM.uk.md', STAGE9 / 'evaluate.py', ROOT / 'models/yamnet_class_map.csv'])
    upstream.update(STAGE9 / 'results/speech-10s' / name for name in FILES)
    upstream.update(STAGE10 / f'prepared/g010-{name}.npy' for name in ['mel', *FORMATS])
    evidence, excluded = {}, []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.name == 'manifest.json':
            continue
        if path.suffix == '.npy':
            excluded.append(dict(path=path.relative_to(ROOT).as_posix(), **meta(path),
                 purpose='Measured full 521-class outputs, mel patches or full-recording spectrograms',
                 restore='Replay README commands in a fresh directory using exact WAV/model bytes and both pip locks',
                 backup_status='Local workstation only; independent backup not confirmed'))
        else:
            evidence[path.relative_to(HERE).as_posix()] = meta(path)
    dependencies = {}
    for path in sorted(upstream):
        ignored = path.suffix in ['.wav', '.npy', '.h5', '.onnx', '.bin', '.espdl']
        dependencies[path.relative_to(ROOT).as_posix()] = dict(**meta(path),
            purpose='Immutable source recording, reference implementation, model or archived verification evidence',
            restore='Restore exact bytes from prior-stage manifests and instructions; do not substitute another recording or model',
            backup_status='Local workstation only; independent backup not confirmed' if ignored else 'Repository evidence; no external backup verified')
    write(HERE / 'manifest.json', dict(evidence=evidence, excluded=excluded, upstream=dependencies,
          scope='Stage 10.1 evidence except this manifest and Python caches; exact dependencies; no Final Holdout'))


def verify():
    manifest = read(HERE / 'manifest.json')
    count = 0
    for group, base in [('evidence', HERE), ('upstream', ROOT)]:
        for name, row in manifest[group].items():
            assert meta(base / name) == {key: row[key] for key in ['bytes', 'sha256']}, name
            count += 1
    for row in manifest['excluded']:
        assert meta(ROOT / row['path']) == {key: row[key] for key in ['bytes', 'sha256']}, row['path']
        count += 1
    print(f'Verified {count} files: sizes and SHA-256 match')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    verify() if parser.parse_args().verify else create()
