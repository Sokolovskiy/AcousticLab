"""Fix review-log EOF whitespace and refresh only current Stage 7 metadata."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    backup = HERE / 'data/pre-whitespace-finalization'
    backup.mkdir(exist_ok=False)
    changes = []
    provenance = read(HERE / 'normalization-provenance.json')
    for raw_name, meta in provenance.items():
        raw = HERE / raw_name
        target = raw.with_suffix('.txt')
        text = raw.read_bytes().decode('utf-8-sig').replace('\r\n', '\n')
        value = '\n'.join(line.rstrip() for line in text.splitlines()).rstrip() + '\n' if text.strip() else ''
        if target.read_text(encoding='utf-8') != value:
            (backup / target.name).write_bytes(target.read_bytes())
            target.write_bytes(value.encode('utf-8'))
            changes.append(target.name)
        meta['normalized_sha256'] = sha(target)
        meta['transformation'] += '; trailing blank lines removed; empty output stays empty'
    for name in ['normalization-provenance.json', 'excluded-artifacts.json', 'evidence-manifest.json']:
        (backup / name).write_bytes((HERE / name).read_bytes())
    write(HERE / 'normalization-provenance.json', provenance)
    write(HERE / 'whitespace-finalization.json', dict(changed_review_logs=changes,
        reason='git diff --cached --check identified blank EOF lines; raw logs and original metadata preserved',
        metric_values_changed=False, backup_directory=backup.relative_to(ROOT).as_posix()))
    excluded = read(HERE / 'excluded-artifacts.json')
    for path in sorted(backup.iterdir()):
        excluded.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path),
            purpose='Pre-finalization metadata/review-log snapshot',
            recovery='Original bytes retained locally; final metadata and raw source logs are separately inventoried',
            backup_status='Only local copy confirmed; no independent backup'))
    write(HERE / 'excluded-artifacts.json', excluded)
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix != '.raw' and p.name != 'evidence-manifest.json']
    write(HERE / 'evidence-manifest.json', {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)})


if __name__ == '__main__':
    main()
