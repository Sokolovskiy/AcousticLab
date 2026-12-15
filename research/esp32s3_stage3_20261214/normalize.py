"""Normalize portable text snapshots while retaining original IDF-generated metadata."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent


def main():
    names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '--',
                                     ROOT.relative_to(REPO).as_posix()], cwd=REPO, text=True).splitlines()
    originals = []
    for name in sorted(set(names)):
        path = REPO / name
        if not path.is_file():
            continue
        content = path.read_bytes()
        text = content.decode('utf-8-sig')
        if path.name in {'sdkconfig', 'dependencies.lock'}:
            raw = path.with_name(path.name + '.original.raw')
            if not raw.exists():
                raw.write_bytes(content)
            originals.append(dict(path=raw.relative_to(ROOT).as_posix(),
                                  original_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                                  canonical=path.relative_to(ROOT).as_posix()))
        canonical = '\n'.join(line.rstrip() for line in text.splitlines()).rstrip() + '\n'
        path.write_text(canonical, encoding='utf-8', newline='\n')
    (ROOT / 'metadata-normalization.json').write_text(json.dumps(originals, indent=2) + '\n', newline='\n')
    manifest_path = ROOT / 'source-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for record in manifest['sources']:
        snapshot = ROOT / record['path']
        record['sha256'] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        record['snapshot_normalization'] = 'LF, trailing whitespace and extra blank EOF lines removed'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', newline='\n')


if __name__ == '__main__':
    main()
