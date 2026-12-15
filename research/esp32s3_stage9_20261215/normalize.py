"""Preserve exact generated text as .raw before Git whitespace normalization."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    changed = []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or any(part in {'build', '__pycache__'} for part in path.relative_to(HERE).parts):
            continue
        if path.suffix not in {'.py', '.c', '.h', '.md', '.txt', '.json', '.ps1', '.defaults'} and path.name not in {'sdkconfig', '.gitignore'}:
            continue
        raw = path.read_bytes()
        text = raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8')
        normalized = '\n'.join(line.rstrip() for line in text.splitlines()).rstrip()
        result = (normalized+'\n' if normalized else '').encode('utf-8')
        if result != raw:
            with path.with_name(path.name+'.raw').open('xb') as stream:
                stream.write(raw)
            path.write_bytes(result)
            changed.append(path.relative_to(HERE).as_posix())
    print(f'Normalized {len(changed)} files; original bytes retained as .raw')


if __name__ == '__main__':
    main()
