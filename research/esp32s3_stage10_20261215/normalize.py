"""Normalize Stage 10 text for Git while preserving exact original bytes locally."""
from experiment import HERE, write, sha


def main():
    changed = []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        if path.suffix not in ['.py', '.md', '.txt', '.json', '.csv', '.svg']:
            continue
        if path.name == 'spectrogram-candidates.json':
            continue
        original = path.read_bytes()
        normalized = b'\n'.join(line.rstrip(b' \t') for line in original.replace(b'\r\n', b'\n').split(b'\n')).rstrip(b'\n') + b'\n'
        if normalized == original:
            continue
        backup = path.with_name(path.name + '.raw')
        revision = 2
        while backup.exists():
            backup = path.with_name(path.name + f'.normalization-{revision}.raw')
            revision += 1
        with backup.open('xb') as stream:
            stream.write(original)
        path.write_bytes(normalized)
        changed.append(dict(path=path.relative_to(HERE).as_posix(), original_sha256=sha(backup),
                            original_path=backup.relative_to(HERE).as_posix(), normalized_sha256=sha(path),
                            operation='LF, trailing whitespace removal, one final newline; exact original bytes preserved as .raw'))
    write(HERE / 'normalization.json', changed)


if __name__ == '__main__':
    main()
