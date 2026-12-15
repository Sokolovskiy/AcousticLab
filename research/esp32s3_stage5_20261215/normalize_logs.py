"""Keep raw bytes locally, normalize only line endings/trailing ASCII whitespace for Git."""
from common import HERE, write, sha


def main():
    records=[]
    for path in sorted(HERE.rglob('*')):
        relative=path.relative_to(HERE)
        if not path.is_file() or any(p in ['build','prepared','managed_components','__pycache__'] for p in relative.parts):
            continue
        if path.suffix in ['.raw','.bin','.elf','.map'] or relative.parts[0]=='attempts':
            continue
        raw=path.with_name(path.name+'.raw')
        data=path.read_bytes()
        if not raw.exists():
            raw.write_bytes(data)
        lines=data.replace(b'\r\n',b'\n').replace(b'\r',b'\n').split(b'\n')
        normalized=b'\n'.join(line.rstrip(b' \t') for line in lines)
        normalized=normalized.rstrip(b'\n')
        if normalized:
            normalized+=b'\n'
        path.write_bytes(normalized)
        records.append(dict(path=relative.as_posix(),raw_sha256=sha(raw),normalized_sha256=sha(path),
            change='CRLF/CR to LF; remove trailing ASCII spaces/tabs; preserve all record bytes and non-UTF8 boot bytes'))
    write(HERE/'normalization-provenance.json',records)


if __name__=='__main__':
    main()
