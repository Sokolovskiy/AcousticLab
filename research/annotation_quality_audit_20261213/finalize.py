"""Seal compact audit artifacts with SHA-256 without overwriting a completed seal."""
from audit import HERE, sha, write


if __name__ == '__main__':
    paths = [p for p in HERE.rglob('*') if p.is_file() and p.name != 'SHA256.json'
             and '__pycache__' not in p.parts and 'local-review' not in p.parts]
    write(HERE/'SHA256.json', {p.relative_to(HERE).as_posix(): sha(p) for p in sorted(paths)})
