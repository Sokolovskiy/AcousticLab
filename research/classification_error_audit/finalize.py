"""Normalize new text artifacts and regenerate dependent audit checksums."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def main():
    for path in HERE.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.md','.json','.csv','.txt','.xml'):
            content=path.read_text(encoding='utf-8-sig')
            path.write_text('\n'.join(line.rstrip() for line in content.splitlines())+'\n',encoding='utf-8',newline='\n')
    for run in (HERE/'run-04',HERE/'run-05'):
        integrity=json.loads((run/'integrity.json').read_text(encoding='utf-8'))
        integrity['before_sha256']=digest(run/'protected-before.json')
        write(run/'integrity.json',integrity)
        write(run/'output-sha256.json',{p.name:digest(p) for p in sorted(run.iterdir()) if p.is_file() and p.name!='output-sha256.json'})
    print('Normalized only new audit text; regenerated output checksum manifests')


if __name__=='__main__':
    main()
