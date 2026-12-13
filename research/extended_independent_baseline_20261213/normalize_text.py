"""Normalize only this study's compact text evidence before sealing."""
from evaluate import HERE

def normalize():
    count=0
    for path in HERE.rglob('*'):
        if not path.is_file() or any(part in ('raw','diagnostics','__pycache__') for part in path.relative_to(HERE).parts):
            continue
        if path.suffix in ('.py','.json','.md','.txt','.csv','.xml','.svg') or path.name in ('.gitignore','.gitattributes'):
            data=path.read_bytes()
            updated=data.replace(b'\r\n',b'\n')
            if path.suffix=='.svg':
                updated=b'\n'.join(line.rstrip(b' \t') for line in updated.split(b'\n'))
            if updated!=data:
                path.write_bytes(updated)
                count+=1
    print(f'Normalized {count} new study text files')

if __name__=='__main__':
    normalize()
