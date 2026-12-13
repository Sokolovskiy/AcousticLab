"""Freeze compact-file checksums after all checks; leave audio outside ordinary Git."""
import subprocess

from build import HERE,ROOT,read,sha,write,retain
from verify import verify


def main():
    if not (HERE/'SHA256.json').exists():
        result=verify()
        retain(HERE/'verification.json',result)
    prefix=HERE.relative_to(ROOT).as_posix()
    names=set()
    for arguments in (['--cached'],['--others','--exclude-standard']):
        names.update(name for name in subprocess.check_output(['git','ls-files',*arguments,'-z','--',prefix],cwd=ROOT).decode().split('\0') if name)
    excluded={'.wav','.flac','.mp3','.zip','.gz','.npz','.npy'}
    assert all((ROOT/name).suffix not in excluded for name in names)
    assert not any(name.endswith('/tracks.csv') for name in names)
    checksums={(ROOT/name).relative_to(HERE).as_posix():sha(ROOT/name) for name in sorted(names)
               if (ROOT/name).name!='SHA256.json'}
    import json
    with (HERE/'SHA256.json').open('w',encoding='utf-8',newline='\n') as stream:
        json.dump(checksums,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(verify())
    print('Compact checksums',len(checksums))


if __name__=='__main__':
    main()
