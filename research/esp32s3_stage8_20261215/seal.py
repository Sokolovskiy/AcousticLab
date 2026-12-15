"""Seal compact evidence and inventory critical excluded bytes, preserving raw console output."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def meta(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return dict(bytes=path.stat().st_size,sha256=h.hexdigest())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def main():
    assert json.loads((HERE/'final-device-state.json').read_text())['full_readback_match']
    assert all(x['exit_code']==0 for x in json.loads((HERE/'checks.json').read_text()))
    # Only review copies are normalized; preserve exact original bytes first.
    for path in HERE.rglob('*.txt'):
        if any(name in path.relative_to(HERE).parts for name in ['build','managed_components']): continue
        original=path.read_bytes()
        text=original.decode('utf-8-sig',errors='strict')
        normalized='\n'.join(line.rstrip() for line in text.splitlines()).rstrip()
        normalized += '\n' if normalized else ''
        if normalized.encode('utf-8')!=original:
            raw=path.with_name(path.name+'.raw')
            if not raw.exists():
                raw.write_bytes(original)
            path.write_text(normalized,encoding='utf-8',newline='\n')
    excluded=[]
    files=list((HERE/'prepared').rglob('*'))
    files += [p for p in HERE.iterdir() if p.suffix in ['.bin','.uart','.raw']]
    for name in ['acousticlab_stage8.bin','acousticlab_stage8.elf','acousticlab_stage8.map','flasher_args.json','bootloader/bootloader.bin','partition_table/partition-table.bin']:
        files.append(HERE/'build'/name)
    for path in sorted(set(files)):
        if not path.is_file(): continue
        if 'flash.bin' in path.name:
            purpose='Original flash backup or restored full readback; irreplaceable physical state evidence'
            restore='Preserve these exact bytes. Regeneration from firmware source cannot recover original full flash.'
        elif path.suffix in ['.uart','.raw']:
            purpose='Unmodified physical UART capture or original console log'
            restore='Preserve exact bytes. A new physical measurement produces a separate result, not this evidence.'
        elif path.name.startswith('dense-attempt'):
            purpose='Historical incomplete dense frontend attempt; not part of final three series'
            restore='Preserve original bytes; dense-attempt-main.c, locked tools and prepared fixture describe the candidate.'
        elif 'prepared' in path.parts:
            purpose='Deterministic synthetic PCM, coefficients or dense reference/device arrays'
            restore='Inputs/reference: prepare.py in a new stage directory with pinned environment; device arrays: decode archived boot1.uart with analyze.py.'
        else:
            purpose='Exact benchmark firmware or linker/build evidence'
            restore='Build from saved code/config/dependency lock and pinned ESP-IDF; verify saved SHA-256. Build paths/timestamps can affect binary identity.'
        excluded.append(dict(path=str(path.relative_to(ROOT)).replace('\\','/'),**meta(path),purpose=purpose,restore=restore,backup_status='Local file only; independent external backup not confirmed'))
    write(HERE/'excluded-artifacts.json',excluded)
    input_paths=[ROOT/'vendor/yamnet/features.py',ROOT/'vendor/yamnet/params.py',ROOT/'research/esp32s3_stage7_20261215/evidence-manifest.json']
    write(HERE/'historical-inputs.json',{str(p.relative_to(ROOT)).replace('\\','/'):meta(p) for p in input_paths})
    evidence={}
    for path in sorted(HERE.rglob('*')):
        if not path.is_file(): continue
        relative=path.relative_to(HERE)
        if any(part in ['build','prepared','managed_components','__pycache__'] for part in relative.parts): continue
        if path.suffix in ['.bin','.uart','.raw','.old'] or path.name in ['evidence-manifest.json']: continue
        evidence[str(relative).replace('\\','/')]=meta(path)
    write(HERE/'evidence-manifest.json',evidence)
    print(f'Sealed {len(evidence)} compact files and {len(excluded)} critical excluded artifacts')

if __name__=='__main__': main()
