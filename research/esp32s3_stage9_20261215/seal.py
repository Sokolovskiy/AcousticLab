"""Seal exact local evidence and critical excluded artifacts, or verify hashes."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKIP = {'evidence-manifest.json', 'excluded-artifacts.json'}


def meta(path):
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(verify=False):
    if verify:
        evidence = json.loads((HERE/'evidence-manifest.json').read_text())
        excluded = json.loads((HERE/'excluded-artifacts.json').read_text())
        for name, expected in evidence.items():
            assert meta(HERE/name) == expected, name
        for record in excluded:
            assert meta(ROOT/record['path']) == {key:record[key] for key in ['bytes', 'sha256']}, record['path']
        print(json.dumps(dict(verified_files=len(evidence)+len(excluded), all_sizes_and_sha256_match=True)))
        return
    evidence, excluded = {}, []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.name in SKIP:
            continue
        relative = path.relative_to(HERE)
        if 'build' in relative.parts:
            if str(relative).replace('\\', '/') not in {
                'build/acousticlab_stage9.bin', 'build/acousticlab_stage9.elf',
                'build/acousticlab_stage9.map', 'build/bootloader/bootloader.bin',
                'build/partition_table/partition-table.bin', 'build/flasher_args.json',
                'build/project_description.json', 'build/compile_commands.json',
                'build/config/sdkconfig.json'}:
                continue
        is_excluded = path.suffix in {'.bin', '.elf', '.map', '.uart', '.s32le', '.wav', '.raw'} or 'build' in relative.parts
        if is_excluded:
            if path.suffix in {'.uart', '.s32le', '.wav'}:
                purpose = 'Original physical audio/transport evidence or unamplified WAV export'
                restore = 'Keep exact local bytes; a new recording cannot reproduce this evidence. WAV can be rederived from exact original slots and saved conversion code.'
            elif path.name.endswith('flash.bin'):
                purpose = 'Complete pre/post Stage 9 physical Flash state, required for recovery'
                restore = 'Preserve exact bytes; source rebuild cannot recover the full historical Flash. Recovery instructions in README.uk.md.'
            elif path.suffix == '.raw':
                purpose = 'Exact original generated text before line ending/trailing whitespace normalization for Git'
                restore = 'Keep exact bytes; normalized readable counterpart retained in Git. Physical logs cannot be regenerated identically.'
            else:
                purpose = 'Pinned firmware build evidence'
                restore = 'Rebuild from saved source/config with pinned ESP-IDF and dependency locks; timestamps/paths may affect exact binary identity.'
            excluded.append(dict(path=path.relative_to(ROOT).as_posix(), **meta(path),
                                 purpose=purpose, restore=restore,
                                 backup_status='Local only; independent external backup not confirmed'))
        else:
            evidence[relative.as_posix()] = meta(path)
    for filename, data in [('excluded-artifacts.json', excluded), ('evidence-manifest.json', evidence)]:
        with (HERE/filename).open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(data, indent=2)+'\n')
    print(json.dumps(dict(evidence=len(evidence), excluded=len(excluded))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
