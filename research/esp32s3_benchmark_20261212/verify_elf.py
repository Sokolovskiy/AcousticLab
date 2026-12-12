"""Verify model/input bytes in the linked ELF; run with ESP-IDF Python."""
import argparse
import hashlib
import json
from elftools.elf.elffile import ELFFile

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--elf', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    with open(args.manifest, encoding='utf-8') as f:
        spec = json.load(f)['models'][args.model]
    checks = {}
    with open(args.elf, 'rb') as f:
        elf = ELFFile(f)
        table = elf.get_section_by_name('.symtab')
        for key,stem,expected in [('model', 'model_tflite', spec['sha256']),
                                  ('inputs', 'inputs_bin', spec['inputs_sha256'])]:
            begin = table.get_symbol_by_name('_binary_'+stem+'_start')[0]
            end = table.get_symbol_by_name('_binary_'+stem+'_end')[0]
            section = elf.get_section(begin['st_shndx'])
            offset = begin['st_value']-section['sh_addr']
            length = end['st_value']-begin['st_value']
            value = section.data()[offset:offset+length]
            actual = hashlib.sha256(value).hexdigest()
            assert actual == expected, f'{key} embedded hash mismatch'
            checks[key] = dict(bytes=length, sha256=actual, matches_prepared=True,
                               address=hex(begin['st_value']), aligned16=begin['st_value']%16==0)
            assert checks[key]['aligned16']
    with open(args.out, 'x', encoding='utf-8') as f:
        json.dump(checks, f, indent=2)

if __name__ == '__main__':
    main()
