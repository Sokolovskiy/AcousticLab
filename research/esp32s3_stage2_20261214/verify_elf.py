"""Verify exact ELF payload bytes against a frozen Stage 2 reference."""
import argparse
import hashlib
import json
from elftools.elf.elffile import ELFFile
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--elf',type=Path,required=True)
parser.add_argument('--reference',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
reference=json.loads(args.reference.read_text(encoding='utf-8-sig'))
checks={}
with args.elf.open('rb') as stream:
    elf=ELFFile(stream); table=elf.get_section_by_name('.symtab')
    for name,stem in [('model','model_tflite'),('inputs','inputs_bin')]:
        begin=table.get_symbol_by_name('_binary_'+stem+'_start')[0]
        end=table.get_symbol_by_name('_binary_'+stem+'_end')[0]
        section=elf.get_section(begin['st_shndx'])
        offset=begin['st_value']-section['sh_addr']; length=end['st_value']-begin['st_value']
        actual=hashlib.sha256(section.data()[offset:offset+length]).hexdigest()
        assert actual==reference[name+'_sha256']
        assert begin['st_value']%16==0
        checks[name]=dict(sha256=actual,bytes=length,address=hex(begin['st_value']),aligned16=True)
with args.out.open('x',encoding='utf-8') as stream: json.dump(checks,stream,indent=2)
