"""Verify firmware embeds exact generated PCM16 and FP32 coefficients."""
import hashlib
import json
from pathlib import Path
import re
import struct
from elftools.elf.elffile import ELFFile
HERE=Path(__file__).resolve().parent

def main():
    source=(HERE/'prepared/fixture.h').read_text(encoding='ascii')
    verified={}
    with (HERE/'build/acousticlab_stage8.elf').open('rb') as stream:
        elf=ELFFile(stream)
        symbols=elf.get_section_by_name('.symtab')
        for name,dtype in [('hann','f'),('mel_offsets','H'),('mel_bins','H'),('mel_values','f'),('pcm_inputs','h')]:
            symbol=symbols.get_symbol_by_name(name)[0]
            section=elf.get_section(symbol['st_shndx'])
            offset=symbol['st_value']-section['sh_addr']
            actual=section.data()[offset:offset+symbol['st_size']]
            text=re.search(r' '+name+r'\[\d+\] = \{([^}]+)\}',source).group(1)
            values=[float.fromhex(v[:-1]) if dtype=='f' else int(v) for v in text.split(',')]
            expected=struct.pack('<'+str(len(values))+dtype,*values)
            assert actual==expected,name
            verified[name]=dict(bytes=len(actual),sha256=hashlib.sha256(actual).hexdigest(),elf_symbol_address=symbol['st_value'])
    (HERE/'elf-input-verification.json').write_text(json.dumps(verified,indent=2)+'\n',encoding='utf-8')
    print('Verified ELF PCM, periodic Hann and sparse mel coefficients byte-for-byte')
if __name__=='__main__': main()
