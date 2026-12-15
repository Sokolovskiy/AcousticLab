"""Use the IDF environment to compare linker symbols with frozen payload hashes."""
import hashlib
from elftools.elf.elffile import ELFFile
from common import HERE, read, write

for scheme in ['w8a8', 'w8a16', 'w16a16']:
    name = f'espdl-{scheme}'
    reference = read(HERE / 'references' / f'{name}.json')
    run = HERE / 'runs' / name
    result = {}
    with (run / 'acousticlab_stage4.elf').open('rb') as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name('.symtab')
        for label, expected_hash in [('model', reference['model_sha256']), ('inputs', reference['inputs_sha256'])]:
            start = symbols.get_symbol_by_name(f'stage4_{label}_start')[0]
            end = symbols.get_symbol_by_name(f'stage4_{label}_end')[0]
            section = elf.get_section(start['st_shndx'])
            offset = start['st_value'] - section['sh_addr']
            length = end['st_value'] - start['st_value']
            payload = section.data()[offset:offset + length]
            assert start['st_value'] % 16 == 0
            actual = hashlib.sha256(payload).hexdigest()
            assert actual == expected_hash
            result[label] = dict(bytes=length, sha256=actual, alignment=16)
    write(run / 'embedded-integrity.json', result)
