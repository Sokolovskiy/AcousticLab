"""Verify immutable embedded payloads and prohibit float tensors in device graphs."""
import hashlib
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--elf-only', action='store_true')
    parser.add_argument('--graphs-only', action='store_true')
    args = parser.parse_args()
    assert not (args.elf_only and args.graphs_only)
    if not args.graphs_only:
        from elftools.elf.elffile import ELFFile
    checks = {}
    for path in sorted((ROOT / 'references').glob('*.json')):
        reference = json.loads(path.read_text())
        name = reference['name']
        run = ROOT / 'runs' / name
        build = json.loads((run / 'build-summary.json').read_text(encoding='utf-8-sig'))
        app = (run / 'acousticlab_stage3.bin').read_bytes()
        assert hashlib.sha256(app).hexdigest() == build['app_sha256']
        assert len(app) == build['app_bytes'] and build['build_exit'] == 0
        integrity = run / 'embedded-integrity.json'
        record = json.loads(integrity.read_text()) if args.graphs_only else {}
        if not args.graphs_only:
            with (run / 'acousticlab_stage3.elf').open('rb') as stream:
                elf = ELFFile(stream)
                symbols = elf.get_section_by_name('.symtab')
                for label in ['model', 'inputs']:
                    start = symbols.get_symbol_by_name(f'stage3_{label}_start')[0]
                    end = symbols.get_symbol_by_name(f'stage3_{label}_end')[0]
                    section = elf.get_section(start['st_shndx'])
                    offset = start['st_value'] - section['sh_addr']
                    length = end['st_value'] - start['st_value']
                    digest = hashlib.sha256(section.data()[offset:offset+length]).hexdigest()
                    assert digest == reference[label + '_sha256'], (name, label)
                    assert start['st_value'] % 16 == 0
                    record[label] = dict(sha256=digest, bytes=length, aligned16=True)
        if args.elf_only:
            pass
        elif name.startswith('tflm'):
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_content=(ROOT / 'prepared' / name / 'model.data').read_bytes())
            interpreter.allocate_tensors()
            types = sorted({str(t['dtype']) for t in interpreter.get_tensor_details()})
            assert not any('float' in t for t in types), (name, types)
            assert interpreter.get_input_details()[0]['dtype'].__name__ == reference['input_dtype']
            assert interpreter.get_output_details()[0]['dtype'].__name__ == reference['output_dtype']
            record['tensor_dtypes'] = types
        else:
            info = (ROOT / 'prepared' / (name.removeprefix('espdl-') + '.info')).read_text()
            assert 'FLOAT' not in info and "quant_type = 'F32'" not in info
            record['no_float_graph'] = True
        (run / 'embedded-integrity.json').write_text(json.dumps(record, indent=2) + '\n', newline='\n')
        checks[name] = record
    assert len(checks) == 5
    (ROOT / 'integrity.json').write_text(json.dumps(checks, indent=2) + '\n', newline='\n')
    print('Five variants verified for the requested evidence layer.')


if __name__ == '__main__':
    main()
