"""Validate capture completeness and compare baseline and intermediate evidence."""
import hashlib
import json
import numpy as np
from common import BASE, HERE, read, write


def events(path, prefix):
    marker = prefix.encode('ascii')
    return [json.loads(line[len(marker):].decode('utf-8')) for line in path.read_bytes().splitlines() if line.startswith(marker)]


def baseline(scheme):
    rows = events(HERE / f'baseline-{scheme}.txt', 'BENCH ')
    old = events(BASE / f'runs/espdl-{scheme}/device-01.txt', 'BENCH ')
    ref = read(BASE / f'references/espdl-{scheme}.json')
    start = [r for r in rows if r['event'] == 'start']
    assert len(start) == 1
    assert start[0]['model_sha256'] == ref['model_sha256'] and start[0]['inputs_sha256'] == ref['inputs_sha256']
    assert len([r for r in rows if r['event'] == 'complete']) == 1
    calls = [r for r in rows if r['event'] == 'invoke']
    archived = {(r['sample'],r['repeat']): r['output'] for r in old if r['event'] == 'invoke'}
    assert len(calls) == 40 and {(r['sample'],r['repeat']) for r in calls} == set(archived)
    maximum = 0
    for row in calls:
        assert row['output'] == archived[row['sample'], row['repeat']]
        maximum = max(maximum, int(np.abs(np.array(row['output']) - ref['expected'][row['sample']]).max()))
    assert maximum == {'w8a8':0,'w8a16':1176,'w16a16':185}[scheme]
    return dict(calls=len(calls), same_as_stage4=True, max_lsb=maximum, max_score=maximum*ref['output_scale'])


def audit(scheme):
    rows = events(HERE / f'audit-{scheme}.txt', 'AUDIT ')
    assert len([r for r in rows if r['event'] == 'complete']) == 1
    meta = read(HERE / f'desktop-{scheme}.json')
    identity = [r for r in rows if r['event'] == 'identity']
    assert len(identity) == 1
    for key in ['model','inputs','expected']:
        assert identity[0][key] == meta[key+'_sha256']
    tensors = [r for r in rows if r['event'] == 'tensor']
    assert len(tensors) == 240
    assert {(r['sample'],r['isolated'],r['layer']) for r in tensors} == {(s,i,l) for s in range(4) for i in range(2) for l in range(30)}
    dtype = np.int8 if scheme == 'w8a8' else np.int16
    sizes = [int(np.prod(r['shape'])) * np.dtype(dtype).itemsize for r in meta['layers']]
    offsets = np.cumsum([0]+sizes)
    blob = (HERE / f'prepared/{scheme}/expected.bin').read_bytes()
    for row in tensors:
        begin = int(row['sample']*offsets[-1]+offsets[row['layer']])
        digest = hashlib.sha256(blob[begin:begin+sizes[row['layer']]]).hexdigest()
        assert (row['count'] == 0) == (row['sha256'] == digest)
    result = []
    for sample in range(4):
        modes = {}
        for isolated in range(2):
            selected = [r for r in tensors if r['sample'] == sample and r['isolated'] == isolated]
            mismatch = [r for r in selected if r['count']]
            modes[str(isolated)] = dict(first=None if not mismatch else dict(mismatch[0], operator=meta['layers'][mismatch[0]['layer']]['name']),
                mismatching_layers=[r['layer'] for r in mismatch], final_max_lsb=selected[-1]['max_lsb'])
        result.append(dict(sample=sample, modes=modes))
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['baseline','audit'])
    parser.add_argument('scheme', choices=['w8a8','w8a16','w16a16'])
    args = parser.parse_args()
    result = globals()[args.mode](args.scheme)
    write(HERE / f'{args.mode}-summary-{args.scheme}.json', result)
    print(json.dumps(result, indent=2))
