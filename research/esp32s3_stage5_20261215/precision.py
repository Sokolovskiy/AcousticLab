"""Diagnostic FP64 accumulation with frozen quantization; not a model/export change."""
import numpy as np
import torch
from esp_ppq.core import TargetPlatform
from common import HERE, read, write
from prepare import restore, integer


def main(scheme):
    torch.set_num_threads(1)
    graph, executor, audit = restore(scheme)
    meta = read(HERE / f'desktop-{scheme}.json')
    dtype = np.int8 if scheme == 'w8a8' else np.int16
    for op in graph.operations.values():
        # Preserve FP64 through passive Conv->ReLU boundaries as well.
        op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
    inputs = np.fromfile(HERE / f'prepared/{scheme}/inputs.bin', dtype=dtype).reshape(4,96,64,1).transpose(0,3,1,2).copy()
    ppq = np.fromfile(HERE / f'prepared/{scheme}/expected.bin', dtype=dtype)
    sizes = [int(np.prod(r['shape'])) for r in meta['layers']]
    offsets = np.cumsum([0]+sizes)
    hashes = []
    import hashlib
    for sample, source in enumerate(inputs):
        x = torch.from_numpy(source[None].astype(np.float32)*audit[0]['tensors'][0]['scale'])
        ys = executor.forward(x, output_names=[r['output'] for r in meta['layers']])
        previous = x
        for i, (layer,y) in enumerate(zip(meta['layers'],ys)):
            op = graph.operations[layer['name']]
            operations = [op]
            if op.type == 'Conv':
                operations.append(op.outputs[0].dest_ops[0])
            local = executor.partial_graph_forward(operations, {op.inputs[0].name: previous}, [layer['output']])[0]
            record = dict(sample=sample,layer=i)
            for key, value in [('full',y),('local',local)]:
                arr = integer(value, layer['scale'], dtype)
                if arr.ndim == 4:
                    arr = arr.transpose(0,2,3,1).copy()
                record[key+'_sha256'] = hashlib.sha256(arr.tobytes()).hexdigest()
            hashes.append(record)
            arr = ppq[sample*offsets[-1]+offsets[i]:sample*offsets[-1]+offsets[i+1]]
            shape = layer['shape']
            if len(shape) == 4:
                arr = arr.reshape(shape[0],shape[2],shape[3],shape[1]).transpose(0,3,1,2).copy()
            else:
                arr = arr.reshape(shape)
            previous = torch.from_numpy(arr.astype(np.float32)*layer['scale'])
    write(HERE / f'precision-all-{scheme}.json', hashes)


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
