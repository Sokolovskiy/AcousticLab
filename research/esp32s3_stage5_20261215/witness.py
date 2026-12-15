"""Compute scalar integer witnesses at the first divergent convolution output."""
import ast
import numpy as np
import torch
from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model
from esp_ppq.parser.espdl.helper import tensor_dtype_to_np_dtype
from common import BASE, HERE, read, write
from prepare import restore
from analyze import events


def main(scheme):
    torch.set_num_threads(1)
    graph, executor, audit = restore(scheme)
    meta = read(HERE / f'desktop-{scheme}.json')
    dtype = np.int8 if scheme == 'w8a8' else np.int16
    ppq = np.fromfile(HERE / f'prepared/{scheme}/expected.bin', dtype=dtype)
    sizes = [int(np.prod(r['shape'])) for r in meta['layers']]
    offsets = np.cumsum([0]+sizes)
    source = np.fromfile(HERE / f'prepared/{scheme}/inputs.bin', dtype=dtype).reshape(4,96,64,1)
    binary = Model.GetRootAs((BASE / f'prepared/espdl-{scheme}/model.data').read_bytes()[16:],0).Graph()
    initializers = {binary.Initializer(i).Name().decode(): binary.Initializer(i) for i in range(binary.InitializerLength())}
    rows = events(HERE / f'audit-{scheme}.txt','AUDIT ')
    results = []
    for sample in range(4):
        divergent = [r for r in rows if r['event']=='tensor' and r['sample']==sample and r['isolated']==0 and r['count']]
        if not divergent:
            continue
        row = divergent[0]
        layer = row['layer']
        op = graph.operations[meta['layers'][layer]['name']]
        assert op.type == 'Conv'
        info = next(r for r in audit if r['name']==op.name)
        configs = info['tensors']
        weight = executor.quantize_function(op.inputs[1].value,op.input_quant_config[1]).numpy().astype(np.float64)/configs[1]['scale']
        weight = weight.astype(np.int64)
        bias_tensor = initializers[op.inputs[2].name]
        bias = np.concatenate([np.frombuffer(bias_tensor.RawData(i).BytesAsNumpy().tobytes(),dtype=tensor_dtype_to_np_dtype(bias_tensor.DataType())) for i in range(bias_tensor.RawDataLength())])[:weight.shape[0]]
        assert configs[2]['scale'] == configs[0]['scale'] * configs[1]['scale']
        if layer:
            previous = meta['layers'][layer-1]['shape']
            x = ppq[sample*offsets[-1]+offsets[layer-1]:sample*offsets[-1]+offsets[layer]].reshape(previous[2],previous[3],previous[1])
        else:
            x = source[sample]
        attrs = ast.literal_eval(info['attributes'])
        raw = executor.partial_graph_forward([op], {op.inputs[0].name: torch.from_numpy(x.transpose(2,0,1).copy()[None].astype(np.float32)*configs[0]['scale'])}, [op.outputs[0].name])[0]
        outshape = meta['layers'][layer]['shape']
        shift = int(round(np.log2(configs[-1]['scale']/configs[2]['scale'])))
        for index, desktop, device in row['examples']:
            h,w,c = np.unravel_index(index,(outshape[2],outshape[3],outshape[1]))
            groups = attrs['group']
            in_per_group = weight.shape[1]
            base_channel = (c // (weight.shape[0]//groups)) * in_per_group
            terms = []
            for kh in range(weight.shape[2]):
                for kw in range(weight.shape[3]):
                    ih = h*attrs['strides'][0]-attrs['pads'][0]+kh
                    iw = w*attrs['strides'][1]-attrs['pads'][1]+kw
                    for ic in range(in_per_group):
                        a = int(x[ih,iw,base_channel+ic]) if 0 <= ih < x.shape[0] and 0 <= iw < x.shape[1] else 0
                        b = int(weight[c,ic,kh,kw])
                        terms.append([a,b])
            acc = sum(a*b for a,b in terms)+int(bias[c])
            exact = (acc + (1 << (shift-1))) >> shift
            exact = max(0,min(np.iinfo(dtype).max,exact))
            results.append(dict(sample=sample,layer=layer,operator=op.name,index=index,coordinates=[int(h),int(w),int(c)],
                terms=terms,bias=int(bias[c]),accumulator=acc,shift=shift,remainder=acc % (1<<shift),half=1<<(shift-1),
                desktop=desktop,device=device,integer_half_up=exact,device_matches_integer=device==exact,
                scales=[configs[0]['scale'],configs[1]['scale'],configs[2]['scale'],configs[-1]['scale']]))
            results[-1]['fp32_accumulator'] = float(raw[0,c,h,w] / configs[2]['scale'])
    write(HERE / f'witness-verified-{scheme}.json',results)
    print([(r['sample'],r['layer'],r['desktop'],r['device'],r['integer_half_up'],r['remainder']-r['half']) for r in results])


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
