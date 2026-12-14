"""Compare Micro outputs and node hashes with both desktop integer kernel paths."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from prepare import fnv
from analyze_runs import read_events

parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--prepared',type=Path,required=True);args=parser.parse_args()
events=read_events(args.run/'device.txt');reference=json.loads((args.prepared/'reference.json').read_text())
paths={};node_arrays={}
for name,resolver in [('reference',tf.lite.experimental.OpResolverType.BUILTIN_REF),('builtin',tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)]:
    runtime=tf.lite.Interpreter(model_path=str(args.prepared/'model.tflite'),num_threads=1,experimental_preserve_all_tensors=True,experimental_op_resolver_type=resolver)
    runtime.allocate_tensors();inputs=runtime.get_input_details();output=runtime.get_output_details()[0];blob=(args.prepared/'inputs.bin').read_bytes()
    size=sum(int(np.prod(x['shape']))*np.dtype(x['dtype']).itemsize for x in inputs)
    differences=[];agreements=[];node_differences=[]
    for sample in range(len(reference['samples'])):
        offset=sample*size
        for detail in inputs:
            length=int(np.prod(detail['shape']))*np.dtype(detail['dtype']).itemsize
            runtime.set_tensor(detail['index'],np.frombuffer(blob[offset:offset+length],dtype=detail['dtype']).reshape(detail['shape']).copy());offset+=length
        runtime.invoke();expected=runtime.get_tensor(output['index'])
        for event in [x for x in events if x['event']=='output' and x['sample']==sample]:
            actual=np.frombuffer(bytes.fromhex(event['hex']),dtype=output['dtype']).reshape(output['shape'])
            differences.extend((actual.astype(np.int64)-expected.astype(np.int64)).flatten().tolist());agreements.append(actual.argmax()==expected.argmax())
        for node in runtime._get_ops_details():
            idx=int(node['index']);tensor=runtime.get_tensor(int(node['outputs'][0]));hash_value=fnv(tensor.tobytes())
            matching=all(x['hash']==hash_value for x in events if x['event']=='node' and x['sample']==sample and x['node']==idx)
            key=(sample,idx)
            if name=='reference': node_arrays[key]=tensor.copy()
            delta=tensor.astype(np.int64)-node_arrays[key].astype(np.int64)
            if not matching or np.any(delta):
                node_differences.append(dict(sample=sample,node=idx,op=node['op_name'],micro_hash_matches_desktop=matching,desktop_max_lsb_from_reference=int(np.abs(delta).max()),desktop_different_elements_from_reference=int(np.count_nonzero(delta))))
    delta=np.array(differences)
    paths[name]=dict(max_lsb=int(np.abs(delta).max()),max_abs=float(np.abs(delta).max()*output['quantization'][0]),top1_agreement=float(np.mean(agreements)),all_outputs_bit_exact=not bool(np.any(delta)),node_differences=node_differences)
result=dict(tensorflow=tf.__version__,default_delegates=False,threads=1,model_sha256=reference['model_sha256'],inputs_sha256=reference['inputs_sha256'],desktop_paths=paths,interpretation='Measured Micro bytes versus explicit desktop reference and builtin kernels; no tolerance adjustment')
with (args.run/'desktop-path-comparison.json').open('x',encoding='utf-8') as stream: json.dump(result,stream,indent=2)
print(args.run.name,json.dumps({k:{a:b for a,b in v.items() if a!='node_differences'} for k,v in paths.items()}),flush=True)
