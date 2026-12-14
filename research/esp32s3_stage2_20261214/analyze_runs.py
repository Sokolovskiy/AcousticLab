"""Analyze measured captures, full outputs, snapshots, and the input-reuse control."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import tensorflow as tf
from collect import collect
from prepare import digest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def read_events(path):
    return [json.loads(line[6:]) for line in path.read_text(errors='replace').splitlines() if line.startswith('BENCH ')]

def analyze(run,prepared):
    reference=json.loads((prepared/'reference.json').read_text())
    result=collect(reference,(run/'device.txt').read_text(errors='replace'))
    events=read_events(run/'device.txt')
    runtime=tf.lite.Interpreter(model_path=str(prepared/'model.tflite'),num_threads=1,experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    runtime.allocate_tensors()
    inputs=runtime.get_input_details();output=runtime.get_output_details()[0]
    blob=(prepared/'inputs.bin').read_bytes();sample_bytes=sum(int(np.prod(t['shape']))*np.dtype(t['dtype']).itemsize for t in inputs)
    differences=[];agreements=[];bit_exact=[];snapshot_metrics=[];replay=[]
    for event in [x for x in events if x['event']=='output']:
        sample=event['sample'];offset=sample*sample_bytes
        for detail in inputs:
            size=int(np.prod(detail['shape']))*np.dtype(detail['dtype']).itemsize
            runtime.set_tensor(detail['index'],np.frombuffer(blob[offset:offset+size],dtype=detail['dtype']).reshape(detail['shape']).copy());offset+=size
        runtime.invoke();expected=runtime.get_tensor(output['index']).copy()
        actual=np.frombuffer(bytes.fromhex(event['hex']),dtype=output['dtype']).reshape(output['shape'])
        delta=actual.astype(np.int64)-expected.astype(np.int64)
        differences.extend(delta.flatten().tolist());agreements.append(int(actual.argmax())==int(expected.argmax()));bit_exact.append(np.array_equal(actual,expected))
        snapshots=[x for x in events if x['event']=='snapshot' and (x['sample'],x['repeat'])==(sample,event['repeat'])]
        for snapshot in snapshots:
            node=runtime._get_ops_details()[snapshot['node']];value=runtime.get_tensor(int(node['outputs'][0]))
            captured=np.frombuffer(bytes.fromhex(snapshot['hex']),dtype=value.dtype).reshape(value.shape)
            snapshot_metrics.append(dict(sample=sample,repeat=event['repeat'],node=snapshot['node'],elements=value.size,bit_exact=bool(np.array_equal(captured,value)),max_lsb=int(np.abs(captured.astype(np.int64)-value.astype(np.int64)).max())))
            if prepared.name.startswith('no-reload'):
                runtime.set_tensor(inputs[0]['index'],captured.reshape(inputs[0]['shape']).copy());runtime.invoke()
                predicted=runtime.get_tensor(output['index'])
                replay.append(dict(sample=sample,repeat=event['repeat'],desktop_replay_of_captured_actual_input_bit_exact=bool(np.array_equal(predicted,actual))))
    difference=np.array(differences,dtype=np.float64);scale=output['quantization'][0]
    result['numerical']=dict(all_outputs_bit_exact_to_correct_input_desktop=all(bit_exact),max_lsb=float(np.abs(difference).max()),max_abs=float(np.abs(difference).max()*scale),mean_abs=float(np.abs(difference).mean()*scale),rmse=float(np.sqrt(np.mean(difference**2))*scale),top1_agreement=float(np.mean(agreements)))
    result['full_tensor_snapshots']=snapshot_metrics;result['captured_input_desktop_replay']=replay
    result['input_hash_events']=[x for x in events if x['event']=='input_hash']
    result['device_log_sha256']=digest(run/'device.txt')
    result['build']=json.loads((run/'build-summary.json').read_text())
    if prepared.name.startswith('no-reload'):
        old=read_events(ROOT/'research/esp32s3_stage1_20261214/run-03/device.txt')
        prior=next(x['hex'] for x in old if x['event']=='output' and x['sample']==0)
        result['matches_stage1_door_output_by_repeat']=[dict(repeat=x['repeat'],bit_exact_to_stage1=x['hex']==prior) for x in events if x['event']=='output']
    with (run/'results.json').open('x') as stream: json.dump(result,stream,indent=2)
    print(run.name,json.dumps(result['numerical']), 'kernel sum',result['mean_kernel_sum_us'],flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--prepared',type=Path,required=True);args=parser.parse_args()
    analyze(args.run,args.prepared)
