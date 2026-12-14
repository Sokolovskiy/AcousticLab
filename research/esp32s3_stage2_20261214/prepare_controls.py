"""Extract independent operator controls; preserve original weights and quantization."""
import copy
import json
from pathlib import Path
import sys
import flatbuffers
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema
from prepare import fnv, digest

HERE=Path(__file__).resolve().parent

def main():
    out=Path(sys.argv[1]); out.mkdir(exist_ok=False)
    source=HERE/'prepared-01/model.tflite'
    model=schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source.read_bytes(),0))
    graph=model.subgraphs[0]
    chosen=[]
    for code in [schema.BuiltinOperator.CONV_2D,schema.BuiltinOperator.DEPTHWISE_CONV_2D,schema.BuiltinOperator.MEAN,schema.BuiltinOperator.FULLY_CONNECTED,schema.BuiltinOperator.LOGISTIC]:
        chosen.append(next(i for i,op in enumerate(graph.operators) if model.operatorCodes[op.opcodeIndex].builtinCode==code))
    original_nodes=graph.operators
    graph.operators=[copy.deepcopy(original_nodes[i]) for i in chosen]
    independent_inputs=[]
    for index,op in enumerate(graph.operators):
        tensor=copy.deepcopy(graph.tensors[int(op.inputs[0])])
        tensor.name=f'stage2_independent_input_{index}'.encode()
        tensor.buffer=0
        independent_inputs.append(len(graph.tensors))
        graph.tensors.append(tensor)
        op.inputs[0]=independent_inputs[-1]
    graph.inputs=np.array(independent_inputs,dtype=np.int32)
    produced={int(tensor) for op in graph.operators for tensor in op.outputs}
    assert not produced.intersection(independent_inputs)
    graph.outputs=np.array([graph.operators[-1].outputs[0]]+[op.outputs[0] for op in graph.operators[:-1]],dtype=np.int32)
    graph.name=b'Stage2 independent operator controls'
    builder=flatbuffers.Builder(0); builder.Finish(model.Pack(builder),file_identifier=b'TFL3')
    (out/'model.tflite').write_bytes(bytes(builder.Output()))
    runtime=tf.lite.Interpreter(model_path=str(out/'model.tflite'),num_threads=1,experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    runtime.allocate_tensors()
    rng=np.random.default_rng(20261214)
    references=[]; payload=bytearray()
    source_ref=json.loads((HERE/'prepared-01/reference.json').read_text())
    source_runtime=tf.lite.Interpreter(model_path=str(source),num_threads=1)
    original_details={t['index']:t for t in source_runtime.get_tensor_details()}
    original_ops=source_runtime._get_ops_details()
    for sample in range(3):
        for detail,node in zip(runtime.get_input_details(),chosen):
            idx=int(original_ops[node]['inputs'][0]); shape=detail['shape']
            if sample==0:
                producer=next((n['node'] for n in source_ref['samples'][0]['nodes'] if n['tensor']==idx),None)
                value=np.load(HERE/f'prepared-01/s0-n{producer}.npy')
            elif sample==1: value=np.zeros(shape,dtype=np.int16)
            else: value=rng.integers(-16000,16001,shape,dtype=np.int16)
            runtime.set_tensor(detail['index'],value); payload.extend(value.tobytes())
        repeated=[]
        for repeat in range(2):
            runtime.invoke(); record=[]
            for op in runtime._get_ops_details():
                idx=int(op['outputs'][0]); value=runtime.get_tensor(idx)
                record.append(dict(node=int(op['index']),op=op['op_name'],tensor=idx,hash=fnv(value.tobytes()),shape=list(value.shape),dtype=str(value.dtype)))
                if repeat==0: np.save(out/f's{sample}-n{int(op["index"])}.npy',value)
            repeated.append(record)
        assert repeated[0]==repeated[1]
        references.append(dict(sample=sample,name=['desktop_intermediates','synthetic_zero','synthetic_random'][sample],nodes=repeated[0]))
    (out/'inputs.bin').write_bytes(payload)
    (out/'reference.json').write_text(json.dumps(dict(model_sha256=digest(out/'model.tflite'),inputs_sha256=digest(out/'inputs.bin'),samples=references,source_sha256=digest(source),source_nodes=chosen,working_model_changed=False,input_tensor_indices=independent_inputs,produced_tensor_indices=sorted(produced),operator_inputs_disjoint=True),indent=2))
    (out/'bench_data.h').write_text(f'''#pragma once
#define BENCH_MODEL_SHA "{digest(out/'model.tflite')}"
#define BENCH_INPUT_SHA "{digest(out/'inputs.bin')}"
#define BENCH_SAMPLES 3
#define BENCH_ITERATIONS 2
#define BENCH_INPUT_BYTES {len(payload)//3}
#define BENCH_OUTPUT_BYTES 1044
#define BENCH_ARENA_BYTES 6291456
#define BENCH_SNAPSHOT_NODE 0
''')
    print(chosen, len(payload))

if __name__=='__main__': main()
