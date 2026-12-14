"""Compare unchanged registered formats on the same six neutral sound patches."""
import importlib.util
import json
from pathlib import Path
import shutil
import hashlib
import time
import sys
import numpy as np
import tensorflow as tf
from prepare import fnv, digest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('stage1prepare',ROOT/'research/esp32s3_stage1_20261214/prepare.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def main():
    out=Path(sys.argv[1]); out.mkdir(exist_ok=False)
    manifest=json.loads((ROOT/'research/esp32s3_stage1_20261214/prepared-05/manifest.json').read_text())
    patches=[]
    for sample in manifest['samples']:
        path=ROOT/sample['path']
        assert digest(path)==sample['source']['sha256']
        wave,rate=prior.prior.sf.read(path,dtype='float32')
        wave=prior.prior.resample(wave,rate,48000)[:46800]
        patches.append(prior.prior.patches(wave,48000)[0][0][None])
    registry=json.loads((ROOT/'models/registry.json').read_text())
    rows=[]; baseline=None
    for name in ['extended_fp32','extended_fp16','extended_int8','extended_int16x8','extended_qat_int8']:
        entry=next(x for x in registry['models'] if x['model_id']==name)
        model=ROOT/entry['model_path']; assert digest(model)==entry['sha256']
        runtime=tf.lite.Interpreter(model_path=str(model),num_threads=1,experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        runtime.allocate_tensors()
        inp=runtime.get_input_details()[0]; output=runtime.get_output_details()[0]
        assert output['shape'].tolist()==[1,522]
        nodes=runtime._get_ops_details()
        results=[]; inputs=[]; references=[]; times=[]
        for sample,patch in enumerate(patches):
            value=prior.prior.quantize(patch,inp) if np.issubdtype(inp['dtype'],np.integer) else patch.astype(inp['dtype'])
            inputs.append(value)
            hashes=[]
            for repeat in range(2):
                runtime.set_tensor(inp['index'],value)
                begin=time.perf_counter_ns(); runtime.invoke(); times.append((time.perf_counter_ns()-begin)/1000)
                actual=runtime.get_tensor(output['index'])
                record=[]
                for node in nodes:
                    tensor=runtime.get_tensor(int(node['outputs'][0]))
                    record.append(dict(node=int(node['index']),op=node['op_name'],tensor=int(node['outputs'][0]),shape=list(tensor.shape),dtype=str(tensor.dtype),hash=fnv(tensor.tobytes())))
                hashes.append(record)
            assert hashes[0]==hashes[1]
            references.append(dict(sample=sample,name=manifest['samples'][sample]['category'],nodes=hashes[0]))
            if np.issubdtype(actual.dtype,np.integer):
                actual=(actual.astype(np.float64)-output['quantization'][1])*output['quantization'][0]
            results.append(actual)
        results=np.array(results)
        if baseline is None: baseline=results.copy()
        row=dict(format=name,source=entry['model_path'],sha256=entry['sha256'],model_bytes=model.stat().st_size,input_dtype=str(np.dtype(inp['dtype'])),output_dtype=str(np.dtype(output['dtype'])),desktop_mean_invoke_us=float(np.mean(times)),desktop_top1_to_fp32=float(np.mean(results.argmax(-1)==baseline.argmax(-1))),desktop_max_abs_to_fp32=float(np.abs(results-baseline).max()),desktop_mean_abs_to_fp32=float(np.abs(results-baseline).mean()),operators={k:sum(x['op_name']==k for x in nodes) for k in sorted(set(x['op_name'] for x in nodes))})
        rows.append(row)
        np.save(out/f'{name}-outputs.npy',results)
        if name in ['extended_int8','extended_qat_int8']:
            payload=out/name; payload.mkdir()
            shutil.copyfile(model,payload/'model.tflite'); np.array(inputs).tofile(payload/'inputs.bin')
            header=f'''#pragma once
#define BENCH_MODEL_SHA "{digest(payload/'model.tflite')}"
#define BENCH_INPUT_SHA "{digest(payload/'inputs.bin')}"
#define BENCH_SAMPLES 6
#define BENCH_ITERATIONS 2
#define BENCH_INPUT_BYTES {inputs[0].nbytes}
#define BENCH_OUTPUT_BYTES {runtime.get_tensor(output['index']).nbytes}
#define BENCH_ARENA_BYTES 6291456
#define BENCH_SNAPSHOT_NODE -1
'''
            (payload/'bench_data.h').write_text(header)
            (payload/'reference.json').write_text(json.dumps(dict(model_sha256=digest(model),inputs_sha256=digest(payload/'inputs.bin'),samples=references),indent=2))
        print(name,row['desktop_max_abs_to_fp32'],flush=True)
    (out/'comparison.json').write_text(json.dumps(dict(hardware_measured=False,final_holdout_used=False,attribution=manifest['attribution'],tensorflow=tf.__version__,numpy=np.__version__,formats=rows),indent=2))

if __name__=='__main__': main()
