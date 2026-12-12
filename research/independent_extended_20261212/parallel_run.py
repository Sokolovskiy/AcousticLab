"""Resume the frozen protocol, parallelizing independent model invocations only."""
import os
import time
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from study import ROOT,OUT,read,write,sha256,pcmhash,open_eval,snapshot

def main():
    import tensorflow as tf
    from src.models.yamnet import patches,quantize,dequantize
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    from src.dsp import resample
    plan=read(OUT/'plan.json')
    assert sha256(ROOT/'research/independent_extended_20261212/study.py')==plan['script_sha256']
    for r in plan['models'].values():assert sha256(r['path'])==r['sha256']
    assert snapshot()==read(OUT/'integrity-before.json')
    fp=YamnetFP32Adapter(ROOT/'models'); objects={}
    for n,r in plan['models'].items():
        if n=='Original_FP32':continue
        obj=tf.lite.Interpreter(model_path=r['path'],num_threads=2,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        obj.allocate_tensors(); objects[n]=(obj,obj.get_input_details()[0],obj.get_output_details()[0])
        assert list(objects[n][1]['shape'])==[1,96,64]
        assert list(objects[n][2]['shape'])==[1,522 if n.startswith('extended') else 521]
    def forward(n,mel):
        if n=='Original_FP32':return n,fp.forward(mel).numpy(),None
        obj,inp,out=objects[n]; values=[]; native=[]
        for patch in mel:
            value=patch[None]
            if np.issubdtype(inp['dtype'],np.integer):value=quantize(value,inp)
            obj.set_tensor(inp['index'],value);obj.invoke();y=obj.get_tensor(out['index'])[0]
            if np.issubdtype(out['dtype'],np.integer):native.append(y.copy());y=dequantize(y,out)
            values.append(y)
        return n,np.asarray(values),np.asarray(native) if native else None
    # Concurrency changes execution scheduling only. There is one interpreter per model.
    validation=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in [0,1]:
            z=np.load(OUT/'windows'/f'{i:04d}.npz');mel=z['mel']
            for n,v,raw in [f.result() for f in [pool.submit(forward,n,mel) for n in plan['models']]]:
                np.testing.assert_array_equal(v,z[n])
                if raw is not None:np.testing.assert_array_equal(raw,z['native_'+n])
            validation.append(i)
    write(OUT/'execution-amendment.json',dict(reason='Parallel independent model invocations for CPU throughput; same inputs, models, thresholds and preprocessing',
        workers=5,threads_per_interpreter=2,serial_parallel_bitwise_identical_sources=validation,
        script_sha256=sha256(__file__),plan_sha256=sha256(OUT/'plan.json')))
    archive,stream=open_eval();started=time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,r in enumerate(plan['records']):
            dest=OUT/'windows'/f'{i:04d}.npz'
            if dest.exists():
                with np.load(dest) as z:
                    assert z['plan_sha256'].item()==sha256(OUT/'plan.json')
                continue
            raw=archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav") if r['dataset']=='FSD50K' else __import__('pathlib').Path(r['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            x,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
            assert pcmhash(x,sr)==r['decoded_pcm_sha256']
            x=resample(x,sr,48000);starts=np.arange(0,max(0,len(x)-46800)+1,24000,dtype=np.int64)
            mel=np.stack([patches(x[s:s+46800],48000)[0][0] for s in starts])
            assert mel.shape==(len(starts),96,64)
            scores={};native={}
            for n,v,rawscores in [f.result() for f in [pool.submit(forward,n,mel) for n in plan['models']]]:
                scores[n]=v
                if rawscores is not None:native['native_'+n]=rawscores
            with dest.open('xb') as f:
                np.savez_compressed(f,**scores,**native,starts=starts/48000,mel=mel,
                    mel_sha256=np.array(hashlib.sha256(mel.tobytes()).hexdigest()),plan_sha256=np.array(sha256(OUT/'plan.json')))
            print(f"{i+1}/{len(plan['records'])}: {r['dataset']}/{r['group']} windows={len(starts)} elapsed={(time.monotonic()-started)/60:.1f}min",flush=True)
    archive.close();stream.close()
    assert snapshot()==read(OUT/'integrity-before.json')
    write(OUT/'inference-complete.json',dict(protected_files_unchanged=True,files=len(snapshot()),tensorflow=tf.__version__,sources=len(plan['records']),elapsed_seconds=time.monotonic()-started,parallel=True))

if __name__=='__main__':main()
