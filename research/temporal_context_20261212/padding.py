"""Controlled short recordings with positive labels supported over the whole crop."""
import sys
import time
import numpy as np
import soundfile as sf
from study import ROOT, HERE, read, write, sha, frontend


def prepare():
    out=HERE/'run-01';plan=read(out/'plan.json')
    records=[r for r in plan['records'] if r['dataset']=='AudioSetStrong'][:10]
    write(out/'padding-plan.json',dict(parent_plan_sha256=sha(out/'plan.json'),script_sha256=sha(__file__),
        reason='No naturally short recordings in the frozen main subset; predefined diagnostic crops, no parameter selection',
        crop_seconds=[.25,.495,.75],policies=['zero','reflect','repeat'],records=records,
        positive_truth='Only annotated events covering the entire [0,crop_length) interval; no negative labels or window inheritance',
        interpretation='Derived recordings, not independent sources; padding quality claims limited to positive Top-k'))


def run():
    import tensorflow as tf
    from src.dsp import resample
    from src.models.yamnet import quantize,dequantize
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    out=HERE/'run-01';plan=read(out/'plan.json');protocol=read(out/'padding-plan.json')
    assert protocol['script_sha256']==sha(__file__) and protocol['parent_plan_sha256']==sha(out/'plan.json')
    rows=[];arrays={}
    waves=[]
    for record in protocol['records']:
        assert sha(record['path'])==record['sha256']
        wave,rate=sf.read(record['path'],dtype='float32',always_2d=True)
        waves.append(resample(wave,rate,16000))
    for name,model in plan['models'].items():
        assert sha(model['path'])==model['sha256']
        if name=='Original_FP32':
            fp=YamnetFP32Adapter(ROOT/'models')
            def invoke(patch):return fp.forward(patch[None]).numpy()[0]
        else:
            obj=tf.lite.Interpreter(model_path=model['path'],num_threads=2,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            obj.allocate_tensors();inp=obj.get_input_details()[0];output=obj.get_output_details()[0]
            def invoke(patch):
                values=patch[None]
                if np.issubdtype(inp['dtype'],np.integer):values=quantize(values,inp)
                obj.set_tensor(inp['index'],values);obj.invoke();values=obj.get_tensor(output['index'])[0]
                return dequantize(values,output) if np.issubdtype(output['dtype'],np.integer) else values
        for i,(record,wave) in enumerate(zip(protocol['records'],waves)):
            for length in protocol['crop_seconds']:
                expected=sorted({e['index'] for e in record['events'] if e['start']<=0 and e['end']>=length})
                base=None
                for policy in protocol['policies']:
                    mel,pad=frontend(wave[:round(length*16000)],policy)
                    score=invoke(mel[0]);order=np.argsort(-score,kind='stable')
                    if base is None:base=score
                    key=f'{name}__{i}__{length}__{policy}';arrays[key]=score
                    rows.append(dict(model=name,source=record['source_id'],crop_seconds=length,policy=policy,padding_seconds=pad,
                        expected=expected,top1=int(order[0]),top5=order[:5].tolist(),
                        hits={str(k):bool(set(order[:k])&set(expected)) for k in (1,3,5)} if expected else None,
                        mae_vs_zero=float(np.abs(score-base).mean()),max_vs_zero=float(np.abs(score-base).max()),
                        top1_agreement_zero=bool(order[0]==base.argmax())))
    write(out/'padding-results.json',dict(rows=rows,actual_inference_calls=len(rows)))
    np.savez_compressed(out/'padding-scores.npz',**arrays)
    print('Padding diagnostic complete',len(rows),'inference calls',flush=True)


if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
