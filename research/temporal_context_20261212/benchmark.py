"""Sequential warm desktop benchmark with directly measured end-to-end latency."""
import time
import platform
import numpy as np
import soundfile as sf
from study import ROOT, HERE, read, write, sha, frontend


def main():
    import tensorflow as tf
    from src.dsp import resample
    from src.models.yamnet import quantize, dequantize
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    out=HERE/'run-01'; plan=read(out/'plan.json')
    record=next(r for r in plan['records'] if r['dataset']=='AudioSetStrong')
    assert sha(record['path'])==record['sha256']
    wave,rate=sf.read(record['path'],dtype='float32',always_2d=True)
    rows=[]
    for name,model in plan['models'].items():
        assert sha(model['path'])==model['sha256']
        if name=='Original_FP32':
            fp=YamnetFP32Adapter(ROOT/'models')
            def invoke(patch):
                return fp.forward(patch[None]).numpy()[0]
        else:
            obj=tf.lite.Interpreter(model_path=model['path'],num_threads=2,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            obj.allocate_tensors();inp=obj.get_input_details()[0];output=obj.get_output_details()[0]
            def invoke(patch):
                values=patch[None]
                if np.issubdtype(inp['dtype'],np.integer):values=quantize(values,inp)
                obj.set_tensor(inp['index'],values);obj.invoke()
                values=obj.get_tensor(output['index'])[0]
                return dequantize(values,output) if np.issubdtype(output['dtype'],np.integer) else values
        for config in plan['configs']:
            # Short-padding policies also receive a real 0.25-second crop, without inferred labels.
            length=.25 if config['name'] in ('reflect_short','repeat_short') else config['window']
            segment=wave[:round(length*rate)]
            for repeat in range(33):
                begin=time.perf_counter()
                mel,padding=frontend(resample(segment,rate,16000),config['padding'])
                pre_end=time.perf_counter()
                scores=np.stack([invoke(patch) for patch in mel])
                infer_end=time.perf_counter()
                result=scores.mean(0) if config['aggregation']=='mean' else scores.max(0) if config['aggregation']=='max' else scores[-1]
                end=time.perf_counter()
                assert result.shape==(521,) and np.isfinite(result).all()
                if repeat>=3:
                    rows.append(dict(model=name,config=config['name'],repeat=repeat-3,source=record['source_id'],source_rate=rate,
                        input_seconds=length,patches=len(mel),padding_seconds=padding,
                        preprocessing_ms=(pre_end-begin)*1000,inference_ms=(infer_end-pre_end)*1000,
                        end_to_end_ms=(end-begin)*1000))
        print('Benchmark complete:',name,flush=True)
    write(out/'benchmark.json',dict(platform=platform.platform(),processor=platform.processor(),tensorflow=tf.__version__,
        protocol='3 warm-up plus 30 timed windows per configuration, sequential models, source resampling included, decoding and init excluded',rows=rows))


if __name__=='__main__':main()
