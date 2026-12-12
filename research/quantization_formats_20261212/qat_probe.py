"""Probe QAT graph, gradients and full-integer export without fitting a model."""
import os
import sys
import json
import traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'deps'))
sys.path.insert(0,str(HERE/'deps-qat075'))
sys.path.insert(0,str(ROOT))
os.environ['TF_USE_LEGACY_KERAS']='0'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['TF_NUM_INTRAOP_THREADS']='2'
os.environ['TF_NUM_INTEROP_THREADS']='2'


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',required=True)
    args=parser.parse_args()
    out=HERE/args.run_name
    out.mkdir(exist_ok=False)
    result=dict(training_performed=False,optimizer_steps=0,accuracy_evaluated=False)
    try:
        import numpy as np
        import tensorflow as tf
        import tensorflow_model_optimization as tfmot
        keras=tf.keras
        import soundfile as sf
        from vendor.yamnet import yamnet,params,features
        from src.dsp import resample
        from src.models.manager import sha256
        from src.models.yamnet import quantize,dequantize
        result.update(tensorflow=tf.__version__,tfmot=tfmot.__version__,keras_module=tf.keras.__name__)
        p=params.Params()
        ref=yamnet.yamnet_frames_model(p)
        ref.load_weights(str(ROOT/'models/yamnet-reference.h5'))
        # Use one Keras implementation throughout the isolated QAT head.
        yamnet.layers=keras.layers
        yamnet.Model=keras.Model
        inp=keras.Input(batch_size=1,shape=(96,64))
        scores,_=yamnet.yamnet(inp,p)
        head=keras.Model(inp,scores)
        head.set_weights(ref.get_weights())
        qat=tfmot.quantization.keras.quantize_model(head)
        result['wrapping']='passed'
        manifest=json.loads((ROOT/'models/validation/calibration-fold2/subset-manifest.json').read_text())
        record=manifest['recordings'][0]
        assert sha256(record['path'])==record['sha256']
        pcm,rate=sf.read(record['path'],dtype='float32',always_2d=True)
        wave=resample(pcm,rate,16000)
        _,mel=features.waveform_to_log_mel_spectrogram_patches(features.pad_waveform(wave,p),p)
        x=mel[:1]
        target=np.zeros((1,521),np.float32)
        target[0,69]=1
        before=[w.numpy().copy() for w in qat.trainable_weights]
        with tf.GradientTape() as tape:
            y=qat(x,training=True)
            loss=tf.reduce_mean(keras.losses.binary_crossentropy(target,y))
        gradients=tape.gradient(loss,qat.trainable_weights)
        result['gradients']=dict(trainable_tensors=len(gradients),non_none=sum(g is not None for g in gradients),
            all_finite=all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients if g is not None),loss=float(loss))
        result['trainable_weights_unchanged']=all(np.array_equal(a,w.numpy()) for a,w in zip(before,qat.trainable_weights))
        result['range_initialization']='One training=True forward pass on one calibration patch; fake-quant/BN nontrainable state can update; no optimizer step.'
        converter=tf.lite.TFLiteConverter.from_keras_model(qat)
        converter.optimizations=[tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type=tf.int8
        converter.inference_output_type=tf.int8
        converter.representative_dataset=lambda: iter([[patch[None].numpy()] for patch in mel])
        path=out/'QAT-smoke-untrained.tflite'
        path.write_bytes(converter.convert())
        obj=tf.lite.Interpreter(model_path=str(path),num_threads=2,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        obj.allocate_tensors()
        inp_d,out_d=obj.get_input_details()[0],obj.get_output_details()[0]
        obj.set_tensor(inp_d['index'],quantize(x.numpy(),inp_d));obj.invoke()
        y=dequantize(obj.get_tensor(out_d['index']),out_d)
        result['export']=dict(passed=True,bytes=path.stat().st_size,sha256=sha256(path),
            input_dtype=str(inp_d['dtype']),output_dtype=str(out_d['dtype']),
            output_finite=bool(np.isfinite(y).all()),
            no_float_tensors=all(t['dtype'] not in (np.float16,np.float32,np.float64) for t in obj.get_tensor_details()),
            ops=sorted(set(op['op_name'] for op in obj._get_ops_details())))
    except Exception:
        result['error']=traceback.format_exc()
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
