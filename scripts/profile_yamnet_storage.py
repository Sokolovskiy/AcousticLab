"""Measure comparable mel-input FlatBuffers; no MCU latency or arena is inferred."""
import os,sys,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import soundfile as sf
from src.audio import AudioBlock,WindowBuffer
from src.dsp import resample
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.manager import sha256

OUT=ROOT/'reports/yamnet-int8-fp32-live'


def flatbuffer_stats(path):
    from tensorflow.lite.python import schema_py_generated as schema
    model=schema.Model.GetRootAsModel(Path(path).read_bytes(),0)
    graph=model.Subgraphs(0)
    sizes={schema.TensorType.FLOAT32:4,schema.TensorType.FLOAT16:2,
           schema.TensorType.INT8:1,schema.TensorType.UINT8:1,
           schema.TensorType.INT32:4,schema.TensorType.INT64:8,schema.TensorType.BOOL:1}
    constants=set();largest=0;largest_name=''
    for i in range(graph.TensorsLength()):
        t=graph.Tensors(i)
        if model.Buffers(t.Buffer()).DataLength():constants.add(t.Buffer())
        else:
            size=math.prod(t.ShapeAsNumpy())*sizes.get(t.Type(),0)
            if size>largest:largest=int(size);largest_name=t.Name().decode()
    return dict(bytes=Path(path).stat().st_size,sha256=sha256(path),
                constant_buffer_bytes=sum(model.Buffers(b).DataLength() for b in constants),
                largest_single_nonconstant_tensor_bytes=largest,largest_tensor=largest_name,
                note='Largest tensor is not the peak arena, scratch memory, or total RAM. No TFLM memory planning performed.')


def main():
    OUT.mkdir(exist_ok=True)
    adapter=YamnetFP32Adapter(ROOT/'models')
    import tensorflow as tf
    converter=tf.lite.TFLiteConverter.from_keras_model(adapter.model)
    converter.optimizations=[]
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.inference_input_type=tf.float32
    converter.inference_output_type=tf.float32
    raw=converter.convert()
    path=OUT/'yamnet-fp32-mel.tflite'
    path.write_bytes(raw)
    interpreter=tf.lite.Interpreter(model_path=str(path),num_threads=2,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    input_detail=interpreter.get_input_details()[0];output_detail=interpreter.get_output_details()[0]
    assert input_detail['dtype']==np.float32 and output_detail['dtype']==np.float32
    assert list(input_detail['shape'])==[1,96,64] and list(output_detail['shape'])==[1,521]
    data=json.loads((ROOT/'reports/live-thresholds/dataset.json').read_text())['validation'][:5]
    errors=[]
    for r in data:
        x,sr=sf.read(r['path'],dtype='float32',always_2d=True)
        w=WindowBuffer(.975,.5).push(AudioBlock(resample(x,sr,48000),48000,0))[0][0]
        features,_=adapter.preprocess(w.samples,w.rate)
        expected=adapter.infer(features)
        interpreter.set_tensor(input_detail['index'],features.numpy())
        interpreter.invoke()
        actual=interpreter.get_tensor(output_detail['index'])[0]
        np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=2e-5)
        errors.append(float(np.max(np.abs(actual-expected))))
    results=dict(INT8=flatbuffer_stats(ROOT/'models/yamnet-google-verified-int8.tflite'),
                 FP32_TFLite=flatbuffer_stats(path),
                 FP32_HDF5=dict(bytes=(ROOT/'models/yamnet-reference.h5').stat().st_size,
                                sha256=sha256(ROOT/'models/yamnet-reference.h5')),
                 fp32_export_validation=dict(files=5,split='validation only',max_absolute_error=max(errors)),
                 board=dict(name='ESP32-S3 N16R8',flash_bytes=16*1024**2,psram_bytes=8*1024**2,
                            measured_on_board=False),
                 note='Flash/file sizes measured on host. HDF5 is not an MCU model. No ESP32 firmware, operator compatibility, tensor arena, or timing benchmark validated.')
    (OUT/'storage.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
