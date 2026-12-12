"""Equivalent per-class-quantized convolutional classifier, selected on val only."""
import os,sys,json,shutil,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import tensorflow as tf
import flatbuffers
from tensorflow.lite.python import schema_py_generated as schema
from vendor.yamnet import yamnet,params
from src.models.manager import sha256
from src.models.yamnet import patches
from scripts.yamnet_equalization import equalized_head
from scripts.build_live_ptq_candidates import evaluate_candidate,OUT,SOURCE,CAL


def convolutional_head(head,copies):
    dense=next(l for l in reversed(head.layers) if isinstance(l,tf.keras.layers.Dense))
    kernel,bias=dense.get_weights()
    x=tf.keras.layers.Reshape((1,1,1024))(dense.input)
    if copies>1:x=tf.keras.layers.Concatenate(axis=2)([x]*copies)
    conv=tf.keras.layers.Conv2D(521,1,use_bias=True,name='per_class_classifier')
    x=conv(x)
    logits=tf.keras.layers.GlobalAveragePooling2D()(x)
    output=tf.keras.layers.Activation('sigmoid')(logits)
    result=tf.keras.Model(head.input,output)
    conv.set_weights([kernel.reshape(1,1,1024,521),bias])
    return result


def bound_classifier_chain(raw):
    model=schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw,0))
    graph=model.subgraphs[0]
    opcodes=[model.operatorCodes[o.opcodeIndex].builtinCode for o in graph.operators]
    candidates=[]
    for i,o in enumerate(graph.operators):
        if opcodes[i]==schema.BuiltinOperator.CONV_2D:
            weight=graph.tensors[o.inputs[1]]
            if list(weight.shape)==[521,1,1,1024]:candidates.append(i)
    if len(candidates)!=1:raise ValueError('Converter did not retain the per-class convolutional head')
    start=candidates[0]
    weight=graph.tensors[graph.operators[start].inputs[1]]
    if len(weight.quantization.scale)!=521:raise ValueError('Classifier does not have per-class weight scales')
    end=[i for i,c in enumerate(opcodes) if c==schema.BuiltinOperator.LOGISTIC]
    assert len(end)==1 and end[0]>start
    current=None;changed=[]
    for i in range(start,end[0]):
        o=graph.operators[i]
        if i>start:
            assert opcodes[i] in (schema.BuiltinOperator.MEAN,schema.BuiltinOperator.RESHAPE,schema.BuiltinOperator.QUANTIZE)
            assert o.inputs[0]==current
        current=int(o.outputs[0]);tensor=graph.tensors[current]
        assert tensor.type==schema.TensorType.INT8 and int(np.prod(tensor.shape)) in (521,1042)
        tensor.quantization.scale=np.array([.0625],dtype=np.float32)
        tensor.quantization.zeroPoint=np.array([0],dtype=np.int64)
        tensor.quantization.min=np.array([-8],dtype=np.float32)
        tensor.quantization.max=np.array([127/16],dtype=np.float32)
        changed.append(current)
    assert graph.operators[end[0]].inputs[0]==current
    builder=flatbuffers.Builder(0);offset=model.Pack(builder);builder.Finish(offset,file_identifier=b'TFL3')
    return bytes(builder.Output()),dict(classifier_weight_scales=521,bounded_logit_tensors=changed)


def main():
    calibration=json.loads((OUT/'calibration.json').read_text())
    assert sha256(CAL)==calibration['mel_sha256']
    mel=np.load(CAL)
    mel=np.concatenate([mel,patches(np.zeros(15600,dtype=np.float32),16000)[0]],axis=0)
    source=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    dataset=json.loads((SOURCE/'dataset.json').read_text())
    native=json.loads((SOURCE/'native-labels.json').read_text())[0]
    mapping={c['mid']:c['index'] for c in native}
    ix=[mapping[source['classes'][j]['mid']] for j in source['calibrated_indices']]
    truth=np.load(SOURCE/'validation-truth.npy')[:,source['calibrated_indices']]
    fp32=np.load(SOURCE/'validation-scores-0.npy')
    plan=dict(recipes=['convhead_real_bounded','convhead_activation_bounded'],
              calibration_sha256=sha256(OUT/'calibration.json'),
              previous_development_sha256=sha256(OUT/'ptq-development-results.json'),
              method='Replace Dense by equal 1x1 Conv on pooled embeddings. If necessary duplicate identical spatial locations to preserve per-class Conv weight quantization. Bound the equivalent post-classifier identity chain before sigmoid.',
              size_limit=4200000,test_used=False,script_sha256=sha256(Path(__file__)))
    (OUT/'convhead-development-plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    p=params.Params();reference=yamnet.yamnet_frames_model(p)
    reference.load_weights(str(ROOT/'models/yamnet-reference.h5'))
    inp=tf.keras.Input(batch_size=1,shape=(96,64));output,_=yamnet.yamnet(inp,p)
    plain=tf.keras.Model(inp,output);plain.set_weights(reference.get_weights())
    maxima=None;results=[]
    for recipe in plan['recipes']:
        model_dir=ROOT/'models'/('candidate-live-'+recipe);model_dir.mkdir(exist_ok=True)
        dest=model_dir/'yamnet-google-verified-int8.tflite'
        if not dest.exists():
            if 'activation' in recipe:
                relus=[l.output for l in plain.layers if isinstance(l,tf.keras.layers.ReLU)]
                observer=tf.keras.Model(plain.input,relus);maxima=[None]*len(relus)
                for j in np.unique(np.linspace(0,len(mel)-1,200).astype(int)):
                    for k,v in enumerate(observer(mel[j:j+1],training=False)):
                        high=np.max(np.abs(v.numpy()),axis=(0,1,2))
                        maxima[k]=high if maxima[k] is None else np.maximum(maxima[k],high)
                base=equalized_head(reference,maxima)
            else:base=plain
            for copies in (1,2):
                model=convolutional_head(base,copies)
                errors=[float(np.max(np.abs(model(mel[j:j+1],training=False).numpy()-plain(mel[j:j+1],training=False).numpy())))
                        for j in np.unique(np.linspace(0,len(mel)-1,12).astype(int))]
                assert max(errors)<1e-4
                converter=tf.lite.TFLiteConverter.from_keras_model(model)
                converter.optimizations=[tf.lite.Optimize.DEFAULT]
                def representative():
                    for j,patch in enumerate(mel):
                        if j%400==0:print(f'{recipe}, copies={copies}: calibrating {j}/{len(mel)}',flush=True)
                        yield [patch[None].astype(np.float32)]
                converter.representative_dataset=representative
                converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
                raw=converter.convert()
                try:raw,details=bound_classifier_chain(raw)
                except ValueError as error:
                    if copies==2:raise
                    print(str(error)+'; retrying with two identical positions',flush=True)
                    continue
                assert len(raw)<=4200000
                dest.write_bytes(raw)
                manifest=dict(name='YAMNet INT8 per-class convolutional head '+recipe,conversion_version=5,
                              sha256=sha256(dest),bytes=len(raw),source_sha256=sha256(ROOT/'models/yamnet-reference.h5'),
                              parameters=model.count_params(),calibration_sha256=sha256(OUT/'calibration.json'),
                              calibration_patches=len(mel),recipe=recipe,training=False,
                              fp32_transform_max_abs_error=max(errors),classifier_spatial_copies=copies,
                              license='Apache-2.0 pretrained weights',**details)
                dest.with_suffix('.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
                shutil.copy2(ROOT/'models/yamnet_class_map.csv',model_dir/'yamnet_class_map.csv')
                print(f'Built {recipe}: {len(raw)} bytes; {details}',flush=True)
                break
        results.append(evaluate_candidate(recipe,model_dir,source,dataset,truth,fp32,ix));gc.collect()
    results.sort(key=lambda r:(-r['validation_f1'],r['top5_union_mae']))
    (OUT/'convhead-development-results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('RANKED '+json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
