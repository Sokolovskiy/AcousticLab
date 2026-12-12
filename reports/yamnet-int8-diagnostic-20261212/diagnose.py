"""Read-only diagnostic of frozen base YAMNet artifacts; no conversion or training."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import sys, json, csv, hashlib, platform
from pathlib import Path
from collections import Counter
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import tensorflow as tf
import soundfile as sf
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.yamnet import patches, quantize, dequantize
from src.dsp import resample
from scripts.yamnet_equalization import equalized_head

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def stats(a, b):
    e = np.abs(a-b)
    mask = np.zeros(a.shape, bool)
    for x in (a,b):
        np.put_along_axis(mask, np.argsort(x, axis=1)[:,-5:], True, axis=1)
    return dict(mae=float(e.mean()), p95=float(np.quantile(e,.95)), max=float(e.max()),
                top5_union_mae=float(e[mask].mean()), top1_agreement=float(np.mean(a.argmax(1)==b.argmax(1))))

def dq(v, d):
    q=d['quantization_parameters']; s=q['scales']; z=q['zero_points']
    shape=[1]*v.ndim
    if len(s)>1: shape[q['quantized_dimension']]=len(s)
    return (v.astype(np.float32)-z.reshape(shape))*s.reshape(shape)

def interpreter(path, ref=False):
    i=tf.lite.Interpreter(model_path=str(path), num_threads=2, experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=(tf.lite.experimental.OpResolverType.BUILTIN_REF if ref else
        tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES))
    i.allocate_tensors()
    return i

def run(i, x):
    d=i.get_input_details()[0]; o=i.get_output_details()[0]
    i.set_tensor(d['index'], quantize(x, d)); i.invoke()
    return dequantize(i.get_tensor(o['index'])[0],o)

def main():
    protected=list((ROOT/'models').rglob('*.tflite'))+list((ROOT/'models').rglob('*.h5'))
    protected += list((ROOT/'src').rglob('*.py'))+list((ROOT/'profiles').rglob('*.*'))
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    save('integrity-before.json',before)
    labels=list(csv.DictReader((ROOT/'models/yamnet_class_map.csv').open(encoding='utf-8')))
    targets=[0,132,282,106,107,508]
    path=ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite'
    rawpath=ROOT/'reports/yamnet-int8-improved/activation_bounded.tflite'
    it=interpreter(path); raw=interpreter(rawpath); refit=interpreter(path,True)
    det={d['index']:d for d in it.get_tensor_details()}; ops=it._get_ops_details()
    convops=[o for o in ops if o['op_name'] in ('CONV_2D','DEPTHWISE_CONV_2D')]
    fc=next(o for o in ops if o['op_name']=='FULLY_CONNECTED')
    audit=[]
    for op in convops+[fc]:
        inp,w,b=[det[int(j)] for j in op['inputs'][:3]]; output=det[int(op['outputs'][0])]
        ws=w['quantization_parameters']['scales']; bs=b['quantization_parameters']['scales']
        expected=inp['quantization'][0]*ws
        audit.append(dict(op=op['op_name'],weight=w['name'],weight_shape=w['shape'].tolist(),
            weight_scales=len(ws),weight_zero_points=np.unique(w['quantization_parameters']['zero_points']).tolist(),
            bias_dtype=str(b['dtype']),bias_scale_relative_error=float(np.max(np.abs(bs-expected)/expected)),
            input_scale=inp['quantization'][0],output_scale=output['quantization'][0]))
    rawdet={d['index']:d for d in raw.get_tensor_details()}
    diffs=[]
    for idx,d in det.items():
        rd=rawdet[idx]
        if d['quantization']!=rd['quantization']:
            diffs.append(dict(index=idx,name=d['name'],release=list(d['quantization']),raw=list(rd['quantization'])))
    from tensorflow.lite.python import schema_py_generated as schema
    ma=schema.Model.GetRootAsModel(path.read_bytes(),0); mb=schema.Model.GetRootAsModel(rawpath.read_bytes(),0)
    same_buffers=ma.BuffersLength()==mb.BuffersLength() and all(
        np.array_equal(ma.Buffers(j).DataAsNumpy(),mb.Buffers(j).DataAsNumpy()) for j in range(ma.BuffersLength()))
    save('graph-audit.json',dict(operators=Counter(o['op_name'] for o in ops),
        dtypes=Counter(str(d['dtype']) for d in det.values()),layers=audit,raw_release_quantization_diffs=diffs,
        raw_release_constant_buffers_identical=same_buffers,
        input_quantization=list(it.get_input_details()[0]['quantization']),
        output_quantization=list(it.get_output_details()[0]['quantization']),tensorflow=tf.__version__,python=platform.python_version()))
    fp=YamnetFP32Adapter(ROOT/'models')
    cal=np.load(ROOT/'models/validation/yamnet-live-calibration/mel.npy')
    idle=patches(np.zeros(15600,np.float32),16000)[0]
    cal=np.concatenate([cal,idle])
    relus=[l.output for l in fp.model.layers if isinstance(l,tf.keras.layers.ReLU)]
    obs=tf.keras.Model(fp.model.input,relus); maxima=[None]*len(relus)
    for j in np.unique(np.linspace(0,len(cal)-1,200).astype(int)):
        for k,v in enumerate(obs(cal[j:j+1],training=False)):
            high=np.max(np.abs(v.numpy()),axis=(0,1,2))
            maxima[k]=high if maxima[k] is None else np.maximum(maxima[k],high)
    eq=equalized_head(fp.model,maxima)
    # A runtime FP32 shadow uses dequantized frozen INT8 constants, without an artifact.
    shadow=tf.keras.models.clone_model(eq); shadow.set_weights(eq.get_weights())
    eqlayers=[l for l in eq.layers if isinstance(l,(tf.keras.layers.Conv2D,tf.keras.layers.DepthwiseConv2D,tf.keras.layers.Dense))]
    shlayers=[l for l in shadow.layers if isinstance(l,(tf.keras.layers.Conv2D,tf.keras.layers.DepthwiseConv2D,tf.keras.layers.Dense))]
    provenance=[]
    for layer,sl,op in zip(eqlayers,shlayers,convops+[fc]):
        wd=det[int(op['inputs'][1])]; bd=det[int(op['inputs'][2])]
        w=dq(it.get_tensor(wd['index']),wd); b=dq(it.get_tensor(bd['index']),bd)
        if op['op_name']=='CONV_2D': w=w.transpose(1,2,3,0)
        elif op['op_name']=='DEPTHWISE_CONV_2D': w=w.transpose(1,2,3,0)
        else: w=w.T
        ew,eb=layer.get_weights(); step=float(max(wd['quantization_parameters']['scales']))
        provenance.append(dict(layer=layer.name,weight_max_error=float(np.abs(ew-w).max()),
            max_quantization_step=step,bias_max_error=float(np.abs(eb-b).max()),
            bias_half_step=float(max(bd['quantization_parameters']['scales'])/2)))
        sl.set_weights([w.astype(np.float32),b.astype(np.float32)])
    eqobs=tf.keras.Model(eq.input,[l.output for l in eqlayers[:-1]]+[eq.layers[-2].output,eq.output])
    # Existing full-test predictions quantify local errors without new threshold selection.
    fullfp=np.load(ROOT/'reports/live-thresholds/test-scores-0.npy')
    fullq=np.load(ROOT/'reports/yamnet-int8-improved/final-test/test-int8-scores.npy')
    windows=json.loads((ROOT/'reports/live-thresholds/test-windows.json').read_text())
    dataset=json.loads((ROOT/'reports/live-thresholds/dataset.json').read_text())['test']
    record_by_id={r['video_id']:r for r in dataset}
    plan=json.loads((ROOT/'reports/live-thresholds/plan.json').read_text(encoding='utf-8'))
    truth=np.load(ROOT/'reports/live-thresholds/test-truth.npy')
    per=[]; selected=set()
    for c in range(521):
        a,b=fullfp[:,c],fullq[:,c]; err=np.abs(a-b); row=dict(index=c,name=labels[c]['display_name'],
            mae=float(err.mean()),max=float(err.max()),p95=float(np.quantile(err,.95)),
            signed_mean=float((b-a).mean()),fp_ge_05=int((a>=.5).sum()),int8_ge_05=int((b>=.5).sum()))
        if c in targets:
            row['fixed_threshold_disagreements']={str(t):int(np.count_nonzero((a>=t)!=(b>=t))) for t in [.049,.085,.3,.5]}
            positions=np.argsort(err)[::-1]; ids=set(); worst=[]
            for j in positions:
                vid=windows[j]['video_id']
                if vid in ids: continue
                ids.add(vid); selected.add(int(j)); worst.append(dict(window=int(j),**windows[j],fp32=float(a[j]),int8=float(b[j])))
                if len(ids)==3: break
            row['worst_distinct_videos']=worst
            mid=labels[c]['mid']; tc=next((k for k,v in enumerate(plan['classes']) if v['mid']==mid),None)
            row['truth_support']=int(truth[:,tc].sum()) if tc is not None else None
            row['in_103_scope']=tc in plan['calibrated_indices'] if tc is not None else False
        per.append(row)
    save('full-test-analysis.json',dict(windows=len(fullfp),videos=len(dataset),overall=stats(fullfp,fullq),classes=per))
    # Independent ESC-50 household/nature recordings plus deliberately selected local failure cases.
    allowed={'dog','cat','chirping_birds','rain','sea_waves','crackling_fire','crickets','water_drops',
        'pouring_water','toilet_flush','brushing_teeth','vacuum_cleaner','washing_machine','clock_alarm',
        'clock_tick','glass_breaking','door_wood_knock','door_wood_creaks','can_opening','mouse_click',
        'keyboard_typing','drinking_sipping','coughing','sneezing','laughing','crying_baby','breathing','snoring'}
    manifest=[]; xs=[]; official=[]
    holdout=json.loads((ROOT/'reports/yamnet-real-ptq-final/plan.json').read_text())['holdout']
    for r in holdout:
        if r['category'] not in allowed: continue
        assert sha(r['path'])==r['sha256']
        audio,sr=sf.read(r['path'],dtype='float32',always_2d=True); audio=resample(audio,sr,48000)
        for start in [0.,1.,2.,3.,4.]:
            chunk=audio[int(start*48000):int((start+.975)*48000)]
            x=patches(chunk,48000)[0]; y=fp.preprocess(chunk,48000)[0].numpy()
            assert x.shape==y.shape==(1,96,64)
            xs.append(x[0]); official.append(y[0]); manifest.append(dict(source='ESC-50',path=r['path'],sha256=r['sha256'],category=r['category'],start=start))
    for j in sorted(selected):
        win=windows[j]; r=record_by_id[win['video_id']]; assert sha(r['path'])==r['sha256']
        audio,sr=sf.read(r['path'],dtype='float32',always_2d=True); audio=resample(audio,sr,48000)
        chunk=audio[round(win['start']*48000):round(win['end']*48000)]
        x=patches(chunk,48000)[0]; y=fp.preprocess(chunk,48000)[0].numpy()
        xs.append(x[0]); official.append(y[0]); manifest.append(dict(source='AudioSet diagnostic worst cases',path=r['path'],sha256=r['sha256'],test_window=j,**win))
    save('inputs.json',manifest)
    x=np.array(xs); official=np.array(official); np.save(OUT/'identical-mel.npy',x)
    original=fp.forward(x).numpy(); official_scores=fp.forward(official).numpy()
    eqscores=np.concatenate([eq(v[None],training=False).numpy() for v in x])
    shadow_scores=shadow(x,training=False).numpy()
    ind=it.get_input_details()[0]; xqd=dequantize(quantize(x,ind),ind)
    input_only=fp.forward(xqd).numpy()
    q=[]; rq=[]; refs=[]; layerrows=[]; tail=[]; tailq=[]
    for j,v in enumerate(x):
        q.append(run(it,v[None])); rq.append(run(raw,v[None])); refs.append(run(refit,v[None]))
        values=eqobs(v[None],training=False)
        for k,(op,fvalue) in enumerate(zip(convops,values[:27])):
            od=det[int(op['outputs'][0])]; actual=it.get_tensor(od['index']); real=dq(actual,od)
            fv=fvalue.numpy(); err=real-fv; upper=(127-od['quantization'][1])*od['quantization'][0]
            layerrows.append(dict(patch=j,layer=k,name=eqlayers[k].name,rmse=float(np.sqrt(np.mean(err**2))),
                relative_l2=float(np.linalg.norm(err)/max(np.linalg.norm(fv),1e-12)),
                float_above_range_fraction=float(np.mean(fv>upper)),upper_endpoint_fraction=float(np.mean(actual==127))))
        ed=det[int(fc['inputs'][0])]; emb=dq(it.get_tensor(ed['index']),ed)
        w,b=eqlayers[-1].get_weights(); logits=emb@w+b; tail.append(tf.sigmoid(logits).numpy()[0])
        w,b=shlayers[-1].get_weights(); tailq.append(tf.sigmoid(emb@w+b).numpy()[0])
        if (j+1)%25==0: print(f'Diagnosed {j+1}/{len(x)} patches',flush=True)
    q=np.array(q); rq=np.array(rq); refs=np.array(refs); tail=np.array(tail); tailq=np.array(tailq)
    arrays=dict(fp32=original,int8=q,official_fp32=official_scores,equalized_fp32=eqscores,
        weight_bias_shadow=shadow_scores,input_quantization_only=input_only,raw_int8=rq,reference_int8=refs,
        float_head_on_int8_embedding=tail,quantized_float_head_on_int8_embedding=tailq)
    np.savez_compressed(OUT/'scores.npz',**arrays)
    with (OUT/'layer-errors.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=layerrows[0]);writer.writeheader();writer.writerows(layerrows)
    summary={k:stats(original,v) for k,v in arrays.items() if k!='fp32'}
    summary['backend_difference']=stats(q,refs)
    summary['head_integer_vs_float_same_embedding_and_constants']=stats(tailq,q)
    summary['raw_vs_bounded']=stats(rq,q)
    summary['frontend_mel_max_abs']=float(np.abs(x-official).max())
    summary['input_quantization_mel_max_abs']=float(np.abs(x-xqd).max())
    lo=(-128-ind['quantization'][1])*ind['quantization'][0]; hi=(127-ind['quantization'][1])*ind['quantization'][0]
    summary['input_outside_range_fraction']=float(np.mean((x<lo)|(x>hi)))
    summary['input_range']=[lo,hi]; summary['provenance']=provenance
    summary['n_patches']=len(x);summary['n_files']=len(set(r['path'] for r in manifest))
    summary['target_classes']={labels[c]['display_name']:dict(mae=float(np.abs(original[:,c]-q[:,c]).mean()),
        max=float(np.abs(original[:,c]-q[:,c]).max())) for c in targets}
    save('experiment-summary.json',summary)
    after={str(p.relative_to(ROOT)):sha(p) for p in protected}
    assert before==after
    save('integrity-after.json',dict(unchanged=True,files=after,script_sha256=sha(__file__),mel_sha256=sha(OUT/'identical-mel.npy')))
    print(json.dumps({k:v for k,v in summary.items() if k!='provenance'},indent=2),flush=True)

if __name__=='__main__': main()
