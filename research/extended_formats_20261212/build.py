"""Create isolated 522-output FP16, INT16x8 and genuinely trained QAT exports."""
from __future__ import annotations
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEPS=ROOT/'research/quantization_formats_20261212'
sys.path[:0]=[str(DEPS/'deps-qat075'),str(DEPS/'deps'),str(DEPS),str(ROOT)]
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0',TF_USE_LEGACY_KERAS='0')
import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
import traceback
from collections import Counter
from datetime import datetime,timezone
import numpy as np
import soundfile as sf
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from vendor.yamnet import yamnet,params
from src.dsp import resample
from src.models.yamnet import patches
from src.models.manager import sha256
from run_study import interpreter,invoke,graph_stats

BASE=ROOT/'research/yamnet_extended/models'
SEED=20261212

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(p,v):
    with p.open('x',encoding='utf-8') as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)

def snapshot():
    result={}
    for folder in ('src','vendor/yamnet','models','research'):
        for p in (ROOT/folder).rglob('*'):
            if HERE in p.parents or any(k in p.parts for k in ('deps','deps-qat075','__pycache__','validation')):
                continue
            if p.is_file() and p.suffix in ('.py','.json','.csv','.h5','.tflite'):
                result[str(p)]=sha256(p)
    settings=Path(os.environ['LOCALAPPDATA'])/'AcousticModelLab/settings.json'
    result[str(settings)]=sha256(settings)
    result[str(BASE/'drone_column.npz')]=sha256(BASE/'drone_column.npz')
    return result

def prepare(out):
    household=read(ROOT/'research/qat_household_20261212/runs/pilot-03/plan.json')['groups']
    legacy=list(csv.DictReader((ROOT/'research/yamnet_extended/datasets/datasets_manifest.csv').open(encoding='utf-8')))
    overlap=read(ROOT/'reports/regression-audit-20261212-01/run-01/legacy_overlap_recheck.json')
    excluded={p[k] for p in overlap for k in ('a','b')}
    final=read(ROOT/'research/final_baseline_20261212/run-01/plan.json')
    final_ids={r['source_id'] for r in final['records']}
    final_hashes={r['sha256'] for r in final['records']}
    groups={}
    for split in ('train','validation','test'):
        rows=[]
        for row in household[split]:
            r=dict(row,kind='household',drone_label=-1,source_id=row['src_file'])
            assert r['source_id'] not in final_ids and r['sha256'] not in final_hashes
            rows.append(r)
        for row in legacy:
            if row['split']!=split or row['recording_id'] in excluded:
                continue
            p=ROOT/'research/yamnet_extended/datasets/original'/row['original_filename']
            rows.append(dict(kind='drone',source_id=row['recording_id'],path=str(p),sha256=row['checksum'],
                             expected=[521] if row['labels']=='Drone' else [],drone_label=int(row['labels']=='Drone'),
                             category=row['labels'],source_url=row['source_url'],license=row['license']))
        groups[split]=rows
    ids={k:{r['source_id'] for r in v} for k,v in groups.items()}
    for a in groups:
        for b in groups:
            if a<b:
                assert not ids[a]&ids[b]
    decoded={}
    for split,rows in groups.items():
        decoded[split]=set()
        for r in rows:
            p=Path(r['path'])
            assert sha256(p)==r['sha256'] and r['sha256'] not in final_hashes
            x,rate=sf.read(p,dtype='float32',always_2d=True)
            h=hashlib.sha256(str((rate,x.shape)).encode()+x.tobytes()).hexdigest()
            r['pcm_sha256']=h
            assert h not in {v['decoded_pcm_sha256'] for v in final['records']}
            decoded[split].add(h)
    assert all(not decoded[a]&decoded[b] for a in groups for b in groups if a<b)
    meta=read(BASE/'model_metadata.json')
    assert sha256(BASE/meta['exports']['fp32']['filename'])==meta['exports']['fp32']['sha256']
    assert sha256(BASE/'yamnet_extended_class_map.csv')==meta['class_map_sha256']
    labels=list(csv.DictReader((BASE/'yamnet_extended_class_map.csv').open(encoding='utf-8')))
    assert len(labels)==522 and labels[521]['mid']=='custom:drone'
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,groups=groups,
        excluded_known_shifted_sources=sorted(excluded),classes=522,drone_index=521,
        source_fp32_sha256=meta['exports']['fp32']['sha256'],class_map_sha256=meta['class_map_sha256'],
        source_column_sha256=sha256(BASE/'drone_column.npz'),script_sha256=sha256(Path(__file__)),
        protocol=dict(epochs=3,optimizer='Adam',learning_rate=1e-5,clipnorm=1.,bn='All BN affine parameters and moving statistics frozen',
            loss='10 * mean BCE(FP32 teacher on 522 outputs, QAT) + 0.1 * positive-bag NLL for household OR binary bag BCE for explicit Drone/Background/Helicopter source labels',
            batch='One source, at most nine uniformly selected full live windows on the original hop grid',
            window_seconds=.975,hop_seconds=.5,sample_rate=48000,frontend='Unchanged src.models.yamnet.patches',
            representative='200 evenly spaced training-only patches, frozen deterministic indices',
            selection='Minimum validation objective over three epochs; earlier epoch on ties; no test selection',
            thresholds=dict(fp16=.781,int16x8=.781,qat_int8=.768),threshold_status='Inherited existing 522 FP32/INT8 cutoffs, not calibrated for new formats',
            final_500_sources_used_for_training_or_calibration=False,promotion=False),
        limitations=['Legacy Drone source clip labels are weak; parent sessions unknown.',
                     'All data were previously inspected development evidence, not an independent final test.',
                     'Known shifted pairs are excluded entirely; unknown acoustic duplicates may remain.',
                     'QAT can change the first 521 outputs and is not an acceptance claim.',
                     'No complete negative ground truth for household classes or Drone in household clips.'],
        environment=dict(python=sys.version,tensorflow=tf.__version__,tfmot=tfmot.__version__,platform=platform.platform()))
    write(out/'plan.json',plan)
    shutil.copy2(BASE/'yamnet_extended_class_map.csv',out/'yamnet_extended_class_map.csv')
    print('Frozen data:',{k:dict(Counter(r['kind'] for r in v)) for k,v in groups.items()},flush=True)
    return plan

def mel(record):
    x,rate=sf.read(record['path'],dtype='float32',always_2d=True)
    assert np.isfinite(x).all()
    x=resample(x,rate,48000)
    starts=list(range(0,max(0,len(x)-46800)+1,24000))
    selected=np.unique(np.linspace(0,len(starts)-1,min(9,len(starts)),dtype=int))
    return np.concatenate([patches(x[starts[i]:starts[i]+46800],48000)[0] for i in selected])

def reference():
    p=params.Params()
    original=yamnet.yamnet_frames_model(p)
    original.load_weights(str(ROOT/'models/yamnet-reference.h5'))
    yamnet.layers,yamnet.Model=tf.keras.layers,tf.keras.Model
    inp=tf.keras.Input(shape=(96,64),name='mel_patch')
    scores,_=yamnet.yamnet(inp,p)
    head=tf.keras.Model(inp,scores)
    head.set_weights(original.get_weights())
    dense=next(l for l in head.layers if isinstance(l,tf.keras.layers.Dense))
    kernel,bias=dense.get_weights()
    col=np.load(BASE/'drone_column.npz')
    layer=tf.keras.layers.Dense(522,activation='sigmoid',name='extended_classifier')
    extended=tf.keras.Model(inp,layer(dense.input))
    layer.set_weights([np.column_stack([kernel,col['kernel']]),np.r_[bias,col['bias']]])
    np.testing.assert_array_equal(layer.get_weights()[0][:,:521],kernel)
    return extended

def convert(head,path,kind,cal):
    converter=tf.lite.TFLiteConverter.from_keras_model(head)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    if kind=='fp16':
        converter.optimizations=[tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types=[tf.float16]
    else:
        converter.optimizations=[tf.lite.Optimize.DEFAULT]
        converter.representative_dataset=lambda:([x[None].astype(np.float32)] for x in cal)
        if kind=='int16x8':
            converter.target_spec.supported_ops=[tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
            converter.inference_input_type=tf.int16
            converter.inference_output_type=tf.int16
        else:
            converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type=tf.int8
            converter.inference_output_type=tf.int8
    path.write_bytes(converter.convert())
    obj=interpreter(path)
    inp,out=obj.get_input_details()[0],obj.get_output_details()[0]
    assert list(inp['shape'])==[1,96,64] and list(out['shape'])==[1,522]
    audit=graph_stats(path)
    if kind!='fp16':
        assert not any(t['dtype'].startswith('FLOAT') for t in audit['tensors'])
        expected=np.int16 if kind=='int16x8' else np.int8
        assert inp['dtype']==out['dtype']==expected
    result=invoke(obj,cal[:1])
    assert result.shape==(522,) and np.isfinite(result).all() and result.min()>=0 and result.max()<=1
    print('Exported',kind,path.stat().st_size,'bytes',flush=True)
    return dict(filename=path.name,sha256=sha256(path),bytes=path.stat().st_size,
                input_dtype=np.dtype(inp['dtype']).name,output_dtype=np.dtype(out['dtype']).name,
                input_shape=inp['shape'].tolist(),output_shape=out['shape'].tolist(),
                input_quantization=list(inp['quantization']),output_quantization=list(out['quantization']),
                graph=audit)

def train(out,head,groups,xs,cal):
    qat=tfmot.quantization.keras.quantize_model(head)
    bn=[]
    for layer in qat.layers:
        if isinstance(getattr(layer,'layer',None),tf.keras.layers.BatchNormalization):
            layer.trainable=False
            layer.layer.trainable=False
    for layer in qat.submodules:
        if isinstance(layer,tf.keras.layers.BatchNormalization):
            layer.trainable=False
            bn.extend(layer.weights)
    bn_ids={id(w) for w in bn}
    weights=[w for w in qat.trainable_weights if id(w) not in bn_ids]
    initial=[w.numpy().copy() for w in weights]
    bn_before=[w.numpy().copy() for w in bn]
    teacher={s:[head(x,training=False).numpy() for x in xs[s]] for s in ('train','validation')}
    masks={}
    for s in ('train','validation'):
        masks[s]=[]
        for row in groups[s]:
            mask=np.zeros(522,np.float32)
            if row['kind']=='household':
                mask[row['expected']]=1
            masks[s].append(mask)
    for x in xs['train']:
        qat(x,training=True)
    control=convert(qat,out/'QAT-untrained-control.tflite','qat_int8',cal)
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5,clipnorm=1.)
    def objective(t,p,m,label):
        distill=tf.reduce_mean(tf.keras.backend.binary_crossentropy(t,p))
        aux=tf.cond(label>=0,
            lambda:tf.keras.backend.binary_crossentropy(tf.reshape(label,[1]),tf.reshape(tf.reduce_mean(p[:,521]),[1]))[0],
            lambda:-tf.math.log(tf.maximum(tf.reduce_mean(tf.reduce_max(p*m,axis=1)),1e-7)))
        return 10*distill+.1*aux,distill,aux
    @tf.function(input_signature=[tf.TensorSpec([None,96,64],tf.float32),tf.TensorSpec([None,522],tf.float32),tf.TensorSpec([522],tf.float32),tf.TensorSpec([],tf.float32)])
    def step(x,t,m,label):
        with tf.GradientTape() as tape:
            values=objective(t,qat(x,training=True),m,label)
        grads=tape.gradient(values[0],weights)
        for g in grads:
            tf.debugging.assert_all_finite(g,'Nonfinite QAT gradient')
        optimizer.apply_gradients(zip(grads,weights))
        return values
    def validation():
        return float(np.mean([float(objective(t,qat(x,training=False),m,tf.constant(r['drone_label'],tf.float32))[0])
                              for x,t,m,r in zip(xs['validation'],teacher['validation'],masks['validation'],groups['validation'])]))
    history=[dict(epoch=0,optimizer_steps=0,validation_objective=validation())]
    best=float('inf');selected=None
    rng=np.random.default_rng(SEED)
    for epoch in range(1,4):
        order=rng.permutation(len(groups['train'])).tolist()
        losses=[]
        for j,i in enumerate(order):
            r=groups['train'][i]
            losses.append([float(v) for v in step(xs['train'][i],teacher['train'][i],masks['train'][i],tf.constant(r['drone_label'],tf.float32))])
            if (j+1)%25==0:
                print(f'QAT epoch {epoch}: {j+1}/{len(order)} sources',flush=True)
        val=validation()
        history.append(dict(epoch=epoch,optimizer_steps=int(optimizer.iterations),train_losses=np.mean(losses,0).tolist(),validation_objective=val,source_order=order))
        qat.save_weights(str(out/f'epoch-{epoch}.weights.h5'))
        if val<best:
            best,selected=val,epoch
        print(f'Epoch {epoch}: validation={val:.6f}',flush=True)
    qat.load_weights(str(out/f'epoch-{selected}.weights.h5'))
    assert all(np.array_equal(a,w.numpy()) for a,w in zip(bn_before,bn))
    changed=sum(not np.array_equal(a,w.numpy()) for a,w in zip(initial,weights))
    assert changed>0 and int(optimizer.iterations)>0
    write(out/'training-history.json',history)
    write(out/'training-result.json',dict(training_performed=True,optimizer_steps=int(optimizer.iterations),selected_epoch=selected,
          selected_checkpoint_sha256=sha256(out/f'epoch-{selected}.weights.h5'),trainable_tensors_changed=changed,
          bn_tensors=len(bn),bn_unchanged=True,best_validation_objective=best))
    exported=convert(qat,out/'yamnet_extended_qat_int8.tflite','qat_int8',cal)
    assert exported['sha256']!=control['sha256']
    return exported,control

def evaluate(out,plan,head,exports):
    paths={'source_fp32':BASE/'yamnet_extended_fp32.tflite',**{n:out/r['filename'] for n,r in exports.items()}}
    objects={n:interpreter(p) for n,p in paths.items()}
    rows=plan['groups']['test']
    results={n:[] for n in objects}
    for i,r in enumerate(rows):
        x=mel(r)
        for n,obj in objects.items():
            results[n].append(invoke(obj,x))
        if i%10==0:
            print(f'Development checks {i+1}/{len(rows)}',flush=True)
    arrays={n:np.array(v) for n,v in results.items()}
    np.savez_compressed(out/'development-clip-scores.npz',**arrays)
    metrics={}
    for n,v in arrays.items():
        household=[i for i,r in enumerate(rows) if r['kind']=='household']
        drone=[i for i,r in enumerate(rows) if r['kind']=='drone']
        ranks=np.argsort(-v,axis=1,kind='stable')
        top={f'top{k}':sum(bool(set(ranks[i,:k])&set(rows[i]['expected'])) for i in household)/len(household) for k in (1,5)}
        threshold=.768 if n=='qat_int8' else .781
        gold=np.array([rows[i]['drone_label'] for i in drone],bool)
        pred=v[drone,521]>=threshold
        tp,fp,fn,tn=[int(np.count_nonzero(a)) for a in (pred&gold,pred&~gold,~pred&gold,~pred&~gold)]
        diff=np.abs(v-arrays['source_fp32'])
        metrics[n]=dict(household_n=len(household),household=top,drone_n=len(drone),drone=dict(tp=tp,fp=fp,fn=fn,tn=tn,
            f1=2*tp/max(1,2*tp+fp+fn),threshold=threshold),mae=float(diff.mean()),max_abs=float(diff.max()))
    warm=mel(rows[0])[:1]
    bench={}
    for n,obj in objects.items():
        for _ in range(10):invoke(obj,warm)
        times=[]
        for _ in range(50):
            t=time.perf_counter();invoke(obj,warm);times.append((time.perf_counter()-t)*1000)
        bench[n]=dict(raw_ms=times,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
    write(out/'development-metrics.json',metrics)
    write(out/'benchmark.json',dict(models=bench,threads=2,delegates=False,scope='One mel patch; excludes frontend/allocation/loading; host CPU only'))
    return metrics

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',required=True)
    args=parser.parse_args()
    out=HERE/'runs'/args.run_name
    out.mkdir(parents=True,exist_ok=False)
    before=snapshot()
    write(out/'integrity-before.json',before)
    try:
        tf.keras.utils.set_random_seed(SEED)
        tf.config.experimental.enable_op_determinism()
        plan=prepare(out)
        xs={s:[mel(r) for r in plan['groups'][s]] for s in ('train','validation')}
        all_train=np.concatenate(xs['train'])
        indices=np.unique(np.linspace(0,len(all_train)-1,min(200,len(all_train)),dtype=int))
        cal=all_train[indices]
        write(out/'calibration.json',dict(training_patches=len(all_train),selected_patch_indices=indices.tolist(),patches_sha256=hashlib.sha256(cal.tobytes()).hexdigest()))
        head=reference()
        baseline=interpreter(BASE/'yamnet_extended_fp32.tflite')
        errors=[float(np.max(np.abs(head(x[None],training=False).numpy()[0]-invoke(baseline,x[None])))) for x in cal[:12]]
        assert max(errors)<1e-5,max(errors)
        write(out/'reconstruction.json',dict(max_abs=max(errors),reference_shape=[1,522],exact_original_521_classifier_columns=True))
        exports={}
        exports['fp16']=convert(head,out/'yamnet_extended_fp16.tflite','fp16',cal)
        exports['int16x8']=convert(head,out/'yamnet_extended_int16x8.tflite','int16x8',cal)
        exports['qat_int8'],control=train(out,head,plan['groups'],xs,cal)
        metadata=dict(classes=522,parameters=head.count_params(),drone_index=521,drone_id='custom:drone',
            class_map_sha256=sha256(out/'yamnet_extended_class_map.csv'),source_directory=str(BASE),
            source_fp32_sha256=plan['source_fp32_sha256'],frontend=plan['protocol']['frontend'],
            window_seconds=.975,hop_seconds=.5,status='EXPERIMENTAL_NOT_ACCEPTED',hardware_validated=False,
            automatic_promotion=False,exports={},untrained_control=control['sha256'])
        for n,r in exports.items():
            write(out/f'graph-{n}.json',r['graph'])
            metadata['exports'][n]={k:v for k,v in r.items() if k!='graph'}
            metadata['exports'][n]['inherited_drone_threshold']=plan['protocol']['thresholds'][n]
        write(out/'model_metadata.json',metadata)
        evaluate(out,plan,head,exports)
        write(out/'completion.json',dict(success=True,models=list(exports),qat_training_performed=True,classes=522,promotion=False))
    except Exception:
        write(out/'failure.json',dict(traceback=traceback.format_exc()))
        raise
    finally:
        after=snapshot()
        changed=[p for p in before.keys()|after.keys() if before.get(p)!=after.get(p)]
        write(out/'integrity-result.json',dict(unchanged=not changed,changed_paths=changed,files=len(before)))
        assert not changed,changed
    print('All three 522-class exports completed; existing files unchanged.',flush=True)

if __name__=='__main__':
    main()
