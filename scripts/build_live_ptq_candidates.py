"""Develop compact integer candidates on disjoint calibration and validation only."""
import os,sys,json,shutil,time,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import tensorflow as tf
from vendor.yamnet import yamnet,params
from src.models.manager import sha256
from src.models.yamnet import YamnetAdapter,patches
from scripts.prepare_yamnet import stabilize_logistic_input
from scripts.yamnet_equalization import equalized_head
from scripts.select_fsd50k_thresholds import choose_threshold
import scripts.compare_yamnet_live_precision as comparison

OUT=ROOT/'reports/yamnet-int8-improved'
SOURCE=ROOT/'reports/live-thresholds'
CAL=ROOT/'models/validation/yamnet-live-calibration/mel.npy'
RECIPES=('real_raw','real_bounded','cle_bounded','activation_bounded')


def closeness(reference,scores):
    mask=np.zeros_like(reference,dtype=bool)
    for x in (reference,scores):
        ix=np.argpartition(x,-5,axis=1)[:,-5:]
        np.put_along_axis(mask,ix,True,axis=1)
    error=np.abs(reference-scores)
    return dict(top5_union_mae=float(error[mask].mean()),all_score_mae=float(error.mean()),
                top1_agreement=float(np.mean(reference.argmax(1)==scores.argmax(1))))


def evaluate_candidate(recipe,model_dir,source,dataset,truth,fp32,ix):
    adapter=YamnetAdapter(model_dir)
    tensors=adapter.interpreter.get_tensor_details()
    assert all(t['dtype'] not in (np.float32,np.float16,np.float64) for t in tensors)
    assert not any(op['op_name']=='DELEGATE' for op in adapter.interpreter._get_ops_details())
    destination=OUT/'development'/recipe
    destination.mkdir(parents=True,exist_ok=True)
    previous=comparison.OUT;comparison.OUT=destination
    try:scores=comparison.infer(adapter,'validation',dataset['validation'],len(truth),source)
    finally:comparison.OUT=previous
    best,curve=choose_threshold(truth,scores[:,ix],np.arange(1001)/1000)
    result=dict(recipe=recipe,model_dir=str(model_dir),model_sha256=sha256(model_dir/'yamnet-google-verified-int8.tflite'),
                bytes=(model_dir/'yamnet-google-verified-int8.tflite').stat().st_size,
                threshold=best/1000,validation_f1=float(curve['f1'][best]),
                validation_precision=float(curve['precision'][best]),validation_recall=float(curve['recall'][best]),
                validation_scores_sha256=sha256(destination/'validation-int8-scores.npy'),
                **closeness(fp32,scores))
    (destination/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('VALIDATION '+json.dumps(result),flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    calibration=json.loads((OUT/'calibration.json').read_text())
    assert sha256(CAL)==calibration['mel_sha256']
    mel=np.load(CAL)
    # Include one physically valid idle input; no synthetic training distribution.
    silence=patches(np.zeros(15600,dtype=np.float32),16000)[0][0]
    mel=np.concatenate([mel,silence[None]],axis=0)
    source=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    dataset=json.loads((SOURCE/'dataset.json').read_text())
    calibration_ids={r['video_id'] for r in calibration['records']}
    assert not calibration_ids&{r['video_id'] for rows in dataset.values() for r in rows}
    native=json.loads((SOURCE/'native-labels.json').read_text())[0]
    ix=[{c['mid']:c['index'] for c in native}[source['classes'][j]['mid']] for j in source['calibrated_indices']]
    truth=np.load(SOURCE/'validation-truth.npy')[:,source['calibrated_indices']]
    fp32=np.load(SOURCE/'validation-scores-0.npy')
    p=params.Params();reference=yamnet.yamnet_frames_model(p)
    reference.load_weights(str(ROOT/'models/yamnet-reference.h5'))
    inp=tf.keras.Input(batch_size=1,shape=(96,64),name='mel_patch')
    scores,_=yamnet.yamnet(inp,p)
    plain=tf.keras.Model(inp,scores)
    plain.set_weights(reference.get_weights())
    for a,b in zip(plain.get_weights(),reference.get_weights()):np.testing.assert_array_equal(a,b)
    plan=dict(calibration_sha256=sha256(OUT/'calibration.json'),representative_patches=len(mel),
              calibration_disjoint=True,development_split='Original 369-video live validation only',
              final_test='Same original 361-video, 6768-window test; not loaded for development',
              max_bytes=4200000,classes=521,recipes=list(RECIPES),
              selection='Highest complete-validation micro-F1 at validation-selected global threshold; tie by lower Top5-union MAE',
              threshold_grid='0..1 step .001, highest threshold on ties',
              source_plan_sha256=sha256(SOURCE/'plan.json'),
              source_weights_sha256=sha256(ROOT/'models/yamnet-reference.h5'),
              baseline_int8_sha256=sha256(ROOT/'models/yamnet-google-verified-int8.tflite'),
              script_sha256=sha256(Path(__file__)))
    plan_path=OUT/'development-plan.json'
    if plan_path.exists():assert json.loads(plan_path.read_text())==plan
    else:plan_path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    maxima=None;raw_plain=None;results=[]
    for recipe in RECIPES:
        model_dir=ROOT/'models'/('candidate-live-'+recipe)
        model_dir.mkdir(exist_ok=True)
        dest=model_dir/'yamnet-google-verified-int8.tflite'
        manifest_path=dest.with_suffix('.json')
        if not (dest.exists() and manifest_path.exists() and sha256(dest)==json.loads(manifest_path.read_text())['sha256']):
            if recipe.startswith('real_'):head=plain
            elif recipe=='cle_bounded':head=equalized_head(reference)
            else:
                relus=[l.output for l in plain.layers if isinstance(l,tf.keras.layers.ReLU)]
                observer=tf.keras.Model(plain.input,relus)
                maxima=[None]*len(relus)
                for number,j in enumerate(np.unique(np.linspace(0,len(mel)-1,200).astype(int))):
                    values=observer(mel[j:j+1],training=False)
                    for k,v in enumerate(values):
                        high=np.max(np.abs(v.numpy()),axis=(0,1,2))
                        maxima[k]=high if maxima[k] is None else np.maximum(maxima[k],high)
                    if (number+1)%50==0:print(f'Observed activation maxima {number+1}/200',flush=True)
                head=equalized_head(reference,maxima)
            checks=np.unique(np.linspace(0,len(mel)-1,12).astype(int))
            errors=[float(np.max(np.abs(head(mel[j:j+1],training=False).numpy()-plain(mel[j:j+1],training=False).numpy()))) for j in checks]
            assert max(errors)<1e-4,(recipe,max(errors))
            if recipe=='real_bounded' and (OUT/'real_raw.tflite').exists():raw=(OUT/'real_raw.tflite').read_bytes()
            else:
                converter=tf.lite.TFLiteConverter.from_keras_model(head)
                converter.optimizations=[tf.lite.Optimize.DEFAULT]
                def representative():
                    for j,patch in enumerate(mel):
                        if j%400==0:print(f'{recipe}: calibrating {j}/{len(mel)}',flush=True)
                        yield [patch[None].astype(np.float32)]
                converter.representative_dataset=representative
                converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
                raw=converter.convert()
                (OUT/(recipe+'.tflite')).write_bytes(raw)
            if recipe.endswith('_bounded'):raw=stabilize_logistic_input(raw)
            assert len(raw)<=plan['max_bytes']
            dest.write_bytes(raw)
            manifest=dict(name='Google YAMNet live-calibrated INT8 '+recipe,conversion_version=4,
                          sha256=sha256(dest),bytes=len(raw),source_sha256=plan['source_weights_sha256'],
                          parameters=head.count_params(),calibration_sha256=plan['calibration_sha256'],
                          calibration_patches=len(mel),recipe=recipe,training=False,
                          fp32_transform_max_abs_error=max(errors),license='Apache-2.0 pretrained weights')
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            shutil.copy2(ROOT/'models/yamnet_class_map.csv',model_dir/'yamnet_class_map.csv')
            print(f'Built {recipe}: {len(raw)} bytes',flush=True)
        results.append(evaluate_candidate(recipe,model_dir,source,dataset,truth,fp32,ix))
        gc.collect()
    results.sort(key=lambda r:(-r['validation_f1'],r['top5_union_mae']))
    (OUT/'ptq-development-results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('RANKED '+json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
