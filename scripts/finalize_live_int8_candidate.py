"""Freeze validation-selected compact INT8, then evaluate the unchanged live test."""
import os,sys,json,shutil,math
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import tensorflow as tf
from src.models.yamnet import YamnetAdapter,quantize,dequantize
from src.models.manager import sha256
from scripts.evaluate_fsd50k import metrics
from scripts.evaluate_fsd50k_thresholds import independent_binary_metrics
from scripts.compare_yamnet_live_precision import paired_video_bootstrap
from scripts.build_live_ptq_candidates import closeness
import scripts.compare_yamnet_live_precision as comparison
from scripts.profile_yamnet_storage import flatbuffer_stats

OUT=ROOT/'reports/yamnet-int8-improved'
SOURCE=ROOT/'reports/live-thresholds'
OLD=ROOT/'reports/yamnet-int8-fp32-live'
BUNDLE=ROOT/'models/yamnet-live-improved-int8'


def reference_parity(adapter):
    path=Path(adapter_path(adapter))
    reference=tf.lite.Interpreter(model_path=str(path),num_threads=2,
         experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    reference.allocate_tensors()
    inp=reference.get_input_details()[0];out=reference.get_output_details()[0]
    samples=np.load(ROOT/'models/validation/yamnet-live-calibration/mel.npy',mmap_mode='r')
    errors=[]
    for j in np.unique(np.linspace(0,len(samples)-1,20).astype(int)):
        patch=samples[j:j+1]
        expected=adapter.infer(patch)
        reference.set_tensor(inp['index'],quantize(patch,inp));reference.invoke()
        actual=dequantize(reference.get_tensor(out['index'])[0],out)
        errors.append(float(np.max(np.abs(expected-actual))))
    return dict(calibration_patches=len(errors),max_absolute_error=max(errors),
                mean_patch_max_error=float(np.mean(errors)),runtime='TFLite BUILTIN_REF vs BUILTIN_WITHOUT_DEFAULT_DELEGATES; not ESP32')


def adapter_path(adapter):
    return BUNDLE/'yamnet-google-verified-int8.tflite'


def main():
    candidates=[]
    for name in ('ptq-development-results.json','convhead-development-results.json'):
        candidates.extend(json.loads((OUT/name).read_text()))
    candidates=[r for r in candidates if r['bytes']<=4200000 and 0<r['threshold']<1]
    candidates.sort(key=lambda r:(-r['validation_f1'],r['top5_union_mae']))
    best=candidates[0]
    old_frozen=json.loads((OLD/'frozen-thresholds.json').read_text())
    assert best['validation_f1']>old_frozen['models']['INT8']['validation_f1']
    model_dir=Path(best['model_dir'])
    candidate=model_dir/'yamnet-google-verified-int8.tflite'
    assert sha256(candidate)==best['model_sha256']
    assert sha256(OUT/'development'/best['recipe']/'validation-int8-scores.npy')==best['validation_scores_sha256']
    calibration=json.loads((OUT/'calibration.json').read_text())
    source=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    data=json.loads((SOURCE/'dataset.json').read_text())
    assert not {r['video_id'] for r in calibration['records']}&{r['video_id'] for rows in data.values() for r in rows}
    frozen=dict(created_utc=datetime.now(timezone.utc).isoformat(),selected=best,
                source_plan_sha256=sha256(SOURCE/'plan.json'),calibration_sha256=sha256(OUT/'calibration.json'),
                development_sha256={name:sha256(OUT/name) for name in ('ptq-development-results.json','convhead-development-results.json')},
                selection='Highest validation micro-F1, tie lower Top5-union MAE; no candidate test scores used',
                max_model_bytes=4200000,script_sha256=sha256(Path(__file__)))
    target=OUT/'frozen-candidate.json'
    if target.exists():
        old=json.loads(target.read_text());frozen['created_utc']=old['created_utc'];assert frozen==old
    else:target.write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    BUNDLE.mkdir(exist_ok=True)
    for name in ('yamnet-google-verified-int8.tflite','yamnet-google-verified-int8.json','yamnet_class_map.csv'):
        shutil.copy2(model_dir/name,BUNDLE/name)
    adapter=YamnetAdapter(BUNDLE)
    assert all(t['dtype'] not in (np.float16,np.float32,np.float64) for t in adapter.interpreter.get_tensor_details())
    parity=reference_parity(adapter)
    print('Frozen candidate: '+json.dumps(best),flush=True)
    print('Reference parity: '+json.dumps(parity),flush=True)
    prior=comparison.OUT;comparison.OUT=OUT/'final-test';comparison.OUT.mkdir(exist_ok=True)
    try:new=comparison.infer(adapter,'test',data['test'],source['window_counts']['test'],source)
    finally:comparison.OUT=prior
    scope=source['calibrated_indices']
    classes=[source['classes'][j] for j in scope]
    index={c.mid:c.index for c in adapter.labels};ix=[index[c['mid']] for c in classes]
    truth=np.load(SOURCE/'test-truth.npy')[:,scope]
    old=np.load(OLD/'test-int8-scores.npy',mmap_mode='r')
    fp32=np.load(SOURCE/'test-scores-0.npy',mmap_mode='r')
    old_results=json.loads((OLD/'results.json').read_text())
    old_threshold=old_frozen['models']['INT8']['threshold']
    fp_threshold=old_frozen['models']['FP32']['threshold']
    assert sha256(OLD/'test-int8-scores.npy')==old_results['int8_test_scores_sha256']
    assert sha256(SOURCE/'test-scores-0.npy')==json.loads((SOURCE/'results.json').read_text())['models']['YAMNet FP32']['test_scores_sha256']
    arrays={'Old INT8':old,'Improved INT8':new,'FP32':fp32}
    thresholds={'Old INT8':old_threshold,'Improved INT8':best['threshold'],'FP32':fp_threshold}
    speech=next(j for j,c in enumerate(classes) if c['mid']=='/m/09x0r')
    results=dict(models={},classes=classes,frozen_candidate_sha256=sha256(target),reference_parity=parity,
                 test_windows=len(truth),test_videos=source['file_counts']['test'],
                 source_truth_sha256=sha256(SOURCE/'test-truth.npy'),new_test_scores_sha256=sha256(OUT/'final-test/test-int8-scores.npy'))
    for name,raw in arrays.items():
        selected=metrics(truth,raw[:,ix],thresholds[name])
        direct=independent_binary_metrics(truth,raw[:,ix],thresholds[name])
        for k in ('precision','recall','f1'):
            np.testing.assert_allclose(selected['micro'][k],direct['micro'][k],rtol=0,atol=1e-12)
        results['models'][name]=dict(threshold=thresholds[name],metrics=selected,independent_counts=direct,
            speech=dict(**selected['per_class'][speech],AP=selected['AP'][speech],support=selected['support'][speech]),
            **closeness(fp32,raw))
    videos=[r['video_id'] for r in json.loads((SOURCE/'test-windows.json').read_text())]
    results['improvement_ci']=paired_video_bootstrap(truth,old[:,ix],new[:,ix],old_threshold,best['threshold'],videos)
    results['improvement_ci']['f1_difference']='Improved INT8 minus old INT8'
    results['remaining_gap_ci']=paired_video_bootstrap(truth,new[:,ix],fp32[:,ix],best['threshold'],fp_threshold,videos)
    results['remaining_gap_ci']['f1_difference']='FP32 minus improved INT8'
    result_path=OUT/'results.json';result_path.write_text(json.dumps(results,indent=2),encoding='utf-8')
    for name,h in source['model_weights_sha256'].items():assert sha256(ROOT/'models'/name)==h
    assert sha256(ROOT/'models/yamnet-google-verified-int8.tflite')==json.loads((OLD/'plan.json').read_text())['int8_weights_sha256']
    assert sha256(candidate)==best['model_sha256']==sha256(BUNDLE/candidate.name)
    stats=flatbuffer_stats(BUNDLE/candidate.name)
    deployment=dict(board='ESP32-S3 N16R8',model_file=candidate.name,model_sha256=best['model_sha256'],
                    model_bytes=best['bytes'],input_shape=[1,96,64],input_dtype='int8',
                    input_quantization=list(adapter.input['quantization']),
                    output_shape=[1,521],output_dtype='int8',output_quantization=list(adapter.output['quantization']),
                    validated_threshold=best['threshold'],
                    raw_int8_cutoff=math.ceil(best['threshold']/adapter.output['quantization'][0]+adapter.output['quantization'][1]),
                    calibrated_mids=[c['mid'] for c in classes],
                    frontend='16 kHz mono; periodic Hann 400; hop 160; magnitude FFT 512; 64 HTK mel bands 125..7500 Hz; log(mel + .001). Input quantization rounds to nearest, clips int8.',
                    source_context_seconds=.975,hop_seconds=.5,
                    static_graph=stats,board_tested=False,results_sha256=sha256(result_path),
                    limitation='Threshold quality evaluated for 103 classes on host. TFLM arena, ESP-NN operator/kernel parity and board latency not measured.')
    (BUNDLE/'deployment.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
    print(json.dumps({name:dict(threshold=r['threshold'],micro=r['metrics']['micro'],macro=r['metrics']['macro'],speech=r['speech'])
                      for name,r in results['models'].items()},indent=2),flush=True)


if __name__=='__main__':main()
