"""Read-only checks of original releases, prior metric arithmetic, window boundaries."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import soundfile as sf
from src.models.yamnet import YamnetAdapter,patches
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.manager import sha256
from src.models.base import load_labels
from src.config import Settings
from src.live_thresholds import LiveThresholdPolicy
parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True)
OUT=Path(parser.parse_args().output).resolve()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(n,v):
    with (OUT/n).open('x',encoding='utf-8') as f: json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    original=YamnetFP32Adapter(ROOT/'models')
    improved=YamnetAdapter(ROOT/'models/yamnet-live-improved-int8',threads=2,variant='verified'); improved.name='YAMNet INT8'
    mel=np.load(OUT/'fresh_features.npz')['mel']; baseline=np.load(OUT/'fresh_scores.npz')
    inventory=[]; comparisons={}; outputs={}
    for name,adapter,path,p in [('original_fp32',original,ROOT/'models/yamnet-reference.h5','fp32'),
                               ('improved_int8',improved,ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite','int8')]:
        if p=='fp32': values=np.concatenate([original.forward(mel[i:i+32]).numpy() for i in range(0,len(mel),32)])
        else: values=np.array([adapter.infer(m[None]) for m in mel])
        outputs[name]=values; delta=np.abs(values-baseline['baseline_'+p][:,:521])
        comparisons[name]=dict(against='Extended baseline '+p,windows=len(mel),max_abs_error=float(delta.max()),
            mae=float(delta.mean()),top1_agreement=float(np.mean(values.argmax(1)==baseline['baseline_'+p][:,:521].argmax(1))),
            scope='Identical mel patches; standard FP32 official frontend checked separately')
        decision=LiveThresholdPolicy(Settings.load()).decide(adapter,type('Context',(),dict(rate=48000,start=0,end=.975))())
        inventory.append(dict(name=name,path=str(path),sha256=sha256(path),classes=521,metadata=adapter.metadata,
            policy_thresholds=np.unique(decision.thresholds).tolist(),policy_note=decision.note))
    write('standard_models.json',dict(inventory=inventory,comparisons=comparisons))
    np.savez_compressed(OUT/'standard_model_scores.npz',**outputs)
    frontend=[]
    for path,seconds in [(ROOT/'models/speech_whistling2.wav',.975),
                         (ROOT/'research/yamnet_extended/datasets/raw/DRONE_007.wav',.975),
                         (ROOT/'research/yamnet_extended/datasets/processed/DRONE_007.wav',.975)]:
        if not path.exists():
            candidates=list((ROOT/'research/yamnet_extended/datasets').rglob(path.name)); path=next((p for p in candidates if 'processed' not in p.parts),path)
        if not path.exists(): continue
        x,rate=sf.read(path,dtype='float32',always_2d=True); x=x[:round(seconds*rate)]
        a,pad=patches(x,rate); b,officialpad=original.preprocess(x,rate); b=np.asarray(b)
        frontend.append(dict(path=str(path),rate=rate,source_samples=len(x),patches=len(a),padding_seconds=pad,
            official_patches=len(b),official_padding_seconds=officialpad,max_abs_mel_error=float(np.max(np.abs(a-b))) if a.shape==b.shape else None))
    for rate in (16000,44100,48000,96000):
        a,pad=patches(np.zeros(round(.975*rate),np.float32),rate)
        frontend.append(dict(synthetic=True,rate=rate,source_samples=round(.975*rate),patches=len(a),padding_seconds=pad))
    write('standard_frontend_check.json',frontend)
    plan=read(ROOT/'reports/live-thresholds/plan.json'); truth=np.load(ROOT/'reports/live-thresholds/test-truth.npy')[:,plan['calibrated_indices']].astype(bool)
    labels=load_labels(ROOT/'models/yamnet_class_map.csv'); native={l.mid:l.index for l in labels}
    ix=[native[plan['classes'][j]['mid']] for j in plan['calibrated_indices']]
    prior=read(ROOT/'reports/yamnet_extended/original_results.json'); arrays=np.load(ROOT/'reports/yamnet_extended/original_scores.npz'); checks={}
    for name,values in arrays.items():
        threshold=prior['models'][name]['threshold']; pred=values[:,ix]>=threshold
        tp=int((pred&truth).sum()); fp=int((pred&~truth).sum()); fn=int((~pred&truth).sum())
        checks[name]=dict(tp=tp,fp=fp,fn=fn,micro_f1=2*tp/(2*tp+fp+fn),
            recorded_micro_f1=prior['models'][name]['micro']['f1'],
            counts_match=all(v==prior['models'][name][k] for k,v in [('TP',tp),('FP',fp),('FN',fn)]))
    write('prior_old_class_metric_arithmetic.json',dict(results=checks,windows=len(truth),classes=len(ix),
        limitation='Cached score arithmetic verified; full 6768-window inference not repeated. No independent Drone ground truth in AudioSet labels.'))
    # Static comparison of the FP32 frozen constants, excluding the intentional Drone FC row.
    from tensorflow.lite.python import schema_py_generated as schema
    base=ROOT/'research/yamnet_extended/models/yamnet_extended_fp32.tflite'
    def graph(p): return schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(p.read_bytes(),0))
    a=graph(base); ag=a.subgraphs[0]; fc=next(op for op in ag.operators if a.operatorCodes[op.opcodeIndex].builtinCode==schema.BuiltinOperator.FULLY_CONNECTED)
    audits={}
    for c in ('0.01','0.1','1'):
        b=graph(ROOT/f'research/drone_only_v3/runs/public-20261212/candidates/C-{c}/yamnet_extended_fp32.tflite'); bg=b.subgraphs[0]; changes=[]; checked=0
        for i,(ta,tb) in enumerate(zip(ag.tensors,bg.tensors)):
            da=a.buffers[ta.buffer].data; db=b.buffers[tb.buffer].data
            if da is None and db is None: continue
            checked+=1
            if i in (int(fc.inputs[1]),int(fc.inputs[2])):
                da=np.frombuffer(da.tobytes(),np.float32).reshape(ta.shape)[:521]
                db=np.frombuffer(db.tobytes(),np.float32).reshape(tb.shape)[:521]
            if not np.array_equal(da,db): changes.append(i)
        audits[c]=dict(constant_tensors_checked=checked,old_constant_tensors_changed=changes,
            tensor_counts_equal=len(ag.tensors)==len(bg.tensors),scope='TFLite constant bytes; Drone classifier row excluded')
    write('fp32_constant_audit.json',audits)
    print('Supplement complete',comparisons,checks,flush=True)
if __name__=='__main__': main()
