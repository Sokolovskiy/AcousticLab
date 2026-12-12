"""Compare production FP32 adapters on the same frozen real-audio corpus."""
import os, sys, json, csv, time, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import soundfile as sf
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.efficientat import EfficientATAdapter
from src.models.manager import sha256
from src.audio import AudioWindow
from src.dsp import resample
from src.research import latency_statistics


def normalized(s):
    return re.sub(r'[^a-z0-9]+','',s.lower())


def main():
    corpus=json.loads((ROOT/'reports/yamnet-real-audio/results.json').read_text(encoding='utf-8'))['recordings']
    out=ROOT/'reports/fp32-model-comparison';out.mkdir(exist_ok=True)
    adapters=[YamnetFP32Adapter(ROOT/'models'),EfficientATAdapter(ROOT/'models')]
    common=set(c.mid for c in adapters[0].labels)&set(c.mid for c in adapters[1].labels)
    maps=[{normalized(c.name):c for c in a.labels} for a in adapters]
    mapping={}
    for r in corpus:
        k=normalized(r['category'])
        if k in maps[0] and k in maps[1] and maps[0][k].mid==maps[1][k].mid:
            mapping[r['category']]=maps[0][k].mid
    first,sr=sf.read(corpus[0]['path'],dtype='float32')
    for a in adapters:
        for _ in range(3):a.predict(AudioWindow(first,sr,0,len(first)/sr))
    records=[];arrays={f'{i}_{mode}':[] for i in range(2) for mode in ['clip','live']}
    for index,r in enumerate(corpus):
        assert sha256(r['path'])==r['sha256']
        x,sr=sf.read(r['path'],dtype='float32');wave=resample(x,sr,16000)
        for mode,windows in [('clip',[(0,x,sr)]),('live',[(s/16000,wave[s:s+15600],16000) for s in range(0,len(wave)-15599,8000)])]:
            for start,chunk,rate in windows:
                predictions=[a.predict(AudioWindow(chunk,rate,start,start+len(chunk)/rate,index)) for a in adapters]
                row={'file':r['filename'],'category':r['category'],'mode':mode,'start':start,'end':start+len(chunk)/rate,'models':{}}
                tops=[]
                for i,(a,p) in enumerate(zip(adapters,predictions)):
                    arrays[f'{i}_{mode}'].append(p.scores)
                    top=int(p.top(1)[0]);shared=[c.index for c in a.labels if c.mid in common]
                    shared.sort(key=lambda j:-p.scores[j]);topmids=[a.labels[j].mid for j in shared[:5]];tops.append(topmids)
                    target=mapping.get(r['category'])
                    row['models'][a.name]={'top1':a.labels[top].name,'mid':a.labels[top].mid,'score':float(p.scores[top]),
                        'top5':[{'class':a.labels[j].name,'mid':a.labels[j].mid,'score':float(p.scores[j])} for j in p.top(5)],
                        'total_ms':p.total_ms,'preprocess_ms':p.preprocessing_ms,'inference_ms':p.inference_ms,
                        'target_mid':target,'target_hit1':a.labels[top].mid==target if target else None,
                        'target_hit5':target in [a.labels[j].mid for j in p.top(5)] if target else None}
                row.update(top1_common_agreement=tops[0][0]==tops[1][0],top5_common_overlap=len(set(tops[0])&set(tops[1]))/5)
                records.append(row)
        if (index+1)%5==0:print(f'Compared {index+1}/{len(corpus)} real recordings',flush=True)
    summary={}
    for mode in ['clip','live']:
        rows=[r for r in records if r['mode']==mode]
        summary[mode]={'samples':len(rows),'top1_common_agreement':float(np.mean([r['top1_common_agreement'] for r in rows])),
                      'top5_common_overlap':float(np.mean([r['top5_common_overlap'] for r in rows])), 'models':{}}
        for a in adapters:
            values=[r['models'][a.name] for r in rows];labeled=[r for r in values if r['target_mid']]
            summary[mode]['models'][a.name]={'latency':latency_statistics([v['total_ms'] for v in values]),
                'mapped_samples':len(labeled),'exact_label_hit1':float(np.mean([v['target_hit1'] for v in labeled])) if labeled else None,
                'exact_label_hit5':float(np.mean([v['target_hit5'] for v in labeled])) if labeled else None}
    result={'metadata':{a.name:a.metadata for a in adapters},'summary':summary,'mapping':mapping,'records':records,
            'method':'52 unchanged real recordings; full clips and 0.975 s windows / 0.5 s hop. Three warmups excluded.',
            'limitations':'Exact-name ESC mapping only, single-label retrieval subset; not full multi-label accuracy. Scores not calibrated across models. Overlapping windows correlated.'}
    (out/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    np.savez_compressed(out/'scores.npz',**{k:np.array(v) for k,v in arrays.items()})
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['file','mode','start','end','model','class','mid','score','total_ms'])
        for r in records:
            for model,v in r['models'].items():w.writerow([r['file'],r['mode'],r['start'],r['end'],model,v['top1'],v['mid'],v['score'],v['total_ms']])
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
