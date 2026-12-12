"""Read-only four-model diagnostic; no training, conversion, or asset edits."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys,json,csv,hashlib,platform
from pathlib import Path
from dataclasses import asdict
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.audio import AudioBlock,WindowBuffer
from src.config import Settings
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.yamnet_improved import ImprovedYamnetAdapter
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.models.manager import sha256
from src.live_thresholds import LiveThresholdPolicy

def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def fingerprints():
    files=[]
    for folder,patterns in [('src',['*.py']),('vendor/yamnet',['*.py']),('models',['*.tflite','*.h5','*.json','*.csv']),('profiles',['*.json']),('research/yamnet_extended/models',['*'])]:
        for pattern in patterns:
            files.extend(p for p in (ROOT/folder).rglob(pattern) if p.is_file())
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(set(files))}

def metric(a,b,times,labels):
    d=b[:,:521]-a[:,:521]; wi,ci=np.unravel_index(np.abs(d).argmax(),d.shape)
    return dict(mae=float(np.abs(d).mean()),rmse=float(np.sqrt((d*d).mean())),max_abs=float(np.abs(d).max()),
        mean_signed=float(d.mean()),p95_abs=float(np.percentile(np.abs(d),95)),
        top1_agreement=float(np.mean(a[:,:521].argmax(1)==b[:,:521].argmax(1))),
        changed_at_common_03=int(np.sum((a[:,:521]>=.3)!=(b[:,:521]>=.3))),
        max_location=dict(source_start=float(times[wi,0]),source_end=float(times[wi,1]),index=int(ci),name=labels[ci].name,left=float(a[wi,ci]),right=float(b[wi,ci])))

def main():
    before=fingerprints();save('integrity-before.json',before)
    settings=Settings.load();save('settings.json',asdict(settings))
    assert settings.window_seconds==.975 and settings.hop_seconds==.5
    models={'original_fp32':YamnetFP32Adapter(ROOT/'models'),'improved_int8':ImprovedYamnetAdapter(ROOT/'models'),
        'extended_fp32':ExtendedYamnetAdapter(ROOT/'research/yamnet_extended/models','fp32'),
        'extended_int8':ExtendedYamnetAdapter(ROOT/'research/yamnet_extended/models','int8')}
    labels=models['original_fp32'].labels
    for m in models.values(): assert [(c.mid,c.name) for c in m.labels[:521]]==[(c.mid,c.name) for c in labels]
    save('models.json',{k:m.metadata for k,m in models.items()})
    import tensorflow as tf
    save('environment.json',dict(python=sys.version,platform=platform.platform(),tensorflow=tf.__version__,numpy=np.__version__,delegates='TFLite BUILTIN_WITHOUT_DEFAULT_DELEGATES',threads=2))
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont,QFontDatabase
    import pyqtgraph as pg
    import pyqtgraph.exporters
    app=QApplication.instance() or QApplication([])
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/arial.ttf')
    app.setFont(QFont('Arial',10))
    pg.setConfigOptions(background='w',foreground='k')
    policy=LiveThresholdPolicy(settings)
    base=ROOT/'reports/baseline-real-audio-20261212/youtube'
    plan=[('speech',base/'speech',0,'hnpCeH2Snl4'),('diesel',base/'diesel',9965,'2Y33bTlAA-E'),
          ('nature',base/'nature',283,'eKFTSSKCzWA'),('motorcycle',OUT/'motorcycle',36,'5WfJgtn1uPo')]
    pairs=[('original_fp32','improved_int8'),('original_fp32','extended_fp32'),('original_fp32','extended_int8'),
           ('improved_int8','extended_int8'),('extended_fp32','extended_int8')]
    wanted=['Motorcycle','Engine','Vehicle','Speech','Idling','Car','Truck','Accelerating, revving, vroom','Water','Stream','Waterfall','Bird','Bird vocalization, bird call, bird song','Wind','Music']
    selected=[c.index for c in labels if c.name in wanted]
    result={}
    for name,folder,offset,vid in plan:
        pcm,rate=sf.read(folder/'decoded.wav',dtype='float32',always_2d=True)
        assert np.isfinite(pcm).all()
        buf=WindowBuffer(.975,.5);windows,_=buf.push(AudioBlock(pcm,rate,0));windows+=buf.finish()
        times=np.array([[w.start+offset,w.end+offset] for w in windows])
        arrays={};thresholds={};frontend=[];features=[];pcmhash=[];patchcounts=[]
        for w in windows:
            f,pad=models['improved_int8'].preprocess(w.samples,w.rate)
            for key in ['extended_fp32','extended_int8']:
                g,p=models[key].preprocess(w.samples,w.rate);assert np.array_equal(f,g) and p==pad
            official,_=models['original_fp32'].preprocess(w.samples,w.rate)
            assert official.shape==f.shape
            frontend.append(float(np.abs(official.numpy()-f).max()))
            features.append(f);patchcounts.append(len(f));pcmhash.append(hashlib.sha256(w.samples.tobytes()).hexdigest())
        for key,model in models.items():
            arrays[key]=np.stack([model.predict(w).scores for w in windows])
            thresholds[key]=np.stack([policy.decide(model,w).thresholds[:521] for w in windows])
        arrays['original_shared_mel']=np.stack([models['original_fp32'].infer(f) for f in features])
        assert all(np.isfinite(a).all() and a.shape[0]==len(windows) for a in arrays.values())
        np.savez_compressed(OUT/f'{name}-scores.npz',times=times,**arrays,**{k+'_thresholds':v for k,v in thresholds.items()})
        with (OUT/f'{name}-scores.csv').open('w',newline='',encoding='utf-8') as file:
            writer=csv.writer(file);writer.writerow(['model','source_start','source_end']+[f'{c.index}:{c.mid}:{c.name}' for c in labels])
            for k,a in arrays.items():
                writer.writerows([k,*t,*s[:521]] for t,s in zip(times,a))
        comparisons={a+'__'+b:metric(arrays[a],arrays[b],times,labels) for a,b in pairs}
        comparisons['shared_original__extended_fp32']=metric(arrays['original_shared_mel'],arrays['extended_fp32'],times,labels)
        comparisons['native_original__shared_original']=metric(arrays['original_fp32'],arrays['original_shared_mel'],times,labels)
        with (OUT/f'{name}-per-class.csv').open('w',newline='',encoding='utf-8') as file:
            wr=csv.writer(file);wr.writerow(['left','right','index','mid','name','left_mean','right_mean','mean_delta','mae','max_abs','left_above_03','right_above_03'])
            for left,right in pairs:
                a,b=arrays[left][:,:521],arrays[right][:,:521]
                for c in labels:
                    d=b[:,c.index]-a[:,c.index]
                    wr.writerow([left,right,c.index,c.mid,c.name,float(a[:,c.index].mean()),float(b[:,c.index].mean()),float(d.mean()),float(np.abs(d).mean()),float(np.abs(d).max()),int(sum(a[:,c.index]>=.3)),int(sum(b[:,c.index]>=.3))])
        info=json.loads((folder/'source.info.json').read_text(encoding='utf-8'))
        summary={}
        for k,a in arrays.items():
            order=np.argsort(-a[:,:521].mean(0))[:8]
            summary[k]=dict(top8=[dict(index=int(i),name=labels[i].name,mean=float(a[:,i].mean())) for i in order],
                classes={labels[i].name:dict(mean=float(a[:,i].mean()),min=float(a[:,i].min()),max=float(a[:,i].max()),above03=int(sum(a[:,i]>=.3)),
                    above_policy=int(sum(a[:,i]>=thresholds[k][:,i])) if k in thresholds else None,
                    threshold_values=sorted(set(thresholds[k][:,i].tolist())) if k in thresholds else []) for i in selected})
        e=dict(url=f'https://www.youtube.com/watch?v={vid}',source_start=offset,source_end=offset+len(pcm)/rate,title=info.get('title'),
            rate=rate,channels=pcm.shape[1],duration=len(pcm)/rate,windows=len(windows),decoded_sha256=sha256(folder/'decoded.wav'),
            pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),window_pcm_sha256=pcmhash,patch_counts=patchcounts,
            frontend_max_abs=max(frontend),comparisons=comparisons,models=summary,acoustic_ground_truth_verified=False)
        # Exact check against prior Extended diagnostics, if available; not reused inference.
        if (folder/'all522.npz').exists():
            old=np.load(folder/'all522.npz')
            e['prior_extended_reproduction']={k:float(np.abs(arrays['extended_'+k]-old[k]).max()) for k in ['fp32','int8']}
        result[name]=e;save('results.json',result)
        chart=pg.GraphicsLayoutWidget();plotclasses={'speech':['Speech','Music','Engine','Vehicle'],
            'diesel':['Engine','Idling','Vehicle','Speech'], 'nature':['Water','Stream','Bird','Speech'],
            'motorcycle':['Motorcycle','Engine','Vehicle','Speech','Accelerating, revving, vroom']}[name]
        chart.resize(1200,235*len(plotclasses));chart.addLabel(f'{name} | native PCM windows 0.975s / hop 0.5s | source time');chart.nextRow()
        for cls in plotclasses:
            ci=next(c.index for c in labels if c.name==cls)
            plot=chart.addPlot(title=cls);plot.addLegend()
            for k,color in zip(models,['#175ec2','#bd6100','#12834b','#bd2396']):
                plot.plot(times[:,1],arrays[k][:,ci],pen=pg.mkPen(color,width=2),name=k)
            plot.addItem(pg.InfiniteLine(pos=.3,angle=0,pen=pg.mkPen('#777777',style=pg.QtCore.Qt.PenStyle.DotLine)))
            plot.setYRange(-.02,1.02,padding=0);plot.setLabel('left','Raw sigmoid score');plot.setLabel('bottom','Source window end, seconds');plot.showGrid(x=True,y=True,alpha=.2);chart.nextRow()
        chart.show();app.processEvents();export=pg.exporters.ImageExporter(chart.scene());export.parameters()['width']=1400;export.export(str(OUT/f'{name}-scores.png'));chart.close()
        print(name,'windows',len(windows),'comparisons',comparisons,flush=True)
    after=fingerprints();changed=[p for p in before if before[p]!=after.get(p)]
    save('integrity-after.json',dict(files=len(before),changed=changed,hashes=after));assert not changed
    save('content-verification.json',dict(acoustic_ground_truth_verified=False,independent_listening=False,
        motorcycle_audio_track_present=True,video_tool_frames_error='The video could not be read or decoded',
        reason='Audio perception unavailable in this session; user labels and metadata are not acoustic ground truth'))
    print('DONE; protected files unchanged:',len(before),flush=True)

if __name__=='__main__':main()
