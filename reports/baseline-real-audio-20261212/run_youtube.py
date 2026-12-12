"""Frozen baseline inference on four user-selected, predeclared YouTube excerpts."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
import csv
import json
import hashlib
import subprocess
from pathlib import Path
from dataclasses import asdict
import numpy as np
import soundfile as sf
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.config import Settings
from src.audio import AudioBlock, WindowBuffer
from src.models.catalog import load_model
from src.models.manager import sha256
from src.live_thresholds import LiveThresholdPolicy

PLAN = [('speech','hnpCeH2Snl4',0,[0]), ('diesel','2Y33bTlAA-E',9965,[337,343]),
        ('drone','QO91wfmHPMo',0,[521]), ('nature','eKFTSSKCzWA',283,[282,286,287,106,107])]

def main():
    settings = Settings.load()
    before = json.loads((OUT/'integrity.json').read_text())['after']
    adapters = {p: load_model('extended_'+p, settings) for p in ('fp32','int8')}
    labels = adapters['fp32'].labels
    policy = LiveThresholdPolicy(settings)
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont, QFontDatabase
    import pyqtgraph as pg
    import pyqtgraph.exporters
    app = QApplication.instance() or QApplication([])
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/arial.ttf')
    app.setFont(QFont('Arial',10))
    pg.setConfigOptions(background='w', foreground='k')
    results = []
    for name, video_id, offset, expected in PLAN:
        folder = OUT/'youtube'/name
        media = folder/'source.mp4'
        # Codec decoding only. Resampling, mono and feature generation remain in the application.
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(media),'-t','30',
                        '-vn','-c:a','pcm_f32le',str(folder/'decoded.wav')], check=True)
        pcm, rate = sf.read(folder/'decoded.wav',dtype='float32',always_2d=True)
        assert len(pcm) > 0 and np.isfinite(pcm).all()
        buffer = WindowBuffer(settings.window_seconds, settings.hop_seconds)
        windows, _ = buffer.push(AudioBlock(pcm,rate,0))
        windows += buffer.finish()
        arrays, hashes, thresholds, timing = {}, [], {}, {}
        for w in windows:
            a, _ = adapters['fp32'].preprocess(w.samples,w.rate)
            b, _ = adapters['int8'].preprocess(w.samples,w.rate)
            assert np.array_equal(a,b)
            hashes.append(hashlib.sha256(a.tobytes()).hexdigest())
        for precision,adapter in adapters.items():
            predictions = [adapter.predict(w) for w in windows]
            arrays[precision] = np.stack([p.scores for p in predictions])
            thresholds[precision] = policy.decide(adapter,windows[0]).thresholds
            timing[precision] = {'preprocessing_ms_mean':float(np.mean([p.preprocessing_ms for p in predictions])),
                                 'inference_ms_mean':float(np.mean([p.inference_ms for p in predictions]))}
            assert arrays[precision].shape == (len(windows),522)
            assert np.isfinite(arrays[precision]).all()
        times = np.array([[w.start,w.end] for w in windows])
        np.savez_compressed(folder/'all522.npz',**arrays,times=times,
                            fp32_thresholds=thresholds['fp32'],int8_thresholds=thresholds['int8'])
        with (folder/'all522.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['precision','start_s','end_s']+[f'{c.index}:{c.mid}:{c.name}' for c in labels])
            for precision in arrays:
                writer.writerows([precision,*t,*s] for t,s in zip(times,arrays[precision]))
        changed = (arrays['fp32']>=thresholds['fp32']) != (arrays['int8']>=thresholds['int8'])
        with (folder/'decision_differences.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['start_s','end_s','index','mid','class','fp32','int8','fp32_threshold','int8_threshold'])
            for wi,ci in zip(*np.where(changed)):
                writer.writerow([*times[wi],ci,labels[ci].mid,labels[ci].name,arrays['fp32'][wi,ci],
                                 arrays['int8'][wi,ci],thresholds['fp32'][ci],thresholds['int8'][ci]])
        # Plot choice affects only presentation. Every score is saved above.
        selected=sorted(set([521]+expected+np.argsort(-np.maximum(arrays['fp32'].max(0),arrays['int8'].max(0)))[:4].tolist()))
        chart=pg.GraphicsLayoutWidget()
        chart.resize(1100,230*len(selected))
        chart.addLabel(f'{name}: source {offset}–{offset+30}s; frozen baseline; unverified acoustic labels')
        chart.nextRow()
        for ci in selected:
            plot=chart.addPlot(title=f'{ci}: {labels[ci].name}')
            plot.addLegend()
            for precision,color in [('fp32','#175ec2'),('int8','#cf6500')]:
                plot.plot(times[:,1]+offset,arrays[precision][:,ci],pen=pg.mkPen(color,width=2),name=precision.upper())
                plot.addItem(pg.InfiniteLine(pos=float(thresholds[precision][ci]),angle=0,
                             pen=pg.mkPen(color,style=pg.QtCore.Qt.PenStyle.DotLine)))
            plot.setYRange(-.02,1.02,padding=0)
            plot.setLabel('left','score')
            plot.setLabel('bottom','Source time at window end, seconds')
            plot.showGrid(x=True,y=True,alpha=.2)
            chart.nextRow()
        chart.show()
        app.processEvents()
        exporter=pg.exporters.ImageExporter(chart.scene())
        exporter.parameters()['width']=1400
        exporter.export(str(folder/'scores.png'))
        chart.close()
        info=json.loads((folder/'source.info.json').read_text(encoding='utf-8'))
        delta=arrays['int8']-arrays['fp32']
        wi,ci=np.unravel_index(np.abs(delta).argmax(),delta.shape)
        entry=dict(name=name,url=f'https://www.youtube.com/watch?v={video_id}',
                   source={k:info.get(k) for k in ['id','title','channel','upload_date','duration','license']},
                   source_start=offset,source_end=offset+len(pcm)/rate,duration=len(pcm)/rate,rate=rate,
                   channels=pcm.shape[1],windows=len(windows),final_window=times[-1].tolist(),
                   media_sha256=sha256(media),decoded_sha256=sha256(folder/'decoded.wav'),
                   pcm_sha256=hashlib.sha256(str((rate,pcm.shape)).encode()+pcm.tobytes()).hexdigest(),
                   features_identical=True,feature_sha256=hashes,acoustic_content_verified=False,
                   mean_absolute_difference=float(np.abs(delta).mean()),max_absolute_difference=float(np.abs(delta).max()),
                   max_difference_location=dict(start=float(times[wi,0]+offset),end=float(times[wi,1]+offset),
                                                index=int(ci),name=labels[ci].name,fp32=float(arrays['fp32'][wi,ci]),int8=float(arrays['int8'][wi,ci])),
                   changed_window_class_decisions=int(changed.sum()),
                   top1_disagreements=int((arrays['fp32'].argmax(1)!=arrays['int8'].argmax(1)).sum()),models={})
        for precision,scores in arrays.items():
            order=np.argsort(-scores.mean(0))[:5]
            relevant=sorted(set(expected+[521]+order.tolist()))
            entry['models'][precision]=dict(timing=timing[precision],
                top5_window_mean=[dict(index=int(i),name=labels[i].name,score=float(scores[:,i].mean())) for i in order],
                classes=[dict(index=int(i),name=labels[i].name,mean=float(scores[:,i].mean()),max=float(scores[:,i].max()),
                              above=int((scores[:,i]>=thresholds[precision][i]).sum()),threshold=float(thresholds[precision][i])) for i in relevant])
        (folder/'results.json').write_text(json.dumps(entry,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        results.append(entry)
        print(name,len(windows),entry['changed_window_class_decisions'],flush=True)
    after={p:sha256(Path(p) if Path(p).is_absolute() else ROOT/p) for p in before}
    assert before==after
    result=dict(settings=asdict(settings),models={p:a.metadata for p,a in adapters.items()},recordings=results,
                integrity_unchanged=True,software_errors=0,verified_acoustic_ground_truth=False)
    (OUT/'youtube-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

if __name__=='__main__':
    main()
