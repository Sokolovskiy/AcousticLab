"""Audit existing evidence and replay bounded paths without modifying production code."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OLD = ROOT / 'research/independent_extended_20261212/run-01'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/independent_extended_20261212/deps'))
sys.dont_write_bytecode = True
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def snapshot():
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    selected = {ROOT / p for p in paths if p and not p.startswith('research/classification_error_audit/')}
    for folder in ('models', 'research', 'reports'):
        for p in (ROOT / folder).rglob('*'):
            if HERE in p.parents or any(part.startswith('deps') or part in ('__pycache__', 'build', 'managed_components') for part in p.parts):
                continue
            if p.is_file() and p.suffix in ('.tflite', '.h5', '.npz', '.npy'):
                selected.add(p)
    settings = Path(os.environ['LOCALAPPDATA']) / 'AcousticModelLab/settings.json'
    selected.add(settings)
    return {str(p): digest(p) for p in sorted(selected)}


def delta(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return dict(mae=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()), rmse=float(np.sqrt((d*d).mean())))


def main():
    target = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'run-01')
    target.mkdir(exist_ok=False)
    before = snapshot()
    write(target / 'protected-before.json', before)
    import tensorflow as tf
    import soundfile as sf
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PySide6.QtWidgets import QApplication
    from src.audio import AudioBlock, AudioWindow, WindowBuffer, CaptureSource, LatestQueue
    from src.config import Settings
    from src.dsp import resample, mono
    from src.engine import InferenceWorker
    from src.models.yamnet import patches, quantize, dequantize
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    from src.models.yamnet_extended import ExtendedYamnetAdapter, ExperimentalExtendedYamnetAdapter
    from src.models.base import Prediction
    from src.ui.widgets import ModelPanel
    from scripts.fsd50k_data import open_eval

    plan = read(OLD / 'plan.json')
    fp = YamnetFP32Adapter(ROOT / 'models')
    models = {'Original_FP32': fp,
              'extended_fp32': ExtendedYamnetAdapter(ROOT / 'research/yamnet_extended/models', 'fp32'),
              'extended_fp16': ExperimentalExtendedYamnetAdapter(ROOT / 'research/extended_formats_20261212/runs/extended-04', 'Extended_FP16', manual_selection=True),
              'extended_int8': ExtendedYamnetAdapter(ROOT / 'research/yamnet_extended/models', 'int8'),
              'extended_int16x8': ExperimentalExtendedYamnetAdapter(ROOT / 'research/extended_formats_20261212/runs/extended-04', 'Extended_INT16x8', manual_selection=True),
              'extended_qat_int8': ExperimentalExtendedYamnetAdapter(ROOT / 'research/extended_formats_20261212/runs/extended-04', 'Extended_QAT_INT8', manual_selection=True)}
    contracts = {}
    for name, adapter in models.items():
        assert adapter.labels[:521] == fp.labels
        assert digest(plan['models'][name]['path']) == plan['models'][name]['sha256']
        if name == 'Original_FP32':
            contracts[name] = dict(input_dtype='float32', output_dtype='float32', activation='sigmoid', sha256=plan['models'][name]['sha256'])
            continue
        def detail(d):
            return dict(shape=d['shape'].tolist(), dtype=np.dtype(d['dtype']).name, quantization=list(d['quantization']), scales=d['quantization_parameters']['scales'].tolist(), zero_points=d['quantization_parameters']['zero_points'].tolist())
        ops = [op['op_name'] for op in adapter.interpreter._get_ops_details()]
        assert 'LOGISTIC' in ops and 'SOFTMAX' not in ops
        contracts[name] = dict(input=detail(adapter.input), output=detail(adapter.output), logistic_count=ops.count('LOGISTIC'), softmax_count=ops.count('SOFTMAX'), sha256=plan['models'][name]['sha256'])
    write(target / 'tensor-contracts.json', contracts)

    # Cover each requested category with a real positive annotation; prefer saved errors.
    names = ['Speech', 'Music', 'Bird vocalization, bird call, bird song', 'Water', 'Walk, footsteps', 'Computer keyboard', 'Vacuum cleaner', 'Printer', 'Door', 'Sawing']
    errors = read(OLD / 'errors/counterexamples.json')
    selection = []
    for label in names:
        ix = next(c.index for c in fp.labels if c.name == label)
        candidates = [i for i,r in enumerate(plan['records']) if ix in r['expected'] and r['dataset'] == 'FSD50K']
        if not candidates:
            candidates = [i for i,r in enumerate(plan['records']) if ix in r['expected']]
        if not candidates:
            raise ValueError('No historical positive annotation for '+label)
        saved = [e['source_index'] for e in errors if label in e['expected'] and e['source_index'] in candidates]
        selection.append((label, saved[0] if saved else candidates[0], ix))
    archive, stream = open_eval()
    app = QApplication.instance() or QApplication([])
    replay, cases, rows, inputs = [], [], [], []
    raw_replay = {}
    for label, index, label_index in selection:
        r = plan['records'][index]
        raw = archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav") if r['dataset']=='FSD50K' else Path(r['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r['sha256']
        pcm, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        assert hashlib.sha256(str((rate,pcm.shape)).encode()+pcm.tobytes()).hexdigest()==r['decoded_pcm_sha256']
        x = resample(pcm, rate, 48000)
        saved = np.load(OLD / 'windows' / f'{index:04d}.npz')
        buffer = WindowBuffer(.975, .5)
        windows = []
        for start in range(0, len(x), 2400):
            windows.extend(buffer.push(AudioBlock(x[start:start+2400], 48000, start))[0])
        short_tail = not windows
        if short_tail:
            windows = buffer.finish()
        assert len(windows) == len(saved['starts'])
        for j,w in enumerate(windows):
            np.testing.assert_array_equal(w.samples, x[round(w.start*48000):round(w.start*48000)+46800])
            np.testing.assert_array_equal(patches(w.samples, w.rate)[0][0], saved['mel'][j])
        w = windows[0]
        official, _ = fp.preprocess(w.samples, w.rate)
        custom, _ = patches(w.samples, w.rate)
        raw_replay[f'{index}_official_mel']=official.numpy()
        raw_replay[f'{index}_numpy_mel']=custom
        front = delta(official.numpy(), custom)
        inputs.append(dict(category=label, source_index=index, windows=len(windows), short_clip_requires_finish=short_tail, pcm_buffer_max_abs=0., historical_mel_max_abs=0., official_vs_numpy_mel=front,
                           official_vs_numpy_fp32_scores=delta(fp.infer(official), fp.infer(custom)), peak=float(np.abs(pcm).max()), rms=float(np.sqrt(np.mean(pcm**2)))))
        means = {n: saved[n].mean(axis=0) for n in models}
        case = dict(category=label, dataset=r['dataset'], source_index=index, source_id=r['source_id'], expected=[fp.labels[i].name for i in r['expected']], source_url=r['source_url'], license=r['license'], audio_sha256=r['sha256'], raw_npz=str((OLD/'windows'/f'{index:04d}.npz').relative_to(ROOT)), models={})
        for name, adapter in models.items():
            direct = adapter.predict(w)
            done = threading.Event()
            result, failures = [], []
            worker = InferenceWorker(adapter, lambda p: (result.append(p), done.set()), lambda e: (failures.append(e), done.set()))
            worker.submit(w)
            assert done.wait(30), name
            worker.close()
            assert not failures, failures
            np.testing.assert_array_equal(direct.scores, result[0].scores)
            raw_replay[f'{index}_{name}_direct']=direct.scores
            raw_replay[f'{index}_{name}_worker']=result[0].scores
            p = Prediction(adapter.name, w, means[name], 0, 0, 1, direct.mel)
            panel = ModelPanel(name, '#22c7e6', Settings())
            panel.set_adapter(adapter)
            panel.set_prediction(p)
            decision = panel.detection_policy.decide(adapter,w)
            order = p.top(len(adapter.labels))
            accepted = order[decision.accepted(p.scores)[order]]
            expected_visible = accepted[:5]
            visible = [panel.results.item(k,0).text() for k in range(panel.results.rowCount())]
            assert visible == [adapter.labels[i].name for i in expected_visible]
            for k,ix in enumerate(expected_visible):
                assert float(panel.results.item(k,1).text()) == round(float(p.scores[ix]),4)
            expected = r['expected']
            rank = int(np.flatnonzero(order == label_index)[0])+1
            case['models'][name] = dict(target_score=float(means[name][label_index]), target_rank=rank, target_accepted=bool(decision.accepted(p.scores)[label_index]), target_visible=label in visible, top1=adapter.labels[int(order[0])].name, top5=[dict(label=adapter.labels[i].name,score=float(p.scores[i])) for i in order[:5]], accepted_count=len(accepted), top5_omitted_accepted=max(0,len(accepted)-5))
            replay.append(dict(category=label, model=name, worker_vs_direct=delta(direct.scores,result[0].scores), current_vs_historical=delta(direct.scores,saved[name][0]), score_sum=float(direct.scores.sum()), visible=visible))
            rows.append(dict(category=label, model=name, **delta(saved[name][:,:521],saved['extended_fp32'][:,:521]), target_score=float(means[name][label_index]), target_rank=rank))
            if name != 'Original_FP32' and np.issubdtype(adapter.input['dtype'],np.integer):
                value=custom[0][None]
                q=quantize(value,adapter.input)
                raw_replay[f'{index}_{name}_input']=q
                scale,zero=adapter.input['quantization']
                limits=np.iinfo(q.dtype)
                manual=np.clip(np.rint(value/scale+zero),limits.min,limits.max).astype(q.dtype)
                np.testing.assert_array_equal(q,manual)
                native=saved['native_'+name]
                np.testing.assert_array_equal(dequantize(native,adapter.output),saved[name])
                case['models'][name]['input_clipped_fraction']=float(np.mean((value/scale+zero<limits.min-.5)|(value/scale+zero>limits.max+.5)))
            panel.close()
        cases.append(case)
        fig,axes=plt.subplots(4,1,figsize=(12,11),layout='constrained')
        step=max(1,len(x)//16000)
        axes[0].plot(np.arange(0,len(x),step)/48000,x[::step],linewidth=.5)
        axes[0].set(title=f'{label} — FSD50K {r["source_id"]}',ylabel='PCM amplitude')
        axes[1].imshow(saved['mel'][0].T,origin='lower',aspect='auto',extent=(0,.975,0,64))
        axes[1].set(ylabel='Mel band',title='First window: actual model log-Mel')
        chosen=list(dict.fromkeys([label_index]+[int(i) for i in np.argsort(-means['Original_FP32'])[:3]]))
        for ix in chosen:
            axes[2].plot(saved['starts']+.975,saved['Original_FP32'][:,ix],label=fp.labels[ix].name)
        axes[2].legend(fontsize=8); axes[2].set(ylabel='Original FP32 score')
        for name in models:
            axes[3].plot(saved['starts']+.975,saved[name][:,label_index],label=name)
        axes[3].legend(fontsize=8); axes[3].set(xlabel='Window end (s)',ylabel=f'{label} score')
        fig.savefig(target/f'case-{index:04d}.png',dpi=110); plt.close(fig)
        print('Audited',label,index,flush=True)
    archive.close(); stream.close()
    write(target/'preprocessing.json', inputs)
    write(target/'replay.json', replay)
    write(target/'counterexamples.json', cases)
    np.savez_compressed(target/'replay-tensors.npz',**raw_replay)
    with (target/'deviations.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    # Independent controlled PCM checks include decoding, anti-phase mixing and timeline resets.
    synthetic=[]
    for rate in (16000,32000,44100,48000,96000):
        t=np.arange(round(rate*1.975))/rate
        signal=(.25*np.sin(2*np.pi*997*t)).astype(np.float32)
        pcm=np.column_stack([signal,signal*.5])
        buffer=WindowBuffer(.975,.5); windows=[]
        for start in range(0,len(pcm),round(rate*.05)):
            windows+=buffer.push(AudioBlock(pcm[start:start+round(rate*.05)],rate,start))[0]
        for w in windows:
            start=round(w.start*rate)
            np.testing.assert_array_equal(patches(w.samples,rate)[0],patches(pcm[start:start+round(.975*rate)],rate)[0])
        b=io.BytesIO(); sf.write(b,signal,rate,format='WAV',subtype='PCM_16'); b.seek(0)
        decoded,_=sf.read(b,dtype='float32')
        assert np.max(np.abs(decoded-signal)) <= 1/32768+1e-7
        synthetic.append(dict(rate=rate,windows=len(windows),live_offline_mel_max_abs=0.,pcm16_max_abs=float(np.max(np.abs(decoded-signal)))))
    signal=np.linspace(-.8,.8,46800,dtype=np.float32)
    assert not mono(np.column_stack([signal,-signal])).any()
    delivered=[]; capture=CaptureSource(delivered.append,rate=48000)
    capture._deliver(signal[:2400,None]); capture._deliver(signal[2400:4800,None],overflow=True)
    assert delivered[1].epoch==1 and delivered[1].discontinuity
    buffer=WindowBuffer(.975,.5)
    buffer.push(AudioBlock(signal[:24000],48000,0))
    reset,gap=buffer.push(AudioBlock(signal[:24000],48000,48000,1))
    assert gap and not reset
    queue=LatestQueue(1); queue.put(delivered[0]); queue.put(delivered[1])
    assert queue.dropped==1 and queue.dropped_samples==2400
    write(target/'controlled-pcm.json',dict(rates=synthetic,antiphase_cancels=True,overflow_epoch_reset=True,gap_resets_buffer=True,queue_drop_accounting=True))
    environment=dict(python=sys.version,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},selection_rule='First saved counterexample with exact positive label, otherwise first FSD positive; descriptive only')
    write(target/'environment.json',environment)
    after=snapshot()
    assert before==after, 'Protected artifacts changed'
    write(target/'integrity.json',dict(unchanged=True,protected_count=len(before),before_sha256=digest(target/'protected-before.json')))
    references={OLD/'plan.json',OLD/'errors/counterexamples.json',OLD/'errors/confirmed-counterexamples.json',OLD/'errors/ambiguous-counterexamples.json',OLD/'errors/numerical-deviations.json',OLD/'metrics.json',target/'replay-tensors.npz'}
    references.update(OLD/'windows'/f'{i:04d}.npz' for _,i,_ in selection)
    write(target/'evidence-manifest.json',[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p),purpose='Replay tensors' if p.name=='replay-tensors.npz' else 'Existing audit input; retained in original location',backup_status='Independent backup unconfirmed',restore='Run audit.py with a fresh directory and exact dependencies' if p.name=='replay-tensors.npz' else 'Exact local artifact required; see original study manifests') for p in sorted(references)])
    write(target/'output-sha256.json',{p.name:digest(p) for p in sorted(target.iterdir()) if p.is_file()})
    print('PASS: replay, tensor contracts, quantization, UI, controlled PCM, integrity',flush=True)


if __name__=='__main__':
    main()
