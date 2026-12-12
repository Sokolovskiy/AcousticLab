"""Local provenance inventory and explicitly non-independent baseline diagnostics."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import sys
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter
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

def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def main():
    extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac', '.wma', '.aiff', '.opus'}
    rows = []
    for path in sorted(ROOT.rglob('*')):
        if '.venv' in path.parts or not path.is_file() or path.suffix.lower() not in extensions:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith('models/validation/'):
            evidence = 'Existing validation/calibration corpus; docs/yamnet-real-audio-validation.md; reports/live-thresholds/plan.json'
        elif rel.startswith('research/yamnet_extended/datasets/'):
            evidence = 'research/yamnet_extended/datasets/datasets_manifest.csv'
        elif rel.startswith('research/drone_only_v3/data/'):
            evidence = 'research/drone_only_v3/runs/public-20261212/manifest.json; reports/baseline-recovery-20261212/evaluation-audit.json'
        elif rel.startswith('reports/yamnet_extended/offline_comparison/'):
            evidence = 'reports/yamnet_extended/offline_comparison/provenance.json'
        elif rel.startswith('reports/yamnet_extended/youtube-'):
            evidence = 'reports/yamnet_extended/youtube-DUTQkbuzxtk/results.json'
        elif rel in ('models/metro_station-paris.wav', 'models/speech_whistling2.wav'):
            evidence = 'docs/model-verification.json; docs/yamnet-real-audio-validation.md'
        else:
            evidence = 'Unknown provenance; requires verification before independent test'
        rows.append(dict(path=rel, bytes=path.stat().st_size, evidence=evidence,
                         eligible=False, reason='Previously used corpus' if not evidence.startswith('Unknown') else 'Unverified'))
    with (OUT / 'audio_inventory.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = Settings.load()
    protected = ['src/audio.py', 'src/dsp.py', 'src/models/yamnet.py', 'src/models/yamnet_extended.py',
                 'src/live_thresholds.py', 'models/registry.json', 'profiles/live-thresholds.json',
                 'research/yamnet_extended/models/model_metadata.json',
                 'research/yamnet_extended/models/yamnet_extended_class_map.csv',
                 'research/yamnet_extended/models/yamnet_extended_fp32.tflite',
                 'research/yamnet_extended/models/yamnet_extended_int8.tflite']
    before = {p: sha256(ROOT / p) for p in protected}
    before[str(Settings.default_path())] = sha256(Settings.default_path())
    adapters = {p: load_model('extended_' + p, settings) for p in ('fp32', 'int8')}
    labels = adapters['fp32'].labels
    assert labels == adapters['int8'].labels and len(labels) == 522
    policy = LiveThresholdPolicy(settings)
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont, QFontDatabase
    import pyqtgraph as pg
    import pyqtgraph.exporters
    app = QApplication.instance() or QApplication([])
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/arial.ttf')
    app.setFont(QFont('Arial',10))
    pg.setConfigOptions(background='w', foreground='k')
    results = []
    for name in ('metro_station-paris.wav', 'speech_whistling2.wav'):
        path = ROOT / 'models' / name
        pcm, rate = sf.read(path, dtype='float32', always_2d=True)
        assert np.isfinite(pcm).all()
        buffer = WindowBuffer(settings.window_seconds, settings.hop_seconds)
        windows, _ = buffer.push(AudioBlock(pcm, rate, 0))
        # Retain source rate as FileSource does; use the existing finish contract.
        windows += buffer.finish()
        arrays = {}
        thresholds = {}
        feature_hashes = []
        for window in windows:
            features, _ = adapters['fp32'].preprocess(window.samples, window.rate)
            other, _ = adapters['int8'].preprocess(window.samples, window.rate)
            assert np.array_equal(features, other)
            feature_hashes.append(hashlib.sha256(features.tobytes()).hexdigest())
        for precision, adapter in adapters.items():
            arrays[precision] = np.stack([adapter.predict(w).scores for w in windows])
            thresholds[precision] = policy.decide(adapter, windows[0]).thresholds
            assert arrays[precision].shape == (len(windows), 522)
        times = np.array([[w.start, w.end] for w in windows])
        np.savez_compressed(OUT / (path.stem + '-all522.npz'), **arrays, times=times,
                            fp32_thresholds=thresholds['fp32'], int8_thresholds=thresholds['int8'])
        with (OUT / (path.stem + '-all522.csv')).open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['precision', 'start_s', 'end_s'] + [f'{c.index}:{c.mid}:{c.name}' for c in labels])
            for precision in arrays:
                writer.writerows([precision, *t, *s] for t, s in zip(times, arrays[precision]))
        diff = arrays['int8'] - arrays['fp32']
        changed = (arrays['fp32'] >= thresholds['fp32']) != (arrays['int8'] >= thresholds['int8'])
        selected = sorted(set([521] + np.argsort(-np.maximum(arrays['fp32'].max(0), arrays['int8'].max(0)))[:4].tolist()))
        chart = pg.GraphicsLayoutWidget()
        chart.resize(1100, 240 * len(selected))
        chart.addLabel(name + ' — previously used audio; diagnostic only', col=0)
        chart.nextRow()
        for index in selected:
            ax = chart.addPlot(title=labels[index].name)
            ax.addLegend()
            for precision, color in [('fp32', '#175ec2'), ('int8', '#cf6500')]:
                ax.plot(times[:, 1], arrays[precision][:, index], pen=pg.mkPen(color, width=2), name=precision.upper())
                ax.addItem(pg.InfiniteLine(pos=float(thresholds[precision][index]), angle=0,
                           pen=pg.mkPen(color, style=pg.QtCore.Qt.PenStyle.DotLine)))
            ax.setYRange(-.02, 1.02, padding=0)
            ax.setLabel('left', 'score')
            ax.setLabel('bottom', 'Window end, seconds; final partial window included')
            ax.showGrid(x=True, y=True, alpha=.2)
            chart.nextRow()
        chart.show()
        app.processEvents()
        exporter = pg.exporters.ImageExporter(chart.scene())
        exporter.parameters()['width'] = 1400
        exporter.export(str(OUT / (path.stem + '-scores.png')))
        chart.close()
        entry = dict(file=name, sha256=sha256(path), rate=rate, channels=pcm.shape[1],
                     duration=len(pcm)/rate, windows=len(windows), final_window=times[-1].tolist(),
                     independent=False, acoustic_content_verified=False, pcm_finite=True,
                     identical_features=True, feature_sha256=feature_hashes,
                     mean_absolute_difference=float(np.abs(diff).mean()),
                     max_absolute_difference=float(np.abs(diff).max()),
                     changed_window_class_decisions=int(changed.sum()),
                     top1_disagreements=int((arrays['fp32'].argmax(1) != arrays['int8'].argmax(1)).sum()), models={})
        for precision, scores in arrays.items():
            order = np.argsort(-scores.mean(0))[:5]
            entry['models'][precision] = dict(top5_window_mean=[dict(index=int(i), name=labels[i].name, score=float(scores[:, i].mean())) for i in order],
                drone_max=float(scores[:, 521].max()), drone_above=int((scores[:,521] >= thresholds[precision][521]).sum()))
        results.append(entry)
    after = {p: sha256(Path(p) if Path(p).is_absolute() else ROOT / p) for p in before}
    assert before == after
    write('integrity.json', dict(before=before, after=after, unchanged=True))
    write('results.json', dict(scope='Previously used recordings: software/precision diagnostic, NOT independent quality validation',
          inventory_total=len(rows), inventory_groups=dict(Counter('/'.join(r['path'].split('/')[:3]) for r in rows)),
          verified_new_recordings=0, unknown_paths=[r['path'] for r in rows if r['evidence'].startswith('Unknown')],
          settings=asdict(settings), models={p:a.metadata for p,a in adapters.items()}, recordings=results))
    print(json.dumps(dict(total=len(rows), verified_new=0, diagnostics=results), ensure_ascii=False))

if __name__ == '__main__':
    main()
