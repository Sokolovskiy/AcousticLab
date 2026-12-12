"""Reproducible, resumable whole-clip multilabel evaluation of production models."""
import os
import sys
import csv
import io
import json
import time
import zipfile
import platform
import importlib.metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import soundfile as sf
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from scripts.fsd50k_data import DATA, open_eval, digest
from src.audio import AudioWindow
from src.models.yamnet_fp32 import YamnetFP32Adapter
from src.models.efficientat import EfficientATAdapter
from src.models.manager import sha256

OUT = ROOT / "reports/fsd50k"
THRESHOLDS = (0.3, 0.1, 0.2, 0.5)  # Declared before inference; never fitted on eval.


def metrics(truth, scores, threshold):
    truth = np.asarray(truth, dtype=bool)
    scores = np.asarray(scores)
    if truth.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Incomplete or mismatched predictions")
    prediction = scores >= threshold
    result = {"threshold": threshold}
    for average in ("micro", "macro"):
        p, r, f, _ = precision_recall_fscore_support(
            truth, prediction, average=average, zero_division=0)
        result[average] = {"precision": float(p), "recall": float(r), "f1": float(f)}
    support = truth.sum(axis=0)
    aps = [float(average_precision_score(truth[:, j], scores[:, j])) if n else None
           for j, n in enumerate(support)]
    result.update(mAP=float(np.mean([a for a in aps if a is not None])),
                  micro_AP=float(average_precision_score(truth, scores, average="micro")),
                  AP=aps, support=support.tolist(),
                  supported_classes=int(np.count_nonzero(support)))
    p, r, f, _ = precision_recall_fscore_support(truth, prediction, average=None, zero_division=0)
    result["per_class"] = [dict(precision=float(a), recall=float(b), f1=float(c))
                           for a, b, c in zip(p, r, f)]
    return result


def projection(vocabulary, adapters):
    maps = [{c.mid: c.index for c in a.labels} for a in adapters]
    common = [dict(index=int(i), name=name, mid=mid) for i, name, mid in vocabulary
              if all(mid in m for m in maps)]
    excluded = [dict(name=name, mid=mid,
                     missing_from=[a.name for a, m in zip(adapters, maps) if mid not in m])
                for _, name, mid in vocabulary if not all(mid in m for m in maps)]
    return common, [[m[c["mid"]] for c in common] for m in maps], excluded


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = DATA / "FSD50K.ground_truth/eval.csv"
    vocab = DATA / "FSD50K.ground_truth/vocabulary.csv"
    with gt.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with vocab.open(newline="", encoding="utf-8") as f:
        vocabulary = list(csv.reader(f))
    assert len(rows) == 10231 and len({r['fname'] for r in rows}) == 10231
    assert len(vocabulary) == 200
    vocabulary_mids = {r[2] for r in vocabulary}
    assert all(set(r['mids'].split(',')) <= vocabulary_mids for r in rows)
    # Record validation is independent of inference and makes corrupt downloads fatal.
    record = json.loads((DATA / "zenodo-record.json").read_text())
    files = {e['key']: e for e in record['files']}
    archive_checksums = {}
    for name in ('FSD50K.eval_audio.z01', 'FSD50K.eval_audio.zip', 'FSD50K.ground_truth.zip'):
        expected = files[name]['checksum'].split(':')[1]
        if digest(DATA / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        archive_checksums[name] = expected
    with zipfile.ZipFile(DATA/'FSD50K.ground_truth.zip') as original:
        for path in (gt, vocab):
            assert original.read(path.relative_to(DATA).as_posix()) == path.read_bytes()
    print("Official audio/ground-truth archive MD5 checksums and extracted annotations verified", flush=True)
    adapters = [YamnetFP32Adapter(ROOT / 'models'), EfficientATAdapter(ROOT / 'models')]
    common, indices, excluded = projection(vocabulary, adapters)
    truth = np.array([[c['mid'] in r['mids'].split(',') for c in common] for r in rows], dtype=bool)
    config = dict(dataset='FSD50K official eval 4060432', files=len(rows),
                  archive_md5=archive_checksums, ground_truth_sha256=sha256(gt),
                  vocabulary_sha256=sha256(vocab), classes=common, excluded=excluded,
                  thresholds=list(THRESHOLDS), primary_threshold=0.3,
                  method='Entire clips, original mono PCM; adapter-specific resampling/frontends. '
                         'YAMNet: arithmetic mean over official overlapping patches, including official tail padding. '
                         'EfficientAT: one variable-length whole-clip forward pass and sigmoid. '
                         'Released FSD50K labels used unchanged, projected by MID to shared vocabulary.',
                  model_weights_sha256={name: sha256(ROOT / 'models' / name) for name in
                                        ('yamnet-reference.h5', 'mn04_as_mAP_432.pt')},
                  adapter_source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                                         [ROOT/'src/models/yamnet_fp32.py', ROOT/'src/models/efficientat.py',
                                          ROOT/'src/dsp.py', ROOT/'src/models/base.py',
                                          *sorted((ROOT/'vendor/yamnet').rglob('*.py')),
                                          *sorted((ROOT/'vendor/efficientat').rglob('*.py'))]},
                  evaluation_source_sha256=sha256(Path(__file__)),
                  runtime=dict(python=platform.python_version(), device='CPU',
                               packages={n:importlib.metadata.version(n) for n in
                                         ('numpy', 'scipy', 'soundfile', 'scikit-learn', 'tensorflow-cpu', 'torch', 'torchaudio')}),
                  metadata={a.name: a.metadata for a in adapters},
                  file_order=[r['fname'] for r in rows])
    plan = OUT / 'evaluation-plan.json'
    serialized = json.dumps(config, indent=2, ensure_ascii=False)
    if plan.exists() and json.loads(plan.read_text(encoding='utf-8')) != config:
        raise ValueError('Resume configuration changed; preserve prior output and use a new directory')
    plan.write_text(serialized, encoding='utf-8')
    np.save(OUT/'truth.npy', truth)
    arrays = []
    for i, a in enumerate(adapters):
        path = OUT / f'scores-{i}.npy'
        if path.exists():
            scores = np.load(path, mmap_mode='r+')
            assert scores.shape == (len(rows), len(a.labels))
        else:
            scores = np.lib.format.open_memmap(path, mode='w+', dtype='float32',
                                              shape=(len(rows), len(a.labels)))
            scores[:] = np.nan
            scores.flush()
        arrays.append(scores)
    native_labels = [[dict(index=c.index, mid=c.mid, name=c.name) for c in a.labels] for a in adapters]
    (OUT/'native-labels.json').write_text(json.dumps(native_labels, indent=2), encoding='utf-8')
    durations_path = OUT/'durations.npy'
    durations = np.load(durations_path, mmap_mode='r+') if durations_path.exists() else np.lib.format.open_memmap(
        durations_path, mode='w+', dtype='float64', shape=(len(rows),))
    archive, stream = open_eval()
    print(f"Archive opened: {len(archive.infolist())} entries; shared labels: {len(common)}/{len(vocabulary)}", flush=True)
    names = set(archive.namelist())
    for r in rows:
        assert f"FSD50K.eval_audio/{r['fname']}.wav" in names, r['fname']
    # Read and validate CRC of files at both ends, and around the volume boundary.
    audio_entries = sorted([i for i in archive.infolist() if i.filename.endswith('.wav')], key=lambda i:i.header_offset)
    boundary = next(i for i, e in enumerate(audio_entries) if e.header_offset >= stream.sizes[0])
    for i in sorted(set([0, len(audio_entries)-1, boundary-1, boundary])):
        sf.info(io.BytesIO(archive.read(audio_entries[i])))
    print('Split-ZIP boundary reads and WAV headers validated', flush=True)
    started = time.monotonic()
    initial = sum(all(np.isfinite(s[i]).all() for s in arrays) for i in range(len(rows)))
    for j, row in enumerate(rows):
        if not all(np.isfinite(s[j]).all() for s in arrays):
            audio, rate = sf.read(io.BytesIO(archive.read(f"FSD50K.eval_audio/{row['fname']}.wav")),
                                  dtype='float32', always_2d=True)
            if rate != 44100 or audio.shape[1] != 1 or not np.isfinite(audio).all():
                raise ValueError(f"Unexpected source format {row['fname']}: {rate}, {audio.shape}")
            duration = len(audio)/rate
            window = AudioWindow(audio[:, 0], rate, 0, duration)
            durations[j] = duration
            for a, scores in zip(adapters, arrays):
                if not np.isfinite(scores[j]).all():
                    scores[j] = a.predict(window).scores
        if (j+1)%100 == 0 or j == len(rows)-1:
            for s in [*arrays, durations]: s.flush()
            elapsed = time.monotonic()-started
            completed = max(0, j+1-initial)
            eta = elapsed*(len(rows)-j-1)/completed if completed else 0
            print(f'{j+1}/{len(rows)} clips; elapsed {elapsed/60:.1f} min, ETA {eta/60:.1f} min', flush=True)
    archive.close()
    stream.close()
    results = {}
    for a, scores, ix in zip(adapters, arrays, indices):
        results[a.name] = {str(t): metrics(truth, scores[:, ix], t) for t in THRESHOLDS}
    result = dict(files=len(rows), hours=float(durations.sum()/3600), shared_classes=len(common),
                  mean_labels_per_clip=float(truth.sum(axis=1).mean()),
                  no_shared_positive_clips=int(np.sum(~truth.any(axis=1))),
                  threshold=0.3, results=results)
    (OUT/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    with (OUT/'per-class.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'mid', 'class', 'support', 'AP', 'precision_at_0.3', 'recall_at_0.3', 'f1_at_0.3'])
        for a in adapters:
            r = results[a.name]['0.3']
            for j, c in enumerate(common):
                p = r['per_class'][j]
                writer.writerow([a.name, c['mid'], c['name'], r['support'][j], r['AP'][j],
                                 p['precision'], p['recall'], p['f1']])
    assert config['model_weights_sha256'] == {n:sha256(ROOT/'models'/n) for n in config['model_weights_sha256']}
    print(json.dumps({a.name:{k:v for k,v in results[a.name]['0.3'].items() if k not in ('AP', 'support', 'per_class')}
                      for a in adapters}, indent=2), flush=True)


if __name__ == '__main__':
    main()
