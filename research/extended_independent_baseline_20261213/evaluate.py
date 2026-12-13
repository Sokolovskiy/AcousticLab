"""Frozen five-format evaluation; only explicit development/validation inputs."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import soundfile as sf
from src.dsp import mono
from src.models.yamnet import patches
from src.models.catalog import _load_model
from src.config import Settings

SOURCE = ROOT / 'research/non_music_expansion_20261213'
AUDIT = ROOT / 'research/annotation_quality_audit_20261213'
HUMAN = ROOT / 'research/human_annotation_review_20261213'
SPLITS = ('development', 'validation')
MODELS = ('extended_fp32', 'extended_fp16', 'extended_int8', 'extended_int16x8', 'extended_qat_int8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def load_inputs():
    """Validate every overlay lock before accepting any scoped decision."""
    sys.path.insert(0, str(AUDIT))
    from audit import inputs
    from reviews import validate
    mapping, records = inputs()
    overlay = read(HUMAN / 'run-01/human-overlay-v1.json')
    provenance = read(HUMAN / 'run-01/provenance.json')
    for name, digest in read(HUMAN / 'run-01/SHA256.json').items():
        assert sha(HUMAN / 'run-01' / name) == digest, name
    for name, digest in provenance['local_review_sha256'].items():
        data = gzip.decompress((HUMAN / 'run-01/snapshots' / (Path(name).name + '.gz')).read_bytes())
        assert hashlib.sha256(data).hexdigest() == digest, name
    snapshot_reviews = {}
    for split in SPLITS:
        snapshot = json.loads(gzip.decompress((HUMAN / 'run-01/snapshots' / (split + '-reviews.json.gz')).read_bytes()))
        snapshot_reviews.update({rid: a for rid, a in snapshot['annotations'].items() if a['status'] == 'reviewed'})
    assert overlay['annotations'] == snapshot_reviews
    for name, digest in provenance['input_sha256'].items():
        assert sha(ROOT / name) == digest, name
    assert sha(HUMAN / 'run-01/human-overlay-v1.json') == provenance['overlay_sha256']
    locks = overlay['parent_locks']
    assert locks == read(AUDIT / 'input-locks.json')
    assert locks['source'] == SOURCE.relative_to(ROOT).as_posix()
    for name, digest in locks['manifests'].items():
        assert name in [s + '-manifest.json' for s in SPLITS]
        assert sha(SOURCE / name) == digest
    assert sha(SOURCE / 'class-mapping.json') == locks['class_mapping_sha256']
    assert sha(SOURCE / 'policy.json') == locks['policy_sha256']
    assert sha(AUDIT / 'review-queue.json') == locks['queue_sha256']
    assert mapping['canonical_sha256'] == locks['canonical_sha256']
    by_id = {r['record_id']: r for r in records}
    for rid, annotation in overlay['annotations'].items():
        validate(annotation, by_id[rid])
        assert annotation['status'] == 'reviewed'
    assert len(records) == 820 and len(overlay['annotations']) == 76
    assert sum(len(a['review_scope']) for a in overlay['annotations'].values()) == 118
    return mapping, records, overlay['annotations']


def windows(samples, rate):
    """Use complete production windows and one zero-padded window for short clips."""
    size, hop = round(.975 * rate), round(.5 * rate)
    for start in range(0, max(1, len(samples) - size + 1), hop):
        yield start / rate, samples[start:start + size]


def group_ids(records):
    """Connected components across every declared dependence key."""
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(records):
        keys = [r['related_group'], r['parent_recording_id']] + r.get('group_keys', [])
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    return np.array([find(i) for i in range(len(records))])


def masks(records, annotations, eligibility):
    source = np.zeros((len(records), 522), np.int8)
    human = source.copy()
    excluded = []
    for j, r in enumerate(records):
        rid = r['record_id']
        allowed = eligibility[rid]
        source[j, allowed['source_supported_positive']] = 1
        source[j, allowed['protocol_scoped_negative']] = -1
        if rid in annotations:
            a = annotations[rid]
            for i in a['review_scope']:
                state = {'Positive': 1, 'Negative': -1, 'Unknown': 0}[a['clip_states'][i]]
                human[j, i] = state
                source[j, i] = state
            excluded.extend(dict(record_id=rid, **e) for e in a['events']
                            if e['state'] == 'Positive' and a['clip_states'][e['index']] == 'Unknown')
    # Preserve all raw scores but do not target the additional output in quality metrics.
    source[:, 521] = human[:, 521] = 0
    return source, human, excluded


def prepare():
    if (HERE / 'protocol.json').exists():
        raise FileExistsError('Protocol already frozen; use a new research directory')
    mapping, records, annotations = load_inputs()
    assert [sum(r['split'] == s for r in records) for s in SPLITS] == [549, 271]
    eligibility = {r['record_id']: r for r in read(AUDIT / 'annotation-eligibility.json')['records']}
    source, human, excluded = masks(records, annotations, eligibility)
    assert len(excluded) == 23 and len({e['record_id'] for e in excluded}) == 2
    inputs = [SOURCE / (s + '-manifest.json') for s in SPLITS]
    inputs += [SOURCE / 'class-mapping.json', SOURCE / 'policy.json', AUDIT / 'annotation-eligibility.json',
               AUDIT / 'input-locks.json', HUMAN / 'run-01/human-overlay-v1.json', HUMAN / 'run-01/provenance.json',
               ROOT / 'models/registry.json', ROOT / 'src/models/yamnet.py', ROOT / 'src/dsp.py', ROOT / 'src/config.py',
               ROOT / 'src/models/yamnet_extended.py', ROOT / 'src/models/catalog.py', ROOT / 'src/live_thresholds.py']
    write('input-locks.json', {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs})
    write('protocol.json', dict(version='extended-independent-baseline/v1', initial_head=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), models=MODELS, splits=SPLITS,
        window_seconds=.975, hop_seconds=.5, sample_rate=16000, mel_shape=[96,64], internal_patch_hop=48,
        preprocessing='Call production patches separately on each native-rate .975s window; identical features for five models; no mel cache',
        window_policy='Complete native-rate windows at .5s; short clips zero padded by production patches; trailing incomplete tail omitted',
        clip_aggregation='Arithmetic mean of production window scores; each window uses adapter patch mean',
        threshold=.3, threshold_origin='Existing Extended LiveThresholdPolicy general-class default; no threshold fitting',
        unknown=0, positive=1, negative=-1, source='Audit eligible pairs, with human decisions overlaid only in review_scope',
        human='Only 118 explicit reviewed pairs; 5 Unknown excluded; inherited labels outside scope excluded',
        fma='Separate FMA and non-FMA strata; no pooled headline', ranking='All 522 outputs; exact positive index, no hierarchy expansion; stable index tie break',
        binary='Precision/F1/AP only per class with both Positive and Negative; pooled micro over those eligible classes only',
        bootstrap=dict(seed=20261213, replicates=2000, unit='Connected groups of all group_keys, related_group, parent_recording_id',
                       minimum_groups=10, interval='percentile 95%; paired record weights across formats'),
        event='Positive interval localization: fraction overlapping production windows with class score >= .3; no invented negatives; no onset/offset F1',
        event_exclusions=excluded, latency='Two threads; builtin CPU without default delegates; 3 warmups; per-window wall clock infer includes quantization; preprocessing shared; decode excluded',
        final_holdout_accessed=False))
    write('dataset-annotation-manifest.json', dict(version='non-music-20261213-v2', classes=mapping['classes'],
        mask_encoding={'0':'Unknown/excluded', '1':'Positive', '-1':'Negative'}, records=[dict(
            record_id=r['record_id'], split=r['split'], dataset=r['dataset'], path=r['path'], sha256=r['sha256'],
            group=int(group_ids(records)[i]), source_positive=np.flatnonzero(source[i] == 1).tolist(),
            source_negative=np.flatnonzero(source[i] == -1).tolist(), human_positive=np.flatnonzero(human[i] == 1).tolist(),
            human_negative=np.flatnonzero(human[i] == -1).tolist(), review_scope=annotations.get(r['record_id'], {}).get('review_scope', []),
            annotation_protocol=r['original_annotation']['provenance']) for i,r in enumerate(records)]))
    # Hash tracked historical artifacts without opening any holdout or combined corpus manifest.
    paths = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    protected = [p for p in paths if not p.startswith(HERE.relative_to(ROOT).as_posix() + '/')
                 and not any(k in p.lower() for k in ('holdout', 'dataset-manifest.json'))]
    write('protected-before.json', {p: sha(ROOT / p) for p in protected if (ROOT / p).is_file()})
    write('environment.json', dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
        dependencies=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()))


def run(worker=0, workers=1):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1, user_api='blas')
    mapping, records, _ = load_inputs()
    selected=set(read(HERE/'evaluated-records.json')['original_indices']) if (HERE/'evaluated-records.json').exists() else set(range(len(records)))
    for name, digest in read(HERE / 'input-locks.json').items():
        assert sha(ROOT / name) == digest
    raw = HERE / 'raw'
    raw.mkdir(exist_ok=True)
    adapters = [_load_model(key, Settings(), manual_selection=True) for key in MODELS]
    registry = {r['model_id']: r for r in read(ROOT / 'models/registry.json')['models']}
    manifest = []
    for key, adapter in zip(MODELS, adapters):
        entry = registry[key]
        assert sha(ROOT / entry['model_path']) == entry['sha256']
        assert [(l.index, l.mid, l.name) for l in adapter.labels] == [(int(c['index']), c['mid'], c['display_name']) for c in mapping['classes']]
        def tensor(d):
            return dict(name=d['name'], shape=d['shape'].tolist(), dtype=np.dtype(d['dtype']).name,
                        quantization=list(d['quantization']), scales=d['quantization_parameters']['scales'].tolist(),
                        zero_points=d['quantization_parameters']['zero_points'].tolist())
        manifest.append(dict(**entry, bytes=(ROOT / entry['model_path']).stat().st_size,
                             input=tensor(adapter.input), output=tensor(adapter.output), metadata=adapter.metadata))
        for _ in range(3):
            adapter.infer(np.zeros((1,96,64), np.float32))
    if worker == 0:
        write('model-manifest.json', manifest)
    for index, record in enumerate(records):
        if index not in selected:
            continue
        if index % workers != worker:
            continue
        dest = raw / f'{index:04d}.npz'
        if dest.exists():
            with np.load(dest) as data:
                assert str(data['record_id']) == record['record_id']
            continue
        path = SOURCE / record['path']
        assert sha(path) == record['sha256'], str(path)
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        audio = mono(audio)
        scores, starts, prep_times, infer_times, feature_hashes = [], [], [], [], []
        for ordinal, (start, window) in enumerate(windows(audio, rate)):
            t = time.perf_counter()
            features, _ = patches(window, rate)
            prep_times.append((time.perf_counter() - t) * 1000)
            feature_hashes.append(hashlib.sha256(features.tobytes()).hexdigest())
            values, timings = [], []
            # Rotate order to reduce systematic thermal/order bias, keeping two CPU threads per model.
            order = np.roll(np.arange(5), (ordinal + index) % 5)
            for m in order:
                t = time.perf_counter()
                value = adapters[m].infer(features)
                timings.append((int(m), (time.perf_counter() - t) * 1000))
                values.append((int(m), value))
            scores.append(np.stack([v for _,v in sorted(values)]))
            infer_times.append([v for _,v in sorted(timings)])
            starts.append(start)
        scores = np.asarray(scores, np.float32)
        assert scores.shape[1:] == (5,522) and np.isfinite(scores).all()
        np.savez_compressed(dest, scores=scores, starts=starts, preprocessing_ms=prep_times,
                            inference_ms=infer_times, feature_sha256=feature_hashes, record_id=record['record_id'])
        print(f'{index+1}/820 {record["record_id"]}: {len(starts)} windows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        assert 0 <= args.worker < args.workers
        run(args.worker, args.workers)
