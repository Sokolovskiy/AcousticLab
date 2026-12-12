"""Frozen, read-only evaluation of existing 521-class YAMNet artifacts."""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / 'research/quantization_formats_20261212')]
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
import csv
import hashlib
import io
import json
import platform
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import soundfile as sf
from scripts.fsd50k_data import DATA, digest, open_eval
from src.models.manager import sha256

PRIOR = ROOT / 'research/quantization_formats_20261212/runs/household-fold5-01'
MODELS = {
    'Original_FP32': ROOT / 'models/yamnet-reference.h5',
    'FP16': PRIOR / 'FP16.tflite',
    'Improved_PTQ_INT8': ROOT / 'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite',
    'INT16x8': PRIOR / 'INT16x8.tflite',
    'QAT_trained_INT8': ROOT / 'research/qat_household_20261212/runs/pilot-03/QAT-trained-INT8.tflite',
}
GROUPS = {
    'speech': ['Speech', 'Conversation', 'Child_speech_and_kid_speaking', 'Female_speech_and_woman_speaking', 'Male_speech_and_man_speaking', 'Whispering', 'Chatter'],
    'music': ['Music', 'Musical_instrument', 'Singing', 'Guitar', 'Piano', 'Drum'],
    'animals': ['Dog', 'Cat', 'Bark', 'Meow', 'Purr', 'Growling', 'Livestock_and_farm_animals_and_working_animals', 'Frog', 'Cricket'],
    'birds': ['Bird', 'Bird_vocalization_and_bird_call_and_bird_song', 'Chirp_and_tweet', 'Crow', 'Gull_and_seagull', 'Fowl', 'Chicken_and_rooster'],
    'water_rain': ['Water', 'Rain', 'Raindrop', 'Drip', 'Pour', 'Stream', 'Waves_and_surf', 'Water_tap_and_faucet', 'Splash_and_splatter'],
    'appliances': ['Mechanical_fan', 'Microwave_oven', 'Printer', 'Power_tool', 'Drill'],
    'doors': ['Door', 'Sliding_door', 'Slam', 'Knock', 'Cupboard_open_or_close', 'Drawer_open_or_close'],
    'keyboard': ['Computer_keyboard', 'Typing', 'Typewriter'],
    'footsteps': ['Walk_and_footsteps', 'Run'],
    'other': ['Clapping', 'Cough', 'Sneeze', 'Laughter', 'Clock', 'Tick-tock', 'Glass', 'Shatter', 'Traffic_noise_and_roadway_noise', 'Wind', 'Fire', 'Dishes_and_pots_and_pans', 'Keys_jangling', 'Zipper_(clothing)'],
}

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(p, value):
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)

def pcm_hash(pcm, rate):
    return hashlib.sha256(str((rate, pcm.shape)).encode() + pcm.tobytes()).hexdigest()

def historical():
    ids, hashes, evidence = set(), set(), []
    def walk(x):
        if isinstance(x, dict):
            if 'src_file' in x:
                ids.add(str(x['src_file']))
            for k in ('sha256', 'decoded_pcm_sha256'):
                if isinstance(x.get(k), str):
                    hashes.add(x[k])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for folder in ('models/validation', 'reports', 'research'):
        for p in sorted((ROOT / folder).rglob('*.json')):
            if HERE in p.parents or any(x in p.parts for x in ('deps', 'deps-qat075', 'node_modules', 'original', 'processed')):
                continue
            if p.name in ('source-tree.json', 'ontology.json'):
                continue
            try:
                data = read(p)
            except (ValueError, UnicodeError):
                continue
            before = len(ids)
            walk(data)
            if len(ids) > before or p.name in ('frozen-candidate.json', 'calibration.json'):
                evidence.append(dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)))
    return ids, hashes, evidence

def protected():
    paths = list((ROOT / 'models').rglob('*.tflite')) + list((ROOT / 'models').glob('*.h5'))
    paths += list((ROOT / 'src').rglob('*.py')) + list((ROOT / 'vendor/yamnet').glob('*.py'))
    paths += list(MODELS.values())
    paths += [Path(os.environ['LOCALAPPDATA']) / 'AcousticModelLab/settings.json']
    return {str(p): sha256(p) for p in sorted(set(paths))}

def prepare():
    out = HERE / 'run-01'
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'integrity-before.json', protected())
    ids, hashes, evidence = historical()
    labels = list(csv.DictReader((ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8')))
    mid_ix = {r['mid']: int(r['index']) for r in labels}
    vocab = list(csv.reader((DATA / 'FSD50K.ground_truth/vocabulary.csv').open(encoding='utf-8')))
    group_mids = {k: [m for _, n, m in vocab if n in names] for k, names in GROUPS.items()}
    rows = list(csv.DictReader((DATA / 'FSD50K.ground_truth/eval.csv').open(encoding='utf-8')))
    info = read(DATA / 'FSD50K.metadata/eval_clips_info_FSD50K.json')
    # Scarce groups get first access to uploaders. Selection never reads predictions.
    priority = ['keyboard', 'appliances', 'footsteps', 'doors', 'birds', 'water_rain', 'animals', 'speech', 'music', 'other']
    chosen, used_users, used_ids = [], set(), set()
    for group in priority:
        candidates = [r for r in rows if set(r['mids'].split(',')) & set(group_mids[group]) and r['fname'] not in ids]
        candidates.sort(key=lambda r: hashlib.sha256(('20261212:' + r['fname']).encode()).hexdigest())
        count = 0
        for r in candidates:
            user = str(info[r['fname']]['uploader'])
            if user in used_users or r['fname'] in used_ids:
                continue
            used_users.add(user)
            used_ids.add(r['fname'])
            chosen.append(dict(dataset='FSD50K', source_id=r['fname'], group=group,
                               uploader=user, expected=[mid_ix[m] for m in r['mids'].split(',') if m in mid_ix],
                               mids=r['mids'].split(','), license=info[r['fname']]['license'],
                               source_url='https://freesound.org/s/' + r['fname'] + '/'))
            count += 1
            if count == 40:
                break
    print('Frozen FSD counts:', dict(Counter(r['group'] for r in chosen)), flush=True)
    record = read(DATA / 'zenodo-record.json')
    entries = {r['key']: r for r in record['files']}
    checks = {}
    for name in ('FSD50K.eval_audio.z01', 'FSD50K.eval_audio.zip', 'FSD50K.ground_truth.zip', 'FSD50K.metadata.zip'):
        checks[name] = digest(DATA / name)
        assert checks[name] == entries[name]['checksum'].split(':')[1]
    for kind, names in [('ground_truth', ['eval.csv', 'vocabulary.csv']), ('metadata', ['eval_clips_info_FSD50K.json'])]:
        with zipfile.ZipFile(DATA / f'FSD50K.{kind}.zip') as z:
            for name in names:
                assert z.read(f'FSD50K.{kind}/{name}') == (DATA / f'FSD50K.{kind}' / name).read_bytes()
    # Supplemental ESC clips have unseen source IDs across all discovered manifests.
    from run_study import MAPPING, BASE, fetch
    mapping = dict(MAPPING, **read(ROOT / 'research/quantization_formats_20261212/mapping-amendment-before-results.json')['mapping_overrides'])
    esc_rows = list(csv.DictReader((ROOT / 'models/validation/holdout-fold4/esc50.csv').open(encoding='utf-8')))
    tree = read(ROOT / 'models/validation/holdout-fold4/source-tree.json')
    blobs = {r['path']: r['sha'] for r in tree['tree'] if r['type'] == 'blob'}
    meta = (ROOT / 'models/validation/holdout-fold4/esc50.csv').read_bytes()
    assert hashlib.sha1(f'blob {len(meta)}\0'.encode() + meta).hexdigest() == blobs['meta/esc50.csv']
    esc = []
    for cat in sorted(mapping):
        choices = sorted([r for r in esc_rows if r['category'] == cat and r['src_file'] not in ids | used_ids],
                         key=lambda r: hashlib.sha256(('20261212:' + r['filename']).encode()).hexdigest())
        n = 0
        for r in choices:
            if r['src_file'] in used_ids:
                continue
            used_ids.add(r['src_file'])
            esc.append(dict(r, dataset='ESC-50', source_id=r['src_file'], group=cat, expected=mapping[cat],
                            source_url=f"{BASE}/audio/{r['filename']}"))
            n += 1
            if n == 5:
                break
    (out / 'audio').mkdir()
    def download(r):
        data = fetch(r['source_url'])
        assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == blobs['audio/' + r['filename']]
        p = out / 'audio' / r['filename']
        p.write_bytes(data)
        return dict(r, path=str(p), sha256=sha256(p), git_blob_sha1=blobs['audio/' + r['filename']])
    with ThreadPoolExecutor(max_workers=6) as pool:
        esc = list(pool.map(download, esc))
    archive, stream = open_eval()
    seen_pcm = set()
    for r in chosen + esc:
        if r['dataset'] == 'FSD50K':
            raw = archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav")
            r['sha256'] = hashlib.sha256(raw).hexdigest()
            pcm, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        else:
            pcm, rate = sf.read(r['path'], dtype='float32', always_2d=True)
        h = pcm_hash(pcm, rate)
        assert h not in seen_pcm and r['sha256'] not in hashes
        seen_pcm.add(h)
        r.update(decoded_pcm_sha256=h, rate=rate, duration_seconds=len(pcm)/rate)
    archive.close()
    stream.close()
    settings = read(Path(os.environ['LOCALAPPDATA']) / 'AcousticModelLab/settings.json')
    assert (settings['window_seconds'], settings['hop_seconds'], settings['sample_rate']) == (.975, .5, 48000)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), records=chosen + esc,
                models={k: dict(path=str(p), sha256=sha256(p), bytes=p.stat().st_size) for k, p in MODELS.items()},
                vocabulary=[dict(name=n, mid=m, index=mid_ix[m]) for _, n, m in vocab if m in mid_ix],
                category_mids=group_mids, historical_excluded_source_ids=sorted(ids), historical_evidence=evidence,
                archive_md5=checks, settings_snapshot=settings, source_sha256=sha256(Path(__file__)),
                protocol=dict(window_seconds=.975, hop_seconds=.5, rate=48000,
                    clip_aggregation='Mean of all full live windows; one zero-padded window if shorter than 0.975 seconds; incomplete trailing live window excluded',
                    frontend='Unchanged official vendor frontend for FP32/FP16/INT16x8/QAT; unchanged native patches for Improved PTQ; controlled official-frontend PTQ scores also saved',
                    thresholds='Existing global application threshold 0.3, applied equally for analytical P/R/F1; deployment PTQ class mask (0.085/0.3) reported separately; no fitting',
                    topk='Stable descending rank across all 521 outputs; hit if any annotated positive is present',
                    selection='FSD max40/group, hash order seed20261212, one uploader globally; ESC max5/category unseen source IDs, hash order',
                    bootstrap='2000 paired draws of source units (FSD uploaders unique, ESC Freesound IDs unique), seed20261212; windows never independent units',
                    inference_only=True, promotion=False),
                independence=dict(known_source_id_overlap=0, selected_exact_pcm_duplicates=0,
                    fsd='Official eval already evaluated with FP32 in previous project reports. No documented use for selecting these five artifacts; not an untouched blind test.',
                    esc='Source IDs excluded against discovered historical manifests, including prior calibration/training/selection/evaluation; new source-disjoint supplementary test.',
                    limitations=['Original AudioSet pretraining cross-platform acoustic overlap unverified.',
                                 'Source ID and byte hashes cannot rule out excerpts, reuploads or shared recording sessions.',
                                 'Historical manifests may be incomplete; exhaustive acoustic near-duplicate search not performed.',
                                 'One uploader per FSD sample reduces dependence but changes dataset distribution.',
                                 'ESC-50 has single positive labels, not exhaustive 521-class negatives.']))
    write(out / 'plan.json', plan)
    print(f"Prepared {len(chosen)} FSD + {len(esc)} ESC sources; plan frozen", flush=True)

def run():
    import tensorflow as tf
    from run_study import official, interpreter, invoke, graph_stats
    from src.models.yamnet import patches
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    from src.dsp import resample
    out = HERE / 'run-01'
    plan = read(out / 'plan.json')
    assert plan['source_sha256'] == sha256(Path(__file__))
    for r in plan['models'].values():
        assert sha256(Path(r['path'])) == r['sha256']
    fp = YamnetFP32Adapter(ROOT / 'models')
    objects = {n: interpreter(Path(r['path'])) for n, r in plan['models'].items() if n != 'Original_FP32'}
    for obj in objects.values():
        assert list(obj.get_output_details()[0]['shape']) == [1, 521]
    if not (out / 'graph-audit.json').exists():
        write(out / 'graph-audit.json', {n: graph_stats(Path(plan['models'][n]['path'])) for n in objects})
    archive, stream = open_eval()
    windows_dir = out / 'windows'
    windows_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    for i, r in enumerate(plan['records']):
        destination = windows_dir / f'{i:04d}.npz'
        if destination.exists():
            continue
        raw = archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav") if r['dataset'] == 'FSD50K' else Path(r['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r['sha256']
        x, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        assert pcm_hash(x, rate) == r['decoded_pcm_sha256'] and np.isfinite(x).all()
        x = resample(x, rate, 48000)
        starts = list(range(0, max(0, len(x)-46800)+1, 24000))
        values = {n: [] for n in MODELS}
        values['PTQ_controlled_frontend'] = []
        timings = {n: [] for n in MODELS}
        frontend_errors = []
        for start in starts:
            w = x[start:start+46800]
            t = time.perf_counter()
            mel = official(w, 48000)
            values['Original_FP32'].append(fp.forward(mel).numpy().mean(0))
            timings['Original_FP32'].append((time.perf_counter()-t)*1000)
            native = patches(w, 48000)[0]
            frontend_errors.append(float(np.max(np.abs(native-mel))))
            for n, obj in objects.items():
                t = time.perf_counter()
                used = patches(w, 48000)[0] if n == 'Improved_PTQ_INT8' else official(w, 48000)
                values[n].append(invoke(obj, used))
                timings[n].append((time.perf_counter()-t)*1000)
            values['PTQ_controlled_frontend'].append(invoke(objects['Improved_PTQ_INT8'], mel))
        np.savez_compressed(destination, **{n: np.asarray(v) for n, v in values.items()},
                            starts=np.array(starts)/48000, frontend_max_abs=frontend_errors,
                            **{'ms_' + n: np.asarray(v) for n,v in timings.items()})
        if i % 10 == 0 or i == len(plan['records'])-1:
            print(f"{i+1}/{len(plan['records'])}; {r['dataset']} {r['group']}; elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
    archive.close()
    stream.close()
    # Latency uses a fixed real first source, warm kernels, one patch per call.
    r = plan['records'][0]
    archive, stream = open_eval()
    x, rate = sf.read(io.BytesIO(archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav")), dtype='float32', always_2d=True)
    mel = official(resample(x, rate, 48000)[:46800], 48000)[:1]
    archive.close(); stream.close()
    benchmark = {}
    for n in MODELS:
        call = (lambda: fp.forward(mel).numpy()) if n == 'Original_FP32' else (lambda n=n: invoke(objects[n], mel))
        for _ in range(10):
            call()
        times = []
        for _ in range(100):
            t = time.perf_counter(); call(); times.append((time.perf_counter()-t)*1000)
        benchmark[n] = dict(raw_ms=times, median_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)))
    write(out / 'benchmark.json', dict(models=benchmark, threads=2, delegates=False,
          includes='Single-patch forward, tensor transfers, quantization/dequantization; excludes frontend/loading/allocation',
          hardware=platform.platform(), processor=platform.processor(), tensorflow=tf.__version__, python=sys.version))
    after = protected()
    before = read(out / 'integrity-before.json')
    changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
    write(out / 'integrity-result.json', dict(unchanged=not changed, changed_paths=changed, files=len(before)))
    assert not changed
    print('Inference and model/settings integrity checks complete.', flush=True)

if __name__ == '__main__':
    {'prepare': prepare, 'run': run}[sys.argv[1]]()
