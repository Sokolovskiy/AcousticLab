"""Frozen desktop temporal-context experiment using existing 521-class models."""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import csv
import hashlib
import io
import json
import subprocess
import time
import numpy as np
import soundfile as sf


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot():
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    paths = {ROOT/p for p in tracked if p and not p.replace('\\', '/').startswith('research/temporal_context_20261212/')}
    for folder in ('research', 'models'):
        for base, dirs, files in os.walk(ROOT/folder):
            dirs[:] = [d for d in dirs if not (d.startswith('deps') or d in ('__pycache__', 'build', 'managed_components', 'temporal_context_20261212', '.pytest_cache'))]
            for name in files:
                p = Path(base)/name
                if folder == 'research' or p.suffix in ('.tflite', '.h5'):
                    paths.add(p)
    settings = Path(os.environ['LOCALAPPDATA'])/'AcousticModelLab/settings.json'
    paths.add(settings)
    return {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p) for p in sorted(paths) if p.is_file() and p.suffix != '.pyc'}


def starts(duration, window, hop):
    """Full windows only, except a single EOF-padded window for short clips."""
    return np.arange(max(1, int(np.floor((duration-window+1e-8)/hop))+1))*hop


def frontend(wave, policy='zero'):
    from src.models.yamnet import patches
    count = max(1, int(np.ceil(max(0, len(wave)-15600)/7680))+1)
    target = 15600+(count-1)*7680
    amount = target-len(wave)
    if amount and policy != 'zero':
        wave = np.pad(wave, (0, amount), mode='wrap' if policy == 'repeat' else 'reflect')
    mel, _ = patches(wave, 16000)
    return mel, amount/16000


def prepare():
    out = HERE/'run-01'
    out.mkdir(exist_ok=False)
    print('Hashing protected artifacts', flush=True)
    write(out/'protected-before.json', snapshot())
    old = read(ROOT/'research/independent_extended_20261212/run-01/plan.json')
    models = read(ROOT/'research/final_baseline_20261212/run-01/plan.json')['models']
    for model in models.values():
        assert sha(model['path']) == model['sha256']
    records = []
    for group in sorted({r['group'] for r in old['records'] if r['dataset'] == 'FSD50K'}):
        candidates = [r for r in old['records'] if r['dataset'] == 'FSD50K' and r['group'] == group]
        records.extend(sorted(candidates, key=lambda r: hashlib.sha256(('temporal:'+r['source_id']).encode()).hexdigest())[:5])
    labels = list(csv.DictReader((ROOT/'models/yamnet_class_map.csv').open(encoding='utf-8')))
    mid_index = {r['mid']: int(r['index']) for r in labels}
    strong = read(ROOT/'reports/live-thresholds/dataset.json')['test']
    ordered = sorted(strong, key=lambda r: hashlib.sha256(('temporal:'+r['video_id']).encode()).hexdigest())
    targets = ['Speech', 'Music', 'Water', 'Rain', 'Bird vocalization, bird call, bird song', 'Computer keyboard', 'Door', 'Walk, footsteps', 'Vacuum cleaner', 'Cough']
    selected = {}
    coverage = {}
    for name in targets:
        mid = next(r['mid'] for r in labels if r['display_name'] == name)
        candidates = [r for r in ordered if any(e['mid'] == mid for e in r['events'])]
        coverage[name] = len(candidates)
        for r in candidates[:3]:
            selected[r['video_id']] = r
    for r in ordered:
        if len(selected) >= 40:
            break
        selected[r['video_id']] = r
    for r in selected.values():
        events = [dict(e, index=mid_index[e['mid']]) for e in r['events'] if e['mid'] in mid_index]
        records.append(dict(dataset='AudioSetStrong', source_id=r['video_id'], path=r['path'], sha256=r['sha256'],
                            duration_seconds=r['duration'], group='temporal', events=events,
                            expected=sorted({e['index'] for e in events}), source_url='https://www.youtube.com/watch?v='+r['video_id'],
                            license='AudioSet annotations CC BY 4.0; underlying YouTube audio rights retained by owners'))
    configs = []
    def add(name, window, hop=.5, aggregation='mean', padding='zero'):
        configs.append(dict(name=name, window=window, hop=hop, aggregation=aggregation, padding=padding))
    add('baseline', .975)
    for window in (.495, 1.455, 1.935, 2.895):
        add('context_'+str(window), window)
    add('hop_0.25', .975, .25)
    add('hop_1.0', .975, 1.)
    add('max_2.895', 2.895, aggregation='max')
    add('last_2.895', 2.895, aggregation='last')
    add('reflect_short', .975, padding='reflect')
    add('repeat_short', .975, padding='repeat')
    plan = dict(initial_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                models=models, records=records, configs=configs, labels=labels, vocabulary=old['vocabulary'], target_strong_coverage=coverage,
                protocol=dict(threshold=.3, rate=16000, patch_shape=[96, 64], internal_patch_hop_seconds=.48,
                    bootstrap_draws=2000, seed=20261212, temporal_grid_seconds=.1,
                    temporal_negatives='Only within-record annotated classes; absence in their intervals is conditional negative, not exhaustive 521-class truth',
                    readiness='Full window end plus measured processing; EOF for short clips; no output before readiness; causal hold until next output',
                    tail='Drop incomplete tail except short clip; no end flush; clip score equal mean of external window scores',
                    cache='Unique (source,start,window,padding) computed once, all patches invoked; aggregation and hop reuse identical scores; replay calls reported separately',
                    event_groups='short <1s, medium 1..3s, long >=3s; intermittent if class has multiple annotated intervals in same source',
                    inference='One call per patch for every model including FP32; 2 threads; no model conversion or training',
                    latency='Warm runtime; excludes decoding, disk IO, initialization; resampling measured separately per record; E2E frontend plus invocation plus aggregation',
                    independence='All sources reused from prior evaluated FSD eval or Strong test; no blind independent confirmation; no parameter selection'))
    write(out/'plan.json', plan)
    write(out/'protocol-lock.json', dict(plan_sha256=sha(out/'plan.json'), created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    write(out/'code-lock.json', {p.name:sha(p) for p in HERE.glob('*.py')})
    (out/'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']).decode(), encoding='utf-8')
    print('Frozen:', len(records), 'records;', len(configs), 'configs', flush=True)


def run():
    import tensorflow as tf
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    from src.models.yamnet import quantize, dequantize
    from src.dsp import resample
    from scripts.fsd50k_data import open_eval
    out = HERE/'run-01'
    plan = read(out/'plan.json')
    assert sha(out/'plan.json') == read(out/'protocol-lock.json')['plan_sha256']
    for name, digest in read(out/'code-lock.json').items():
        assert sha(HERE/name) == digest
    fp = YamnetFP32Adapter(ROOT/'models')
    objects = {}
    for name, model in plan['models'].items():
        assert sha(model['path']) == model['sha256']
        if name == 'Original_FP32':
            objects[name] = None
        else:
            obj = tf.lite.Interpreter(model_path=model['path'], num_threads=2,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            obj.allocate_tensors()
            inp, output = obj.get_input_details()[0], obj.get_output_details()[0]
            assert list(inp['shape']) == [1,96,64] and list(output['shape']) == [1,521]
            objects[name] = (obj, inp, output)
    def invoke(name, patch):
        if objects[name] is None:
            return fp.forward(patch[None]).numpy()[0]
        obj, inp, output = objects[name]
        values = patch[None]
        if np.issubdtype(inp['dtype'], np.integer):
            values = quantize(values, inp)
        obj.set_tensor(inp['index'], values)
        obj.invoke()
        result = obj.get_tensor(output['index'])[0]
        return dequantize(result, output) if np.issubdtype(output['dtype'], np.integer) else result
    for name in objects:
        for _ in range(10):
            invoke(name, np.zeros((96,64), np.float32))
    archive, stream = open_eval()
    (out/'raw').mkdir(exist_ok=False)
    for index, record in enumerate(plan['records']):
        raw = archive.read(f"FSD50K.eval_audio/{record['source_id']}.wav") if record['dataset'] == 'FSD50K' else Path(record['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record['sha256']
        wave, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        start = time.perf_counter()
        wave = resample(wave, rate, 16000)
        resample_ms = (time.perf_counter()-start)*1000
        duration = len(wave)/16000
        cache, data = {}, {}
        for config in plan['configs']:
            times = starts(duration, config['window'], config['hop'])
            prefix = config['name']+'__'
            rows, prep, padding, calls, per_model = [], [], [], [], {n:[] for n in objects}
            model_ms = {n:[] for n in objects}
            aggregation_ms = {n:[] for n in objects}
            for position in times:
                segment = wave[round(position*16000):round((position+config['window'])*16000)]
                key = (round(position*16000), round(config['window']*16000), config['padding'])
                if key not in cache:
                    start = time.perf_counter()
                    mel, pad = frontend(segment, config['padding'])
                    prep_ms = (time.perf_counter()-start)*1000
                    scores, latencies = {}, {}
                    for name in objects:
                        start = time.perf_counter()
                        scores[name] = np.stack([invoke(name, patch) for patch in mel])
                        latencies[name] = (time.perf_counter()-start)*1000
                    cache[key] = (scores, latencies, prep_ms, pad, len(mel))
                scores, latencies, prep_ms, pad, count = cache[key]
                prep.append(prep_ms); padding.append(pad); calls.append(count)
                for name in objects:
                    start = time.perf_counter()
                    values = scores[name]
                    aggregate = values.mean(0) if config['aggregation'] == 'mean' else values.max(0) if config['aggregation'] == 'max' else values[-1]
                    aggregation_ms[name].append((time.perf_counter()-start)*1000)
                    per_model[name].append(aggregate)
                    model_ms[name].append(latencies[name])
            data[prefix+'starts'] = times
            data[prefix+'ready'] = np.minimum(times+config['window'], duration)
            data[prefix+'preprocessing_ms'] = prep
            data[prefix+'padding_seconds'] = padding
            data[prefix+'calls'] = calls
            for name in objects:
                data[prefix+name] = np.stack(per_model[name])
                data[prefix+name+'__inference_ms'] = model_ms[name]
                data[prefix+name+'__aggregation_ms'] = aggregation_ms[name]
        data['resampling_ms'] = resample_ms
        data['duration'] = duration
        data['plan_sha256'] = sha(out/'plan.json')
        data['unique_windows'] = len(cache)
        data['actual_calls_per_model'] = sum(v[-1] for v in cache.values())
        np.savez_compressed(out/'raw'/f'{index:03d}.npz', **data)
        print(index+1, '/', len(plan['records']), record['dataset'], record['source_id'], 'unique windows', len(cache), flush=True)
    archive.close(); stream.close()


if __name__ == '__main__':
    {'prepare':prepare, 'run':run}[sys.argv[1]]()
