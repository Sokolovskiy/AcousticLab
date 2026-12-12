"""Disjoint source shards; preserve existing raw files and frozen study code."""
from study import *

def run(shard, shards):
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
    (out/'raw').mkdir(exist_ok=True)
    for index, record in enumerate(plan['records']):
        if index % shards != shard or (out/'raw'/f'{index:03d}.npz').exists():
            continue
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


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
