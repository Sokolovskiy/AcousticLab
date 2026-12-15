"""Controlled PCM gain experiment using immutable Stage 6/7 implementations."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE7 = ROOT / 'research/esp32s3_stage7_20261215'
GAINS = {'g010': .1, 'g050': .5, 'g100': 1., 'g200': 2.}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_pcm(audio, gain):
    """Multiply float32 PCM without saturation or any signal-dependent processing."""
    return (audio * np.float32(gain)).astype(np.float32)


def audio_stats(audio):
    values = audio.astype(np.float64)
    return dict(samples=len(values), peak=float(np.max(np.abs(values))),
                rms=float(np.sqrt(np.mean(values ** 2))),
                rail_samples=int(np.sum(np.abs(values) >= 1)),
                clipping_fraction=float(np.mean(np.abs(values) >= 1)))


def prepare():
    import soundfile as sf
    import tensorflow as tf
    from scipy.signal import resample_poly
    sys.path.insert(0, str(ROOT))
    from vendor.yamnet import features, params, yamnet
    assert not (HERE / 'inputs.json').exists()
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    p = params.Params()
    original = yamnet.yamnet_frames_model(p)
    weights = ROOT / 'models/yamnet-reference.h5'
    assert sha(weights) == read(ROOT / 'research/esp32s3_stage4_20261215/fp32-source.json')['weights_sha256']
    original.load_weights(str(weights))
    inputs = tf.keras.Input(batch_shape=(1, 96, 64), name='mel')
    scores, _ = yamnet.yamnet(inputs, p)
    model = tf.keras.Model(inputs, scores)
    model.set_weights(original.get_weights())
    extract = tf.function(lambda waveform: features.waveform_to_log_mel_spectrogram_patches(waveform, p)[1][0],
                          input_signature=[tf.TensorSpec([15600], tf.float32)])
    forward = tf.function(lambda patch: model(patch[None], training=False)[0],
                          input_signature=[tf.TensorSpec([96, 64], tf.float32)])
    records = read(STAGE7 / 'data-manifest.json')['records']
    old_mel = np.load(STAGE7 / 'prepared/mel.npy', mmap_mode='r')
    old_fp = np.load(STAGE7 / 'prepared/fp32.npy', mmap_mode='r')
    metadata = dict(gains=GAINS, records=[], baseline_max_mel_error=0., baseline_max_score_error=0.,
                    source_manifest_sha256=sha(STAGE7 / 'data-manifest.json'))
    arrays = {key: [] for key in GAINS if key != 'g100'}
    predictions = {key: [] for key in arrays}
    (HERE / 'prepared').mkdir(exist_ok=True)
    examples = {}
    mapping = read(STAGE7 / 'class-mapping.json')['exact']
    for number, record in enumerate(records):
        path = ROOT / record['path']
        assert sha(path) == record['sha256']
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        assert hashlib.sha256(audio.tobytes()).hexdigest() == record['decoded_float32_sha256']
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio.mean(axis=1), 16000 // divisor, rate // divisor).astype(np.float32)
        starts = list(range(0, len(audio) - 15600 + 1, 8000))
        assert starts == record['starts_samples']
        eligible = audio_stats(audio)['peak'] < .5
        row = dict(record_index=number, filename=record['filename'], boost_eligible=eligible, levels={})
        for key, gain in GAINS.items():
            if key == 'g200' and not eligible:
                continue
            scaled = scale_pcm(audio, gain)
            stats = audio_stats(scaled)
            if key == 'g200':
                assert stats['rail_samples'] == 0
            indices = record['patch_indices'] if key == 'g100' else []
            row['levels'][key] = dict(**stats, patch_indices=indices)
            for offset, start in enumerate(starts):
                patch = extract(tf.constant(scaled[start:start + 15600])).numpy()
                score = forward(tf.constant(patch)).numpy()
                if key == 'g100':
                    index = record['patch_indices'][offset]
                    mel_error = float(np.max(np.abs(patch - old_mel[index, 0])))
                    score_error = float(np.max(np.abs(score - old_fp[index])))
                    metadata['baseline_max_mel_error'] = max(metadata['baseline_max_mel_error'], mel_error)
                    metadata['baseline_max_score_error'] = max(metadata['baseline_max_score_error'], score_error)
                    assert mel_error <= 1e-5 and score_error <= 1e-5
                else:
                    indices.append(len(arrays[key]))
                    arrays[key].append(patch[None])
                    predictions[key].append(score)
                for label, index in mapping.items():
                    if record['states'][index] == 1 and offset == 0:
                        examples.setdefault(label, {})
                        if key not in examples[label]:
                            examples[label][key] = dict(record_index=number, patch=patch.tolist())
        metadata['records'].append(row)
        if (number + 1) % 25 == 0:
            print('Prepared', number + 1, '/', len(records), flush=True)
    for key in arrays:
        np.save(HERE / f'prepared/{key}-mel.npy', np.asarray(arrays[key], dtype=np.float32))
        np.save(HERE / f'prepared/{key}-fp32.npy', np.asarray(predictions[key], dtype=np.float32))
    # Pair spectrogram examples by source, using the first eligible positive per class.
    write(HERE / 'spectrogram-candidates.json', examples)
    write(HERE / 'inputs.json', metadata)


def infer(scheme, shard=0, shards=1):
    sys.path.insert(0, str(ROOT / 'research/esp32s3_stage6_20261215'))
    from evaluate import restore, integer, TargetPlatform, BASE, verify_archives
    import torch
    import esp_ppq
    verify_archives()
    for name, meta in read(ROOT / 'research/esp32s3_stage6_20261215/evidence-manifest.json').items():
        assert sha(ROOT / 'research/esp32s3_stage6_20261215' / name) == meta['sha256']
    review = read(ROOT / 'research/esp32s3_stage5_20261215/source-review.json')
    package = Path(esp_ppq.__file__).parent
    for key, meta in review['reviewed_files'].items():
        path = package / key.removeprefix('esp-ppq/') if key.startswith('esp-ppq/') else Path(meta['path'])
        assert sha(path) == meta['sha256'], path
    torch.set_num_threads(1)
    graph, executor, _ = restore(scheme)
    for op in graph.operations.values():
        op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
    ref = read(BASE / f'references/espdl-{scheme}.json')
    limits = np.iinfo(np.int16)
    started = time.monotonic()
    for key in ['g010', 'g050', 'g200']:
        suffix = f'-shard{shard}of{shards}' if shards > 1 else ''
        destination = HERE / f'prepared/{key}-{scheme}{suffix}.npy'
        assert not destination.exists()
        values = np.load(HERE / f'prepared/{key}-mel.npy', mmap_mode='r')
        start, stop = len(values) * shard // shards, len(values) * (shard + 1) // shards
        output, clipped = [], 0
        with torch.no_grad():
            for index in range(start, stop):
                row = values[index]
                rounded = np.floor(row.astype(np.float64) / ref['input_scale'] + .5)
                clipped += int(((rounded < limits.min) | (rounded > limits.max)).sum())
                quantized = np.clip(rounded, limits.min, limits.max).astype(np.int16)
                y = executor.forward(torch.from_numpy(quantized[None].astype(np.float64) * ref['input_scale']))[0]
                assert y.dtype == torch.float64
                output.append(integer(y, ref['output_scale'], np.int16)[0])
                if (index + 1) % 500 == 0:
                    print(scheme, key, index + 1, '/', len(values), 'seconds', round(time.monotonic() - started), flush=True)
        np.save(destination, np.asarray(output, dtype=np.int16))
        write(HERE / f'{key}-{scheme}{suffix}.json', dict(patches=stop-start, start=start, stop=stop,
              mel_input_clipped=clipped, mel_input_elements=int((stop-start) * np.prod(values.shape[1:])), output_scale=ref['output_scale'],
              model_sha256=ref['model_sha256'], output_sha256=sha(destination)))


def merge(shards):
    for scheme in ['w8a16', 'w16a16']:
        for key in ['g010', 'g050', 'g200']:
            rows = [read(HERE / f'{key}-{scheme}-shard{i}of{shards}.json') for i in range(shards)]
            assert all(row['output_scale'] == rows[0]['output_scale'] and
                       row['model_sha256'] == rows[0]['model_sha256'] for row in rows)
            assert rows[0]['start'] == 0
            assert all(a['stop'] == b['start'] for a, b in zip(rows, rows[1:]))
            expected = len(np.load(HERE / f'prepared/{key}-mel.npy', mmap_mode='r'))
            assert rows[-1]['stop'] == expected
            parts = []
            for i, row in enumerate(rows):
                path = HERE / f'prepared/{key}-{scheme}-shard{i}of{shards}.npy'
                assert sha(path) == row['output_sha256']
                part = np.load(path)
                assert part.shape == (row['patches'], 521)
                parts.append(part)
            destination = HERE / f'prepared/{key}-{scheme}.npy'
            assert not destination.exists()
            np.save(destination, np.concatenate(parts))
            write(HERE / f'{key}-{scheme}.json', dict(patches=expected,
                mel_input_clipped=sum(r['mel_input_clipped'] for r in rows),
                mel_input_elements=sum(r['mel_input_elements'] for r in rows),
                output_scale=rows[0]['output_scale'], model_sha256=rows[0]['model_sha256'],
                output_sha256=sha(destination), shards=shards))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'w8a16', 'w16a16', 'merge'])
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards
    if args.action == 'prepare':
        prepare()
    elif args.action == 'merge':
        merge(args.shards)
    else:
        infer(args.action, args.shard, args.shards)
