"""Paired gain/limiter study using the unchanged Stage 10 numerical path."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE10 = ROOT / 'research/esp32s3_stage10_20261215'
STAGE9 = ROOT / 'research/esp32s3_stage9_1_20261215'
FILES = ['original.wav', 'fixed-x08.wav', 'limiter-x16.wav', 'limiter-x64.wav']
FORMATS = ['fp32', 'w8a16', 'w16a16']
WINDOW, HOP, RATE = 15600, 8000, 16000


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_stage10():
    spec = importlib.util.spec_from_file_location('stage10_gain', STAGE10 / 'experiment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def starts(samples):
    return list(range(0, samples - WINDOW + 1, HOP))


def rank(scores, count=5):
    """Resolve ties deterministically by ascending canonical class index."""
    return np.argsort(-scores, axis=-1, kind='stable')[..., :count]


def comparison(baseline, actual):
    assert baseline.shape == actual.shape and baseline.ndim == 2
    left, right = rank(baseline), rank(actual)
    overlap = [len(set(a) & set(b)) / 5 for a, b in zip(left, right)]
    return dict(top1_agreement=float(np.mean(left[:, 0] == right[:, 0])),
                top5_agreement=float(np.mean(overlap)),
                top5_exact_set_agreement=float(np.mean([set(a) == set(b) for a, b in zip(left, right)])),
                rmse=float(np.sqrt(np.mean((actual.astype(np.float64) - baseline) ** 2))))


def prepare():
    import soundfile as sf
    import tensorflow as tf
    sys.path.insert(0, str(ROOT))
    from vendor.yamnet import features, params, yamnet
    assert not (HERE / 'inputs.json').exists(), 'Use a fresh study directory'
    (HERE / 'prepared').mkdir(exist_ok=False)
    manifest = {row['path']: row for row in read(STAGE9 / 'results/manifest.json')}
    records, audio_rows = [], []
    for filename in FILES:
        path = STAGE9 / 'results/speech-10s' / filename
        expected = manifest[path.relative_to(ROOT).as_posix()]
        assert sha(path) == expected['sha256'] and path.stat().st_size == expected['bytes']
        info = sf.info(path)
        assert info.format == 'WAV' and info.subtype == 'PCM_24'
        assert info.samplerate == RATE and info.channels == 1 and info.frames == 160000
        audio, rate = sf.read(path, dtype='float32')
        assert rate == RATE and audio.ndim == 1 and np.isfinite(audio).all()
        audio_rows.append(audio)
        records.append(dict(filename=filename, path=path.relative_to(ROOT).as_posix(),
                            sha256=sha(path), bytes=path.stat().st_size, format=info.format,
                            subtype=info.subtype, rate=rate, channels=info.channels,
                            decoded_float32_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
                            **load_stage10().audio_stats(audio)))
    assert len({row['samples'] for row in records}) == 1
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
                          input_signature=[tf.TensorSpec([WINDOW], tf.float32)])
    forward = tf.function(lambda patch: model(patch[None], training=False)[0],
                          input_signature=[tf.TensorSpec([96, 64], tf.float32)])
    # Recheck the Stage 10 path with archived inputs, without changing old evidence.
    old_mel = np.load(STAGE10 / 'prepared/g010-mel.npy', mmap_mode='r')
    old_scores = np.load(STAGE10 / 'prepared/g010-fp32.npy', mmap_mode='r')
    probe_errors = []
    for index in [0, len(old_mel) - 1]:
        error = float(np.max(np.abs(forward(tf.constant(old_mel[index, 0])).numpy() - old_scores[index])))
        assert error <= 1e-5
        probe_errors.append(error)
    window_starts = starts(len(audio_rows[0]))
    spectrograms = []
    for filename, audio in zip(FILES, audio_rows):
        patches = np.stack([extract(tf.constant(audio[start:start + WINDOW])).numpy() for start in window_starts])
        outputs = np.stack([forward(tf.constant(patch)).numpy() for patch in patches])
        np.save(HERE / f'prepared/{filename[:-4]}-mel.npy', patches[:, None])
        np.save(HERE / f'prepared/{filename[:-4]}-fp32.npy', outputs)
        spectrograms.append(features.waveform_to_log_mel_spectrogram_patches(tf.constant(audio), p)[0].numpy())
    np.save(HERE / 'prepared/spectrograms.npy', np.stack(spectrograms))
    write(HERE / 'inputs.json', dict(records=records, starts_samples=window_starts,
          window_samples=WINDOW, hop_samples=HOP, sample_rate=RATE, windows_per_file=len(window_starts),
          tail_samples=len(audio_rows[0]) - window_starts[-1] - WINDOW,
          fp32_archived_probe_max_errors=probe_errors, frontend='Unchanged vendor/yamnet; identical Stage 10 call path',
          amplitude_processing='None; PCM_24 decoding only; no resampling needed', final_holdout_used=False))


def infer(scheme):
    sys.path.insert(0, str(ROOT / 'research/esp32s3_stage6_20261215'))
    from evaluate import restore, integer, TargetPlatform, BASE
    import torch
    # Reuse all archive/package integrity checks in the Stage 10 implementation.
    from evaluate import verify_archives
    verify_archives()
    import esp_ppq
    for name, meta in read(ROOT / 'research/esp32s3_stage6_20261215/evidence-manifest.json').items():
        assert sha(ROOT / 'research/esp32s3_stage6_20261215' / name) == meta['sha256']
    package = Path(esp_ppq.__file__).parent
    for key, meta in read(ROOT / 'research/esp32s3_stage5_20261215/source-review.json')['reviewed_files'].items():
        path = package / key.removeprefix('esp-ppq/') if key.startswith('esp-ppq/') else Path(meta['path'])
        assert sha(path) == meta['sha256']
    torch.set_num_threads(1)
    graph, executor, _ = restore(scheme)
    for op in graph.operations.values():
        op.platform = TargetPlatform.ESPDL_S3_H_PRE_INT16
    ref = read(BASE / f'references/espdl-{scheme}.json')

    def execute(patches):
        output, clipped = [], 0
        with torch.no_grad():
            for patch in patches:
                rounded = np.floor(patch.astype(np.float64) / ref['input_scale'] + .5)
                clipped += int(((rounded < -32768) | (rounded > 32767)).sum())
                quantized = np.clip(rounded, -32768, 32767).astype(np.int16)
                y = executor.forward(torch.from_numpy(quantized[None].astype(np.float64) * ref['input_scale']))[0]
                assert y.dtype == torch.float64
                output.append(integer(y, ref['output_scale'], np.int16)[0])
        return np.array(output, dtype=np.int16), clipped

    old_mel = np.load(STAGE10 / 'prepared/g010-mel.npy', mmap_mode='r')
    old_scores = np.load(STAGE10 / f'prepared/g010-{scheme}.npy', mmap_mode='r')
    probe_indices = [0, len(old_mel) - 1]
    probes, _ = execute(old_mel[probe_indices])
    assert np.array_equal(probes, old_scores[probe_indices])
    rows = []
    for filename in FILES:
        destination = HERE / f'prepared/{filename[:-4]}-{scheme}.npy'
        assert not destination.exists()
        patches = np.load(HERE / f'prepared/{filename[:-4]}-mel.npy')
        outputs, clipped = execute(patches)
        np.save(destination, outputs)
        rows.append(dict(filename=filename, patches=len(patches), mel_input_clipped=clipped,
                         mel_input_elements=int(patches.size), output_sha256=sha(destination)))
        print(scheme, filename, 'completed', flush=True)
    write(HERE / f'{scheme}.json', dict(model_sha256=ref['model_sha256'], input_scale=ref['input_scale'],
          output_scale=ref['output_scale'], records=rows, archived_probe_indices=probe_indices,
          archived_probes_bit_exact=True, method='Unchanged Stage 10 FP64 diagnostic reference; no device execution'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'w8a16', 'w16a16'])
    action = parser.parse_args().action
    prepare() if action == 'prepare' else infer(action)


if __name__ == '__main__':
    main()
