"""Prepare real development audio and strict original-weight Keras references."""
import csv
import math
import sys
from collections import Counter

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.signal import resample_poly

from common import HERE, ROOT, read, sha, write

sys.path.insert(0, str(ROOT))
from vendor.yamnet import features, params, yamnet


def main():
    output = HERE / 'prepared'
    output.mkdir(exist_ok=False)
    corpus = ROOT / 'research/non_music_expansion_20261213'
    manifest = corpus / 'development-manifest.json'
    source = read(manifest)
    assert source['split'] == 'development' and not source['reserved']
    rows = [r for r in source['records'] if r['source_category'] != 'Music']
    # Union every published grouping key before assigning calibration/evaluation.
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    for row in rows:
        keys = row.get('group_keys', []) + [row['related_group'], row['parent_recording_id']]
        for key in keys:
            parent[find(key)] = find(keys[0])
    nature = {'rain', 'wind', 'sea_waves', 'chirping_birds', 'thunderstorm', 'crickets',
              'frog', 'crow', 'hen', 'rooster', 'cow', 'sheep', 'insects', 'crackling_fire'}
    selected = []
    quotas = {'calibration': {'speech': 12, 'nature': 26, 'other': 26},
              'evaluation': {'speech': 8, 'nature': 20, 'other': 20}}
    counts = {k: Counter() for k in quotas}
    import hashlib
    for row in sorted(rows, key=lambda r: hashlib.sha256(r['record_id'].encode()).hexdigest()):
        group = find(row['related_group'])
        split = 'calibration' if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 2 == 0 else 'evaluation'
        category = 'speech' if row['source_category'] in {'Speech', 'natural conversation'} else ('nature' if row['source_category'] in nature else 'other')
        if counts[split][category] >= quotas[split][category]:
            continue
        counts[split][category] += 1
        selected.append((split, category, group, row))
    assert all(counts[s] == Counter(quotas[s]) for s in quotas), counts
    p = params.Params()
    tf.keras.backend.clear_session()
    original = yamnet.yamnet_frames_model(p)
    weights = ROOT / 'models/yamnet-reference.h5'
    assert sha(weights) == '13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744'
    original.load_weights(str(weights))  # Strict topology load; no skip_mismatch.
    inputs = tf.keras.Input(batch_shape=(1, 96, 64), name='mel')
    scores, _ = yamnet.yamnet(inputs, p)
    model = tf.keras.Model(inputs, scores)
    model.set_weights(original.get_weights())
    weight_arrays = {}
    inventory = []
    for index, layer in enumerate(model.layers):
        values = layer.get_weights()
        if values:
            inventory.append(dict(name=layer.name, type=type(layer).__name__, keys=[f'w{index}_{i}' for i in range(len(values))], shapes=[list(v.shape) for v in values]))
            weight_arrays.update({f'w{index}_{i}': v for i, v in enumerate(values)})
    np.savez(output / 'weights.npz', **weight_arrays)
    write(HERE / 'keras-layers.json', inventory)
    arrays = {'calibration': [], 'evaluation': []}
    records = []
    for split, category, group, row in selected:
        path = corpus / row['path']
        assert sha(path) == row['sha256'], path
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        audio = audio.mean(axis=1)
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
        starts = np.linspace(0, max(0, len(audio) - 15600), 3).astype(int)
        indices = []
        for start in starts:
            window = audio[start:start + 15600]
            window = np.pad(window, (0, 15600 - len(window)))
            mel, patches = features.waveform_to_log_mel_spectrogram_patches(tf.constant(window), p)
            patch = patches.numpy()[0]
            assert patch.shape == (96, 64)
            indices.append(len(arrays[split]))
            arrays[split].append(patch)
        records.append(dict(split=split, category=category, group=group, patch_indices=indices,
                            **{k: row[k] for k in ['record_id', 'path', 'sha256', 'source_category', 'license', 'attribution', 'source_url', 'original_annotation']}))
    for split, values in arrays.items():
        np.save(output / f'{split}.npy', np.array(values, dtype=np.float32)[:, None])
    evaluation = np.array(arrays['evaluation'])
    calibration = np.array(arrays['calibration'])
    floating = np.concatenate([model(x[None], training=False).numpy() for x in evaluation])
    cal_floating = np.concatenate([model(x[None], training=False).numpy() for x in calibration])
    np.save(output / 'fp32.npy', floating)
    np.save(output / 'cal-fp32.npy', cal_floating)
    classes = list(csv.DictReader((ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8')))
    assert len(classes) == 521 and [int(r['index']) for r in classes] == list(range(521))
    write(HERE / 'classes.json', classes)
    write(HERE / 'data-manifest.json', dict(source_manifest=str(manifest.relative_to(ROOT)), source_manifest_sha256=sha(manifest),
          counts=counts, records=records, final_holdout_used=False, selection='SHA256 group parity, deterministic record order, fixed stratum quotas',
          windows='Three evenly spaced 0.975 s windows per clip; 16 kHz resample_poly; canonical YAMNet mel; no augmentation'))
    write(HERE / 'fp32-source.json', dict(weights_sha256=sha(weights), weights_url='https://storage.googleapis.com/audioset/yamnet.h5',
          parameters=model.count_params(), output_shape=list(model.output_shape), source_files={str(f.relative_to(ROOT)): sha(f) for f in (ROOT / 'vendor/yamnet').glob('*.py')},
          strict_weight_loading=True, backbone_shortened=False, frontend_on_device=False))


if __name__ == '__main__':
    main()
