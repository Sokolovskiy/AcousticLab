"""Acquire the immutable public release and prepare source-disjoint audio."""
import csv
import hashlib
import json
import math
import re
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import tensorflow as tf
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'research/esp32s3_stage4_20261215'
URL = 'https://zenodo.org/api/records/4560759/files/DESED_public_eval.tar.gz/content'
MD5 = 'c1bf328257523f7e93244f3c1b160eb4'
SHA256 = '915e36102c1836e7e8be35bb4884dd6cb525cfbd29479ebf107c084625b9765c'
TARGETS = {'Speech': 'Speech', 'Dog': 'Dog', 'Cat': 'Cat',
           'Blender': 'Blender', 'Frying': 'Frying (food)', 'Vacuum_cleaner': 'Vacuum cleaner'}


def digest(path, algorithm='sha256'):
    value = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    if Path(path).exists():
        assert read(path) == value, f'Existing partial artifact differs: {path}'
        return
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def historical_index():
    """Read only historical/non-holdout inventories; never inspect reserved data."""
    ids, hashes, inputs = set(), set(), {}
    paths = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    for name in paths:
        lower = name.lower()
        if any(key in lower for key in ['holdout', 'dataset-manifest', 'draft-before', 'stage7']):
            continue
        if not lower.endswith(('.json', '.csv', '.tsv')):
            continue
        if not any(key in lower for key in ['manifest', 'historical-sources', 'historical-inventory', 'evaluated-annotation']):
            continue
        path = ROOT / name
        if path.stat().st_size > 80_000_000:
            raise ValueError(f'Inventory requires explicit review: {name}')
        text = path.read_text(encoding='utf-8-sig')
        inputs[name] = dict(sha256=digest(path), bytes=path.stat().st_size)
        ids.update(re.findall(r'(?<![A-Za-z0-9_-])([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])', text))
        # Filenames append an underscore to the eleven-character video ID.
        ids.update(re.findall(r'([A-Za-z0-9_-]{11})_\d+(?:\.\d+)?_\d+', text))
        hashes.update(re.findall(r'\b[a-f0-9]{64}\b', text))
    return ids, hashes, inputs


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from vendor.yamnet import features, params, yamnet
    assert not (HERE / 'data-manifest.json').exists(), 'Use a new research directory'
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    archive = HERE / 'data/DESED_public_eval.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        with requests.get(URL, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with archive.open('xb') as stream:
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
    assert digest(archive, 'md5') == MD5, 'Incomplete or altered release'
    assert digest(archive) == SHA256, 'Release differs from the Stage 7 pinned bytes'
    members = []
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            if not member.isfile():
                continue
            target = (HERE / 'data' / member.name).resolve()
            assert target.is_relative_to((HERE / 'data').resolve())
            assert not member.issym() and not member.islnk()
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = source.extractfile(member).read()
            if target.exists():
                assert target.read_bytes() == payload
            else:
                target.write_bytes(payload)
            members.append(dict(path=member.name, bytes=len(payload), sha256=digest(target)))
    write(HERE / 'release-manifest.json', dict(url=URL, md5=MD5, sha256=digest(archive), members=members))
    print('Extracted', len(members), flush=True)
    tables = [HERE / 'data' / m['path'] for m in members if m['path'].endswith(('.tsv', '.csv'))]
    print('Tables', tables, flush=True)
    labels = HERE / 'public.tsv'
    events = list(csv.DictReader(labels.open(encoding='utf-8'), delimiter='\t'))
    # The downloaded repository copy must match the version shipped with audio.
    matching = [p for p in tables if p.name == 'public.tsv']
    assert len(matching) == 1
    assert list(csv.DictReader(matching[0].open(), delimiter='\t')) == events
    classes = read(BASE / 'classes.json')
    mapping = {key: next(int(c['index']) for c in classes if c['display_name'] == value)
               for key, value in TARGETS.items()}
    write(HERE / 'class-mapping.json', dict(exact=mapping, names=TARGETS,
        excluded=['Alarm_bell_ringing', 'Dishes', 'Running_water', 'Electric_shaver_toothbrush'],
        policy='Only six exact target projections have known negatives. All other YAMNet classes are Unknown.'))
    old_ids, old_hashes, inventory = historical_index()
    write(HERE / 'historical-inputs.json', inventory)
    licenses = {r['filename']: r for r in csv.DictReader(
        (HERE / 'data/license_public_eval.tsv').open(encoding='utf-8'), delimiter='\t')}
    grouped = {}
    for row in events:
        assert row['event_label'] in set(TARGETS) | {'Alarm_bell_ringing', 'Dishes', 'Running_water', 'Electric_shaver_toothbrush'}
        assert 0 <= float(row['onset']) < float(row['offset']) and math.isfinite(float(row['offset']))
        grouped.setdefault(row['filename'], []).append(row)
    p = params.Params()
    original = yamnet.yamnet_frames_model(p)
    weights = ROOT / 'models/yamnet-reference.h5'
    assert digest(weights) == read(BASE / 'fp32-source.json')['weights_sha256']
    original.load_weights(str(weights))
    inputs = tf.keras.Input(batch_shape=(1, 96, 64), name='mel')
    scores, _ = yamnet.yamnet(inputs, p)
    model = tf.keras.Model(inputs, scores)
    model.set_weights(original.get_weights())
    extract = tf.function(lambda waveform: features.waveform_to_log_mel_spectrogram_patches(waveform, p)[1][0],
                          input_signature=[tf.TensorSpec([15600], tf.float32)])
    forward = tf.function(lambda patch: model(patch[None], training=False)[0],
                          input_signature=[tf.TensorSpec([96, 64], tf.float32)])
    out = HERE / 'prepared'
    out.mkdir(exist_ok=True)
    records, rejected, patches, floating = [], [], [], []
    seen_hashes = set()
    for filename in sorted(grouped):
        source_id = filename[:11]
        license_row = licenses.get(filename)
        if not license_row or license_row['license'] != 'Creative Commons Attribution license (reuse allowed)':
            rejected.append(dict(filename=filename, source_id=source_id, reason='missing explicit per-file CC-BY license or creator metadata'))
            continue
        path = HERE / 'data/audio/eval/public' / filename
        checksum = digest(path)
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        assert all(float(e['offset']) <= len(audio) / rate + .001 for e in grouped[filename])
        native_hash = hashlib.sha256(audio.tobytes()).hexdigest()
        if source_id in old_ids or checksum in old_hashes or native_hash in old_hashes:
            rejected.append(dict(filename=filename, source_id=source_id, reason='historical identity or audio hash'))
            continue
        assert checksum not in seen_hashes, 'Duplicate audio in public release'
        seen_hashes.add(checksum)
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio.mean(axis=1), 16000 // divisor, rate // divisor).astype(np.float32)
        assert len(audio) >= 15600 and np.isfinite(audio).all()
        starts = list(range(0, len(audio) - 15600 + 1, 8000))
        indices = []
        for start in starts:
            waveform = tf.constant(audio[start:start + 15600])
            patch = extract(waveform).numpy()
            assert patch.shape == (96, 64)
            prediction = forward(tf.constant(patch)).numpy()
            if not patches:
                _, eager = features.waveform_to_log_mel_spectrogram_patches(waveform, p)
                eager_score = model(eager[:1], training=False).numpy()[0]
                assert np.allclose(patch, eager.numpy()[0], rtol=0, atol=1e-5)
                assert np.allclose(prediction, eager_score, rtol=0, atol=1e-5)
                write(HERE / 'graph-eager-check.json', dict(mel_max_abs=float(np.max(np.abs(patch-eager.numpy()[0]))),
                    score_max_abs=float(np.max(np.abs(prediction-eager_score))), tolerance=1e-5,
                    method='Same immutable Keras model/frontend; tf.function avoids per-window Python overhead'))
            indices.append(len(patches))
            patches.append(patch)
            floating.append(prediction)
        present = {e['event_label'] for e in grouped[filename]}
        states = [-1] * 521
        for name, index in mapping.items():
            states[index] = int(name in present)
        records.append(dict(filename=filename, source_id=source_id, group='youtube-uploader:' + license_row['uploader_id'],
            uploader_id=license_row['uploader_id'], uploader=license_row['uploader'], license=license_row['license'],
            path=path.relative_to(ROOT).as_posix(), sha256=checksum, decoded_float32_sha256=native_hash,
            bytes=path.stat().st_size, duration=len(audio) / 16000, starts_samples=starts,
            patch_indices=indices, states=states, events=grouped[filename],
            attribution=license_row['uploader'] + '; DESED public eval; Turpault, Serizel, Shah, Salamon; video ' + source_id,
            original_url='https://www.youtube.com/watch?v=' + source_id))
        if len(records) % 25 == 0:
            print('Prepared', len(records), 'clips', len(patches), 'patches', flush=True)
    np.save(out / 'mel.npy', np.asarray(patches, dtype=np.float32)[:, None])
    np.save(out / 'fp32.npy', np.asarray(floating, dtype=np.float32))
    write(HERE / 'overlap-audit.json', dict(historical_inventories=len(inventory),
        identity_tokens=len(old_ids), hash_tokens=len(old_hashes), candidate_clips=len(grouped),
        rejected=rejected, accepted_clips=len(records), accepted_video_groups=len({r['source_id'] for r in records}),
        accepted_creator_groups=len({r['group'] for r in records}),
        checked=['video ID', 'file SHA-256', 'published decoded PCM hashes where available'],
        limitations='No proof against reuploads, shared creators/sessions, unseen historical data or YAMNet pretraining. Final Holdout files not opened.'))
    write(HERE / 'data-manifest.json', dict(initial_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'],text=True).strip(),
        records=records, windows='0.975 s, hop 0.5 s, 16 kHz resample_poly, canonical 96x64 mel; incomplete trailing window omitted',
        threshold=0.5, class_count=521, final_holdout_used=False, labels_sha256=digest(labels),
        selection='All release clips passing historical identity/hash exclusions; no prediction-based selection'))


if __name__ == '__main__':
    main()
