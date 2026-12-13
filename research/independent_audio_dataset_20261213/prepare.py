"""Prepare a conservative ESC-50 subset without loading any model or prediction."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from core import HERE, ROOT, SPLITS, allocate, analyze_audio, near_duplicate, read, sha, write

REVISION = '33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
BASE = f'https://raw.githubusercontent.com/karolpiczak/ESC-50/{REVISION}'
SKIP = {'deps', 'deps-qat075', 'node_modules', 'managed_components', 'build', '__pycache__'}
IDENTITIES = {'source_id', 'src_file', 'fname', 'recording_id', 'parent_recording_id', 'video_id', 'original_source_id'}
# Only direct semantic equivalents are transferred; siblings and inferred ancestors are not.
CATEGORY_MAP = {
    'dog': 'Dog', 'rooster': 'Chicken, rooster', 'pig': 'Pig', 'cow': 'Cattle, bovinae',
    'frog': 'Frog', 'cat': 'Cat', 'hen': 'Chicken, rooster', 'insects': 'Insect',
    'sheep': 'Sheep', 'crow': 'Crow', 'rain': 'Rain', 'sea_waves': 'Waves, surf',
    'crackling_fire': 'Fire', 'crickets': 'Cricket', 'chirping_birds': 'Bird vocalization, bird call, bird song',
    'water_drops': 'Drip', 'wind': 'Wind', 'pouring_water': 'Pour', 'toilet_flush': 'Toilet flush',
    'thunderstorm': 'Thunderstorm', 'crying_baby': 'Baby cry, infant cry', 'sneezing': 'Sneeze',
    'clapping': 'Clapping', 'breathing': 'Breathing', 'coughing': 'Cough', 'footsteps': 'Walk, footsteps',
    'laughing': 'Laughter', 'brushing_teeth': 'Toothbrush', 'snoring': 'Snoring', 'drinking_sipping': None,
    'door_wood_knock': 'Knock', 'mouse_click': None, 'keyboard_typing': 'Computer keyboard',
    'door_wood_creaks': 'Creak', 'can_opening': None, 'washing_machine': None,
    'vacuum_cleaner': 'Vacuum cleaner', 'clock_alarm': 'Alarm clock', 'clock_tick': 'Tick-tock',
    'glass_breaking': 'Shatter', 'helicopter': 'Helicopter', 'chainsaw': 'Chainsaw', 'siren': 'Siren',
    'car_horn': 'Vehicle horn, car horn, honking', 'engine': 'Engine', 'train': 'Train',
    'church_bells': 'Church bell', 'airplane': 'Aircraft', 'fireworks': 'Fireworks', 'hand_saw': 'Sawing'}


def eligible_path(path):
    return HERE not in path.parents and not SKIP.intersection(path.parts)


def snapshot():
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    paths = {ROOT / name for name in tracked if name and name != 'AGENTS.md' and not name.startswith('research/independent_audio_dataset_20261213/')}
    for folder in ('models', 'research'):
        paths.update(path for path in (ROOT / folder).rglob('*') if eligible_path(path) and path.suffix in ('.tflite', '.h5', '.pt', '.pth', '.onnx'))
    return {str(path.relative_to(ROOT)).replace('\\', '/'): sha(path) for path in sorted(paths) if path.is_file()}


def historical_inventory():
    sources, hashes, evidence, errors = defaultdict(set), set(), [], []
    def collect(value, origin):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in IDENTITIES and isinstance(child, (str, int)):
                    sources[str(child)].add(origin)
                if key in ('sha256', 'decoded_pcm_sha256') and isinstance(child, str):
                    hashes.add(child)
                # Historical excluded IDs are conservatively retained as unavailable.
                if key == 'historical_excluded_source_ids' and isinstance(child, list):
                    for identifier in child:
                        sources[str(identifier)].add(origin)
                collect(child, origin)
        elif isinstance(value, list):
            for child in value:
                collect(child, origin)
        elif isinstance(value, str):
            for identifier in re.findall(r'\b[1-5]-(\d+)-[A-Z]-\d+\.wav', value):
                sources[identifier].add(origin)
    for folder in ('research', 'reports', 'models/validation'):
        for path in sorted((ROOT / folder).rglob('*')):
            if not path.is_file() or not eligible_path(path) or path.suffix not in ('.json', '.csv', '.tsv'):
                continue
            if path.name in ('source-tree.json', 'ontology.json', 'zenodo-record.json', 'esc50.csv') or 'FSD50K.metadata' in path.parts:
                continue
            origin = path.relative_to(ROOT).as_posix()
            before = sum(len(v) for v in sources.values())
            try:
                if path.suffix == '.json':
                    collect(read(path), origin)
                else:
                    with path.open(encoding='utf-8-sig', newline='') as stream:
                        for row in csv.DictReader(stream, delimiter='\t' if path.suffix == '.tsv' else ','):
                            collect(row, origin)
                after = sum(len(v) for v in sources.values())
                evidence.append(dict(path=origin, sha256=sha(path), identity_references_added=after - before))
            except (ValueError, UnicodeError, csv.Error) as error:
                errors.append(dict(path=origin, error=str(error)))
    # All FSD ground truth IDs are conservatively blocked, not asserted to be measured use.
    return dict(sources=[dict(source_id=key, evidence=sorted(value)) for key, value in sorted(sources.items())],
                known_hashes=sorted(hashes), evidence=evidence, parse_errors=errors,
                policy='Conservative union of historical identities, including full FSD metadata inventories; inventory presence is not proof of inference or training',
                roles='training/calibration/validation/test/diagnostic retained through evidence paths; ambiguous roles remain unknown')


def download(row, blobs):
    path = HERE / 'audio' / row['filename']
    url = BASE + '/audio/' + row['filename']
    if not path.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=45) as response:
                    raw = response.read()
                blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
                if blob != blobs['audio/' + row['filename']]:
                    raise ValueError('Upstream blob mismatch')
                with path.open('xb') as stream:
                    stream.write(raw)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1)
    raw = path.read_bytes()
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == blobs['audio/' + row['filename']]
    return path


def main():
    if (HERE / 'dataset-manifest.json').exists():
        raise SystemExit('Frozen result exists; use a separate research directory for a new run')
    (HERE / 'audio').mkdir(exist_ok=True)
    (HERE / 'cache').mkdir(exist_ok=True)
    if not (HERE / 'protected-before.json').exists():
        write(HERE / 'protected-before.json', snapshot())
    history = historical_inventory()
    if not (HERE / 'historical-sources.json').exists():
        write(HERE / 'historical-sources.json', history)
    used = {row['source_id'] for row in history['sources']}
    labels_path = ROOT / 'research/yamnet_extended/models/yamnet_extended_class_map.csv'
    labels = list(csv.DictReader(labels_path.open(encoding='utf-8-sig')))
    assert len(labels) == 522 and [int(row['index']) for row in labels] == list(range(522))
    base_labels = list(csv.DictReader((ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8-sig')))
    assert labels[:521] == base_labels
    by_name = {row['display_name']: int(row['index']) for row in labels}
    unknown_mappings = {key: value for key, value in CATEGORY_MAP.items() if value and value not in by_name}
    if unknown_mappings:
        raise ValueError(unknown_mappings)
    mapping = {key: by_name[value] if value else None for key, value in CATEGORY_MAP.items()}
    write(HERE / 'class-mapping.json', dict(canonical_path=labels_path.relative_to(ROOT).as_posix(), canonical_sha256=sha(labels_path),
          classes=labels, source_mapping=mapping, policy='Direct clip-level equivalence only; no sibling expansion, no automatic negatives, no window propagation; unmapped=Unknown'))
    source = ROOT / 'models/validation/esc50'
    for name in ('LICENSE', 'esc50.csv'):
        destination = HERE / ('ESC50-LICENSE.txt' if name == 'LICENSE' else name)
        if not destination.exists():
            shutil.copyfile(source / name, destination)
    tree = read(source / 'source-tree.json')
    assert tree['sha'] == REVISION
    blobs = {row['path']: row['sha'] for row in tree['tree'] if row['type'] == 'blob'}
    for local_name, upstream_name in (('esc50.csv', 'meta/esc50.csv'), ('LICENSE', 'LICENSE')):
        raw = (source / local_name).read_bytes()
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == blobs[upstream_name]
    license_text = (source / 'LICENSE').read_text(encoding='utf-8')
    attribution = {}
    for line in license_text.splitlines():
        found = re.search(r'\[([1-5]-(\d+)-[A-Z])\.ogg\].*?by (.+?) \[([^\]]+)\]', line)
        if found:
            attribution[found[1]] = dict(uploader=found[3], license=found[4], text=line)
    candidates, excluded, seen = [], [], set()
    for row in sorted(csv.DictReader((source / 'esc50.csv').open(encoding='utf-8')), key=lambda row: row['filename']):
        identifier = row['src_file']
        if identifier in used:
            excluded.append(dict(filename=row['filename'], source_id=identifier, reason='historical_identity_or_conservative_inventory'))
            continue
        if identifier in seen:
            excluded.append(dict(filename=row['filename'], source_id=identifier, reason='same_parent_source'))
            continue
        seen.add(identifier)
        row['attribution'] = attribution.get(row['filename'].rsplit('-', 1)[0])
        if not row['attribution']:
            excluded.append(dict(filename=row['filename'], source_id=identifier, reason='missing_attribution'))
            continue
        candidates.append(row)
    print('Eligible original sources before audio audit:', len(candidates), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(lambda row: download(row, blobs), candidates))
    audio_paths = sorted({path for folder in ('research', 'models/validation') for path in (ROOT / folder).rglob('*')
                          if eligible_path(path) and path.suffix.lower() in ('.wav', '.flac', '.ogg', '.mp3', '.m4a')})
    def analyze_old(path):
        key = hashlib.sha256(str(path).encode()).hexdigest()
        cache = HERE / 'cache' / (key + '.npz')
        if cache.exists():
            with np.load(cache) as data:
                return dict(path=path.relative_to(ROOT).as_posix(), sha256=str(data['file_hash']), decoded_pcm_sha256=str(data['pcm_hash']), fingerprint=data['fingerprint'])
        try:
            metrics, fingerprint, normalized = analyze_audio(path)
            np.savez_compressed(cache, file_hash=sha(path), pcm_hash=metrics['decoded_pcm_sha256'], fingerprint=fingerprint, waveform=normalized)
            return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path), decoded_pcm_sha256=metrics['decoded_pcm_sha256'], fingerprint=fingerprint)
        except Exception as error:
            return dict(path=path.relative_to(ROOT).as_posix(), error=str(error))
    old_audio = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, row in enumerate(pool.map(analyze_old, audio_paths)):
            old_audio.append(row)
            if index % 500 == 0:
                print('Historical audio audit:', index, '/', len(audio_paths), flush=True)
    valid_old = [row for row in old_audio if 'error' not in row]
    historical_fingerprints = np.array([row['fingerprint'] for row in valid_old])
    exact = set(history['known_hashes']) | {row[key] for row in valid_old for key in ('sha256', 'decoded_pcm_sha256')}
    records, near_matches, accepted_waves, accepted_fingerprints = [], [], [], []
    for index, (row, path) in enumerate(zip(candidates, paths)):
        metrics, fingerprint, waveform = analyze_audio(path)
        file_hash = sha(path)
        if file_hash in exact or metrics['decoded_pcm_sha256'] in exact or metrics['rms'] < 1e-7:
            excluded.append(dict(filename=row['filename'], source_id=row['src_file'], reason='exact_duplicate_or_silence'))
            continue
        scores = historical_fingerprints @ fingerprint if len(valid_old) else []
        matches = []
        for neighbor in np.argsort(scores)[-10:]:
            if scores[neighbor] < .95:
                continue
            historical = valid_old[neighbor]
            key = hashlib.sha256(str(ROOT / historical['path']).encode()).hexdigest()
            with np.load(HERE / 'cache' / (key + '.npz')) as data:
                duplicate, score = near_duplicate(waveform, data['waveform'])
            if duplicate:
                matches.append(dict(path=historical['path'], correlation=score, scope='history'))
        if accepted_fingerprints:
            scores = np.array(accepted_fingerprints) @ fingerprint
            for neighbor in np.argsort(scores)[-10:]:
                if scores[neighbor] >= .95:
                    duplicate, score = near_duplicate(waveform, accepted_waves[neighbor])
                    if duplicate:
                        matches.append(dict(path=records[neighbor]['path'], correlation=score, scope='new_corpus'))
        if matches:
            near_matches.append(dict(source_id=row['src_file'], filename=row['filename'], matches=matches))
            excluded.append(dict(filename=row['filename'], source_id=row['src_file'], reason='acoustic_match_quarantined'))
            continue
        states = ['Unknown'] * 522
        positive = mapping[row['category']]
        if positive is not None:
            states[positive] = 'Positive'
        records.append(dict(record_id='esc50:' + row['src_file'], dataset='ESC-50', dataset_revision=REVISION,
             original_source_id='freesound:' + row['src_file'], parent_recording_id='freesound:' + row['src_file'],
             uploader=row['attribution']['uploader'], related_group='freesound-uploader:' + row['attribution']['uploader'],
             recording_session_id=None, path=path.relative_to(HERE).as_posix(), sha256=file_hash,
             bytes=path.stat().st_size, git_blob_sha1=blobs['audio/' + row['filename']],
             source_url=BASE + '/audio/' + row['filename'], original_source_url='https://freesound.org/s/' + row['src_file'] + '/',
             source_category=row['category'], license=row['attribution']['license'], attribution=row['attribution']['text'],
             acoustics=metrics, original_annotation=dict(clip_states=states, events=[], level='clip',
             provenance='Published human-curated ESC-50 label; NOT manually reviewed in AcousticLab',
             source_label=row['category'], event_timing_available=False), review_status='pending'))
        accepted_waves.append(waveform)
        accepted_fingerprints.append(fingerprint)
        exact.update((file_hash, metrics['decoded_pcm_sha256']))
        if index % 100 == 0:
            print('Candidate audio audit:', index, '/', len(candidates), flush=True)
    allocate(records)
    contract = dict(class_map_sha256=sha(labels_path), class_count=522, schema_version=1, unknown_policy='Unlabelled is Unknown; mask Unknown in all future metrics',
                    inference_performed=False, manual_review_performed=False, originals_unmodified=True)
    write(HERE / 'dataset-manifest.json', dict(**contract, records=records, target_sources=1000, target_met=len(records) >= 1000))
    for split in SPLITS:
        write(HERE / f'{split}-manifest.json', dict(**contract, split=split, reserved=split == 'holdout',
              records=[row for row in records if row['split'] == split]))
    write(HERE / 'overlap-audit.json', dict(historical_identity_exclusions=excluded, historical_audio_files=len(old_audio),
          historical_audio_errors=[row for row in old_audio if 'error' in row], candidate_sources=len(candidates), accepted_sources=len(records),
          known_id_overlap_after_exclusion=0, historical_audio=[{key: value for key, value in row.items() if key != 'fingerprint'} for row in old_audio],
          limitations=['Inventories conservatively block potentially unused FSD sources', 'Unknown upload session and reupload identities; AudioSet pretraining overlap cannot be ruled out',
                       'Archived but unextracted historic audio: source IDs only; decode/hash scan covers local loose audio, not every archive member']))
    write(HERE / 'duplicates-report.json', dict(acoustic_matches_quarantined=near_matches, exclusions=Counter(row['reason'] for row in excluded),
          method='File SHA256; decoded native-rate interleaved little-endian float32 PCM SHA256 with rate/shape header; 8kHz mono polyphase derivative; 32-band mean log-spectrum cosine top10 >=.95 retrieval; full-shorter shifted absolute normalized waveform correlation >=.985',
          limitations=['Candidate retrieval is approximate, top10 only', 'Shorter full waveform matching can miss partially overlapping crops, heavy codecs, speed changes, background overlays and same-session recordings',
                       'Uploader grouping avoids known uploader leakage within new splits; historical uploader coincidence is not automatically an acoustic duplicate'],
          cross_split_exact_duplicates=0, known_duplicate_policy='Quarantine; retain downloaded originals locally', related_group_policy='All records from the same uploader belong to one split'))
    write(HERE / 'annotation-progress.json', dict(total=len(records), pending=len(records), manually_reviewed=0, flagged=0,
          by_split={split: dict(total=sum(row['split'] == split for row in records), manually_reviewed=0) for split in SPLITS},
          note='Metadata processing and GUI smoke tests are not manual listening; immutable initial snapshot, live progress in separate local review stores'))
    write(HERE / 'excluded-artifacts.json', [dict(path=row['path'], bytes=row['bytes'], sha256=row['sha256'], purpose='Original corpus input',
          restore=row['source_url'] + '; verify SHA256 and Git blob', license=row['license'], backup_status='Local only; independent backup unconfirmed') for row in records])
    write(HERE / 'environment.json', dict(python=platform.python_version(), platform=platform.platform(),
          dependencies={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'soundfile', 'PySide6', 'pyqtgraph', 'pytest')},
          initial_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(), revision=REVISION))
    print('Frozen corpus:', len(records), dict(Counter(row['split'] for row in records)), flush=True)


if __name__ == '__main__':
    main()
