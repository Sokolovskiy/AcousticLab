"""Audit source identities before sealing a new test, with no model or holdout access."""
import copy
import hashlib
import json
import math
import sys
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save,sha
from research.drone_multicopter_v2_20261214.prepare import ncc_match


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked_path(value):
    path=(ROOT/value).resolve()
    path.relative_to(ROOT.resolve())
    if 'holdout' in str(path).lower():
        raise ValueError('Final Holdout paths are forbidden')
    return path


def audio(path,rate):
    pcm,native=sf.read(checked_path(path),dtype='float32',always_2d=True)
    if not np.isfinite(pcm).all():
        raise ValueError('Nonfinite audio')
    pcm=pcm.mean(axis=1)
    divisor=math.gcd(native,rate)
    return resample_poly(pcm,rate//divisor,native//divisor)


def known_development():
    """Read an explicit development whitelist; never enumerate Holdout audio."""
    paths={}
    evidence={}
    manifests=[ROOT/'research/drone_multicopter_v2_20261214/manifest.json',
        ROOT/'research/drone_v2_review_intake_20261214/development-delta.json',
        ROOT/'research/drone_manual_review_20261213/development-manifest.json']
    for manifest in manifests:
        evidence[manifest.relative_to(ROOT).as_posix()]=sha(manifest)
        data=read(manifest)
        rows=data if isinstance(data,list) else data['records']
        for row in rows:
            value=row.get('source_path',row.get('path'))
            path=checked_path(value)
            if path.exists():
                paths[path.relative_to(ROOT).as_posix()]=dict(
                    sha256=row.get('sha256',row.get('audio_sha256')),source_manifest=manifest.relative_to(ROOT).as_posix())
    for directory in ('models','research/yamnet_extended/datasets/processed',
                      'reports/yamnet_extended/offline_comparison'):
        for path in (ROOT/directory).glob('*.wav'):
            checked_path(path)
            paths.setdefault(path.relative_to(ROOT).as_posix(),dict(source_manifest='Known baseline control audio whitelist'))
    for directory in ('reports/baseline-real-audio-20261212/youtube','reports/yamnet_extended/youtube-DUTQkbuzxtk'):
        for path in (ROOT/directory).rglob('decoded.wav'):
            checked_path(path)
            paths.setdefault(path.relative_to(ROOT).as_posix(),dict(source_manifest='Known YouTube development control'))
    return paths,evidence


def approximate_overlap(first,second,threshold=.995):
    """Scan first/middle/last templates of the candidate against the full reference."""
    size=min(len(first),len(second),5000)
    if size<2000:
        return None
    for start in sorted({0,(len(first)-size)//2,len(first)-size}):
        match=ncc_match(first[start:start+size],second,threshold)
        if match:
            return dict(candidate_start=start/1000,reference_start=match['offset_samples']/1000,
                        seconds=size/1000,ncc_1khz=match['ncc'])
    return None


def audit(candidates,version=''):
    known,evidence=known_development()
    references={}
    known_hashes=defaultdict(list)
    for index,(path,item) in enumerate(known.items()):
        actual=sha(checked_path(path))
        if item.get('sha256') and item['sha256']!=actual:
            raise ValueError('Known development source changed')
        item['sha256']=actual
        known_hashes[actual].append(path)
        references[path]=audio(path,1000)
        item['normalized_pcm_sha256_1khz']=hashlib.sha256(references[path].astype('<f4').tobytes()).hexdigest()
    low={r['id']:audio(r['path'],1000) for r in candidates}
    high={}
    matches=[]
    for index,row in enumerate(candidates):
        row['normalized_pcm_sha256_1khz']=hashlib.sha256(low[row['id']].astype('<f4').tobytes()).hexdigest()
        for path in known_hashes.get(row['sha256'],[]):
            matches.append(dict(id=row['id'],group_id=row['group_id'],reference=path,kind='exact_file'))
        for path,reference in references.items():
            if row['normalized_pcm_sha256_1khz']==known[path]['normalized_pcm_sha256_1khz']:
                matches.append(dict(id=row['id'],group_id=row['group_id'],reference=path,kind='exact_normalized_pcm'))
                continue
            found=approximate_overlap(low[row['id']],reference)
            if not found:
                continue
            for key,value in ((row['id'],row['path']),(path,path)):
                if key not in high:
                    high[key]=audio(value,8000)
            start=round(found['candidate_start']*8000)
            length=round(found['seconds']*8000)
            offset=round(found['reference_start']*8000)
            segment=high[path][max(0,offset-80):offset+length+80]
            confirmed=ncc_match(high[row['id']][start:start+length],segment,.98)
            if confirmed:
                matches.append(dict(id=row['id'],group_id=row['group_id'],reference=path,
                    kind='approximate_waveform',ncc_8khz=confirmed['ncc'],**found))
        print('Audited new audio',index+1,len(candidates),row['id'],flush=True)
    cross=[]
    for index,row in enumerate(candidates):
        for other in candidates[index+1:]:
            if row['group_id']==other['group_id']:
                continue
            found=approximate_overlap(low[row['id']],low[other['id']])
            if found:
                # A conservative suspected relation blocks independence pending review.
                cross.append(dict(first=row['id'],second=other['id'],first_group=row['group_id'],
                    second_group=other['group_id'],**found))
    prefix=version+'-' if version else ''
    save(HERE/(prefix+'development-exclusion-index.json'),dict(records=known,input_manifests=evidence,
        final_holdout_files_opened=False,scope='Explicit prior Drone development/training and baseline-control whitelist only'))
    save(HERE/(prefix+'duplicate-audit.json'),dict(reference_files=len(known),candidate_files=len(candidates),
        matches=matches,cross_group_suspicions=cross,
        algorithm='Exact SHA-256 plus 2-5 s first/middle/last candidate templates; NCC>=0.995 at 1 kHz, existing-data hits confirmed NCC>=0.98 at 8 kHz',
        limitation='Heuristic approximate scan cannot prove absence of all time-stretched, edited or untraceable reuploads',
        performed_before_test_seal=True,model_inference=False,final_holdout_accessed=False))
    blocked={r['group_id'] for r in matches}
    blocked.update(v[key] for v in cross for key in ('first_group','second_group'))
    return blocked


def test_records(candidates,blocked):
    output=[]
    for item in candidates:
        if item.get('license') not in {'CC0-1.0','CC-BY-4.0'}:
            continue
        if not item['id'].startswith(('svanstrom:','poland15190811:','glasgow1348:')) or item['group_id'] in blocked:
            continue
        row=copy.deepcopy(item)
        negative=row['label']==0
        controlled=row['id'].startswith('poland15190811:')
        row.update(split='test',sealed=True,previously_reviewed=False,independent_session=True,
            source='Svanstrom primary CC0 acquisition' if row['id'].startswith('svanstrom:') else
                   'Glasgow primary room-noise acquisition' if row['id'].startswith('glasgow1348:') else 'Poland dated controlled hover',
            source_recording_id=row['id'],session_id=row['group_id'],
            family='indoor_room_noise' if row['id'].startswith('glasgow1348:') else
                   'ambient_and_platform_servo' if negative else 'electric_multicopter',
            verification='explicit_binary_annotation' if not controlled else 'controlled_recording',
            license_status='documented_research_use',
            annotation_resolution='publisher_clip_absence' if negative else 'controlled_continuous_hover' if controlled else 'publisher_clip_presence_only',
            window_metrics_eligible=negative or controlled,
            human_audibility_verified=False,
            intervals=[dict(start=0.,end=row['duration'],label=row['label'] if negative or controlled else None,
                verified=negative or controlled,evidence=row['evidence'])],
            usage_policy='Closed test only; no training, calibration, threshold selection or counterexample mining',
            unknown_time_policy='Clip-presence alone never creates positive window labels')
        output.append(row)
    return output


def main():
    if (HERE/'closed-test.lock.json').exists():
        raise FileExistsError('Sealed test cannot be overwritten')
    svanstrom=[r for r in read(HERE/'svanstrom-acquisition.json') if 'path' in r]
    poland=[r for r in read(HERE/'new-session-acquisition.json') if 'path' in r]
    fpv=[r for r in read(HERE/'fpv-acquisition.json') if 'path' in r]
    candidates=svanstrom+poland+fpv
    blocked=audit(candidates)
    records=test_records(candidates,blocked)
    labels={r['label'] for r in records if r['window_metrics_eligible']}
    ready=labels=={0,1}
    save(HERE/'closed-test.manifest.json',dict(records=records,ready_for_one_time_window_evaluation=ready,
        annotation_warning='Controlled-protocol/source annotations; independent human audible-onset verification is not claimed',
        closed_test_only=True,existing_final_holdout_accessed=False))
    save(HERE/'fpv-development.manifest.json',dict(records=fpv,training_admitted=False,
         clip_presence_source='Primary author description, not model inference',
         intervals_confirmed=False,independent_test_eligible=False))
    save(HERE/'test-summary.json',dict(recordings=len(records),groups=len({r['group_id'] for r in records}),
        labels=dict(Counter(str(r['label']) for r in records)),seconds=sum(r['duration'] for r in records),
        window_eligible_records=sum(r['window_metrics_eligible'] for r in records),
        window_eligible_seconds_by_label={str(label):sum(r['duration'] for r in records if r['window_metrics_eligible'] and r['label']==label) for label in (0,1)},
        group_records=dict(Counter(r['group_id'] for r in records)),blocked_groups=sorted(blocked),
        fpv_licensed_records=len(fpv),fpv_source_groups=len({r['group_id'] for r in fpv}),fpv_seconds=sum(r['duration'] for r in fpv),
        model_evaluations=0,existing_final_holdout_accessed=False,
        ready_for_one_time_window_evaluation=ready))
    lock_inputs={name:sha(HERE/name) for name in ('closed-test.manifest.json','svanstrom-acquisition.json',
        'new-session-acquisition.json','fpv-acquisition.json','duplicate-audit.json','development-exclusion-index.json')}
    save(HERE/'closed-test.lock.json',dict(inputs=lock_inputs,audio_sha256={r['path']:r['sha256'] for r in records},
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        require_frozen_model_and_validation_threshold_before_first_evaluation=True,
        test_evaluations=0,source_selection_before_model_inference=True,existing_final_holdout_accessed=False))


if __name__=='__main__':
    main()
