"""Append nonmusical home/residential sources without rewriting frozen v1 manifests."""
import copy
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from build import HERE, BASE, ROOT, SPLITS, read, sha, write, analyze_audio, near_duplicate, extend_splits
from core import validate_annotation
from duplicate_diagnostics import nondegenerate_correlation

OUTPUT=HERE/'v2'
MAPPING={
    'cutlery':'Cutlery, silverware','dishes':'Dishes, pots, and pans',
    'cupboard':'Cupboard open or close','drawer':'Drawer open or close','water tap running':'Water tap, faucet',
    'glass jingling':'Jingle, tinkle','(object) rustling':'Rustle',
    'people walking':'Walk, footsteps','bird singing':'Bird vocalization, bird call, bird song',
    'car passing by':'Car passing by','children shouting':'Children shouting','people speaking':'Speech','wind blowing':'Wind',
    '(object) banging':'Bang','(object) rattling':'Rattle','(object) knocking':'Knock',
    '(object) squeaking':'Squeak','person breathing':'Breathing','(object) ticking':'Tick',
    'engine running':'Engine','water pouring':'Pour','vacuum cleaner':'Vacuum cleaner',
    'water splashing':'Splash, splatter','engine starting':'Engine starting','leaves rustling':'Rustling leaves',
    'snapping fingers':'Finger snapping','person whistling':'Whistling','pouring drink':'Pour',
    '(object) scraping':'Scrape','typing':'Typing','writing':'Writing','dog barking':'Bark',
    'people shouting':'Shout','children speaking':'Speech','music playing':'Music',
    'person sneezing':'Sneeze','microwave running':'Microwave oven','person clapping':'Clapping',
    'people laughing':'Laughter','children laughing':'Laughter','water dripping':'Drip',
    '(object) beeping':'Beep, bleep','(object) jingling':'Jingle, tinkle','person coughing':'Cough',
    'bicycle passing by':'Bicycle','bus passing by':'Bus','truck passing by':'Truck',
    'airplane passing by':'Aircraft'}
# Absence is restricted to exact target-vocabulary meanings in the relevant scene.
NEGATIVE_TARGETS={'home':{'cutlery','dishes','water tap running','people walking'},
                  'residential_area':{'car passing by','children shouting','people walking','wind blowing'}}


def reference(row):
    path=ROOT/row['path'] if 'cache' in row else HERE/row['path']
    cache=HERE/'cache'/('reference-'+row['sha256']+'.npz')
    if not cache.exists():
        metrics,fingerprint,wave=analyze_audio(path)
        np.savez_compressed(cache,fingerprint=fingerprint,waveform=wave)
    with np.load(cache) as data:
        return dict(path=path.relative_to(ROOT).as_posix(),cache=str(cache),fingerprint=data['fingerprint'],
                    sha256=row['sha256'],decoded_pcm_sha256=row.get('decoded_pcm_sha256',row.get('acoustics',{}).get('decoded_pcm_sha256')))


def main():
    from source_texts import restore
    restore()
    if (OUTPUT/'dataset-manifest.json').exists():
        raise SystemExit('Frozen v2 exists')
    OUTPUT.mkdir(exist_ok=True)
    labels=read(HERE/'class-mapping.json')
    by_name={row['display_name']:int(row['index']) for row in labels['classes']}
    assert all(name in by_name for name in MAPPING.values()),set(MAPPING.values())-set(by_name)
    old=read(HERE/'dataset-manifest.json')['records']
    historical=[]
    for item in read(BASE/'overlap-audit.json')['historical_audio']:
        if 'error' not in item:
            key=hashlib.sha256(str(ROOT/item['path']).encode()).hexdigest()
            cache=BASE/'cache'/(key+'.npz')
            with np.load(cache) as data:
                historical.append(dict(item,cache=str(cache),fingerprint=data['fingerprint']))
    with ThreadPoolExecutor(max_workers=4) as pool:
        historical.extend(pool.map(reference,old))
    print('Supplement references',len(historical),flush=True)
    fingerprints=np.array([item['fingerprint'] for item in historical])
    exact={row[key] for row in historical for key in ('sha256','decoded_pcm_sha256')}
    rows,quarantine,flags,interval_quarantine=[],[],[],[]
    for item in read(HERE/'acquired-household.json'):
        path=HERE/item['path']
        metrics,fingerprint,wave=analyze_audio(path)
        digest=sha(path)
        record_id='tut-sed2016:'+item['identifier']
        matches=[]
        if digest in exact or metrics['decoded_pcm_sha256'] in exact:
            matches.append(dict(reason='exact_hash'))
        scores=fingerprints@fingerprint
        for index in np.argsort(scores)[-10:]:
            if scores[index]<.95:
                continue
            with np.load(historical[index]['cache']) as data:
                legacy,score=near_duplicate(wave,data['waveform'])
                confirmed,stable=nondegenerate_correlation(wave,data['waveform']) if legacy else (False,score)
            if legacy:
                flags.append(dict(record_id=record_id,path=historical[index]['path'],legacy_score=score,
                                  nondegenerate_score=stable,confirmed=confirmed))
            if confirmed:
                matches.append(dict(path=historical[index]['path'],correlation=stable))
        if matches:
            quarantine.append(dict(record_id=record_id,reason='confirmed_duplicate',matches=matches))
            continue
        scene=path.parent.name
        dataset_root=path.parents[2]
        full=dataset_root/'meta_full'/scene/(item['identifier']+'_full.ann')
        target=dataset_root/'meta'/scene/(item['identifier']+'.ann')
        raw=[line.split('\t') for line in full.read_text().splitlines() if line.strip()]
        targets=[line.split('\t') for line in target.read_text().splitlines() if line.strip()]
        states,events=['Unknown']*522,[]
        for start,end,label in raw:
            if label in MAPPING:
                index=by_name[MAPPING[label]]
                states[index]='Positive'
                if not 0<=float(start)<float(end)<=metrics['duration_seconds']:
                    interval_quarantine.append(dict(record_id=record_id,start=float(start),end=float(end),source_label=label,
                        duration_seconds=metrics['duration_seconds'],reason='Publisher interval outside measured audio; no clamping; clip presence retained'))
                    continue
                events.append(dict(index=index,start=float(start),end=float(end),state='Positive',source_label=label,
                                   provenance='TUT 2016 published human full event annotation'))
        present={event[2] for event in targets}
        for label in NEGATIVE_TARGETS[scene]:
            index=by_name[MAPPING[label]]
            if label not in present and states[index]!='Positive':
                states[index]='Negative'
        destination=HERE/'audio'/('tut2016-'+item['identifier']+'.wav')
        if not destination.exists():
            os.link(path,destination)
        row=dict(record_id=record_id,dataset='TUT-SED2016',dataset_revision='zenodo:'+item['zenodo_record'],
                 original_source_id='tut:sed2016:'+item['identifier'],parent_recording_id='tut:sed2016:'+item['identifier'],
                 uploader='TUT research collection',related_group='tut:sed2017:unknown-session',
                 group_keys=['tut:sed2017:unknown-session'],recording_session_id=None,path=destination.relative_to(HERE).as_posix(),
                 sha256=digest,bytes=path.stat().st_size,source_url=item['source_url'],original_source_url=item['source_url'],
                 acoustics=metrics,source_category=scene,license='TUT EULA: internal noncommercial scientific research',
                 attribution='Mesaros, Heittola, Virtanen; Fagerlund and Hiltunen',
                 source_original_annotation=dict(item,events=raw,target_events=targets,full_annotation_path=full.relative_to(HERE).as_posix()),
                 original_annotation=dict(clip_states=states,events=events,provenance='TUT 2016 trained human annotators; full annotations; not reviewed in AcousticLab',
                      annotation_confidence=None,event_timing_available=bool(events),negative_policy='Only exact target vocabulary for this scene; raw full labels never imply other negatives'),
                 review_status='pending',human_reviewed_annotation=None)
        validate_annotation(dict(record_id=record_id,clip_states=states,events=events,status='pending'),row)
        rows.append(row)
        exact.update((digest,metrics['decoded_pcm_sha256']))
        cache=HERE/'cache'/('supplement-'+digest+'.npz')
        np.savez_compressed(cache,waveform=wave)
        historical.append(dict(path=destination.relative_to(ROOT).as_posix(),cache=str(cache),fingerprint=fingerprint))
        fingerprints=np.vstack([fingerprints,fingerprint])
        print('Accepted',record_id,len(events),'events',flush=True)
    rows,conflicts=extend_splits(old,rows)
    quarantine.extend(conflicts)
    combined=old+rows
    for row in combined:
        target=OUTPUT/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            os.link(HERE/row['path'],target)
    contract={key:value for key,value in read(HERE/'dataset-manifest.json').items() if key not in ('records','target_met','target_sources')}
    contract.update(version='expansion-20261213-v2',parent_manifest_sha256=sha(HERE/'dataset-manifest.json'))
    write(OUTPUT/'dataset-manifest.json',dict(contract,records=combined,target_sources=1000,target_met=len(combined)>=1000))
    write(OUTPUT/'class-mapping.json',labels)
    for split in SPLITS:
        write(OUTPUT/f'{split}-manifest.json',dict(contract,split=split,reserved=split=='holdout',records=[row for row in combined if row['split']==split]))
    previous=read(HERE/'duplicates-report.json')
    write(OUTPUT/'duplicates-report.json',dict(previous,acquired=previous['acquired']+len(read(HERE/'acquired-household.json')),
          accepted=previous['accepted']+len(rows),quarantine=previous['quarantine']+quarantine,
          supplement_flags=flags,supplement_method='Legacy retrieval/correlation plus nondegenerate-window validation; v1 conservative flags retained',
          v1_confirmed_duplicates=read(HERE/'duplicate-validation.json')['confirmed_duplicates'],
          historical_references=len(historical)-len(rows)))
    write(OUTPUT/'supplement-source-mapping.json',dict(mapping={key:dict(index=by_name[value],display_name=value) for key,value in MAPPING.items()},negative_targets={key:sorted(value) for key,value in NEGATIVE_TARGETS.items()}))
    write(OUTPUT/'interval-quarantine.json',dict(events=interval_quarantine,policy='Original source intervals unchanged; invalid mapped intervals omitted, no invented timing'))
    write(OUTPUT/'overlap-audit.json',dict(parent=read(HERE/'overlap-audit.json'),added_sources=len(rows),
          all_v1_records_and_assignments_preserved=combined[:len(old)]==old,
          tut_all_years_same_locked_group=True,group_conflicts=conflicts,
          no_absolute_independence_claim=True))
    print('Frozen v2',len(combined),'added nonmusical',len(rows),'quarantined',len(quarantine),flush=True)


if __name__=='__main__':
    main()
