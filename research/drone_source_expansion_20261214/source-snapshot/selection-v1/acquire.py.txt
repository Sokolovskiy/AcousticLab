"""Acquire only pinned, explicitly licensed primary audio; never invoke a model."""
import concurrent.futures
import hashlib
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import requests
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save, sha


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def download(url,path,limit,git_blob=None):
    if path.exists():
        raw=path.read_bytes()
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        chunks=[]
        with requests.get(url,stream=True,timeout=(12,40)) as response:
            response.raise_for_status()
            count=0
            for chunk in response.iter_content(1024*1024):
                count+=len(chunk)
                if count>limit:
                    raise ValueError('Bounded download exceeded declared limit')
                chunks.append(chunk)
        raw=b''.join(chunks)
        path.write_bytes(raw)
    if len(raw)>limit:
        raise ValueError('Existing artifact exceeds bound')
    if git_blob and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=git_blob:
        raise ValueError('Pinned Git blob mismatch')
    return path


def svanstrom():
    index=read(HERE/'sources/svanstrom-tree.json')
    revision=index['revision']
    tree=index['tree']['tree']
    license_entry=next(x for x in tree if x['path']=='LICENSE')
    base='https://raw.githubusercontent.com/'+index['repository']+'/'+revision+'/'
    license_path=download(base+'LICENSE',HERE/'sources/svanstrom-LICENSE.txt',10000,license_entry['sha'])
    if 'CC0' not in license_path.read_text(encoding='utf-8'):
        raise ValueError('Dataset audio permission not established')
    for name in ('README.md','Data/Video_dataset_description.xlsx'):
        entry=next(x for x in tree if x['path']==name)
        download(base+name,HERE/'sources'/('svanstrom-'+Path(name).name),100000,entry['sha'])
    selected=[x for x in tree if x['path'].startswith('Data/Audio/')
              and Path(x['path']).name.startswith(('DRONE_','BACKGROUND_')) and x['path'].endswith('.wav')]
    if len(selected)!=60:
        raise ValueError('Unexpected source class inventory')
    save(HERE/'sources/svanstrom-selection.json',dict(revision=revision,entries=selected,
        group_id='svanstrom:entire-acquisition-campaign',purpose='closed-test candidate; no random clip splitting',
        label_evidence='Publisher paper section 1.2: filename binary classes; background recorded outdoors at acquisition location',
        paper='https://arxiv.org/pdf/2111.01888',model_inference_permitted=False))

    def capture(entry):
        path=HERE/'data/svanstrom'/Path(entry['path']).name
        try:
            download(base+entry['path'],path,entry['size'],entry['sha'])
            info=sf.info(path)
            return dict(id='svanstrom:'+path.stem,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
                git_blob_sha1=entry['sha'],source_url=base+entry['path'],license='CC0-1.0',
                source_revision=revision,group_id='svanstrom:entire-acquisition-campaign',
                label=1 if path.name.startswith('DRONE_') else 0,
                duration=info.duration,sample_rate=info.samplerate,channels=info.channels,
                evidence='Publisher explicit audio filename annotation, section 1.2; three acquired drone models are electric quadcopters',
                target_types=['Hubsan H107D+ FPV','DJI Flame Wheel F450 quadcopter','DJI Phantom 4 Pro'] if path.name.startswith('DRONE_') else [],
                target_type_per_clip='unresolved within publisher electric-multicopter set',
                session_policy='No clip-to-day/site mapping; all source audio conservatively grouped together',
                previous_use='None found in repository before this task; duplicate/ancestry gate pending')
        except (requests.RequestException,ValueError,RuntimeError) as error:
            return dict(source=entry['path'],error=str(error))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(capture,selected))
    save(HERE/'svanstrom-acquisition.json',rows)
    print('Svanstrom acquired',sum('path' in r for r in rows),'errors',sum('error' in r for r in rows),flush=True)


def fpv_previews():
    records=[]
    for identifier,author,group in [('677833','Sadiquecat','freesound:Sadiquecat:2022-01-30'),
        ('854464','qubodup','dvids:1004667:2026-04-17'),
        ('854465','qubodup','dvids:1004667:2026-04-17'),
        ('854466','qubodup','dvids:1004667:2026-04-17')]:
        url=f'https://freesound.org/people/{author}/sounds/{identifier}/'
        try:
            page=requests.get(url,timeout=(12,30))
            page.raise_for_status()
            original=HERE/'private/pages'/f'freesound-{identifier}.html'
            original.write_bytes(page.content)
            if 'creativecommons.org/publicdomain/zero/1.0' not in page.text:
                raise ValueError('Primary page does not expose the expected CC0 grant')
            urls=re.findall(r'https://cdn\.freesound\.org/previews/[^\s<>"\x27]+-hq\.mp3',html.unescape(page.text))
            if not urls:
                raise ValueError('No official public HQ preview in the primary page')
            preview=download(urls[0],HERE/'data/fpv'/f'{identifier}-hq.mp3',10*1024*1024)
            decoded=preview.with_suffix('.wav')
            if not decoded.exists():
                subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(preview),'-vn','-c:a','pcm_f32le',str(decoded)],check=True)
            info=sf.info(decoded)
            records.append(dict(id='freesound:'+identifier,source_url=url,author=author,
                license='CC0-1.0',license_url='https://creativecommons.org/publicdomain/zero/1.0/',
                source_page_sha256=sha(original),source_page_path=original.relative_to(ROOT).as_posix(),
                path=decoded.relative_to(ROOT).as_posix(),sha256=sha(decoded),
                compressed_path=preview.relative_to(ROOT).as_posix(),compressed_sha256=sha(preview),preview_url=urls[0],
                audio_variant='Official public HQ MP3 preview, decoded losslessly to float32 WAV; not original WAV',
                group_id=group,duration=info.duration,sample_rate=info.samplerate,channels=info.channels,
                target_type='TinyHawk 2 micro FPV quadcopter' if identifier=='677833' else 'FPV quadcopter; per-aircraft identity unconfirmed',
                source_presence_label=1,intervals=[],interval_audibility_status='Unknown pending blinded interval review',
                recording_context='Stationary Zoom H5, waist height, indoor, author-operated flight' if identifier=='677833' else 'Onboard first-person-view audio; derivative excerpts of one public-domain DVIDS master',
                master_url=None if identifier=='677833' else 'https://www.dvidshub.net/video/1004667/maneuver-battle-lab-quarterly-drone-race-epkh',
                previous_use='New primary acquisition; no classifier inference in this task',independent_test_eligible=False))
            print('FPV acquired',identifier,info.duration,flush=True)
        except (requests.RequestException,ValueError,RuntimeError,subprocess.CalledProcessError) as error:
            records.append(dict(id='freesound:'+identifier,source_url=url,error=str(error)))
    save(HERE/'fpv-acquisition.json',records)


if __name__=='__main__':
    svanstrom()
    fpv_previews()
