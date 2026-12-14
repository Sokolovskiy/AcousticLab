"""Select new dated Polish sessions by source metadata before any model access."""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save,sha
from research.drone_source_expansion_20261214.ranges import RemoteFile


def main():
    if (HERE/'new-session-acquisition.json').exists():
        raise FileExistsError('Completed acquisition cannot be overwritten')
    metadata=json.loads((HERE/'sources/poland-record.json').read_text(encoding='utf-8'))
    if metadata['metadata']['license']['id']!='cc-by-4.0':
        raise ValueError('Primary dataset permission changed')
    rows=[]
    for archive_name,session,model in [
        ('X4_D7_Mavic2Pro.zip','2023-04-16-Debogorze','DJI Mavic 2 Pro'),
        ('X4_D10_Mavic2Zoom.zip','2023-04-17-Debogorze','DJI Mavic 2 Zoom')]:
        entry=next(f for f in metadata['files'] if f['key']==archive_name)
        url=f'https://zenodo.org/records/15190811/files/{archive_name}?download=1'
        try:
            archive=zipfile.ZipFile(RemoteFile(url,entry['size']))
            infos=[i for i in archive.infolist() if i.filename.lower().endswith('.wav')
                   and 'sekwencja' not in i.filename.lower() and i.compress_size<30*1024*1024]
            by_geometry={}
            for info in sorted(infos,key=lambda i:i.filename):
                match=re.search(r'_(\d+m)_(\d+m)_',info.filename)
                if match:
                    by_geometry.setdefault(match.groups(),info)
            if len(by_geometry)<2:
                raise ValueError('Insufficient documented distinct geometries')
            geometries=sorted(by_geometry)
            selected=[by_geometry[geometries[0]],by_geometry[geometries[-1]]]
            save(HERE/'sources'/(archive_name+'.selection.json'),dict(
                source_url=url,source_archive_size=entry['size'],source_archive_md5=entry['checksum'],
                session_id='poland15190811:'+session,aircraft=model,
                evidence='Primary documentation Table 1 dates and locations; filename altitude/distance fields',
                selection='First recording at lexicographic first/last distinct geometry, no speech sequence',
                entries=[dict(member=i.filename,bytes=i.file_size,compressed_bytes=i.compress_size,crc32=i.CRC) for i in selected]))
            for index,info in enumerate(selected):
                raw=archive.read(info)
                with sf.SoundFile(io.BytesIO(raw)) as stream:
                    rate=stream.samplerate
                    pcm=stream.read(min(30*rate,stream.frames),dtype='float32',always_2d=True)[:,:1]
                path=HERE/'data/new-sessions'/f'{archive_name[:-4]}-{index}.wav'
                path.parent.mkdir(parents=True,exist_ok=True)
                sf.write(path,pcm,rate,subtype='FLOAT')
                rows.append(dict(id='poland15190811:'+path.stem,path=path.relative_to(ROOT).as_posix(),
                    sha256=sha(path),group_id='poland15190811:'+session,source_url='https://zenodo.org/records/15190811',
                    license='CC-BY-4.0',aircraft=model,label=1,duration=len(pcm)/rate,sample_rate=rate,channels=1,
                    member=info.filename,member_sha256=__import__('hashlib').sha256(raw).hexdigest(),
                    archive=archive_name,source_start=0.,source_end=len(pcm)/rate,channel=0,
                    evidence='Publisher controlled electric-quadcopter hover protocol and dated recording; first 30 s of non-speech WAV',
                    previous_use='No recordings from this documented day/site used in v2; identity audit pending'))
                print('New session recording',session,path.name,flush=True)
        except Exception as error:
            rows.append(dict(archive=archive_name,error=type(error).__name__+': '+str(error)))
            print('Acquisition failed',archive_name,str(error)[:200],flush=True)
    save(HERE/'new-session-acquisition.json',rows)


if __name__=='__main__':
    main()
