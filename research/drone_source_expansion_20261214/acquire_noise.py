"""Acquire the primary Glasgow room-noise recording under explicit CC BY 4.0."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import requests
import soundfile as sf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save,sha


def main():
    if (HERE/'noise-acquisition.json').exists():
        raise FileExistsError('Completed acquisition cannot be overwritten')
    url='https://researchdata.gla.ac.uk/1348/1/ACSAC_2022_Drone_Authentication.7z'
    expected_size=1372133976
    save(HERE/'sources/glasgow-selection.json',dict(source_url='https://researchdata.gla.ac.uk/1348/',
        license='CC-BY-4.0',archive_url=url,expected_archive_bytes=expected_size,
        member_suffix='noise/_uav_2022noise_n_noise_1m_.WAV',
        expected_original_sha256='a5058fbe1f6dd37093dae4604ad209204e1c4f02261de1bef235be399dd7f62a',
        selection='First 300 continuous seconds of the single real-room-noise session; no augmentation, no score filtering',
        group_id='glasgow1348:single-room-noise-session-2022',
        label=0,paper_evidence='ACSAC 2022 paper section 3: separately recorded real indoor room noise, used as non-drone impostor class'))
    archive=HERE/'data/glasgow/ACSAC_2022_Drone_Authentication.7z'
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        temporary=archive.with_suffix('.7z.part')
        count=0
        with requests.get(url,stream=True,timeout=(15,45)) as response:
            response.raise_for_status()
            with temporary.open('wb') as output:
                for chunk in response.iter_content(4*1024*1024):
                    if count==0 and not chunk.startswith(b"7z\xbc\xaf\x27\x1c"):
                        raise ValueError('Unexpected archive signature')
                    count+=len(chunk)
                    if count>expected_size:
                        raise ValueError('Archive exceeded the predeclared byte bound')
                    output.write(chunk)
                    if count//(64*1024*1024)!=(count-len(chunk))//(64*1024*1024):
                        print('Downloaded archive MiB',count//(1024*1024),flush=True)
        if count!=expected_size:
            raise ValueError('Incomplete archive')
        temporary.replace(archive)
    if archive.stat().st_size!=expected_size:
        raise ValueError('Existing archive size mismatch')
    members=subprocess.check_output(['tar','-tf',str(archive)],text=True,encoding='utf-8').splitlines()
    save(HERE/'sources/glasgow-archive-index.json',members)
    suffix='noise/_uav_2022noise_n_noise_1m_.WAV'
    selected=[name for name in members if name.replace('\\','/').endswith(suffix)]
    if len(selected)!=1 or '..' in Path(selected[0]).parts or Path(selected[0]).is_absolute():
        raise ValueError('Unsafe or ambiguous archive member')
    original=archive.parent/'original-room-noise.WAV'
    if not original.exists():
        with original.open('xb') as output:
            subprocess.run(['tar','-xOf',str(archive),selected[0]],stdout=output,check=True)
    if sha(original)!='a5058fbe1f6dd37093dae4604ad209204e1c4f02261de1bef235be399dd7f62a':
        raise ValueError('Original room-noise SHA-256 does not match the author manifest')
    with sf.SoundFile(original) as stream:
        rate=stream.samplerate
        original_duration=stream.frames/rate
        pcm=stream.read(300*rate,dtype='float32',always_2d=True)[:,:1]
    if len(pcm)!=300*rate:
        raise ValueError('Incomplete preselected room-noise interval')
    path=archive.parent/'room-noise-first300s.wav'
    if path.exists():
        raise FileExistsError('Do not overwrite derived audio')
    sf.write(path,pcm,rate,subtype='FLOAT')
    save(HERE/'noise-acquisition.json',[dict(id='glasgow1348:room-noise-first300s',
        path=path.relative_to(ROOT).as_posix(),sha256=sha(path),duration=300.,sample_rate=rate,channels=1,
        source_url='https://researchdata.gla.ac.uk/1348/',license='CC-BY-4.0',label=0,
        group_id='glasgow1348:single-room-noise-session-2022',
        original_path=original.relative_to(ROOT).as_posix(),original_sha256=sha(original),original_duration=original_duration,
        archive_path=archive.relative_to(ROOT).as_posix(),archive_sha256=sha(archive),member=selected[0],
        source_start=0.,source_end=300.,channel=0,
        evidence='Primary paper separately records real indoor room noise as the non-drone class; exact original WAV checksum matches author-published manifest',
        previous_use='None found in repository; duplicate audit pending',
        recording_limitation='One continuous indoor room recording, not many independent negative sessions')])
    print('Room noise acquired and checksum verified',flush=True)


if __name__=='__main__':
    main()
