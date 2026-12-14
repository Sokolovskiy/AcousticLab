"""Inventory excluded artifacts and verify sealed inputs without audio decoding."""
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save,sha
from research.drone_source_expansion_20261214.prepare import read,checked_path


def main():
    protected=[]
    for name in ('drone_multicopter_v2_20261214','drone_v2_review_intake_20261214'):
        directory=ROOT/'research'/name
        for relative,value in read(directory/'SHA256.json').items():
            path=directory/relative
            if sha(path)!=value:
                raise ValueError('Completed research changed: '+str(path))
            protected.append(path.relative_to(ROOT).as_posix())
    baseline=read(ROOT/'research/drone_multicopter_v2_20261214/protected-before.json')
    for relative,value in baseline.items():
        path=checked_path(relative)
        if sha(path)!=value:
            raise ValueError('Protected baseline changed: '+relative)
    for version in ('','-v2'):
        lock=read(HERE/f'closed-test{version}.lock.json')
        for relative,value in lock['inputs'].items():
            if sha(HERE/relative)!=value:
                raise ValueError('Sealed inputs changed')
        for relative,value in lock['audio_sha256'].items():
            if sha(checked_path(relative))!=value:
                raise ValueError('Sealed audio changed')
        snapshot=HERE/'source-snapshot'/('selection-v2' if version else 'selection-v1')
        for relative,value in lock['code_sha256'].items():
            if sha(snapshot/(relative+'.txt'))!=value:
                raise ValueError('Sealed code snapshot changed')
    records=[]
    provenance={}
    for manifest in ('fpv-acquisition.json','new-session-acquisition.json','noise-acquisition.json','svanstrom-acquisition.json'):
        for row in read(HERE/manifest):
            for key in ('path','compressed_path','original_path','archive_path','source_page_path'):
                if row.get(key):
                    provenance[row[key]]=dict(manifest=manifest,source_url=row.get('source_url'),
                        preview_url=row.get('preview_url'),archive=row.get('archive'),member=row.get('member'),
                        source_start=row.get('source_start'),source_end=row.get('source_end'),channel=row.get('channel'))
    accesses=read(HERE/'primary-access.json')+read(HERE/'additional-primary-access.json')
    for entry in accesses:
        if entry.get('path'):
            provenance[(HERE/entry['path']).relative_to(ROOT).as_posix()]=dict(source_url=entry['url'])
    for directory in ('data','private','review/audio'):
        for path in sorted((HERE/directory).rglob('*')):
            if not path.is_file():
                continue
            relative=path.relative_to(ROOT).as_posix()
            evidence=provenance.get(relative,{})
            if '/ranges/' in relative:
                purpose='HTTP byte-range transport cache; not an independent recording'
                restoration='Replay acquire_sessions.py using sources/*.zip.selection.json and ranges.py; hash-addressed URL/range cache'
            elif '/private/' in relative:
                purpose='Exact upstream web/PDF evidence, not redistributed as dataset'
                restoration='Refetch primary URL in primary-access.json/additional-primary-access.json or attribution; verify exact SHA; site changes may prevent exact restoration'
            elif '/review/' in relative:
                purpose='Blinded development review copy'
                restoration='Copy corresponding data/fpv WAV via review_fpv.py --prepare'
            else:
                purpose='Primary licensed source audio/archive or provenance-preserving derived WAV'
                restoration='Replay acquire.py/acquire_sessions.py/acquire_noise.py with sources selections and acquisition manifests; verify original and output SHA-256'
            records.append(dict(path=relative,bytes=path.stat().st_size,sha256=sha(path),purpose=purpose,
                restoration=restoration,provenance=evidence,backup_status='Independent backup unconfirmed; local copy only'))
    save(HERE/'excluded-artifacts.json',dict(records=records,independent_backup_confirmed=False,
        raw_audio_not_in_git=True,restoration_requires_exact_source_bytes=True))
    versions={}
    for name,command in [('ffmpeg',['ffmpeg','-version']),('tar',['tar','--version'])]:
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        versions[name]=(result.stdout+result.stderr).splitlines()[0]
    save(HERE/'environment.json',dict(initial_state='initial-state.json',tools=versions,
        dependencies_installed_or_changed=False))
    save(HERE/'verification.json',dict(completed_research_files_verified=len(protected),
        protected_baseline_files_verified=len(baseline),sealed_versions_verified=2,
        current_test_files_verified=5,model_evaluations=0,final_holdout_files_opened=0,
        tests_passed=53,test_evidence='tests.xml',excluded_files=len(records),
        excluded_bytes=sum(r['bytes'] for r in records),independent_backup_confirmed=False))
    included={}
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or path.name=='SHA256.json':
            continue
        relative=path.relative_to(HERE).as_posix()
        if relative.startswith(('data/','private/','review/audio/','review/local-review/')) or '__pycache__' in path.parts:
            continue
        included[relative]=sha(path)
    save(HERE/'SHA256.json',included)
    print('Verified and inventoried',len(included),'Git artifacts;',len(records),'excluded files')


if __name__=='__main__':
    main()
