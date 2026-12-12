"""Audit local exact audio overlap and temporal source provenance."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import soundfile as sf
from study import ROOT,HERE,OUT,read,write,sha256,pcmhash

def main():
    plan=read(OUT/'plan.json')
    targets={r['decoded_pcm_sha256']:r for r in plan['records']}
    target_bytes={r['sha256']:r for r in plan['records']}
    paths=[]
    for folder in ('models/validation','research'):
        for ext in ('*.wav','*.flac'):
            paths.extend(p for p in (ROOT/folder).rglob(ext) if HERE not in p.parents and not any(s in p.parts for s in ('deps','deps-qat075','managed_components')))
    def check(p):
        x,sr=sf.read(p,dtype='float32',always_2d=True)
        h=pcmhash(x,sr); b=sha256(p);r=targets.get(h,target_bytes.get(b))
        return dict(path=str(p),source_id=r['source_id'],dataset=r['dataset']) if r else None
    overlaps=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,r in enumerate(pool.map(check,paths)):
            if r:overlaps.append(r)
            if i%500==0:print('Local exact audio audit',i+1,'/',len(paths),flush=True)
    unexpected=[r for r in overlaps if r['dataset']!='AudioSetStrong']
    # Check annotated source hashes against the official/mirror assets and metadata.
    data=ROOT/'models/validation/audioset-strong-live'
    assets=read(data/'source-manifest.json')['assets']
    needed={'test-00000-of-00039.parquet','audioset_eval_strong.tsv'}
    for a in assets:
        if a['file'] in needed:assert sha256(data/a['file'])==a['sha256']
    selected={r['source_id']:r for r in plan['records'] if r['dataset']=='AudioSetStrong'}
    original=defaultdict(list)
    with (data/'audioset_eval_strong.tsv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['segment_id'].rsplit('_',1)[0] in selected:
                original[r['segment_id']].append(dict(start=float(r['start_time_seconds']),end=float(r['end_time_seconds']),mid=r['label']))
    for r in selected.values():assert r['events']==original[r['segment_id']]
    import pyarrow.parquet as pq
    verified=[]
    parquet=pq.ParquetFile(data/'test-00000-of-00039.parquet')
    for group in range(parquet.metadata.num_row_groups):
        for r in parquet.read_row_group(group,columns=['video_id','audio','events']).to_pylist():
            if r['video_id'] not in selected:continue
            expected=selected[r['video_id']]
            import hashlib
            assert hashlib.sha256(r['audio']['bytes']).hexdigest()==expected['sha256']
            assert sorted((e['start'],e['end']) for e in r['events'])==sorted((e['start'],e['end']) for e in expected['events'])
            verified.append(r['video_id'])
    assert set(verified)==set(selected)
    write(OUT/'historical-audio-audit.json',dict(local_audio_files_checked=len(paths),exact_overlaps=overlaps,
        unexpected_fsd_esc_exact_overlaps=unexpected,strong_sources_verified_against_original_and_pinned_mirror=len(verified),
        known_prior_test_overlap=dict(FSD50K=520,AudioSetStrong=30),
        limitations=['Exact same-rate/channel PCM and bytes only; no shifted/resampled/fuzzy acoustic matching',
                    'Full FSD eval was previously tested from archive, so absence of extracted local copies does not imply independence',
                    'Historical manifests may be incomplete; original pretraining and recording-session identity unverified']))
    assert not unexpected,unexpected
    print('Audio/source provenance audit complete',flush=True)

if __name__=='__main__':main()
