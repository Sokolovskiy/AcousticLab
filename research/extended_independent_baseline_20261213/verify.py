"""Verify completed evidence without opening final holdout or combined manifests."""
import argparse
import subprocess
import sys
from pathlib import Path
from evaluate import HERE, ROOT, MODELS, read, write, sha, load_inputs


def verify(seal=False):
    _,records,_=load_inputs()
    planned_records=len(records)
    indices=read(HERE/'evaluated-records.json')['original_indices']
    records=[records[i] for i in indices]
    from evaluate import SOURCE
    for r in records:
        assert sha(SOURCE/r['path'])==r['sha256'],r['record_id']
    for name,digest in read(HERE/'input-locks.json').items():
        assert sha(ROOT/name)==digest,name
    protected=read(HERE/'protected-before.json')
    for name,digest in protected.items():
        assert sha(ROOT/name)==digest,name
    model_manifest=read(HERE/'model-manifest.json')
    for model in model_manifest:
        assert sha(ROOT/model['model_path'])==model['sha256']
    registry=read(ROOT/'models/registry.json')['models']
    for model in registry:
        assert sha(ROOT/model['model_path'])==model['sha256'],model['model_id']
    excluded=read(HERE/'excluded-artifacts.json')
    for item in excluded:
        path=ROOT/item['path']
        assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256'],str(path)
    diagnostics=read(HERE/'diagnostic-artifacts.json')
    for item in diagnostics:
        assert sha(ROOT/item['path'])==item['sha256'],item['path']
    raw=[r for r in excluded if Path(r['path']).name!='clip-scores.npz']
    assert len(raw)==len(records)
    summary=read(HERE/'metrics-summary.json')
    assert len(summary)==40
    assert {r['model'] for r in summary}==set(MODELS)
    import xml.etree.ElementTree as et
    tests={}
    for name in ('tests-regression.xml','tests-research.xml'):
        tree=et.parse(HERE/name)
        suites=list(tree.getroot().iter('testsuite'))
        counts={field:sum(int(s.get(field,0)) for s in suites) for field in ('tests','failures','errors','skipped')}
        assert counts['errors']==counts['failures']==counts['skipped']==0
        tests[name]=counts
    result=dict(allowed_records=planned_records,evaluated_records=len(records),raw_files=len(excluded),models=len(model_manifest),
                planned_records=planned_records,complete_corpus_evaluation=False,
                allowed_audio_sha256_verified=len(records),
                registered_model_sha256_verified=len(registry),
                preserved_preliminary_files=len(diagnostics),
                protected_files=len(protected),locks_valid=True,models_unchanged=True,
                previous_tracked_artifacts_unchanged=True,final_holdout_accessed=False,tests=tests)
    if seal:
        write('verification.json',result)
        paths=[p for p in HERE.rglob('*') if p.is_file()
               and not any(part in ('raw','diagnostics','__pycache__') for part in p.relative_to(HERE).parts)
               and p.name!='SHA256.json' and p.suffix!='.log']
        write('SHA256.json',{p.relative_to(HERE).as_posix():sha(p) for p in sorted(paths)})
    else:
        for name,digest in read(HERE/'SHA256.json').items():
            assert sha(HERE/name)==digest,name
    print(__import__('json').dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    verify(parser.parse_args().seal)
