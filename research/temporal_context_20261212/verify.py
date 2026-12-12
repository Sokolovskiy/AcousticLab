"""Verify protected files, frozen inputs, raw results and write artifact manifests."""
import json
import subprocess
from pathlib import Path
from study import ROOT, HERE, read, write, sha


def main():
    out=HERE/'run-01';plan=read(out/'plan.json')
    assert sha(out/'plan.json')==read(out/'protocol-lock.json')['plan_sha256']
    changed=[]
    before=read(out/'protected-before.json')
    for name,digest in before.items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name
        if not path.is_file() or sha(path)!=digest:changed.append(name)
    for name,digest in read(out/'code-lock.json').items():
        assert sha(HERE/name)==digest
    assert not changed,changed
    for model in plan['models'].values():assert sha(model['path'])==model['sha256']
    arrays=list((out/'raw').glob('*.npz'))
    assert len(arrays)==len(plan['records'])
    import numpy as np
    for path in arrays:
        with np.load(path) as data:
            assert data['plan_sha256'].item()==sha(out/'plan.json')
            for config in plan['configs']:
                prefix=config['name']+'__'
                n=len(data[prefix+'starts'])
                for name in plan['models']:
                    values=data[prefix+name]
                    assert values.shape==(n,521) and np.isfinite(values).all()
                    assert values.min()>=0 and values.max()<=1
    excluded=[]
    for path in sorted(HERE.rglob('*.npz')):
        excluded.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),
            purpose='Raw measured model scores and component timings',restore='Run frozen scripts with exact input model and audio hashes; new timing samples will differ',
            backup_status='Only local copy confirmed; no independent backup'))
    for model in plan['models'].values():
        excluded.append(dict(path=model['path'],bytes=Path(model['path']).stat().st_size,sha256=model['sha256'],
            purpose='Existing immutable 521-class input model',restore='Restore exact bytes from prior model artifact manifest; no training or conversion in this study',
            backup_status='Only existing local copy confirmed; no independent backup'))
    excluded_path=out/'excluded-artifacts.json'
    write(excluded_path,excluded)
    result=dict(protected_files=len(before),changed=changed,models=len(plan['models']),raw_records=len(arrays),
                initial_head=plan['initial_head'],checked_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip())
    write(out/'integrity.json',result)
    files={str(p.relative_to(HERE)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(HERE.rglob('*'))
           if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='output-sha256.json'}
    write(out/'output-sha256.json',files)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
