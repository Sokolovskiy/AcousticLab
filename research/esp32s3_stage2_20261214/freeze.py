"""Inventory Stage 2 evidence and critical excluded artifacts with SHA-256."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    rows=[]
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or any(x in path.relative_to(HERE).parts for x in ['build','__pycache__']) or path.name in ['evidence-manifest.json','SHA256.json']:
            continue
        relative=path.relative_to(ROOT).as_posix()
        ignored=subprocess.run(['git','check-ignore','-q','--',relative],cwd=ROOT).returncode==0
        suffix=path.suffix
        if path.name=='pre-stage2-flash.bin':
            purpose='Unique pre-experiment 16 MB physical Flash backup'
            restore='Cannot reconstruct unique prior Flash from source; retain these exact bytes. Restore with esptool write-flash 0 pre-stage2-flash.bin.'
        elif suffix in ['.bin','.elf','.map']:
            purpose='Frozen device payload or build evidence'
            restore='Model/input payloads: reproduce using prepare.py, prepare_controls.py, compare_formats.py and frozen headers; firmware: rebuild archived diagnostics.cc with sdkconfig and locked toolchain in an isolated project. Exact firmware bytes/timestamps are not guaranteed by a rebuild.'
        elif suffix in ['.npy','.npz']:
            purpose='Dense desktop intermediate or output tensor'
            restore='Re-run the corresponding preparation script with frozen model/input bytes, seeds and desktop dependency lock; verify SHA-256.'
        elif path.name=='model.tflite':
            purpose='Unchanged registered model copy or explicitly derived diagnostic control graph'
            restore='Copy registered original after SHA verification, or regenerate controls-01 via prepare_controls.py. Never replace working models.'
        elif path.name=='device.txt' or suffix=='.log':
            purpose='Original physical UART or build/flash capture'
            restore='Unique observation; cannot reconstruct original observations. A repeated physical experiment produces new evidence and must use a new path.'
        else:
            purpose='Reproducibility source, configuration, compact results or documentation'
            restore='Restore from the Stage 2 Git commit; source-review snapshots also have immutable upstream URLs and raw SHA-256.'
        rows.append(dict(path=relative,bytes=path.stat().st_size,sha256=digest(path),excluded_from_regular_git=ignored,purpose=purpose,recovery=restore,backup_status='Local file verified; independent external backup not confirmed' if ignored else 'Preserved in the Stage 2 commit; no push performed'))
    registry=json.loads((ROOT/'models/registry.json').read_text())
    protected=[]
    for item in registry['models']:
        if item['model_id'].startswith('extended_'):
            path=ROOT/item['model_path'];actual=digest(path);assert actual==item['sha256']
            protected.append(dict(path=item['model_path'],sha256=actual,unchanged_from_registry=True))
    prior_paths=['research/esp32s3_stage1_20261214','research/esp32s3_benchmark_20261212','src','models/registry.json']
    result=subprocess.run(['git','diff','--exit-code','HEAD','--',*prior_paths],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,'Protected tracked paths changed'
    manifest=dict(schema_version=1,initial_head='dfe57fc4c4b1cdbc78ca259a05e9794beca3f5eb',final_holdout_used=False,independent_backup_confirmed=False,protected_tracked_paths=prior_paths,protected_tracked_diff_clean=True,registered_models_verified=protected,files=rows)
    (HERE/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    print('Inventoried',len(rows),'files; excluded',sum(x['excluded_from_regular_git'] for x in rows))

if __name__=='__main__': main()
