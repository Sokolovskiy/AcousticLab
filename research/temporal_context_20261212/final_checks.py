"""Validate complete evidence, analysis amendments and critical input recovery paths."""
import csv
from pathlib import Path
import numpy as np
from study import ROOT, HERE, read, write, sha


def main():
    out=HERE/'run-01';plan=read(out/'plan.json')
    code=read(out/'analysis-code-lock.json')
    amendment=read(out/'readiness-amendment.json')
    for name,digest in code.items():
        expected=amendment['final_analysis_sha256'] if name=='analyze.py' else digest
        assert sha(HERE/name)==expected,name
    assert amendment['previous_analysis_sha256']==code['analyze.py']
    assert sha(HERE/'resume.py')==read(out/'execution-amendment.json')['resume_sha256']
    assert sha(HERE/'benchmark.py')==read(out/'benchmark-plan.json')['script_sha256']
    benchmark=read(out/'benchmark.json')['rows']
    assert len(benchmark)==5*11*30
    for name in plan['models']:
        for config in plan['configs']:
            rows=[r for r in benchmark if r['model']==name and r['config']==config['name']]
            assert len(rows)==30 and {r['repeat'] for r in rows}==set(range(30))
            assert all(r['end_to_end_ms']>=r['preprocessing_ms']+r['inference_ms']>0 for r in rows)
    padding=read(out/'padding-results.json')['rows']
    assert len(padding)==5*10*3*3
    impulse_protocol=read(out/'impulse-plan.json')
    assert impulse_protocol['script_sha256']==sha(HERE/'impulses.py')
    with (out/'impulse-summary.csv').open(encoding='utf-8-sig') as stream:impulses=list(csv.DictReader(stream))
    assert len(impulses)==5*11 and len({r['n'] for r in impulses})==1
    assert all(int(r['n'])==int(r['detected'])+int(r['missed']) for r in impulses)
    recovery=[]
    for record in plan['records']:
        path=record.get('path',str(ROOT/'models/validation/fsd50k/FSD50K.eval_audio.zip')+'!/'+f"FSD50K.eval_audio/{record['source_id']}.wav")
        recovery.append(dict(path=path,sha256=record['sha256'],source_id=record['source_id'],purpose='Immutable labeled audio input',
            restore=record['source_url']+'; exact SHA-256 required; local split archive uses scripts.fsd50k_data.open_eval',
            license=record['license'],backup_status='Existing local corpus only; independent backup unconfirmed'))
    write(out/'input-audio-artifacts.json',recovery)
    with (out/'summary.csv').open(encoding='utf-8-sig') as stream:summary=list(csv.DictReader(stream))
    assert len(summary)==5*11*2
    for row in summary:
        for metric in ('top1','top3','top5','precision','recall','f1','mAP'):
            assert 0<=float(row[metric])<=1
        assert float(row['top1'])<=float(row['top3'])<=float(row['top5'])
    # Full baseline input receives no padding; changed policies must preserve measured scores.
    for path in (out/'raw').glob('*.npz'):
        with np.load(path) as data:
            for name in plan['models']:
                for policy in ('reflect_short','repeat_short'):
                    np.testing.assert_array_equal(data['baseline__'+name],data[policy+'__'+name])
    write(out/'evidence-checks.json',dict(summary_rows=len(summary),benchmark_timed_windows=len(benchmark),padding_calls=len(padding),
        input_records=len(recovery),code_locks='PASS including explicit pre-analysis amendment',baseline_padding_identity='PASS'))
    print('Complete evidence checks passed')


if __name__=='__main__':main()
