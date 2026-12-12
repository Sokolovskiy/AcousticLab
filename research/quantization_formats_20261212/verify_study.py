"""Check evidence consistency, numerical export fidelity and protected assets."""
import hashlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))


def main():
    import numpy as np
    from run_study import protected,write,sha256,graph_stats
    run=HERE/'runs/household-fold5-01'
    before=json.loads((run/'integrity-before.json').read_text())
    after=protected()
    changes=[p for p in before.keys()|after.keys() if before.get(p)!=after.get(p)]
    assert not changes,changes
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'))
    assert len(plan['test'])==40 and len({r['src_file'] for r in plan['test']})==40
    assert len({r['category'] for r in plan['test']})==20
    assert not ({r['src_file'] for r in plan['test']} & {r['src_file'] for r in plan['calibration']})
    for r in plan['test']+plan['calibration']:assert sha256(r['path'])==r['sha256']
    assert plan['script_sha256']==sha256(HERE/'run_study.py')
    graph=json.loads((run/'graph-audit.json').read_text())
    for name in ('FP32_TFLite','FP16','INT16x8'):
        assert graph[name]['sha256']==sha256(run/f'{name}.tflite')
    assert not (set(graph['INT16x8']['tensor_type_counts']) & {'FLOAT16','FLOAT32','FLOAT64'})
    scores=np.load(run/'window-scores.npz')
    assert np.max(np.abs(scores['Original_FP32']-scores['FP32_TFLite']))<2e-5
    for name in scores.files:assert scores[name].shape==(360,521) and np.isfinite(scores[name]).all()
    original=json.loads((run/'results.json').read_text())
    independent=json.loads((HERE/'analysis-01/classification.json').read_text())
    for name,result in independent['models'].items():
        for old,new in [('top1_correct','top1'),('top5_correct','top5'),('target_threshold_hits','threshold')]:
            assert original['models'][name][old]==result['counts'][new]
    qat=json.loads((HERE/'qat-probe-03/results.json').read_text())
    assert qat['optimizer_steps']==0 and qat['trainable_weights_unchanged']
    assert qat['gradients']['all_finite'] and qat['gradients']['non_none']==56
    assert qat['export']['passed'] and qat['export']['no_float_tensors']
    report=(HERE/'REPORT.uk.md').read_text(encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',report)
    missing=[p for p in links if not p.startswith('http') and not (HERE/p).exists()]
    assert not missing,missing
    environment={name:importlib.metadata.version(name) for name in ['tensorflow-intel','keras','numpy','scipy','soundfile','flatbuffers']}
    write(HERE/'verification.json',dict(passed=True,protected_files=len(before),changed_paths=changes,
        test_clips=40,test_sources=40,categories=20,windows=360,source_disjoint=True,
        model_hashes_verified=True,reference_export_atol=2e-5,independent_classification_matches=True,
        qat_smoke_passed=True,qat_optimizer_steps=0,local_report_links_verified=len(links)-sum(p.startswith('http') for p in links),
        environment=environment,
        report_sha256=sha256(HERE/'REPORT.uk.md')))
    print('All verification checks passed',flush=True)


if __name__=='__main__':main()
