"""Create a new reservation version with verified negatives; never overwrite v1."""
import copy
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_source_expansion_20261214.inspect_sources import save,sha
from research.drone_source_expansion_20261214.prepare import read,audit,test_records


def main():
    if (HERE/'closed-test-v2.lock.json').exists():
        raise FileExistsError('Completed reservation version cannot be overwritten')
    previous=read(HERE/'closed-test.lock.json')
    for name,value in previous['inputs'].items():
        if sha(HERE/name)!=value:
            raise ValueError('Initial reservation inputs changed')
    for name,value in previous['audio_sha256'].items():
        if sha(ROOT/name)!=value:
            raise ValueError('Initially reserved audio changed')
    noise=read(HERE/'noise-acquisition.json')
    initial=copy.deepcopy(read(HERE/'closed-test.manifest.json')['records'])
    blocked=audit(noise+initial,version='noise-v2')
    if any(row['group_id'] in blocked for row in initial):
        raise ValueError('Previously reserved group failed supplemental audit')
    records=initial+test_records(noise,blocked)
    labels={r['label'] for r in records if r['window_metrics_eligible']}
    if labels!={0,1}:
        raise ValueError('No verified new test with both labels; keep the initial incomplete reservation')
    save(HERE/'closed-test-v2.manifest.json',dict(records=records,
        ready_for_one_time_window_evaluation=True,closed_test_only=True,existing_final_holdout_accessed=False,
        annotation_warning='Primary controlled-hover and room-noise protocol; independent human audible-onset verification not claimed',
        previous_version='closed-test.manifest.json',supersedes_incomplete_reservation=True))
    save(HERE/'test-v2-summary.json',dict(recordings=len(records),groups=len({r['group_id'] for r in records}),
        labels=dict(Counter(str(r['label']) for r in records)),
        group_records=dict(Counter(r['group_id'] for r in records)),
        source_seconds_by_label={str(label):sum(r['duration'] for r in records if r['label']==label) for label in (0,1)},
        independent_negative_groups=len({r['group_id'] for r in records if r['label']==0}),
        independent_positive_groups=len({r['group_id'] for r in records if r['label']==1}),
        negative_contexts=['Single indoor room-noise session'],
        statistical_limitation='One negative group and two positive groups; narrow conditions, large uncertainty, no broad false-alarm claim',
        model_evaluations=0,existing_final_holdout_accessed=False))
    names=('closed-test-v2.manifest.json','closed-test.lock.json','noise-acquisition.json',
           'noise-v2-duplicate-audit.json','noise-v2-development-exclusion-index.json')
    snapshots=HERE/'source-snapshot/selection-v2'
    snapshots.mkdir(parents=True,exist_ok=True)
    for path in HERE.glob('*.py'):
        with (snapshots/(path.name+'.txt')).open('xb') as stream:
            stream.write(path.read_bytes())
    save(HERE/'closed-test-v2.lock.json',dict(inputs={name:sha(HERE/name) for name in names},
        audio_sha256={r['path']:r['sha256'] for r in records},
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        require_frozen_model_and_validation_threshold_before_first_evaluation=True,
        allowed_usage=['integrity verification','one-time final evaluation after model/threshold/code freeze'],
        forbidden_usage=['training','calibration','threshold selection','architecture selection','counterexample mining'],
        test_evaluations=0,source_selection_before_model_inference=True,existing_final_holdout_accessed=False))


if __name__=='__main__':
    main()
