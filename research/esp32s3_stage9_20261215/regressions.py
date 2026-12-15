"""Run required regression suites without editing historical stages."""
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULT=ROOT/'.venv/Scripts/python.exe'
PPQ=ROOT/'research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe'

def main():
    log_root=HERE/'regressions'
    log_root.mkdir(exist_ok=False)
    # Model execution is explicitly outside Stage 9 authorization. Run relevant
    # model-free repository tests and historical offline evidence suites.
    specs=[('repository-model-free',DEFAULT,['-m','pytest','tests/test_core.py','tests/test_stale_inference.py','tests/test_baseline_recovery.py::test_frozen_preprocessing_and_regression_evidence','tests/test_baseline_recovery.py::test_multilabel_metrics_count_only_known_labels','-q']),('stage7-integrity',DEFAULT,['research/esp32s3_stage7_20261215/verify.py'])]
    for stage,date,pattern in [(1,'20261214','test_collect.py'),(2,'20261214','test_collect.py'),(3,'20261214','test_analyze.py'),(4,'20261215','test_benchmark.py'),(5,'20261215','test_audit.py'),(6,'20261215','test_evaluation.py'),(7,'20261215','test_quality.py'),(7,'20261215','test_artifacts.py'),(8,'20261215','test_frontend.py')]:
        # Stage 6 includes a network forward test; Stage 9 uses its sealed
        # evidence via Stage 8 integrity instead of executing that suite.
        if stage==6:
            continue
        if stage==8 and '--historical-only' in sys.argv:
            continue
        specs.append((f'stage{stage}-{pattern}',PPQ if stage in [5,6] else DEFAULT,['-m','unittest','discover','-s',f'research/esp32s3_stage{stage}_{date}','-p',pattern,'-v']))
    results=[]
    for name,python,args in specs:
        if (log_root/f'{name}.txt').exists():
            raise FileExistsError('Use a new log directory for another regression run')
        with (log_root/f'{name}.txt').open('xb') as log:
            p=subprocess.run([str(python),'-X','utf8',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(suite=name,command=[str(python),'-X','utf8',*args],exit_code=p.returncode))
        print(name,p.returncode,flush=True)
    (log_root/'checks.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    return int(any(x['exit_code'] for x in results))
if __name__=='__main__':
    sys.exit(main())
