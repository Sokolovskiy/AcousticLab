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
    specs=[('repository',DEFAULT,['-m','pytest','tests','-q']),('stage7-integrity',DEFAULT,['research/esp32s3_stage7_20261215/verify.py'])]
    for stage,date,pattern in [(1,'20261214','test_collect.py'),(2,'20261214','test_collect.py'),(3,'20261214','test_analyze.py'),(4,'20261215','test_benchmark.py'),(5,'20261215','test_audit.py'),(6,'20261215','test_evaluation.py'),(7,'20261215','test_quality.py'),(7,'20261215','test_artifacts.py'),(8,'20261215','test_frontend.py')]:
        if stage==8 and '--historical-only' in sys.argv:
            continue
        specs.append((f'stage{stage}-{pattern}',PPQ if stage in [5,6] else DEFAULT,['-m','unittest','discover','-s',f'research/esp32s3_stage{stage}_{date}','-p',pattern,'-v']))
    results=[]
    for name,python,args in specs:
        with (HERE/f'{name}.txt').open('xb') as log:
            p=subprocess.run([str(python),'-X','utf8',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(suite=name,command=[str(python),'-X','utf8',*args],exit_code=p.returncode))
        print(name,p.returncode,flush=True)
    (HERE/'checks.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    return int(any(x['exit_code'] for x in results))
if __name__=='__main__':
    sys.exit(main())
