"""Annotation-defined short impulsive subgroup, fixed before quality analysis."""
import csv
import sys
import numpy as np
from study import HERE, read, write, sha


def prepare():
    out=HERE/'run-01'
    write(out/'impulse-plan.json',dict(parent_plan_sha256=sha(out/'plan.json'),script_sha256=sha(__file__),
        labels=['Cough','Sneeze','Finger snapping','Clapping','Slam','Knock','Tap','Burst, pop','Shatter','Thump, thud','Tick','Thunk','Clang'],
        duration='Strictly less than 1 second, based only on annotations',
        caveat='Semantic operational subgroup; waveform impulses not manually adjudicated; truncated annotations possible; overlaps with intermittent'))


def run():
    out=HERE/'run-01';plan=read(out/'plan.json');protocol=read(out/'impulse-plan.json')
    assert protocol['script_sha256']==sha(__file__) and protocol['parent_plan_sha256']==sha(out/'plan.json')
    with (out/'events.csv').open(encoding='utf-8-sig') as stream:events=list(csv.DictReader(stream))
    rows=[]
    for config in plan['configs']:
        for name in plan['models']:
            subset=[r for r in events if r['config']==config['name'] and r['model']==name and r['kind']=='short' and r['label'] in protocol['labels']]
            detected=sum(r['detected']=='True' for r in subset)
            rows.append(dict(config=config['name'],model=name,n=len(subset),sources=len({r['source'] for r in subset}),detected=detected,
                missed=len(subset)-detected,recall=detected/len(subset) if subset else None))
    with (out/'impulse-summary.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Impulsive subgroup complete')


if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
