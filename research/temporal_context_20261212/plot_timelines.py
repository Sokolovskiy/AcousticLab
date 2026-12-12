"""Render corrected and annotation-selected representative temporal plots."""
import numpy as np
from analyze import plt
from study import HERE, read


def main():
    out=HERE/'run-01';plan=read(out/'plan.json');benchmark=read(out/'benchmark.json')['rows']
    records=plan['records'];names=list(plan['models']);labels=[r['display_name'] for r in plan['labels']]
    strong=[i for i,r in enumerate(records) if r['dataset']=='AudioSetStrong']
    chosen=sorted(strong,key=lambda i:min(e['end']-e['start'] for e in records[i]['events']))[:3]
    specifications=[(i,min(records[i]['events'],key=lambda e:e['end']-e['start'])['index'],f'timeline-corrected-{number+1}') for number,i in enumerate(chosen)]
    for label,slug in [('Speech','speech'),('Music','music'),('Rain','rain'),('Cough','cough'),('Bird vocalization, bird call, bird song','bird')]:
        target=labels.index(label)
        candidates=[i for i in strong if any(e['index']==target for e in records[i]['events'])]
        if candidates:specifications.append((candidates[0],target,'timeline-'+slug))
    for i,target,filename in specifications:
        record=records[i]
        with np.load(out/'raw'/f'{i:03d}.npz') as data:
            duration=float(data['duration'])
            fig,axes=plt.subplots(len(names),1,figsize=(11,9),sharex=True)
            for ax,name in zip(axes,names):
                for config in ('baseline','hop_0.25','context_2.895','max_2.895'):
                    prefix=config+'__'
                    budget=float(np.median([r['end_to_end_ms'] for r in benchmark if r['model']==name and r['config']==config]))/1000
                    ready=data[prefix+'ready']+budget
                    valid=ready<duration
                    values=data[prefix+name][valid,target]
                    ax.step(np.r_[ready[valid],duration] if len(values) else [],np.r_[values,values[-1]] if len(values) else [],where='post',label=config)
                for event in record['events']:
                    if event['index']==target:ax.axvspan(event['start'],event['end'],color='green',alpha=.18)
                ax.axhline(.3,color='black',ls=':',lw=.7);ax.set(ylabel=name,ylim=(0,1),xlim=(0,duration))
            axes[0].set_title(record['source_id']+' - '+labels[target]+'; green = annotated event')
            axes[0].legend(fontsize=7,ncol=4);axes[-1].set_xlabel('Audio time (s), output available after processing')
            fig.tight_layout();fig.savefig(out/'figures'/f'{filename}.png',dpi=150);plt.close(fig)
    print('Rendered',len(specifications),'annotation-selected timelines; original figures preserved')


if __name__=='__main__':main()
