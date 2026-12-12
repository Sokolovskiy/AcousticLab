"""Source-level clip metrics and causal, annotation-masked temporal diagnostics."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'research/independent_extended_20261212/deps'))
import csv
import warnings
import numpy as np
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study import ROOT, read, write, sha


def ratio(a, b):
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=np.asarray(b)!=0)


def csvwrite(path, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def evaluate(truth, scores, mask=None, available=None):
    if mask is None:
        mask = np.ones_like(truth, bool)
    pred = scores >= .3
    tp = (truth & pred & mask).sum(0)
    fp = (~truth & pred & mask).sum(0)
    fn = (truth & ~pred & mask).sum(0)
    support = (truth & mask).sum(0)
    aps = []
    for j in range(truth.shape[1]):
        valid = mask[:,j]
        aps.append(float(average_precision_score(truth[valid,j], scores[valid,j])) if support[j] else None)
    per = [dict(index=j, support=int(support[j]), known=int(mask[:,j].sum()), precision=float(ratio(tp[j],tp[j]+fp[j])),
                recall=float(ratio(tp[j],tp[j]+fn[j])), f1=float(ratio(2*tp[j],2*tp[j]+fp[j]+fn[j])), AP=aps[j]) for j in range(truth.shape[1])]
    result = dict(precision=float(ratio(tp.sum(),(tp+fp).sum())), recall=float(ratio(tp.sum(),(tp+fn).sum())),
                  f1=float(ratio(2*tp.sum(),(2*tp+fp+fn).sum())), mAP=float(np.mean([a for a in aps if a is not None])),
                  supported_classes=int((support>0).sum()))
    return result, per


def hit(truth, scores, k, available=None):
    ranks = np.argsort(-scores, axis=1, kind='stable')[:,:k]
    values = np.take_along_axis(truth, ranks, axis=1).any(1)
    return values if available is None else values & available


def hold(ready, scores, grid):
    indices = np.searchsorted(ready, grid, side='right')-1
    available = indices >= 0
    values = scores[np.maximum(indices, 0)].copy()
    values[~available] = 0
    return values, available


def event_measure(event, ready, scores, duration):
    """Intersect causal held-positive intervals with the true event interval."""
    ends = np.r_[ready[1:], duration]
    active = scores[:,event['index']] >= .3
    valid = active & (ready < event['end']) & (ends > event['start']) & (ready < duration)
    detected = bool(valid.any())
    delay = float(max(0, ready[np.flatnonzero(valid)[0]]-event['start'])) if detected else None
    offset = None
    censored = False
    if detected and event['end'] < duration:
        current = np.searchsorted(ready, event['end'], side='right')-1
        if current < 0 or not active[current]:
            offset = 0.
        else:
            later = np.flatnonzero((ready >= event['end']) & (ready < duration) & ~active)
            if len(later):
                offset = float(ready[later[0]]-event['end'])
            else:
                censored = True
    return detected, delay, offset, censored


def main():
    out = HERE/'run-01'
    plan = read(out/'plan.json')
    assert sha(out/'plan.json') == read(out/'protocol-lock.json')['plan_sha256']
    records = plan['records']; names = list(plan['models']); labels = [r['display_name'] for r in plan['labels']]
    benchmark = read(out/'benchmark.json')['rows']
    budgets = {(c['name'], n):float(np.median([r['end_to_end_ms'] for r in benchmark if r['model']==n and r['config']==('baseline' if c['name'] in ('reflect_short','repeat_short') else c['name'])]))/1000 for c in plan['configs'] for n in names}
    fsd = [i for i,r in enumerate(records) if r['dataset']=='FSD50K']
    strong = [i for i,r in enumerate(records) if r['dataset']=='AudioSetStrong']
    vocabulary = np.array(sorted({r['index'] for r in plan['vocabulary']}))
    truth = np.zeros((len(fsd),521), bool)
    for j,i in enumerate(fsd): truth[j,records[i]['expected']] = True
    raw = [dict(np.load(out/'raw'/f'{i:03d}.npz')) for i in range(len(records))]
    for data in raw:
        assert data['plan_sha256'].item() == sha(out/'plan.json')
    summary, per_class, events, costs, deltas, counterexamples = [], [], [], [], [], []
    clip_results, event_results = {}, {}
    rng = np.random.default_rng(plan['protocol']['seed'])
    draws = rng.integers(0,len(fsd),(plan['protocol']['bootstrap_draws'],len(fsd)))
    weights = np.stack([np.bincount(row,minlength=len(fsd)) for row in draws])
    event_draws = rng.integers(0,len(strong),(plan['protocol']['bootstrap_draws'],len(strong)))
    event_weights = np.stack([np.bincount(row,minlength=len(strong)) for row in event_draws])
    (out/'figures').mkdir(exist_ok=False)
    for config in plan['configs']:
        prefix = config['name']+'__'
        for name in names:
            scores = np.stack([raw[i][prefix+name].mean(0) for i in fsd])
            assert np.isfinite(scores).all() and scores.shape==(len(fsd),521)
            metrics, per = evaluate(truth[:,vocabulary],scores[:,vocabulary])
            hits = {k:hit(truth,scores,k) for k in (1,3,5)}
            metrics.update({f'top{k}':float(v.mean()) for k,v in hits.items()})
            summary.append(dict(config=config['name'], model=name, scope='clip_FSD', n=len(fsd), **metrics))
            for row in per:
                row['index'] = int(vocabulary[row['index']])
                per_class.append(dict(config=config['name'],model=name,scope='clip_FSD',label=labels[row['index']],**row))
            pred = scores[:,vocabulary] >= .3; y = truth[:,vocabulary]
            tp=(pred&y).sum(1); fp=(pred&~y).sum(1); fn=(~pred&y).sum(1)
            f1_draw = ratio(2*(weights@tp), weights@(2*tp+fp+fn))
            clip_results[(config['name'],name)] = (hits[1], f1_draw, scores)
            all_truth, all_scores, all_mask, availability = [],[],[],[]
            source_detected, source_total = [],[]
            for source_index,i in enumerate(strong):
                data, record = raw[i], records[i]
                proc = data[prefix+'preprocessing_ms']+data[prefix+name+'__inference_ms']+data[prefix+name+'__aggregation_ms']
                ready = data[prefix+'ready']+budgets[(config['name'],name)]
                duration = float(data['duration'])
                grid = np.arange(.05,duration,.1)
                held, available = hold(ready,data[prefix+name],grid)
                y = np.zeros((len(grid),521),bool); mask = np.zeros_like(y)
                known = sorted({e['index'] for e in record['events']})
                mask[:,known] = True
                total=0; detected_count=0
                counts = {j:sum(e['index']==j for e in record['events']) for j in known}
                for event_index,event in enumerate(record['events']):
                    y[:,event['index']] |= (grid>=event['start']) & (grid<event['end'])
                    detected,delay,offset,censored = event_measure(event,ready,data[prefix+name],duration)
                    length=event['end']-event['start']
                    kind='short' if length<1 else 'medium' if length<3 else 'long'
                    events.append(dict(config=config['name'],model=name,source=record['source_id'],source_index=source_index,event_index=event_index,
                        label=labels[event['index']],start=event['start'],end=event['end'],kind=kind,intermittent=counts[event['index']]>1,
                        detected=detected,onset_delay_seconds=delay,offset_delay_seconds=offset,offset_censored=censored))
                    total+=1; detected_count+=detected
                source_detected.append(detected_count); source_total.append(total)
                all_truth.append(y); all_scores.append(held); all_mask.append(mask); availability.append(available)
            y=np.concatenate(all_truth); values=np.concatenate(all_scores); mask=np.concatenate(all_mask); available=np.concatenate(availability)
            metrics,per=evaluate(y,values,mask)
            positive=y.any(1)
            metrics.update({f'top{k}':float(hit(y,values,k,available)[positive].mean()) for k in (1,3,5)})
            summary.append(dict(config=config['name'],model=name,scope='temporal_conditional_Strong',n=len(y),**metrics))
            for row in per:
                if row['known']:
                    per_class.append(dict(config=config['name'],model=name,scope='temporal_conditional_Strong',label=labels[row['index']],**row))
            event_results[(config['name'],name)] = ratio(event_weights@np.array(source_detected),event_weights@np.array(source_total))
            selected_events=[e for e in events if e['config']==config['name'] and e['model']==name]
            for kind in ('all','short','medium','long','intermittent'):
                subset=[e for e in selected_events if kind=='all' or (e['intermittent'] if kind=='intermittent' else e['kind']==kind)]
                delays=[e['onset_delay_seconds'] for e in subset if e['onset_delay_seconds'] is not None]
                offsets=[e['offset_delay_seconds'] for e in subset if e['offset_delay_seconds'] is not None]
                event_row=dict(config=config['name'],model=name,kind=kind,n=len(subset),detected=sum(e['detected'] for e in subset),
                    missed=sum(not e['detected'] for e in subset),recall=float(np.mean([e['detected'] for e in subset])) if subset else None,
                    onset_median_seconds=float(np.median(delays)) if delays else None,offset_median_seconds=float(np.median(offsets)) if offsets else None,
                    offset_observed=len(offsets),offset_censored=sum(e['offset_censored'] for e in subset))
                costs.append(event_row)
    for config in plan['configs']:
        for name in names:
            base=clip_results[('baseline',name)]; current=clip_results[(config['name'],name)]
            top_delta=(current[0].astype(float)-base[0])[draws].mean(1)
            event_delta=event_results[(config['name'],name)]-event_results[('baseline',name)]
            deltas.append(dict(config=config['name'],model=name,top1_delta=float(current[0].mean()-base[0].mean()),
                top1_ci=np.percentile(top_delta,[2.5,97.5]).tolist(), f1_ci=np.percentile(current[1]-base[1],[2.5,97.5]).tolist(),
                event_recall_ci=np.percentile(event_delta,[2.5,97.5]).tolist()))
            if config['name']!='baseline':
                for j in np.flatnonzero(current[0]!=base[0]):
                    counterexamples.append(dict(config=config['name'],model=name,source=records[fsd[j]]['source_id'],group=records[fsd[j]]['group'],
                        baseline_hit=bool(base[0][j]),candidate_hit=bool(current[0][j]),baseline_label=labels[base[2][j].argmax()],
                        candidate_label=labels[current[2][j].argmax()],expected=' | '.join(labels[k] for k in records[fsd[j]]['expected'])))
    latency=[]
    for config in plan['configs']:
        prefix=config['name']+'__'
        for name in names:
            preprocessing=np.concatenate([d[prefix+'preprocessing_ms'] for d in raw])
            inference=np.concatenate([d[prefix+name+'__inference_ms'] for d in raw])
            aggregate=np.concatenate([d[prefix+name+'__aggregation_ms'] for d in raw])
            e2e=preprocessing+inference+aggregate
            total_seconds=sum(float(d['duration']) for d in raw)
            calls=sum(int(d[prefix+'calls'].sum()) for d in raw)
            latency.append(dict(config=config['name'],model=name,windows=len(inference),calls=calls,
                calls_per_audio_second=calls/total_seconds,windows_per_audio_second=len(inference)/total_seconds,
                patches_per_window=float(np.concatenate([d[prefix+'calls'] for d in raw]).mean()),
                preprocessing_median_ms=float(np.median(preprocessing)),inference_median_ms=float(np.median(inference)),
                component_sum_median_ms=float(np.median(e2e)),component_sum_p95_ms=float(np.percentile(e2e,95)),
                first_ready_median_seconds=float(np.median([d[prefix+'ready'][0]+(d[prefix+'preprocessing_ms'][0]+d[prefix+name+'__inference_ms'][0]+d[prefix+name+'__aggregation_ms'][0])/1000 for d in raw])),
                over_hop=int((e2e>config['hop']*1000).sum())))
    csvwrite(out/'summary.csv',summary); csvwrite(out/'per-class.csv',per_class); csvwrite(out/'events.csv',events)
    csvwrite(out/'event-summary.csv',costs); csvwrite(out/'latency-components.csv',latency); csvwrite(out/'counterexamples.csv',counterexamples)
    write(out/'paired-deltas.json',deltas)
    write(out/'run-accounting.json',dict(actual_calls_per_model=sum(int(d['actual_calls_per_model']) for d in raw),
        actual_calls_all_models=len(names)*sum(int(d['actual_calls_per_model']) for d in raw),
        unique_windows=sum(int(d['unique_windows']) for d in raw),total_audio_seconds=sum(float(d['duration']) for d in raw),
        natural_short_clips=sum(float(d['duration'])<.975 for d in raw),resampling_median_ms=float(np.median([d['resampling_ms'] for d in raw]))))
    context=[c for c in plan['configs'] if c['name']=='baseline' or c['name'].startswith('context_')]
    context.sort(key=lambda c:c['window'])
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name in names:
        for ax,scope,metric in [(axes[0],'clip_FSD','top1'),(axes[1],'temporal_conditional_Strong','f1')]:
            ax.plot([c['window'] for c in context],[next(r[metric]*100 for r in summary if r['config']==c['name'] and r['model']==name and r['scope']==scope) for c in context],marker='o',label=name)
    for ax,title in zip(axes,['FSD clip Top-1 (%)','Strong conditional temporal F1 (%)']):
        ax.set(xlabel='External window (s), hop = 0.5 s',ylabel=title); ax.grid(alpha=.3)
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/context.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for name in names:
        rows=[r for r in latency if r['model']==name and r['config'] in ('baseline','hop_0.25','hop_1.0')]
        ax.plot([r['windows_per_audio_second'] for r in rows],[r['calls_per_audio_second']*r['inference_median_ms'] for r in rows],marker='o',label=name)
    ax.set(xlabel='Actual predictions per audio second',ylabel='Calls/s Ã— median ms/window (descriptive load proxy)');ax.legend(fontsize=7);ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'figures/load.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,kind in zip(axes,['short','long']):
        for name in names:
            ax.plot([c['window'] for c in context],[next(r['recall']*100 for r in costs if r['config']==c['name'] and r['model']==name and r['kind']==kind) for c in context],marker='o',label=name)
        ax.set(title=kind+' events',xlabel='External window (s)',ylabel='Causal event recall (%)');ax.grid(alpha=.3)
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/events.png',dpi=150);plt.close(fig)
    # Choose timeline sources from annotations, never from score quality.
    timeline_indices=sorted(strong,key=lambda i:min(e['end']-e['start'] for e in records[i]['events']))[:3]
    for number,i in enumerate(timeline_indices):
        record=records[i]; event=min(record['events'],key=lambda e:e['end']-e['start']); target=event['index']
        fig,axes=plt.subplots(len(names),1,figsize=(11,9),sharex=True)
        for ax,name in zip(axes,names):
            for config_name in ('baseline','hop_0.25','context_2.895','max_2.895'):
                prefix=config_name+'__';d=raw[i]
                ready=d[prefix+'ready']+budgets[(config_name,name)]
                ax.step(ready,d[prefix+name][:,target],where='post',label=config_name)
            for e in record['events']:
                if e['index']==target:ax.axvspan(e['start'],e['end'],color='green',alpha=.18)
            ax.axhline(.3,color='black',ls=':',lw=.7);ax.set(ylabel=name,ylim=(0,1),xlim=(0,float(raw[i]['duration'])))
        axes[0].set_title(record['source_id']+' â€” '+labels[target]+'; green = annotated event')
        axes[0].legend(fontsize=7,ncol=4);axes[-1].set_xlabel('Audio time (s), output available after processing')
        fig.tight_layout();fig.savefig(out/f'figures/timeline-{number+1}.png',dpi=150);plt.close(fig)
    print('Analysis complete:',len(summary),'summary rows;',len(events),'event rows',flush=True)


if __name__=='__main__':
    main()
