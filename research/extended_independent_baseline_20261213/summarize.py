"""Compute masked quality metrics and paired group-bootstrap comparisons."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from evaluate import HERE, ROOT, SOURCE, AUDIT, MODELS, SPLITS, read, write, sha, load_inputs, masks, group_ids


def divide(a, b):
    return float(a / b) if b else None


def interval(numerators, denominators, groups):
    """Paired cluster bootstrap: sample components and retain their whole records."""
    unique = np.unique(groups)
    if len(np.unique(groups[np.asarray(denominators) != 0])) < 10 or not np.sum(denominators):
        return None
    values = np.array([[np.sum(numerators[groups == g]), np.sum(denominators[groups == g])] for g in unique])
    rng = np.random.default_rng(20261213)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), 2000)
    totals = weights @ values
    valid = totals[:, 1] > 0
    return np.percentile(totals[valid,0] / totals[valid,1], [2.5,97.5]).tolist()


def hits(scores, mask, k):
    order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    return np.any(np.take_along_axis(mask == 1, order, axis=1), axis=1)


def quality(scores, mask, groups, classes):
    positive = mask == 1
    negative = mask == -1
    known = mask != 0
    has_positive = positive.any(axis=1)
    eligible = positive.any(axis=0) & negative.any(axis=0)
    selected = np.flatnonzero(eligible)
    ranking = {}
    for k in (1,3,5):
        hit = hits(scores, mask, k) & has_positive
        ranking[f'top{k}'] = dict(value=divide(hit.sum(), has_positive.sum()),
            ci95=interval(hit.astype(float), has_positive.astype(float), groups),
            records=int(has_positive.sum()), groups=int(len(np.unique(groups[has_positive]))))
    per_class = []
    ordered = np.argsort(-scores,axis=1,kind='stable')
    for i in np.flatnonzero(known.any(axis=0)):
        pos, neg = positive[:,i], negative[:,i]
        pred = scores[:,i] >= .3
        tp, fp, fn = int(np.sum(pred & pos)), int(np.sum(pred & neg)), int(np.sum(~pred & pos))
        valid = bool(eligible[i])
        per_class.append(dict(index=int(i), mid=classes[i]['mid'], name=classes[i]['display_name'],
            records=int(known[:,i].sum()), groups=int(len(np.unique(groups[known[:,i]]))),
            positive_groups=int(len(np.unique(groups[pos]))), negative_groups=int(len(np.unique(groups[neg]))),
            positive=int(pos.sum()), negative=int(neg.sum()), unknown=int((~known[:,i]).sum()),
            precision=divide(tp,tp+fp) if valid else None, recall=divide(tp,tp+fn),
            f1=divide(2*tp,2*tp+fp+fn) if valid else None,
            ap=float(average_precision_score(pos[known[:,i]],scores[known[:,i],i])) if valid else None,
            tp=tp, fp=fp, fn=fn, eligible_precision_f1_ap=valid))
        per_class[-1].update({f'top{k}_positive_hit':divide(np.sum(np.any(ordered[:,:k]==i,axis=1)&pos),pos.sum()) for k in (1,3,5)})
    pred = scores[:,selected] >= .3
    pos, neg = positive[:,selected], negative[:,selected]
    tp = np.sum(pred & pos, axis=1)
    fp = np.sum(pred & neg, axis=1)
    fn = np.sum(~pred & pos, axis=1)
    complete = [r for r in per_class if r['eligible_precision_f1_ap']]
    micro = dict(precision=divide(tp.sum(), (tp+fp).sum()), recall=divide(tp.sum(), (tp+fn).sum()),
                 f1=divide(2*tp.sum(),(2*tp+fp+fn).sum()),
                 f1_ci95=interval(2*tp, 2*tp+fp+fn, groups))
    return dict(records=int(known.any(axis=1).sum()), groups=int(len(np.unique(groups[known.any(axis=1)]))),
        total_records=len(scores), positive=int(positive.sum()), negative=int(negative.sum()), unknown=int((~known).sum()),
        classes=np.flatnonzero(known.any(axis=0)).tolist(), binary_eligible_classes=selected.tolist(),
        binary_records=int(known[:, selected].any(axis=1).sum()), binary_positive=int(pos.sum()), binary_negative=int(neg.sum()),
        binary_groups=int(len(np.unique(groups[known[:,selected].any(axis=1)]))),
        binary_unknown=int(np.sum(~known[:,selected])),
        ranking=ranking, micro=micro, macro_f1=float(np.mean([r['f1'] for r in complete])) if complete else None,
        mAP=float(np.mean([r['ap'] for r in complete])) if complete else None,
        positive_only_recall=divide(np.sum((scores >= .3) & positive),positive.sum()), per_class=per_class)


def stats(values):
    return dict(n=len(values), median_ms=float(np.median(values)), p95_ms=float(np.percentile(values,95)))


def summarize():
    mapping, records, annotations = load_inputs()
    classes = mapping['classes']
    eligibility = {r['record_id']:r for r in read(AUDIT / 'annotation-eligibility.json')['records']}
    source, human, excluded = masks(records, annotations, eligibility)
    groups = group_ids(records)
    indices=read(HERE/'evaluated-records.json')['original_indices']
    source,human,groups=source[indices],human[indices],groups[indices]
    records=[records[i] for i in indices]
    selected_ids={r['record_id'] for r in records}
    excluded=[e for e in excluded if e['record_id'] in selected_ids]
    original_manifest=read(HERE/'dataset-annotation-manifest.json')
    write('evaluated-annotation-manifest.json',dict(original_manifest,records=[r for r in original_manifest['records'] if r['record_id'] in selected_ids],
        scope_amendment=read(HERE/'scope-amendment.json')))
    clip = []
    latencies = {s:dict(prep=[], infer=[]) for s in SPLITS}
    # Numerics are window-weighted; report clip-weighted statistics separately.
    deviation = {s:{m:dict(count=0, absolute=0., squared=0., max=0., top1=0, overlap=0., rank_l1=0.,
                          hist=np.zeros(11,dtype=np.int64)) for m in MODELS[1:]} for s in SPLITS}
    bins = np.array([0,1e-6,1e-5,1e-4,.001,.005,.01,.025,.05,.1,.25,1.000001])
    artifact_manifest, event_rows, event_exclusions, coverage = [], [], [], []
    for j,r in enumerate(records):
        path = HERE / 'raw' / f'{indices[j]:04d}.npz'
        with np.load(path) as data:
            assert str(data['record_id']) == r['record_id']
            score = data['scores']
            starts = data['starts']
            assert score.shape == (len(starts),5,522)
            coverage.append(dict(record_id=r['record_id'],split=r['split'],dataset=r['dataset'],
                windows=len(starts),duration_seconds_from_locked_manifest=r['acoustics']['duration_seconds'],
                native_sample_rate=r['acoustics']['sample_rate'],group=int(groups[j])))
            clip.append(score.mean(axis=0))
            latencies[r['split']]['prep'].extend(data['preprocessing_ms'])
            latencies[r['split']]['infer'].extend(data['inference_ms'])
            reference = score[:,0]
            order = np.argsort(-score,axis=2,kind='stable')
            ranks = np.argsort(order,axis=2)
            for m,key in enumerate(MODELS[1:],1):
                d = deviation[r['split']][key]
                diff = np.abs(score[:,m].astype(np.float64)-reference)
                d['count'] += diff.size
                d['absolute'] += float(diff.sum())
                d['squared'] += float(np.square(diff).sum())
                d['max'] = max(d['max'],float(diff.max()))
                d['top1'] += int(np.sum(order[:,m,0] == order[:,0,0]))
                d['overlap'] += sum(len(set(a)&set(b))/5 for a,b in zip(order[:,m,:5],order[:,0,:5]))
                d['rank_l1'] += float(np.abs(ranks[:,m,:]-ranks[:,0,:]).sum())
                d['hist'] += np.histogram(diff,bins)[0]
            # Source temporal labels are not silently promoted to human verification.
            events = r['original_annotation']['events']
            rate=r['acoustics']['sample_rate']
            ends=np.minimum(starts+round(.975*rate)/rate,r['acoustics']['duration_seconds'])
            for e in events:
                i = e['index']
                if i == 521 or e['state'] != 'Positive' or source[j,i] != 1:
                    event_exclusions.append(dict(record_id=r['record_id'],split=r['split'],index=i,
                        start=e['start'],end=e['end'],reason='Not an eligible general-category Positive after audit and scoped overlay'))
                    continue
                overlap = (starts < e['end']) & (ends > e['start'])
                if not overlap.any():
                    event_exclusions.append(dict(record_id=r['record_id'],split=r['split'],index=i,
                        start=e['start'],end=e['end'],reason='No complete production window overlaps interval'))
                    continue
                covered = np.maximum(0,np.minimum(ends,e['end'])-np.maximum(starts,e['start']))
                event_rows.append(dict(record_id=r['record_id'], split=r['split'], group=int(groups[j]), index=i,
                    start=e['start'], end=e['end'], provenance=e.get('provenance'),
                    human_clip_positive=bool(human[j,i] == 1), human_timing_verified=False,
                    detected=[bool(np.any(score[overlap,m,i]>=.3)) for m in range(5)],
                    overlap_window_weighted_positive_fraction=[float(np.sum(covered*(score[:,m,i]>=.3))/covered.sum()) for m in range(5)]))
        artifact_manifest.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
            sha256=sha(path), purpose='All 522 raw per-window scores, times, starts and mel hashes',
            restore='evaluate.py run with exact input locks, models, audio and environment; latency varies',
            backup='Local only; independent backup unconfirmed'))
    clip = np.stack(clip)
    np.savez_compressed(HERE/'raw/clip-scores.npz', scores=clip, source_mask=source, human_mask=human,
                        groups=groups, record_ids=[r['record_id'] for r in records])
    results, class_rows, paired, examples = [], [], [], []
    for split in SPLITS:
        for stratum in ('non_FMA','FMA'):
            chosen = np.array([r['split'] == split and (r['dataset']=='FMA') == (stratum=='FMA') for r in records])
            for subset,mask in [('source',source),('human',human)]:
                for m,key in enumerate(MODELS):
                    q = quality(clip[chosen,m],mask[chosen],groups[chosen],classes)
                    for c in q.pop('per_class'):
                        class_rows.append(dict(split=split,stratum=stratum,subset=subset,model=key,**c))
                    results.append(dict(split=split,stratum=stratum,subset=subset,model=key,**q))
                for m,key in enumerate(MODELS[1:],1):
                    has = (mask[chosen]==1).any(axis=1)
                    a = hits(clip[chosen,m],mask[chosen],1).astype(float)
                    b = hits(clip[chosen,0],mask[chosen],1).astype(float)
                    difference = (a-b)*has
                    paired.append(dict(split=split,stratum=stratum,subset=subset,model=key,
                        metric='top1 positive-label hit rate delta vs FP32',
                        delta=divide(difference.sum(),has.sum()), ci95=interval(difference,has.astype(float),groups[chosen]),
                        records=int(has.sum()), groups=int(len(np.unique(groups[chosen][has])))))
    for j,r in enumerate(records):
        if r['dataset']=='FMA' or not (human[j] == 1).any():
            continue
        ranks = np.argsort(-clip[j],axis=1,kind='stable')
        hit = [bool(human[j,rank[0]] == 1) for rank in ranks]
        if not all(hit):
            examples.append(dict(record_id=r['record_id'], split=r['split'], dataset=r['dataset'],
                audio_path=(SOURCE/r['path']).relative_to(ROOT).as_posix(),audio_sha256=r['sha256'],source_category=r['source_category'],
                human_positive=np.flatnonzero(human[j]==1).tolist(), human_negative=np.flatnonzero(human[j]==-1).tolist(),
                top1=ranks[:,0].tolist(), top5=ranks[:,:5].tolist(), top1_scores=[float(clip[j,m,ranks[m,0]]) for m in range(5)],
                top1_positive_hit=hit, fp32_existing_miss=not hit[0], additional_format_misses=[MODELS[m] for m in range(1,5) if hit[0] and not hit[m]],
                interpretation='Confirmed Positive absent from top-1; predicted Unknown is not a proven false positive'))
    numerical, latency = [], []
    for split in SPLITS:
        prep = np.array(latencies[split]['prep'])
        infer = np.array(latencies[split]['infer'])
        for m,key in enumerate(MODELS):
            latency.append(dict(split=split,model=key,preprocessing=stats(prep),inference=stats(infer[:,m]),
                                end_to_end=stats(prep+infer[:,m])))
        for key,d in deviation[split].items():
            n = d['count']; count = n//522
            sel = np.array([r['split']==split for r in records])
            m = MODELS.index(key)
            cd = clip[sel,m]-clip[sel,0]
            numerical.append(dict(split=split,model=key,windows=count,scores=n,mae=d['absolute']/n,
                rmse=(d['squared']/n)**.5,max_absolute=d['max'],top1_agreement=d['top1']/count,
                top5_overlap=d['overlap']/count,mean_absolute_rank_shift=d['rank_l1']/n,
                absolute_error_bin_edges=bins.tolist(), absolute_error_histogram=d['hist'].tolist(),
                clip_mae=float(np.abs(cd).mean()),clip_rmse=float(np.sqrt(np.square(cd).mean())),
                note='QAT has changed weights' if 'qat' in key else 'Format comparison'))
    write('metrics-summary.json',results)
    write('evaluation-coverage.json',coverage)
    write('per-class-metrics.json',class_rows)
    write('paired-comparisons.json',paired)
    write('numerical-deviations.json',numerical)
    write('desktop-latency.json',latency)
    write('counterexamples.json',examples)
    fixed_errors=[]
    for j,r in enumerate(records):
        if r['dataset']=='FMA':
            continue
        for i in np.flatnonzero(human[j]):
            truth=int(human[j,i])
            decisions=clip[j,:,i]>=.3
            wrong=~decisions if truth==1 else decisions
            if wrong.any():
                fixed_errors.append(dict(record_id=r['record_id'],split=r['split'],dataset=r['dataset'],index=int(i),
                    audio_path=(SOURCE/r['path']).relative_to(ROOT).as_posix(),audio_sha256=r['sha256'],source_category=r['source_category'],
                    name=classes[i]['display_name'],truth=truth,scores=clip[j,:,i].tolist(),
                    error_type='Confirmed Positive below fixed threshold' if truth==1 else 'Confirmed Negative above fixed threshold',
                    fp32_existing=bool(wrong[0]), additional_formats=[MODELS[m] for m in range(1,5) if wrong[m] and not wrong[0]],
                    wrong=wrong.tolist(),annotation_scope='Explicit human-reviewed pair'))
    write('confirmed-fixed-threshold-errors.json',fixed_errors)
    error_summary=[]
    for split in SPLITS:
        for i in sorted({e['index'] for e in fixed_errors if e['split']==split}):
            cohort=[e for e in fixed_errors if e['split']==split and e['index']==i]
            error_summary.append(dict(split=split,index=i,name=classes[i]['display_name'],
                false_negative=[sum(e['truth']==1 and e['wrong'][m] for e in cohort) for m in range(5)],
                false_positive=[sum(e['truth']==-1 and e['wrong'][m] for e in cohort) for m in range(5)],
                fp32_existing=sum(e['fp32_existing'] for e in cohort),
                additional=[sum(not e['fp32_existing'] and e['wrong'][m] for e in cohort) for m in range(5)]))
    write('error-analysis.json',dict(protocol='Only explicit human pairs at fixed .3; FMA separate',by_class=error_summary,
        annotation_ambiguity=dict(reviewed_pairs=118,changed_pairs=8,unknown_pairs=5,excluded_intervals=23),
        insufficient_evidence='All Unknown pairs; no false-positive conclusion from high Unknown scores'))
    event_summary=[]
    for split in SPLITS:
        for subset in ('source','human_clip_positive'):
            rows=[r for r in event_rows if r['split']==split and (subset=='source' or r['human_clip_positive'])]
            for m,key in enumerate(MODELS):
                g=np.array([r['group'] for r in rows])
                detected=np.array([r['detected'][m] for r in rows],float)
                event_summary.append(dict(split=split,subset=subset,model=key,events=len(rows),
                    records=len({r['record_id'] for r in rows}),groups=len(set(g)),
                    classes=sorted({r['index'] for r in rows}),positive=len(rows),negative=0,
                    positive_interval_hit_rate=float(detected.mean()) if len(rows) else None,
                    ci95=interval(detected,np.ones(len(rows)),g),precision=None,f1=None,ap=None,
                    human_timing_verified=False))
    write('event-level.json',dict(protocol='Source Positive-interval localization; .3 threshold; no event negative assumptions',
                                excluded_unknown_clip_intervals=excluded, all_exclusions=event_exclusions,
                                summaries=event_summary, events=event_rows))
    artifact_manifest.append(dict(path=(HERE/'raw/clip-scores.npz').relative_to(ROOT).as_posix(),
        sha256=sha(HERE/'raw/clip-scores.npz'), bytes=(HERE/'raw/clip-scores.npz').stat().st_size,
        purpose='Mean clip scores and explicit annotation masks', restore='summarize.py after raw window outputs',
        backup='Local only; independent backup unconfirmed'))
    write('excluded-artifacts.json',artifact_manifest)
    write('diagnostic-artifacts.json',[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size,
        purpose='Preserved preliminary interrupted run; not baseline evidence',
        restore='Not required for accepted baseline; preserve local bytes for execution provenance',
        backup='Local only; independent backup unconfirmed') for p in sorted((HERE/'diagnostics').rglob('*.npz'))])
    for name,rows in [('per-class-metrics.csv',class_rows)]:
        with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    summarize()
