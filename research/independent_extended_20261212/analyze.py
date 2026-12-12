"""Masked label metrics, paired source bootstrap, window diagnostics and report."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'deps'))
import numpy as np
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study import ROOT,HERE,OUT,read,write,sha256

PAIRS={'extended_fp32':'Original_FP32','extended_fp16':'FP16','extended_int8':'Improved_PTQ_INT8',
       'extended_int16x8':'INT16x8','extended_qat_int8':'QAT_trained_INT8'}
TITLES={'extended_fp32':'Extended FP32 V1/V2','extended_fp16':'Extended FP16','extended_int8':'Extended PTQ INT8 V1/V2',
        'extended_int16x8':'Extended INT16×8','extended_qat_int8':'Extended QAT-trained INT8'}

def csvwrite(p,rows):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def div(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return np.divide(a,b,out=np.zeros(np.broadcast_shapes(a.shape,b.shape)),where=b!=0)

def interval(x):
    return np.percentile(x,[2.5,97.5],axis=0).tolist()

def wilson(k,n):
    if n==0:return None
    z=1.959963984540054; p=k/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,center-half)),float(min(1,center+half))]

def hits(scores,truth,k):
    ranks=np.argsort(-scores,axis=1,kind='stable')[:,:k]
    return np.take_along_axis(truth,ranks,axis=1).any(1)

def weighted_ap(y,score,weights):
    """Exact weighted AP with score ties grouped, including bootstrap weights."""
    order=np.argsort(-score,kind='stable')
    y=y[order]; score=score[order]; w=weights[:,order]
    end=np.r_[np.flatnonzero(np.diff(score)!=0),len(score)-1]
    tp=np.cumsum(w*y,axis=1)[:,end]
    allp=np.cumsum(w,axis=1)[:,end]
    dtp=np.diff(tp,axis=1,prepend=0)
    return div((div(tp,allp)*dtp).sum(1),tp[:,-1])

def metrics(y,score,weights,threshold):
    pred=score>=threshold
    tp=weights@(y&pred); fp=weights@(~y&pred); fn=weights@(y&~pred)
    p=div(tp,tp+fp); r=div(tp,tp+fn); f=div(2*tp,2*tp+fp+fn)
    supported=y.any(0)
    # The fixed vocabulary includes absent classes for P/R/F1; AP excludes no-positive classes.
    aps=np.stack([weighted_ap(y[:,j],score[:,j],weights) for j in range(y.shape[1])],axis=1)
    out=dict(precision=div(tp.sum(1),(tp+fp).sum(1)),recall=div(tp.sum(1),(tp+fn).sum(1)),
             micro_f1=div(2*tp.sum(1),(2*tp+fp+fn).sum(1)),macro_f1=f.mean(1),
             mAP=aps[:,supported].mean(1))
    per=dict(precision=p,recall=r,f1=f,AP=aps,tp=tp,fp=fp,fn=fn)
    return out,per

def numerical(reference,values):
    e=np.abs(values-reference); d=values-reference
    union=np.zeros(reference.shape,bool)
    for a in (reference,values):
        np.put_along_axis(union,np.argsort(-a,axis=1,kind='stable')[:,:5],True,axis=1)
    return dict(mae=float(e.mean()),rmse=float(np.sqrt((d*d).mean())),p95=float(np.percentile(e,95)),
        p99=float(np.percentile(e,99)),max_abs=float(e.max()),top1_agreement=float((reference.argmax(1)==values.argmax(1)).mean()),
        top5_union_mae=float(e[union].mean()),signed_bias=float(d.mean()))

def load():
    plan=read(OUT/'plan.json'); names=list(plan['models']); records=plan['records']
    windows={n:[] for n in names}; starts=[]; offsets=[0]
    for i,r in enumerate(records):
        with np.load(OUT/'windows'/f'{i:04d}.npz') as z:
            assert z['plan_sha256'].item()==sha256(OUT/'plan.json')
            assert z['mel_sha256'].item()==__import__('hashlib').sha256(z['mel'].tobytes()).hexdigest()
            for n in names:
                a=z[n]; assert a.shape==(len(z['starts']),522 if n.startswith('extended') else 521)
                assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
                windows[n].append(a)
            starts.extend(z['starts'].tolist()); offsets.append(len(starts))
    clips={n:np.stack([v.mean(0) for v in a]) for n,a in windows.items()}
    return plan,clips,{n:np.concatenate(v) for n,v in windows.items()},np.array(starts),np.array(offsets)

def main():
    plan,clips,windows,starts,offsets=load()
    names=list(clips); records=plan['records']; labels=[r['display_name'] for r in plan['labels']]
    excluded=set(read(OUT/'eligibility-amendment.json')['excluded_source_indices'])
    fsd=np.array([i for i,r in enumerate(records) if r['dataset']=='FSD50K'])
    esc=np.array([i for i,r in enumerate(records) if r['dataset']=='ESC-50' and i not in excluded])
    strong=np.array([i for i,r in enumerate(records) if r['dataset']=='AudioSetStrong'])
    eligible=np.array([i for i in range(len(records)) if i not in excluded])
    eligible_windows=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in eligible])
    analyzed_windows={n:v[eligible_windows] for n,v in windows.items()}
    truth=np.zeros((len(records),522),bool)
    for i,r in enumerate(records):truth[i,r['expected']]=True
    ix=np.array([r['index'] for r in plan['vocabulary']])
    y=truth[fsd][:,ix]
    rng=np.random.default_rng(20261212)
    draws=rng.integers(0,len(fsd),size=(2000,len(fsd)))
    weights=np.vstack([np.ones(len(fsd)),np.stack([np.bincount(a,minlength=len(fsd)) for a in draws])]).astype(np.float64)
    np.savez_compressed(OUT/'bootstrap-design.npz',draws=draws,source_indices=fsd)
    results={}; samples={}; perrows=[]; per_samples={}; group_rows=[]; hist={}
    for n in names:
        print('Analyzing',n,flush=True)
        score=clips[n]; sc=score[fsd][:,ix]
        m,pc=metrics(y,sc,weights,plan['protocol']['threshold'])
        per_samples[n]={key:pc[key] for key in ('precision','recall','f1','AP')}
        for k in (1,3,5):
            for width in (521,522) if score.shape[1]==522 else (521,):
                h=hits(score[:,:width],truth[:,:width],k)
                v=weights@h[fsd]/len(fsd)
                m[f'top{k}_{width}']=v
        samples[n]=m
        result={key:dict(value=float(v[0]),ci95=interval(v[1:])) for key,v in m.items()}
        for j,c in enumerate(ix):
            row=dict(model=n,index=int(c),label=labels[c],support=int(y[:,j].sum()),
                tp=int(pc['tp'][0,j]),fp=int(pc['fp'][0,j]),fn=int(pc['fn'][0,j]),
                ap_defined=bool(y[:,j].any()))
            for key in ('precision','recall','f1','AP'):
                row[key]=float(pc[key][0,j]) if key!='AP' or y[:,j].any() else None
                ci=interval(pc[key][1:,j])
                row[key+'_ci_low'],row[key+'_ci_high']=ci if key!='AP' or y[:,j].any() else (None,None)
            perrows.append(row)
        # Independently check AP arithmetic against sklearn, without bootstrap.
        for j in np.flatnonzero(y.any(0)):
            assert abs(pc['AP'][0,j]-average_precision_score(y[:,j],sc[:,j]))<1e-12
        result['n_fsd']=len(fsd); result['vocabulary_classes']=len(ix)
        result['supported_AP_classes']=int(y.any(0).sum())
        result['esc_positive_topk']={}
        for split,use in [('ESC-50',esc),('AudioSetStrong_clip_diagnostic',strong)]:
            local=rng.integers(0,len(use),size=(2000,len(use)))
            for width in ((521,522) if score.shape[1]==522 else (521,)):
                for k in (1,3,5):
                    h=hits(score[:,:width],truth[:,:width],k)[use]
                    result['esc_positive_topk' if split=='ESC-50' else 'strong_clip_positive_topk']=result.get('esc_positive_topk' if split=='ESC-50' else 'strong_clip_positive_topk',{})
                    result['esc_positive_topk' if split=='ESC-50' else 'strong_clip_positive_topk'][f'top{k}_{width}']=dict(value=float(h.mean()),ci95=interval(h[local].mean(1)),wilson95=wilson(int(h.sum()),len(h)))
        for dataset,group in dict.fromkeys((r['dataset'],r['group']) for r in records):
            use=np.array([i for i,r in enumerate(records) if r['dataset']==dataset and r['group']==group and i not in excluded])
            if dataset=='AudioSetStrong':continue
            row=dict(model=n,dataset=dataset,group=group,n=len(use))
            for width in ((521,522) if score.shape[1]==522 else (521,)):
                for k in (1,3,5):
                    h=hits(score[:,:width],truth[:,:width],k)[use]
                    row[f'top{k}_{width}']=float(h.mean())
            # Every row has the same schema, with 522 diagnostics inapplicable to controls.
            for k in (1,3,5): row.setdefault(f'top{k}_522',None)
            group_rows.append(row)
        result['window_numerical_vs_fp32']=numerical(analyzed_windows['extended_fp32' if n.startswith('extended') else 'Original_FP32'][:,:521],analyzed_windows[n][:,:521])
        result['clip_numerical_vs_fp32']=numerical(clips['extended_fp32' if n.startswith('extended') else 'Original_FP32'][eligible,:521],clips[n][eligible,:521])
        if n.startswith('extended'):
            result['window_numerical_522_vs_extended_fp32']=numerical(analyzed_windows['extended_fp32'],analyzed_windows[n])
            result['window_extension_vs_same_format']=numerical(analyzed_windows[PAIRS[n]],analyzed_windows[n][:,:521])
            result['clip_extension_vs_same_format']=numerical(clips[PAIRS[n]][eligible],clips[n][eligible,:521])
            threshold=.768 if n in ('extended_int8','extended_qat_int8') else .781
            source_drone=(score[fsd].argmax(1)==521)
            source_gate=score[fsd,521]>=threshold
            window_drone=(analyzed_windows[n].argmax(1)==521)
            result['extra_class_competition']=dict(existing_drone_threshold=threshold,
                fsd_clips_raw_drone_top1=int(source_drone.sum()),fsd_clips_drone_above_threshold=int(source_gate.sum()),
                fsd_clips_drone_top1_and_above_threshold=int((source_drone&source_gate).sum()),
                all_windows_raw_drone_top1=int(window_drone.sum()),
                all_windows_drone_top1_and_above_threshold=int((window_drone&(analyzed_windows[n][:,521]>=threshold)).sum()),
                fsd_positive_top1_lost_due_extra_output=int((hits(score[fsd,:521],truth[fsd,:521],1)&~hits(score[fsd],truth[fsd],1)).sum()),
                caveat='Competition with annotated original positives; Drone itself lacks reliable negative labels, not a false-positive rate')
        hist[n]=dict(edges=np.linspace(0,1,101).tolist(),counts=np.histogram(analyzed_windows[n],np.linspace(0,1,101))[0].tolist(),
            quantiles=np.percentile(analyzed_windows[n],[0,25,50,75,90,95,99,99.9,100]).tolist())
        results[n]=result
    paired={}; class_deltas=[]
    for n,base in PAIRS.items():
        paired[n]={}
        for j,c in enumerate(ix):
            row=dict(model=n,control=base,index=int(c),label=labels[c],support=int(y[:,j].sum()))
            for key in ('precision','recall','f1','AP'):
                d=per_samples[n][key][:,j]-per_samples[base][key][:,j]
                row['delta_'+key]=float(d[0]) if key!='AP' or y[:,j].any() else None
                row['delta_'+key+'_ci_low'],row['delta_'+key+'_ci_high']=interval(d[1:]) if key!='AP' or y[:,j].any() else (None,None)
            class_deltas.append(row)
        for key in ('top1_521','top3_521','top5_521','precision','recall','micro_f1','macro_f1','mAP'):
            d=samples[n][key]-samples[base][key]
            paired[n][key]=dict(delta=float(d[0]),ci95=interval(d[1:]))
        width=522
        for k in (1,3,5):
            d=samples[n][f'top{k}_{width}']-samples[base][f'top{k}_521']
            paired[n][f'top{k}_all_outputs']=dict(delta=float(d[0]),ci95=interval(d[1:]))
    paired_formats={}
    for n in PAIRS:
        paired_formats[n]={}
        for key in ('top1_522','top3_522','top5_522','precision','recall','micro_f1','macro_f1','mAP'):
            d=samples[n][key]-samples['extended_fp32'][key]
            paired_formats[n][key]=dict(delta=float(d[0]),ci95=interval(d[1:]))
    paired_esc={}
    esc_draws=np.random.default_rng(20261212).integers(0,len(esc),size=(2000,len(esc)))
    for n,b in PAIRS.items():
        paired_esc[n]={}
        for width in (521,522):
            for k in (1,3,5):
                h=hits(clips[n][esc,:width],truth[esc,:width],k).astype(float)-hits(clips[b][esc],truth[esc,:521],k)
                paired_esc[n][f'top{k}_{width}']=dict(delta=float(h.mean()),ci95=interval(h[esc_draws].mean(1)))
    # Temporal positives only, with source-level resampling; no inferred negatives.
    temporal={}; temporal_rows=[]
    for n in names:
        acc=[]; ns=[]
        for i in strong:
            r=records[i]; positives=np.zeros((offsets[i+1]-offsets[i],windows[n].shape[1]),bool)
            mid_ix={v['mid']:int(v['index']) for v in plan['labels']}
            for wi,t in enumerate(starts[offsets[i]:offsets[i+1]]):
                for e in r['events']:
                    if e['mid'] in mid_ix and e['start']<t+.975 and e['end']>t:
                        positives[wi,mid_ix[e['mid']]]=True
            valid=positives.any(1); ns.append(int(valid.sum()))
            local={}
            for width in ((521,522) if windows[n].shape[1]==522 else (521,)):
                for k in (1,3,5):
                    h=hits(windows[n][offsets[i]:offsets[i+1],:width],positives[:,:width],k)
                    local[f'top{k}_{width}']=int(h[valid].sum())
            acc.append(local)
        draw=rng.integers(0,len(strong),size=(2000,len(strong))); counts=np.array(ns)
        temporal[n]=dict(sources=len(strong),labeled_windows=int(counts.sum()),metrics={})
        for key in acc[0]:
            h=np.array([a[key] for a in acc]); b=div(h[draw].sum(1),counts[draw].sum(1))
            temporal[n]['metrics'][key]=dict(value=float(div(h.sum(),counts.sum())),ci95=interval(b))
    write(OUT/'metrics.json',dict(models=results,paired_extension=paired,paired_formats_vs_extended_fp32=paired_formats,paired_esc_extension=paired_esc,temporal_positive_topk=temporal,score_distributions=hist,
        raw_sources=len(records),evaluated_sources=len(eligible),raw_windows=len(starts),evaluated_windows=len(eligible_windows),excluded_source_indices=sorted(excluded),
        bootstrap='2000 paired whole-source nonparametric draws; fixed FSD vocabulary; AP no-positive bootstrap class is zero; unsupported corpus AP excluded',
        caveat='Nominal 95% marginal intervals; no multiple-testing correction; no equivalence margin; observational corpus, not AudioSet population'))
    np.savez_compressed(OUT/'clip-scores.npz',**clips)
    np.savez_compressed(OUT/'truth-mask.npz',positive=truth,fsd_indices=fsd,fsd_known_classes=ix,esc_indices=esc,strong_indices=strong,window_offsets=offsets,excluded_source_indices=sorted(excluded),eligible_window_indices=eligible_windows)
    np.savez_compressed(OUT/'bootstrap-metrics.npz',**{n+'__'+k:v for n,d in samples.items() for k,v in d.items()})
    csvwrite(OUT/'per-class.csv',perrows); csvwrite(OUT/'groups.csv',group_rows)
    csvwrite(OUT/'per-class-extension-deltas.csv',class_deltas)
    comparison=[]
    for n in names:
        row=dict(model=n,n=len(fsd))
        for key,v in results[n].items():
            if isinstance(v,dict) and 'value' in v:
                row[key]=v['value']; row[key+'_ci_low'],row[key+'_ci_high']=v['ci95']
        for k in (1,3,5):
            for suffix in ('', '_ci_low','_ci_high'):row.setdefault(f'top{k}_522'+suffix,None)
        comparison.append(row)
    csvwrite(OUT/'comparison.csv',comparison)
    # Preserve index and source metadata separately from large raw score matrices.
    csvwrite(OUT/'sources.csv',[dict(index=i,dataset=r['dataset'],source_id=r['source_id'],group=r['group'],source_url=r['source_url'],
        expected='|'.join(labels[j] for j in r['expected']),sha256=r['sha256'],pcm_sha256=r['decoded_pcm_sha256'],
        duration=r['duration_seconds'],windows=int(offsets[i+1]-offsets[i]),history=r['history'],eligible=i not in excluded) for i,r in enumerate(records)])
    (OUT/'figures').mkdir(exist_ok=True); (OUT/'errors').mkdir(exist_ok=True)
    errors=[]; numerical_errors=[]
    for n in names:
        rank=np.argsort(-clips[n],axis=1,kind='stable')
        candidates=[]
        for i in np.r_[fsd,esc]:
            r=records[i]; best=min(int(np.flatnonzero(rank[i]==c)[0])+1 for c in r['expected'])
            top=int(rank[i,0]); known=top in set(ix)
            status='confirmed_against_exhaustive_vocabulary' if r['dataset']=='FSD50K' and known and top not in r['expected'] else 'ambiguous_or_incomplete'
            if best==1:continue
            baseline='extended_fp32' if n.startswith('extended') else 'Original_FP32'
            baseline_hit=hits(clips[baseline][i:i+1],truth[i:i+1,:clips[baseline].shape[1]],1)[0]
            candidates.append((int(baseline_hit),best,i,status))
        candidates.sort(reverse=True)
        selected_errors=candidates[:10]
        selected_errors += [c for c in candidates if c[3]=='confirmed_against_exhaustive_vocabulary' and c not in selected_errors][:5]
        for number,(_,best,i,status) in enumerate(selected_errors):
            r=records[i]; baseline='extended_fp32' if n.startswith('extended') else 'Original_FP32'
            e=np.abs(windows[n][offsets[i]:offsets[i+1],:521]-windows[baseline][offsets[i]:offsets[i+1],:521])
            wi,cj=np.unravel_index(np.argmax(e),e.shape)
            row=dict(model=n,source_index=int(i),dataset=r['dataset'],source_id=r['source_id'],source_url=r['source_url'],
                expected=[labels[j] for j in r['expected']],top5=[dict(label=labels[int(c)],score=float(clips[n][i,c])) for c in rank[i,:5]],
                best_positive_rank=best,status=status,review='Annotation-based; no independent listening adjudication',
                raw_npz=f'windows/{i:04d}.npz',mae_vs_fp32=float(e.mean()),max_window_abs_vs_fp32=float(e.max()),
                worst_time_seconds=float(starts[offsets[i]+wi]),worst_class=labels[cj],
                fp32_top5=[dict(label=labels[int(c)],score=float(clips[baseline][i,c])) for c in np.argsort(-clips[baseline][i],kind='stable')[:5]],
                timeline=f'figures/{n}-error-{number+1}.png')
            errors.append(row)
            if number<15:
                fig,ax=plt.subplots(figsize=(9,3.5)); tt=starts[offsets[i]:offsets[i+1]]
                classes=list(dict.fromkeys(r['expected'][:2]+[int(rank[i,0])]))
                for c in classes:
                    ax.plot(tt,windows[n][offsets[i]:offsets[i+1],c],label=labels[c])
                    if c<521:ax.plot(tt,windows[baseline][offsets[i]:offsets[i+1],c],'--',alpha=.6,label=labels[c]+' FP32')
                ax.set(xlabel='Window start (s)',ylabel='Raw sigmoid score',ylim=(-.02,1.02),title=f'{n}: {r["source_id"]} ({status})')
                ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'figures'/f'{n}-error-{number+1}.png',dpi=130); plt.close(fig)
        deviations=[]
        for i in np.r_[fsd,esc]:
            baseline='extended_fp32' if n.startswith('extended') else 'Original_FP32'
            d=np.abs(windows[n][offsets[i]:offsets[i+1],:521]-windows[baseline][offsets[i]:offsets[i+1],:521])
            wi,cj=np.unravel_index(np.argmax(d),d.shape)
            deviations.append(dict(model=n,source_index=int(i),source_id=records[i]['source_id'],source_url=records[i]['source_url'],
                expected=[labels[c] for c in records[i]['expected']],mae=float(d.mean()),max_abs=float(d.max()),
                time=float(starts[offsets[i]+wi]),label=labels[cj],raw_npz=f'windows/{i:04d}.npz'))
        numerical_errors.extend(sorted(deviations,key=lambda r:r['max_abs'],reverse=True)[:10])
    write(OUT/'errors/counterexamples.json',errors)
    write(OUT/'errors/confirmed-counterexamples.json',[r for r in errors if r['status']=='confirmed_against_exhaustive_vocabulary'])
    write(OUT/'errors/ambiguous-counterexamples.json',[r for r in errors if r['status']=='ambiguous_or_incomplete'])
    write(OUT/'errors/numerical-deviations.json',numerical_errors)
    # Compact aggregate figures remain readable in a Markdown report.
    extnames=list(PAIRS)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,key in zip(axes,['top1_522','mAP']):
        vals=np.array([results[n][key]['value'] for n in extnames]); cis=np.array([results[n][key]['ci95'] for n in extnames])
        ax.bar(range(5),vals,yerr=np.maximum(0,np.stack([vals-cis[:,0],cis[:,1]-vals])),capsize=4)
        ax.set_xticks(range(5),['FP32','FP16','PTQ INT8','INT16x8','QAT INT8'],rotation=20); ax.set(ylabel=key,ylim=(0,1))
    fig.tight_layout();fig.savefig(OUT/'figures/quality.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for n in extnames:
        bins=np.array(hist[n]['edges']); counts=np.array(hist[n]['counts'])
        ax.plot((bins[:-1]+bins[1:])/2,counts/counts.sum(),label=TITLES[n])
    ax.set(xlabel='Raw score',ylabel='Fraction of window outputs',yscale='log');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'figures/distributions.png',dpi=150);plt.close(fig)
    groupnames=list(dict.fromkeys(r['group'] for r in records if r['dataset']=='FSD50K'))
    matrix=np.array([[next(r['top1_522'] for r in group_rows if r['model']==n and r['dataset']=='FSD50K' and r['group']==g) for g in groupnames] for n in extnames])
    fig,ax=plt.subplots(figsize=(13,4));im=ax.imshow(matrix,vmin=0,vmax=1,aspect='auto');fig.colorbar(im,ax=ax)
    ax.set_xticks(range(len(groupnames)),groupnames,rotation=40,ha='right');ax.set_yticks(range(5),[TITLES[n] for n in extnames])
    fig.tight_layout();fig.savefig(OUT/'figures/categories.png',dpi=150);plt.close(fig)
    eligible=[int(c) for j,c in enumerate(ix) if y[:,j].sum()>=5]
    selected=sorted(eligible,key=lambda c:min(r['delta_AP'] for r in class_deltas if r['index']==c))[:20]
    mat=np.array([[next(r['delta_AP'] for r in class_deltas if r['model']==n and r['index']==c) for c in selected] for n in extnames])
    fig,ax=plt.subplots(figsize=(14,4));bound=max(.01,float(abs(mat).max()))
    im=ax.imshow(mat,vmin=-bound,vmax=bound,cmap='RdBu',aspect='auto');fig.colorbar(im,ax=ax,label='AP difference vs corresponding 521-output model')
    ax.set_xticks(range(len(selected)),[labels[c] for c in selected],rotation=45,ha='right')
    ax.set_yticks(range(5),[TITLES[n] for n in extnames]);fig.tight_layout()
    fig.savefig(OUT/'figures/class-regressions.png',dpi=150);plt.close(fig)
    report(plan,results,paired,paired_formats,paired_esc,temporal,offsets,perrows)
    print('Analysis and report complete',flush=True)

def report(plan,results,paired,paired_formats,paired_esc,temporal,offsets,perrows):
    def pct(v):return f'{100*v:.2f}'
    def cell(n,k):
        a=results[n][k];return f"{pct(a['value'])} [{pct(a['ci95'][0])}; {pct(a['ci95'][1])}]"
    lines=['# Незалежне оцінювання якості YAMNet Extended', '',
        'Дата: 12 грудня 2026 року. Дослід `independent_extended_20261212/run-01`. Усі зміни та результати ізольовано в цьому research-каталозі.', '',
        '## Межі висновку', '',
        'Зібрано сирі результати 610 різних першоджерел; підсумкові показники охоплюють 605 після виключення п’яти історичних validation-джерел. Це не повністю новий сліпий тест. '
        '520 записів FSD50K eval (40 у кожній із 13 груп, один uploader на запис) раніше входили до загального тестування проєкту. '
        'Первинно відібрано 60 ESC-50 першоджерел. Розширений аудит поля fname виявив п’ять спільних першоджерел із попереднім FSD50K validation; '
        'їх виключено з усіх підсумкових метрик до обчислення їхніх передбачень. Залишилося 55 нових за відомими історичними ID ESC-50 джерел. '
        '30 раніше тестованих AudioSet Strong записів використано окремо лише для часової діагностики. '
        'Перетин із початковим AudioSet pretraining, перевикладеннями та іншими уривками однієї сесії не виключено. '
        'Не можна стверджувати незалежність усіх 610 записів від попередніх тестів.', '',
        '## Артефакти й незмінний протокол','',
        'Перевірено SHA-256 усіх 10 моделей до інференсу; контрольні хеші взято з попереднього зафіксованого baseline-плану, '
        'Extended — з реєстру та manifest. Карти класів перевірені: перші 521 рядок збігаються, 522-й — Drone. '
        'V1/V2 мають однакові FP32/PTQ SHA-256 у `reports/yamnet_extended/v2/integrity_before.json`; '
        '`verification.json` підтверджує незмінність усіх виходів. Це дві версії оцінювання тих самих артефактів, тому окремих числових рядків V1/V2 немає.', '',
        'Window 0,975 с; hop 0,5 с; захоплення/відтворення до 48 kHz, незмінний frontend `src.models.yamnet.patches` '
        'із внутрішнім resampling до 16 kHz; log-Mel 96×64. Mel обчислюється один раз для кожного вікна й передається всім 10 моделям; '
        'відмінність integer-входів обмежена штатною квантизацією scale/zero point. Усі mel та їх SHA-256 збережено. '
        'Внутрішній patch hop frontend 48 mel-кадрів не підміняє зовнішній Live hop 0,5 с. '
        'FP16 позначає зберігання ваг; float32 I/O та CPU runtime не є доказом виконання всіх операцій у FP16. '
        'Для повних записів — середнє всіх повних вікон; останнє неповне відкинуто; короткі записи мають одне padded-вікно. '
        f"Всього {int(offsets[-1])} сирих вікон; кількість придатних після виключення наведено у metrics.json. Збережено всі 522 непороговані score Extended та 521 score контрольних моделей.", '',
        'Використано існуючий Extended поріг 0,3 для початкових категорій; такий самий поріг застосовано до контрольних моделей '
        'для парного порівняння ваг/форматів. Це не оцінка окремих deployment-профілів базових моделей (наприклад Live PTQ 0,085). '
        'Пороги Drone 0,781/0,768 не змінено; для поточних метрик початкових категорій вони не застосовуються. '
        'Навчання, конвертація, нові ваги, tuning та заміна робочих моделей не виконувалися.', '',
        '## Розмітка й статистика','',
        'Top-k: принаймні одна достовірна позитивна мітка серед k найвищих score, стабільне сортування за індексом при ties; '
        'це multi-label hit rate, а не exact-match accuracy. Для ESC використано зафіксовану раніше відповідність класів, '
        'зокрема допустимі вокалізації dog/cat; правила не підбиралися на цьому тесті. '
        f"Precision/Recall/Micro F1/Macro F1/mAP рахуються лише для FSD eval у перетині його вичерпно розміченого словника із YAMNet: {results['extended_fp32']['vocabulary_classes']} класів, "
        f"із них {results['extended_fp32']['supported_AP_classes']} мають позитивні приклади. Невідомі класи решти 521/522 виходів не вважаються негативними. "
        'ESC і Strong не включено у P/R/F1/AP. Вичерпність FSD стосується його 200-класного словника; можливий залишковий шум анотацій.', '',
        'Precision і Recall у зведенні — micro. Macro F1 використовує фіксований словник, zero division=0; '
        'AP — sklearn-compatible noninterpolated average precision із групуванням ties; mAP — середнє лише класів із позитивною підтримкою. '
        '95% CI: 2000 парних bootstrap-повторів цілих першоджерел, seed 20261212. Вікна не трактуються як незалежні спостереження. '
        'Клас без позитивів у bootstrap-повторі отримує AP=0; покласові CI рідкісних класів нестабільні. '
        'CI маргінальні, без корекції множинних перевірок. Відсутність значущої різниці не доводить еквівалентність; межу non-inferiority не задано.', '',
        '## Єдина таблиця Extended','',
        'FSD50K, %, у дужках 95% CI. Top-k ранжується серед усіх 522 виходів.','',
        '| Модель | Top-1 | Top-3 | Top-5 | Precision | Recall | Micro F1 | Macro F1 | mAP |',
        '|---|---|---|---|---|---|---|---|---|']
    for n in PAIRS:
        lines.append('| '+TITLES[n]+' | '+' | '.join(cell(n,k) for k in ('top1_522','top3_522','top5_522','precision','recall','micro_f1','macro_f1','mAP'))+' |')
    lines += ['', '![Якість та CI](run-01/figures/quality.png)', '',
        'Парні різниці форматів відносно Extended FP32 на FSD50K, в.п. [95% CI]:','',
        '| Модель | Δ Top-1 / 522 | Δ Micro F1 | Δ mAP |', '|---|---|---|---|']
    for n in PAIRS:
        cells=[]
        for key in ('top1_522','micro_f1','mAP'):
            d=paired_formats[n][key];cells.append(f"{pct(d['delta'])} [{pct(d['ci95'][0])}; {pct(d['ci95'][1])}]")
        lines.append('| '+TITLES[n]+' | '+' | '.join(cells)+' |')
    lines += ['', '## Контрольні пари 521 → 522','',
        'Top-1 для Extended тут обмежено початковими 521 виходом. Δ — Extended мінус відповідний контроль, відсоткові пункти.','',
        '| Extended / контроль | Top-1 контроль | Top-1 Extended | Δ Top-1 [95% CI] | Δ Micro F1 [95% CI] | Δ mAP [95% CI] |',
        '|---|---|---|---|---|---|']
    for n,b in PAIRS.items():
        def dcell(k):
            d=paired[n][k];return f"{pct(d['delta'])} [{pct(d['ci95'][0])}; {pct(d['ci95'][1])}]"
        lines.append(f"| {TITLES[n]} / {b} | {pct(results[b]['top1_521']['value'])} | {pct(results[n]['top1_521']['value'])} | {dcell('top1_521')} | {dcell('micro_f1')} | {dcell('mAP')} |")
    lines += ['', 'Повні метрики всіх десяти моделей: [comparison.csv](run-01/comparison.csv), '
        '[парні CI](run-01/metrics.json). QAT контроль і Extended QAT тренувалися окремо; їх різниця включає '
        'відмінності навчання, а не лише додавання колонки. PTQ контроль також має іншу процедуру калібрування. '
        'Тому ці пари не є чистим причинним експериментом із впливу лише кількості виходів.', '',
        '## Вплив 522-го виходу на ранжування','',
        '| Модель | Top-1 / 521 | Top-1 / 522 | Top-3 / 521 | Top-3 / 522 | Top-5 / 521 | Top-5 / 522 |',
        '|---|---|---|---|---|---|---|']
    for n in PAIRS:
        lines.append('| '+TITLES[n]+' | '+' | '.join(pct(results[n][f'top{k}_{w}']['value']) for k in (1,3,5) for w in (521,522))+' |')
    lines += ['', 'Високий Top-1/521 при нижчому Top-1/522 означає конкуренцію додаткового виходу з достовірними початковими мітками; '
        'це не доказ зміни ваг початкових категорій. Top-k використовує непороговані score й не відтворює цілком перелік подій після Live-порогів. '
        'Drone не має достовірної негативної розмітки в цьому корпусі, тому його частку не називаємо false-positive rate.', '',
        '| Модель | Drone raw Top-1, із 520 | Drone Top-1 і вище чинного порога | Втрачені позитивні Top-1 через 522-й вихід |',
        '|---|---|---|---|']
    for n in PAIRS:
        c=results[n]['extra_class_competition']
        lines.append(f"| {TITLES[n]} | {c['fsd_clips_raw_drone_top1']} | {c['fsd_clips_drone_top1_and_above_threshold']} (поріг {c['existing_drone_threshold']}) | {c['fsd_positive_top1_lost_due_extra_output']} |")
    lines += ['', '## Нові за відомими source ID ESC-50 записи','',
        '55 записів у 20 побутових категоріях після п’яти виключень за першоджерелом. Лише позитивний Top-k серед усіх виходів; '
        'невказані звуки не оцінюються як негативні.','',
        '| Модель | Top-1 [95% CI] | Top-3 [95% CI] | Top-5 [95% CI] |', '|---|---|---|---|']
    for n in PAIRS:
        cells=[]
        for k in (1,3,5):
            v=results[n]['esc_positive_topk'][f'top{k}_522'];cells.append(f"{pct(v['value'])} [{pct(v['ci95'][0])}; {pct(v['ci95'][1])}]")
        lines.append('| '+TITLES[n]+' | '+' | '.join(cells)+' |')
    lines += ['', 'Парна перевірка з відповідними контролями на цих самих 55 першоджерелах, Δ у відсоткових пунктах. '
        'Контроль має 521 вихід; для Extended показано обидва способи ранжування.','',
        '| Модель | Δ Top-1 / 521 [95% CI] | Δ Top-1 / 522 [95% CI] | Δ Top-5 / 522 [95% CI] |',
        '|---|---|---|---|']
    for n in PAIRS:
        cells=[]
        for key in ('top1_521','top1_522','top5_522'):
            d=paired_esc[n][key];cells.append(f"{pct(d['delta'])} [{pct(d['ci95'][0])}; {pct(d['ci95'][1])}]")
        lines.append('| '+TITLES[n]+' | '+' | '.join(cells)+' |')
    lines += ['', '## Числова поведінка вікон','',
        'Усі придатні вікна 605 записів, перші 521 score, відповідний FP32: Extended FP32 для Extended, Original FP32 для контролів. '
        'Ці метрики вимірюють розбіжність виходів і не є точністю класифікації.','',
        '| Модель | MAE | RMSE | P95 | P99 | max | Top-1 agreement | Top-5 union MAE |',
        '|---|---|---|---|---|---|---|---|']
    for n in PAIRS:
        v=results[n]['window_numerical_vs_fp32']
        lines.append('| '+TITLES[n]+' | '+' | '.join(f'{v[k]:.6f}' for k in ('mae','rmse','p95','p99','max_abs','top1_agreement','top5_union_mae'))+' |')
    lines += ['', 'Top-5 union MAE — середня абсолютна різниця на об’єднанні top-5 обох моделей для кожного вікна. '
        'У JSON також збережені числові результати цілих записів, усіх 522 виходів, контрольних моделей і відповідних пар форматів. '
        'Розподіли score містять 100 bins і квантили; низький глобальний MAE може приховувати великі похибки кількох активних класів.', '',
        '![Розподіли score](run-01/figures/distributions.png)', '',
        '## Часова класифікація','',
        'AudioSet Strong: 30 першоджерел, достовірні прямі часові мітки. Позитивна подія має ненульовий перетин із контекстом '
        '0,975 с. Вікна без жодної прямої мітки YAMNet виключено з Top-k; це умовна точність на анотованих позитивних вікнах, '
        'а не precision виявлення або оцінка onset/offset. Немає перенесення міток цілого запису на всі вікна. '
        '95% CI отримано bootstrap першоджерел, з вагою за кількістю позитивних вікон.','',
        '| Модель | Позитивних вікон | Top-1 / 522 | Top-3 / 522 | Top-5 / 522 |', '|---|---|---|---|---|']
    for n in PAIRS:
        t=temporal[n]
        lines.append(f"| {TITLES[n]} | {t['labeled_windows']} | "+' | '.join(f"{pct(t['metrics'][f'top{k}_522']['value'])} [{pct(t['metrics'][f'top{k}_522']['ci95'][0])}; {pct(t['metrics'][f'top{k}_522']['ci95'][1])}]" for k in (1,3,5))+' |')
    lines += ['', '## Регресії та контрприклади','',
        '![Top-1 за групами](run-01/figures/categories.png)', '',
        '![Покласові різниці AP](run-01/figures/class-regressions.png)', '',
        'На покласовому графіку показано 20 найбільших знижень AP серед класів із support ≥5; це описовий відбір після аналізу, '
        'а не окрема перевірка значущості. Повні парні покласові CI наведено у CSV.', '',
        'Покласові support, TP/FP/FN, Precision/Recall/F1/AP та 95% CI — [per-class.csv](run-01/per-class.csv); '
        'парні покласові регресії з CI — [per-class-extension-deltas.csv](run-01/per-class-extension-deltas.csv); '
        'групові Top-1/3/5 — [groups.csv](run-01/groups.csv). '
        'По 10 найгірших прикладів кожної моделі та до п’яти додаткових підтверджених за анотацією: [counterexamples.json](run-01/errors/counterexamples.json). '
        'Порядок: спочатку втрати top-1 проти FP32, потім найгірший ранг достовірної позитивної мітки. '
        'Вказано URL, очікувані мітки, top-5 зі score і посилання на сирий NPZ. '
        'Для всіх відібраних випадків побудовано часові графіки model/FP32 у `run-01/figures/*-error-*.png`; '
        'окремі списки — `errors/confirmed-counterexamples.json` та `errors/ambiguous-counterexamples.json`; '
        'окремі найбільші числові відхилення — `errors/numerical-deviations.json`. '
        'Підтверджені за анотацією випадки означають неправильний top-1 у межах вичерпного FSD-словника. '
        'ESC, позасловникові FSD-передбачення та Drone позначено як неоднозначні/неповністю розмічені. '
        'Незалежне прослуховування й adjudication не виконувалися, тож статус не є людським експертним підтвердженням.', '',
        '## Висновки за форматами','']
    for n in PAIRS:
        d=paired[n]['top1_521']; a=results[n]['window_numerical_vs_fp32']; ci=d['ci95']
        verdict='виявлено регресію Top-1 відносно контролю' if ci[1]<0 else ('виявлено покращення Top-1 відносно контролю' if ci[0]>0 else 'CI різниці Top-1 включає нуль; еквівалентність не доведена')
        size=Path(plan['models'][n]['path']).stat().st_size
        refsize=Path(plan['models']['extended_fp32']['path']).stat().st_size
        lines.append(f"- **{TITLES[n]}:** {verdict}; Δ {pct(d['delta'])} в.п. [{pct(ci[0])}; {pct(ci[1])}]. "
            f"Top-1/522={pct(results[n]['top1_522']['value'])}%, mAP={pct(results[n]['mAP']['value'])}%; максимальна віконна розбіжність із FP32={a['max_abs']:.4f}. "
            f"Розмір {size/1e6:.3f} MB ({100*(1-size/refsize):.1f}% скорочення від FP32; це розмір файлу, не RAM).")
    lines += ['', 'Якість слід порівнювати за мітками, окремо від числової близькості. Для вибору формату потрібні також '
        'обмеження цільового пристрою; цей дослід не вимірює hardware latency/RAM та не рекомендує автоматичну заміну моделей.', '',
        '## Обмеження й відтворення','',
        'Балансування по 40 записів/групу та один uploader на FSD-запис змінюють природний розподіл; '
        'результати не можна переносити на весь AudioSet або всі 521 класи. Є класи без позитивної підтримки. '
        'Мітки мають ієрархічні зв’язки; top-k з прямою відповідністю може не враховувати семантично допустимі дочірні звуки. '
        'Немає повного акустичного пошуку near-duplicates/зсунутих/ресемпльованих копій. '
        'Історичні manifests можуть бути неповними. Відомий попередній тестовий перетин FSD/Strong наведено явно; '
        'порівняння контрольоване за входами, але не є проспективним незалежним benchmark.', '',
        'Запуск: `.venv/Scripts/python.exe research/independent_extended_20261212/study.py prepare`, потім `study.py run`, '
        '`analyze.py`, `verify.py`. Наявний `run-01` збережено; prepare/analysis відхиляють наявні фінальні файли. '
        'Для нового експерименту слід скопіювати скрипти в новий каталог і задати новий OUT; не перезаписувати цей запуск.', '',
        'Сирі дані: `windows/*.npz` (float score, native integer score, mel, час, SHA-256 плану), '
        '`clip-scores.npz`, `truth-mask.npz`, `bootstrap-design.npz`, `bootstrap-metrics.npz`, '
        '`comparison.csv`, `per-class.csv`, `groups.csv`, `sources.csv`, `metrics.json`, '
        '`plan.json`, `eligibility-amendment.json`, `historical-audio-audit.json`, `verification.json`, `evidence-sha256.json`. '
        'Аудіо та атрибуції залишаються під ліцензіями відповідних джерел.', '',
        'Джерела: [офіційний FSD50K](https://zenodo.org/records/4060432), '
        '[ESC-50](https://github.com/karolpiczak/ESC-50), '
        '[AudioSet Strong](https://research.google.com/audioset/download_strong.html). '
        'Вичерпність FSD eval перевірено також за локальним офіційним README в архіві корпусу.', '']
    with (HERE/'REPORT.uk.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))

if __name__=='__main__': main()
