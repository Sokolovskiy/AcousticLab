"""Compute label metrics, paired source uncertainty, errors and a Ukrainian report."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from evaluate import HERE, ROOT, MODELS, read, write, sha256

OUT = HERE / 'run-01'
UK = dict(speech='Людська мова', music='Музика', animals='Тварини', birds='Птахи',
          water_rain='Вода та дощ', appliances='Техніка й інструменти', doors='Двері та меблі',
          keyboard='Клавіатура', footsteps='Кроки та біг', other='Інші повсякденні звуки')
NAMES = dict(Original_FP32='Original FP32', FP16='FP16', Improved_PTQ_INT8='Improved PTQ INT8',
             INT16x8='INT16×8', QAT_trained_INT8='QAT-trained INT8')
ESC_UK = dict(breathing='Дихання', brushing_teeth='Чищення зубів', cat='Кіт', clapping='Плескання',
              clock_alarm='Будильник', clock_tick='Цокання годинника', coughing='Кашель',
              crying_baby='Плач немовляти', dog='Собака', door_wood_creaks='Скрип дверей',
              door_wood_knock='Стукіт у двері', footsteps='Кроки', glass_breaking='Розбивання скла',
              keyboard_typing='Друк на клавіатурі', laughing='Сміх', pouring_water='Наливання води',
              sneezing='Чхання', toilet_flush='Змивання унітаза', vacuum_cleaner='Пилосос', water_drops='Краплі води')

def fraction(a, b):
    return np.divide(a, b, out=np.zeros_like(np.asarray(a), dtype=float), where=np.asarray(b) != 0)

def prf(truth, pred):
    tp = (truth & pred).sum(axis=0)
    fp = (~truth & pred).sum(axis=0)
    fn = (truth & ~pred).sum(axis=0)
    p, r = fraction(tp, tp+fp), fraction(tp, tp+fn)
    f = fraction(2*tp, 2*tp+fp+fn)
    return dict(tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()),
                micro=dict(precision=float(fraction(tp.sum(), (tp+fp).sum())),
                           recall=float(fraction(tp.sum(), (tp+fn).sum())),
                           f1=float(fraction(2*tp.sum(), (2*tp+fp+fn).sum()))),
                macro=dict(precision=float(p.mean()), recall=float(r.mean()), f1=float(f.mean())),
                per_class=[dict(precision=float(a), recall=float(b), f1=float(c), support=int(s))
                           for a,b,c,s in zip(p,r,f,truth.sum(0))])

def ci(values):
    return np.percentile(values, [2.5,97.5]).tolist()

def wilson(hits):
    """Add a nondegenerate binomial interval for small or perfect hit counts."""
    n=len(hits)
    p=float(np.mean(hits))
    z=1.959963984540054
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,float(center-radius)),min(1.,float(center+radius))]

def bootstrap(truth, pred, hits, draws):
    result = {k: dict(value=float(v.mean()), ci95=ci(v[draws].mean(1))) for k,v in hits.items()}
    # Resample whole sources with a fixed evaluation vocabulary, including zero support.
    arrays = [(truth & pred).astype(np.int16), (~truth & pred).astype(np.int16), (truth & ~pred).astype(np.int16)]
    metrics = {a+'_'+m: [] for a in ('micro','macro') for m in ('precision','recall','f1')}
    for chunk in np.array_split(draws, 40):
        tp, fp, fn = [v[chunk].sum(1) for v in arrays]
        for average in ('micro','macro'):
            if average == 'micro':
                a,b,c = tp.sum(1), fp.sum(1), fn.sum(1)
            else:
                a,b,c = tp,fp,fn
            for key, v in [('precision', fraction(a,a+b)), ('recall', fraction(a,a+c)), ('f1', fraction(2*a,2*a+b+c))]:
                metrics[average+'_'+key].extend((v.mean(1) if average == 'macro' else v).tolist())
    result.update({k: dict(ci95=ci(v)) for k,v in metrics.items()})
    result['_samples']={k:np.asarray(v) for k,v in metrics.items()}
    return result

def numerical(reference, values):
    delta = values-reference
    error = np.abs(delta)
    union = np.zeros(reference.shape, bool)
    for x in (reference, values):
        np.put_along_axis(union, np.argsort(-x, axis=1, kind='stable')[:,:5], True, axis=1)
    bins = [0, 1e-5, 1e-4, 1e-3, .01, .05, .1, .25, .5, 1.000001]
    return dict(mae=float(error.mean()), rmse=float(np.sqrt(np.mean(delta**2))),
                signed_bias=float(delta.mean()), max_abs=float(error.max()),
                absolute_quantiles=dict(zip(['p50','p90','p95','p99','p99_9','max'], np.percentile(error,[50,90,95,99,99.9,100]).tolist())),
                per_unit_mae_quantiles=np.percentile(error.mean(1), [0,25,50,75,95,99,100]).tolist(),
                signed_quantiles=np.percentile(delta,[0,1,5,50,95,99,100]).tolist(),
                histogram=dict(edges=bins, counts=np.histogram(error,bins)[0].tolist()),
                top5_union_mae=float(error[union].mean()),
                top1_agreement=float(np.mean(reference.argmax(1)==values.argmax(1))))

def main():
    plan = read(OUT / 'plan.json')
    records = plan['records']
    labels = list(csv.DictReader((ROOT/'models/yamnet_class_map.csv').open(encoding='utf-8')))
    label_names = [r['display_name'] for r in labels]
    names = list(MODELS)
    windows = {n: [] for n in names + ['PTQ_controlled_frontend']}
    clips = {n: [] for n in windows}
    times = {n: [] for n in names}
    frontend, offsets = [], [0]
    for i, r in enumerate(records):
        with np.load(OUT/'windows'/f'{i:04d}.npz') as z:
            for n in windows:
                v = z[n]
                assert v.ndim == 2 and v.shape[1] == 521 and np.isfinite(v).all()
                windows[n].append(v)
                clips[n].append(v.mean(0))
            for n in times:
                times[n].extend(z['ms_'+n].tolist())
            frontend.extend(z['frontend_max_abs'].tolist())
            offsets.append(offsets[-1]+len(z['Original_FP32']))
    clips = {n: np.asarray(v) for n,v in clips.items()}
    windows = {n: np.concatenate(v) for n,v in windows.items()}
    np.savez_compressed(OUT/'clip-scores.npz', **clips)
    expected = np.zeros((len(records), 521), bool)
    for i,r in enumerate(records):
        expected[i,r['expected']] = True
    fsd = np.array([i for i,r in enumerate(records) if r['dataset']=='FSD50K'])
    esc = np.array([i for i,r in enumerate(records) if r['dataset']=='ESC-50'])
    ix = [v['index'] for v in plan['vocabulary']]
    truth = expected[fsd][:,ix]
    np.save(OUT/'fsd-truth.npy', truth)
    rng = np.random.default_rng(20261212)
    draws = rng.integers(0,len(fsd), size=(2000,len(fsd)))
    esc_draws = rng.integers(0,len(esc), size=(2000,len(esc)))
    results, all_hits, rows, worst, bootstrap_samples = {}, {}, [], {}, {}
    deployment = read(ROOT/'models/yamnet-live-improved-int8/deployment.json')
    assert deployment['model_sha256']==plan['models']['Improved_PTQ_INT8']['sha256']
    for n in names:
        v = clips[n]
        ranks = np.argsort(-v,axis=1,kind='stable')
        hits = {f'top{k}': np.take_along_axis(expected, ranks[:,:k], axis=1).any(1) for k in (1,5)}
        all_hits[n] = hits
        pred = v[fsd][:,ix] >= plan['settings_snapshot']['threshold']
        metric = prf(truth,pred)
        aps = [float(average_precision_score(truth[:,j],v[fsd][:,ix[j]])) if truth[:,j].any() else None for j in range(len(ix))]
        metric.update(mAP_supported=float(np.mean([a for a in aps if a is not None])),
                      micro_AP=float(average_precision_score(truth,v[fsd][:,ix],average='micro')),
                      AP=aps, supported_classes=int(truth.any(0).sum()), vocabulary_classes=len(ix))
        uncertainty = bootstrap(truth,pred,{k:h[fsd] for k,h in hits.items()},draws)
        bootstrap_samples[n]=uncertainty.pop('_samples')
        groups = {}
        for dataset,group in dict.fromkeys((r['dataset'],r['group']) for r in records):
            use = np.array([i for i,r in enumerate(records) if r['dataset']==dataset and r['group']==group])
            if not len(use):
                continue
            local_draws = np.random.default_rng(20261212).integers(0,len(use),size=(2000,len(use)))
            category_key=dataset+'/'+group
            groups[category_key] = dict(n=len(use), dataset=dataset,group=group,
                                 **{k: dict(count=int(h[use].sum()), rate=float(h[use].mean()),
                                            ci95=ci(h[use][local_draws].mean(1)),wilson_ci95=wilson(h[use])) for k,h in hits.items()})
            if records[use[0]]['dataset'] == 'FSD50K':
                groups[category_key]['label_metrics'] = prf(expected[use][:,ix],v[use][:,ix]>=.3)
        esc_metrics = {k: dict(count=int(h[esc].sum()), rate=float(h[esc].mean()),
                               ci95=ci(h[esc][esc_draws].mean(1)),wilson_ci95=wilson(h[esc])) for k,h in hits.items()}
        result = dict(fsd=dict(**metric, **{k: dict(count=int(h[fsd].sum()),rate=float(h[fsd].mean()),wilson_ci95=wilson(h[fsd])) for k,h in hits.items()},
                               uncertainty=uncertainty), esc=esc_metrics, categories=groups,
                      numerical_clip=numerical(clips['Original_FP32'],v),
                      numerical_window=numerical(windows['Original_FP32'],windows[n]),
                      observed_frontend_plus_inference_ms=dict(median=float(np.median(times[n])),p95=float(np.percentile(times[n],95)),count=len(times[n])))
        if n == 'Improved_PTQ_INT8':
            thresholds=np.array([deployment['validated_threshold'] if labels[j]['mid'] in deployment['calibrated_mids'] else .3 for j in ix])
            result['fsd_existing_deployment_thresholds'] = prf(truth,v[fsd][:,ix]>=thresholds)
            result['controlled_frontend_numerical_window'] = numerical(windows['Original_FP32'],windows['PTQ_controlled_frontend'])
        results[n] = result
        failures, regressions, deviations = [], [], []
        for i,r in enumerate(records):
            target_rank = min(int(np.where(ranks[i]==j)[0][0])+1 for j in r['expected'])
            diff=np.abs(windows[n][offsets[i]:offsets[i+1]]-windows['Original_FP32'][offsets[i]:offsets[i+1]])
            wi,cj=np.unravel_index(np.argmax(diff),diff.shape)
            row = dict(model=n,dataset=r['dataset'],source_id=r['source_id'],group=r['group'],
                       source_url=r['source_url'],top1=label_names[int(ranks[i,0])],
                       top1_score=float(v[i,ranks[i,0]]),top5=' | '.join(label_names[int(j)] for j in ranks[i,:5]),
                       expected=' | '.join(label_names[j] for j in r['expected']),
                       best_positive_rank=target_rank,best_positive_score=float(v[i,r['expected']].max()),
                       top1_hit=bool(hits['top1'][i]),top5_hit=bool(hits['top5'][i]),
                       max_clip_abs_error=float(np.max(np.abs(v[i]-clips['Original_FP32'][i]))),
                       max_window_abs_error=float(diff[wi,cj]),worst_window_start_seconds=float(wi*.5),
                       worst_error_class=label_names[cj],
                       fp32_score_at_worst_error=float(windows['Original_FP32'][offsets[i]+wi,cj]),
                       model_score_at_worst_error=float(windows[n][offsets[i]+wi,cj]))
            rows.append(row)
            if not hits['top5'][i]:
                failures.append(row)
            if n != 'Original_FP32' and all_hits['Original_FP32']['top1'][i] and not hits['top1'][i]:
                regressions.append(row)
            deviations.append(row)
        worst[n] = dict(label_failures=sorted(failures,key=lambda r:(-r['best_positive_rank'],-r['top1_score']))[:5],
                        fp32_correct_model_wrong=sorted(regressions,key=lambda r:-r['max_clip_abs_error'])[:5],
                        largest_numerical_deviation=sorted(deviations,key=lambda r:-r['max_window_abs_error'])[:5])
    for n in names:
        paired={}
        for k in ('top1','top5'):
            d = all_hits[n][k][fsd].astype(float)-all_hits['Original_FP32'][k][fsd]
            e = all_hits[n][k][esc].astype(float)-all_hits['Original_FP32'][k][esc]
            paired[k] = dict(delta=float(d.mean()),ci95=ci(d[draws].mean(1)),esc_delta=float(e.mean()),esc_ci95=ci(e[esc_draws].mean(1)))
        results[n]['paired_vs_fp32']=paired
        for average in ('micro','macro'):
            key=average+'_f1'
            samples=bootstrap_samples[n][key]-bootstrap_samples['Original_FP32'][key]
            paired[key]=dict(delta=results[n]['fsd'][average]['f1']-results['Original_FP32']['fsd'][average]['f1'],ci95=ci(samples))
        per_source_mae=np.abs(clips[n]-clips['Original_FP32']).mean(1)
        numerical_draws=np.random.default_rng(20261212).integers(0,len(records),size=(2000,len(records)))
        results[n]['numerical_clip']['source_bootstrap_mae_ci95']=ci(per_source_mae[numerical_draws].mean(1))
    write(OUT/'metrics.json',dict(models=results,fsd_sources=len(fsd),esc_sources=len(esc),windows=offsets[-1],
                                 frontend_max_abs=float(max(frontend)),threshold=.3,bootstrap_repeats=2000,
                                 script_sha256=sha256(Path(__file__))))
    write(OUT/'worst-examples.json',worst)
    np.savez_compressed(OUT/'bootstrap-prf-samples.npz', **{n+'__'+k:v for n,groups in bootstrap_samples.items() for k,v in groups.items()})
    with (OUT/'predictions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (OUT/'per-class.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['model','mid','class','support','AP','precision','recall','f1']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for n,result in results.items():
            for j,c in enumerate(plan['vocabulary']):
                writer.writerow(dict(model=n,mid=c['mid'],**{'class':c['name']}, AP=result['fsd']['AP'][j],**result['fsd']['per_class'][j]))
    report(plan,results,worst,len(fsd),len(esc),offsets[-1],frontend)
    print(json.dumps({n:dict(top1=r['fsd']['top1'],top5=r['fsd']['top5'],micro=r['fsd']['micro'],esc=r['esc']) for n,r in results.items()},indent=2))

def pc(v):
    return f'{100*v:.2f}'

def interval(v):
    return f'[{pc(v[0])}; {pc(v[1])}]'

def report(plan,results,worst,nf,ne,nw,frontend):
    bench=read(OUT/'benchmark.json')['models']
    lines=['# AcousticLab — порівняння п’яти базових YAMNet', '',
           'Дата: 12 грудня 2026 року. Усі результати отримано новим інференсом існуючих 521-класних моделей. Навчання, зміни ваг, порогів, preprocessing, Window/Hop та автоматичної заміни робочих моделей не виконувалися.', '',
           '**Статус незалежності: частково підтверджений, умовний.** Нові джерела ESC-50 відсутні у знайдених локальних маніфестах; FSD50K eval уже використовувався в попередньому оцінюванні FP32. Документованого використання цього eval для навчання, калібрування чи вибору цих п’яти артефактів не виявлено. Перетин із початковим AudioSet-навчанням Google та акустичні дублікати між платформами не встановлено. Тому це широке порівняння з аудитом походження, а не безумовно незалежний сліпий фінальний тест.', '',
           '## Єдина порівняльна таблиця', '',
           f'Основні метрики — на {nf} FSD50K-кліпах. Top-1/5 — частка кліпів із хоча б однією правильною позитивною міткою серед перших 1/5 **усіх 521** виходів. Значення у відсотках. F1 обчислено лише в доступному FSD-словнику за незмінним глобальним порогом застосунку 0,3. ESC-50 наведено окремо в тій самій таблиці. MAE — за всіма 521 виходами live-вікон.', '',
           '| Модель | FSD Top-1 (95% CI) | FSD Top-5 (95% CI) | F1 micro / macro @0,3 | mAP* | ESC Top-1 / Top-5 | MAE до FP32 | MiB | Ядро p50 / p95, мс |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in results.items():
        f=r['fsd']; b=bench[n]
        lines.append(f"| {NAMES[n]} | {pc(f['top1']['rate'])} {interval(f['uncertainty']['top1']['ci95'])} | {pc(f['top5']['rate'])} {interval(f['uncertainty']['top5']['ci95'])} | {pc(f['micro']['f1'])} / {pc(f['macro']['f1'])} | {pc(f['mAP_supported'])} | {pc(r['esc']['top1']['rate'])} / {pc(r['esc']['top5']['rate'])} | {r['numerical_window']['mae']:.6f} | {plan['models'][n]['bytes']/2**20:.3f} | {b['median_ms']:.2f} / {b['p95_ms']:.2f} |")
    first=results['Original_FP32']['fsd']
    best_rate=max(r['fsd']['top1']['rate'] for r in results.values())
    best=', '.join(NAMES[n] for n,r in results.items() if r['fsd']['top1']['rate']==best_rate)
    ptq_delta=results['Improved_PTQ_INT8']['paired_vs_fp32']['top1']
    qat_delta=results['QAT_trained_INT8']['paired_vs_fp32']
    lines += ['',f"*mAP усереднюється за {first['supported_classes']} класами з позитивними прикладами; macro P/R/F1 — за фіксованими {first['vocabulary_classes']} спільними MID, включно з нульовою підтримкою (zero_division=0). Micro AP та повна класова деталізація збережені у `run-01/metrics.json` і `run-01/per-class.csv`.", '',
              f"Найвищу точкову FSD Top-1 мають {best} ({pc(best_rate)}%). PTQ − FP32 за FSD Top-1: {pc(ptq_delta['delta'])} в.п., CI {interval(ptq_delta['ci95'])}. QAT − FP32 за ESC Top-1: {pc(qat_delta['top1']['esc_delta'])} в.п., CI {interval(qat_delta['top1']['esc_ci95'])}; за ESC Top-5: {pc(qat_delta['top5']['esc_delta'])} в.п., CI {interval(qat_delta['top5']['esc_ci95'])}. На FSD QAT ΔTop-1 = {pc(qat_delta['top1']['delta'])} в.п., CI {interval(qat_delta['top1']['ci95'])}; Δmicro F1 = {pc(qat_delta['micro_f1']['delta'])} в.п., CI {interval(qat_delta['micro_f1']['ci95'])}. Ці оцінки описують зафіксовані корпуси; побутові результати не доводять загального покращення на всіх класах. Жоден формат не обирається автоматично за тестом.", '',
              '## Корпус і незалежність', '',
              f'FSD50K: {nf} джерел, по 40 на кожну з 10 груп; автори не повторюються. ESC-50: {ne} джерел, по 5 на кожну з 20 побутових категорій. Загалом {nw} live-вікон; кількість незалежних статистичних одиниць — джерела, а не вікна. Відбір за хеш-порядком із seed 20261212, без читання результатів моделей. Збалансовано групи, а не всі класи; це не оцінка частот звуків у реальному побуті та не офіційний повний 10231-кліповий FSD50K benchmark.', '',
              '[FSD50K eval](https://zenodo.org/records/4060432) має повну кліпову розмітку в межах власного 200-класного словника. За точним MID спільними з YAMNet є 188 класів; інші 333 виходи YAMNet не трактуються як негативні в P/R/F1. 12 FSD-класів без прямого MID-відповідника не оцінюються: Crash cymbal, Domestic sounds, Female singing/speech, Gull/seagull, Human group actions, Human voice, Male singing/speech, Packing tape, Respiratory sounds, Screech. Кожен вибраний кліп має хоча б один спільний позитивний MID. FSD dev/val має неповні мітки та вже використовувався локально; він виключений. Офіційні MD5 двох аудіотомів, ground truth та metadata перевірено; розпаковані метадані звірено з ZIP.', '',
              '[ESC-50](https://github.com/karolpiczak/ESC-50) має одну основну мітку на 5-секундний кліп. Використано незмінну ревізію `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`, перевірені Git blob SHA-1 метаданих та кожного завантаженого WAV. Source ID виключено проти всіх знайдених локальних маніфестів попереднього навчання, калібрування, вибору й оцінювання, а також проти вибраного FSD-корпусу. Семантичний mapping успадковано з попереднього протоколу та зафіксовано до інференсу. Для ESC не обчислюються multilabel precision/F1, бо неанотовані звуки не можна вважати відсутніми.', '',
              'Top-k у повному 521-вихідному просторі є показником влучання в наявні позитивні мітки, а не вичерпною accuracy 521 класу. Правильний тонший клас поза FSD-словником може бути зарахований як промах; оцінка акустичної правильності такого прогнозу невідома. Додаткового підняття/розширення ієрархії за результатами не робили. Кліпові мітки не доводять наявність події в кожному вікні; усереднення може послаблювати короткі події, а неповний хвіст кліпу не потрапляє в live-буфер.', '',
              'AudioSet Strong відхилено як основний незалежний тест через відоме AudioSet-походження навчання YAMNet і локальне використання для PTQ. Extended/drone-корпуси не мають достатньої розмітки звичайних 521 класів і не використовувалися. Інші нові корпуси не додавалися без перевірених міток і відповідності MID.', '',
              f"Виключено {len(plan['historical_excluded_source_ids'])} відомих Freesound source ID. Між вибраними джерелами немає точних дублікатів декодованого PCM; byte hashes звірено з виявленими попередніми записами. Додатковий аудит 5609 історичних WAV/FLAC шляхів (5557 унікальних записів) не знайшов точного PCM-перетину з новими 500 джерелами — `run-01/historical-pcm-audit.json`. Це не пошук зсунутих/обрізаних дублікатів. Походження всіх кліпів, SHA-256, автори FSD, ліцензії та джерела аудиту — у `run-01/plan.json`. Незалежність від невідомих попередніх дій та спільних сесій не доведено.", '',
              'Додатково перевірено 355 WAV/FLAC шляхів у решті історичних research-каталогів (353 унікальних записи): точних PCM-перетинів немає — `run-01/research-pcm-audit.json`. Цей підрахунок частково перетинається з попереднім аудитом, тому кількості не слід додавати.', '',
              'Ліцензія колекції ESC-50 — CC BY-NC 3.0; індивідуальні атрибуції залишаються в оригінальному LICENSE. FSD має індивідуальні Freesound-ліцензії, внесені в plan. Аудіо не публікувалося й не перерозповсюджувалося.', '',
              '## Якість за категоріями', '',
              'Кліп віднесено до однієї групи за зафіксованим пріоритетом; усі його офіційні позитивні MID беруть участь у hit-метриці. Отже, правильний супутній звук теж є влучанням. Комірка FSD: Top-1 / Top-5 / micro F1 @0,3, %. F1 охоплює всі 188 розмічених класів на кліпах цієї групи. Детальні CI та P/R/F1 за групою — у metrics.json.', '',
              '| Група FSD, n=40 | Original FP32 | FP16 | Improved PTQ INT8 | INT16×8 | QAT-trained INT8 |',
              '|---|---:|---:|---:|---:|---:|']
    for g in UK:
        key='FSD50K/'+g
        lines.append('| '+UK[g]+' | '+' | '.join(pc(results[n]['categories'][key]['top1']['rate'])+' / '+pc(results[n]['categories'][key]['top5']['rate'])+' / '+pc(results[n]['categories'][key]['label_metrics']['micro']['f1']) for n in MODELS)+' |')
    lines += ['', 'Група «техніка» включає вентилятор, мікрохвильову піч, принтер, дриль та power tools; це не вичерпна оцінка пилососів/пральних машин. Двері включають меблеві дверцята, стукіт та slam. Клавіатура включає друкарські машинки; кроки — біг. Детальний склад MID зафіксований до результатів у plan.', '',
              '| Категорія ESC, n=5 | Original FP32 | FP16 | Improved PTQ INT8 | INT16×8 | QAT-trained INT8 |',
              '|---|---:|---:|---:|---:|---:|']
    for g,r in results['Original_FP32']['categories'].items():
        if r['dataset']=='ESC-50':
            lines.append('| '+ESC_UK.get(r['group'],r['group'])+' | '+' | '.join(pc(results[n]['categories'][g]['top1']['rate'])+' / '+pc(results[n]['categories'][g]['top5']['rate']) for n in MODELS)+' |')
    lines += ['', '## Macro, micro та пороги', '',
              'Поріг 0,3 — збережений загальний поріг застосунку, використаний лише як спільна аналітична робоча точка; налаштування не змінювалися. Це не нове калібрування та не твердження про оптимальні пороги форматів. Наявний PTQ deployment-contract 0,085 для 103 MID / 0,3 для решти оцінено додатково лише для PTQ. Його не переносили на інші моделі. Попередній FP32 live-поріг 0,049 належить іншому 103-класному часовому протоколу; тут його не підбирали та не поширювали на всі класи.', '',
              '| Модель | Micro P / R / F1 @0,3 | Macro P / R / F1 @0,3 | Micro AP | 95% CI micro F1 | 95% CI macro F1 |',
              '|---|---:|---:|---:|---:|---:|']
    for n,r in results.items():
        f=r['fsd']; u=f['uncertainty']
        lines.append('| '+NAMES[n]+' | '+' / '.join(pc(f['micro'][k]) for k in ('precision','recall','f1'))+' | '+' / '.join(pc(f['macro'][k]) for k in ('precision','recall','f1'))+f" | {pc(f['micro_AP'])} | {interval(u['micro_f1']['ci95'])} | {interval(u['macro_f1']['ci95'])} |")
    ptq=results['Improved_PTQ_INT8']['fsd_existing_deployment_thresholds']
    lines += ['', f"PTQ з існуючим deployment-contract: micro P/R/F1 = {' / '.join(pc(ptq['micro'][k]) for k in ('precision','recall','f1'))}%; macro F1 = {pc(ptq['macro']['f1'])}%. Це інша фіксована робоча точка, її не включено у головне міжформатне F1-порівняння.", '',
              '## Невизначеність', '',
              '2000 парних bootstrap-вибірок цілих джерел, seed 20261212. Для FSD автори унікальні; для ESC source IDs унікальні. Вікна залишаються разом. У таблицях наведено percentile 95% CI, умовні на цьому відборі, порозі та mapping. Для малих категорій додатково збережено Wilson 95% CI hit-часток у JSON: 0/5 означає [0; 43,45]%, а 5/5 — [56,55; 100]%, навіть якщо bootstrap вироджується. Парний bootstrap [0; 0] при відсутності спостережуваних розбіжностей не доводить тотожності моделей у популяції. Поправка на множинні порівняння не застосовувалася; CI не є доказом еквівалентності й не враховують помилки розмітки чи невідомий витік даних. Для mAP наведено точкові оцінки без bootstrap CI; CI Top-k/P/R/F1 та clip-level MAE збережено в JSON.', '',
              '| Модель − FP32 | FSD ΔTop-1, в.п. (95% CI) | FSD ΔTop-5, в.п. (95% CI) | FSD Δmicro F1, в.п. (95% CI) | ESC ΔTop-1, в.п. (95% CI) |',
              '|---|---:|---:|---:|---:|']
    for n,r in results.items():
        d=r['paired_vs_fp32']; a=d['top1']; b=d['top5']
        f=d['micro_f1']
        lines.append(f"| {NAMES[n]} | {pc(a['delta'])} {interval(a['ci95'])} | {pc(b['delta'])} {interval(b['ci95'])} | {pc(f['delta'])} {interval(f['ci95'])} | {pc(a['esc_delta'])} {interval(a['esc_ci95'])} |")
    lines += ['', '## Числова близькість до FP32', '',
              'Це окремі показники відповідності оригінальним scores, а не правильності за людськими мітками. Мала MAE за всіма класами може приховувати великий зсув найсильніших класів. Розподіли нижче — за всіма live-вікнами обох корпусів; вони описові, вікна залежні.', '',
              '| Модель | RMSE | Bias | abs p50 / p95 / p99 / max | MAE об’єднання Top-5 | Збіг Top-1 з FP32, % |',
              '|---|---:|---:|---:|---:|---:|']
    for n,r in results.items():
        v=r['numerical_window']; q=v['absolute_quantiles']
        lines.append(f"| {NAMES[n]} | {v['rmse']:.6f} | {v['signed_bias']:.6f} | "+' / '.join(f'{q[k]:.6f}' for k in ('p50','p95','p99','max'))+f" | {v['top5_union_mae']:.6f} | {pc(v['top1_agreement'])} |")
    ctl=results['Improved_PTQ_INT8']['controlled_frontend_numerical_window']
    lines += ['',f"Нативний PTQ frontend та офіційний frontend порівняно без змін: максимум різниці mel = {max(frontend):.8f}. Додатковий контроль PTQ на тих самих official mel: MAE = {ctl['mae']:.6f}, Top-5 union MAE = {ctl['top5_union_mae']:.6f}, Top-1 agreement = {pc(ctl['top1_agreement'])}%. Отже, основне зіставлення містить штатні frontend-відмінності, контроль дозволяє відокремити їх від графа. Квантили signed error, гістограми та розподіли per-window MAE, а також clip-level відхилення — у metrics.json.", '',
              '## Розмір, швидкодія та межі форматів', '',
              'Розмір — байти існуючого файла, а не RAM. FP32 у головній таблиці — оригінальний H5 з native TensorFlow-викликом; інші — TFLite mel-графи, тому контейнер і backend різні. H5 не є оцінкою розміру FP32 deployment-графа. Оператори й типи тензорів TFLite збережено в graph-audit.json.', '',
              'Вимірювання на Intel Core i7-10850H, Windows x64, CPU, TensorFlow 2.15.1, 2 потоки, TFLite default delegates вимкнено. 10 прогрівів + 100 послідовних вимірів на один реальний mel-патч. Ядро включає tensor transfers і quantize/dequantize, виключає preprocessing, завантаження та allocation. Квантили — емпіричний розкид викликів, а не CI швидкодії пристроїв. Додатково збережено виміри frontend+inference для кожного live-вікна; це спостережуваний час цього запуску. Висновки про ESP32, TFLM arena та пікову RAM не робляться.', '',
              '| Модель | Frontend + inference p50 / p95, мс | Обмеження |', '|---|---:|---|']
    limitations={
        'Original_FP32':'Еталон числових scores, але сам помиляється за мітками; найбільший файл; TensorFlow backend відрізняється від TFLite.',
        'FP16':'FP16 зберігання ваг; float32 I/O та CPU-обчислення/деквантування. Не гарантує прискорення чи integer-сумісності.',
        'Improved_PTQ_INT8':'Integer-граф із bounded logits та попередньою PTQ-калібровкою. Нативний float frontend поза графом; 103-класний поріг не валідований на всіх 521 класах.',
        'INT16x8':'INT16 активації × INT8 ваги, ширші bias/accumulators; підтримка операторів залежить від runtime. Велика точність не гарантує швидкодії.',
        'QAT_trained_INT8':'Використано вже навчений pilot-03. Це зміна ваг відносно FP32, тому числові відхилення включають і навчання, і квантизацію. Малий побутовий QAT-корпус не доводить збереження всіх 521 класів.'}
    for n,r in results.items():
        t=r['observed_frontend_plus_inference_ms']
        lines.append(f"| {NAMES[n]} | {t['median']:.2f} / {t['p95']:.2f} | {limitations[n]} |")
    lines += ['', '## Найгірші контрприклади', '',
              'Нижче — найбільший ранг найкращої позитивної мітки серед випадків промаху Top-5 (тайбрейк — більша впевненість Top-1). Це систематичний критерій, а не ручний вибір зручних прикладів. Повні Top-5, очікувані мітки й ще по 5 числових максимумів та регресій «FP32 правильно → формат неправильно» — у worst-examples.json і predictions.csv.', '',
              '| Модель | Джерело / група | Очікувані мітки | Top-1 (score) | Найкращий правильний ранг |',
              '|---|---|---|---|---:|']
    for n in MODELS:
        for r in worst[n]['label_failures'][:3]:
            lines.append(f"| {NAMES[n]} | [{r['dataset']} {r['source_id']}]({r['source_url']}) / {r['group']} | {r['expected'].replace('|',',')} | {r['top1']} ({r['top1_score']:.3f}) | {r['best_positive_rank']} |")
    lines += ['', '## Відтворення й артефакти', '',
              'Код має англомовні коментарі. `evaluate.py prepare` створює новий каталог і заморожує план; поточний run-01 не перезаписується. `evaluate.py run` виконує лише інференс і може продовжувати неповний запуск. Для нового повного запуску потрібно явно вибрати інший вихідний каталог у копії скрипта; не запускати prepare повторно над run-01.', '',
              '```powershell', '.venv/Scripts/python.exe research/final_baseline_20261212/evaluate.py run',
              '.venv/Scripts/python.exe research/final_baseline_20261212/analyze.py',
              '.venv/Scripts/python.exe research/final_baseline_20261212/verify.py', '```', '',
              'Скрипт аналізу відмовляється перезаписувати JSON/CSV-звіти. Для повторного аналізу використовуйте копію каталогу з новим output. Докази: plan.json (план до інференсу), windows/*.npz (scores і timings кожного вікна), clip-scores.npz, fsd-truth.npy, metrics.json, per-class.csv, predictions.csv, worst-examples.json, graph-audit.json, benchmark.json та integrity-result.json.', '',
              'Початкове групування помилково об’єднало однойменні footsteps з FSD та ESC. Первинний аналіз збережено в `run-01/analysis-review-01`; виправлення ключа на dataset/group описане в `run-01/analysis-correction.json`. Загальні метрики, scores, пороги та корпус від цього не змінювалися. Первинний план аналізу збережено в analysis-freeze.json. Фінальна перевірка додатково звіряє суму категоріальних hit-counts з підсумками кожного датасету.', '',
              '| Артефакт | SHA-256 | Байти |', '|---|---|---:|']
    for n,r in plan['models'].items():
        lines.append(f"| {NAMES[n]} | `{r['sha256']}` | {r['bytes']} |")
    integrity=read(OUT/'integrity-result.json')
    lines += ['',f"Контроль цілісності: {integrity['files']} файлів моделей, коду та налаштувань; unchanged={integrity['unchanged']}. Оригінальні артефакти й робочий вибір моделей збережено.", '',
              'Цей корпус дозволяє порівняти формати на різноманітних звичайних звуках. Він не покриває всі 521 класи, усі акустичні умови чи апаратні платформи. Формального висновку про повністю незалежну фінальну якість або автоматичної рекомендації заміни робочої моделі немає.']
    with (HERE/'REPORT.uk.md').open('x',encoding='utf-8') as f:
        f.write('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
