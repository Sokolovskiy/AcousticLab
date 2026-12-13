"""Render Ukrainian report and standalone plots from measured artifacts."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['svg.hashsalt']='extended-independent-baseline-20261213'
from evaluate import HERE, ROOT, MODELS, SPLITS, read, write

TITLES=['FP32','FP16','PTQ INT8','INT16×8','QAT INT8']
COLORS=['#335c81','#4b8b66','#d89c32','#8467a3','#c76464']


def number(value, percent=False):
    if value is None:
        return 'N/A'
    return f'{value*100:.2f}%' if percent else f'{value:.5g}'


def delta(value):
    return 'N/A' if value is None else f'{value*100:+.2f} в.п.'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])


def save_plot(name):
    plt.tight_layout()
    for suffix in ('png','svg'):
        plt.savefig(HERE/'plots'/f'{name}.{suffix}',dpi=150,bbox_inches='tight',metadata={'Date':None} if suffix=='svg' else None)
    plt.close()


def document():
    results=read(HERE/'metrics-summary.json')
    per_class=read(HERE/'per-class-metrics.json')
    deviations=read(HERE/'numerical-deviations.json')
    manifest=read(HERE/'model-manifest.json')
    bench=read(HERE/'isolated-desktop-benchmark.json')['summaries']
    events=read(HERE/'event-level.json')['summaries']
    paired=read(HERE/'paired-comparisons.json')
    fixed_errors=read(HERE/'confirmed-fixed-threshold-errors.json')
    representative=[]
    seen=set()
    for e in fixed_errors:
        key=(e['split'],e['dataset'],e['index'],e['truth'])
        if key not in seen:
            representative.append(e); seen.add(key)
    examples=read(HERE/'counterexamples.json')
    protocol=read(HERE/'protocol.json')
    dataset=read(HERE/'dataset-annotation-manifest.json')
    coverage=read(HERE/'evaluation-coverage.json')
    evaluated_ids={r['record_id'] for r in coverage}
    reviewed_selected=[r for r in dataset['records'] if r['record_id'] in evaluated_ids and r['review_scope']]
    selected_pairs=sum(len(r['review_scope']) for r in reviewed_selected)
    def rows(split,subset='source',stratum='non_FMA'):
        return [next(r for r in results if r['split']==split and r['subset']==subset and r['stratum']==stratum and r['model']==m) for m in MODELS]
    (HERE/'plots').mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,split in zip(axes,SPLITS):
        x=np.arange(5)
        for offset,k in zip((-.24,0,.24),(1,3,5)):
            ax.bar(x+offset,[r['ranking'][f'top{k}']['value']*100 for r in rows(split)],.23,label=f'Top-{k}')
        ax.set_xticks(x,TITLES,rotation=15); ax.set_title(split); ax.set_ylabel('Частка влучань у Positive, %'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3)
    fig.suptitle('Джерельні мітки + людські рішення у scope; без FMA; середнє вікон')
    save_plot('quality-comparison')
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,split in zip(axes,SPLITS):
        for offset,subset in zip((-.18,.18),('source','human')):
            vals=[r['ranking']['top1']['value'] for r in rows(split,subset)]
            ax.bar(np.arange(5)+offset,[v*100 if v is not None else 0 for v in vals],.35,label='Джерельні + overlay' if subset=='source' else 'Перевірені пари')
        ax.set_xticks(np.arange(5),TITLES,rotation=15); ax.set_title(split); ax.set_ylabel('Top-1 hit, %'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
    fig.suptitle('Різні когорти: різниця не доводить впливу якості анотацій')
    save_plot('annotation-subsets')
    common=[c for c in per_class if c['split']=='validation' and c['stratum']=='non_FMA' and c['subset']=='source' and c['model']==MODELS[0] and c['positive']>=5]
    common=sorted(common,key=lambda c:-c['positive'])[:25]
    matrix=np.array([[next(c['recall'] for c in per_class if c['split']=='validation' and c['stratum']=='non_FMA' and c['subset']=='source' and c['model']==m and c['index']==target['index']) for m in MODELS] for target in common])
    fig,ax=plt.subplots(figsize=(8,max(5,len(common)*.3)))
    image=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(np.arange(5),TITLES)
    ax.set_yticks(np.arange(len(common)),[f"{c['name']} (P={c['positive']}, N={c['negative']})" for c in common])
    ax.set_title('Validation без FMA: recall при 0,3; джерельні + overlay\nДо 25 категорій із ≥5 Positive')
    fig.colorbar(image,ax=ax); save_plot('per-class-recall')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,split in zip(axes,SPLITS):
        for m,title in zip(MODELS[1:],TITLES[1:]):
            r=next(d for d in deviations if d['split']==split and d['model']==m)
            hist=np.array(r['absolute_error_histogram'])/r['scores']
            ax.plot(np.arange(11),hist,marker='.',label=title)
        ax.set_yscale('log'); ax.set_title(split); ax.set_ylabel('Частка оцінок вікон (лог.)')
        ax.set_xticks(np.arange(11),['<1e-6','1e-5','1e-4','.001','.005','.01','.025','.05','.1','.25','1'],rotation=50)
        ax.set_xlabel('Верхня межа абсолютного відхилення'); ax.legend()
    save_plot('numerical-error-distribution')
    fig,ax=plt.subplots(figsize=(8,5))
    for m,title,color in zip(MODELS,TITLES,COLORS):
        b=next(b for b in bench if b['model']==m)
        size=next(r['bytes'] for r in manifest if r['model_id']==m)/1048576
        q=next(r for r in rows('validation') if r['model']==m)['ranking']['top1']['value']*100
        ax.scatter(size,b['inference']['median_ms'],s=60+q*3,color=color)
        offset=(5,-18) if 'qat' in m else ((5,16) if m=='extended_int8' else (5,5))
        ax.annotate(f'{title}: {q:.1f}%',(size,b['inference']['median_ms']),xytext=offset,textcoords='offset points')
    ax.set_xlabel('Розмір моделі, MiB'); ax.set_ylabel('Медіана desktop-інференсу, мс')
    ax.set_title('Площа точки відповідає Top-1 hit на Validation без FMA')
    save_plot('quality-size-latency')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,split in zip(axes,SPLITS):
        cohorts=[rows(split,s)[0] for s in ('source','human')]
        x=np.arange(2)
        ax.bar(x-.18,[c['positive'] for c in cohorts],.35,label='Positive')
        ax.bar(x+.18,[c['negative'] for c in cohorts],.35,label='Negative')
        ax.set_xticks(x,['Джерельні + overlay','Перевірені пари']); ax.set_title(split+' без FMA'); ax.legend()
        for i,c in enumerate(cohorts):
            ax.text(i,max(c['positive'],c['negative']),f"n={c['records']}, груп={c['groups']}",ha='center',va='bottom')
    save_plot('support')
    lines=['# Незалежний baseline п’яти форматів YAMNet Extended','',
        f"Виконано фактичний інференс усіх п’яти незмінених Extended-моделей на {sum(r['split']=='development' for r in coverage)} Development і {sum(r['split']=='validation' for r in coverage)} Validation записах. "
        'Версія корпусу — `non-music-20261213-v2`; усі 522 виходи збережено. Final Holdout (502 записи) не відкривався. '
        'Це baseline у межах наявної неповної розмітки, а не повна accuracy 522 класів.','',
        'За прямою вказівкою користувача подальшу обробку зупинено на вже завершених записах: '
        f"{len(coverage)} із 820 запланованих. Точний склад — evaluated-records.json; зміна обсягу — scope-amendment.json. "
        'Це піднабір за моментом завершення обчислень, а не випадкова вибірка; повне покриття дозволеного корпусу не заявляється. '
        'Записи не відбиралися за значеннями метрик або якістю прогнозів.','',
        '## Зафіксований протокол','',
        f"Початковий HEAD: `{protocol['initial_head']}`. Точна конфігурація — [protocol.json](protocol.json); "
        'моделі та контракти — [model-manifest.json](model-manifest.json); аудіо, групи, MID, назви й маски — '
        '[evaluated-annotation-manifest.json](evaluated-annotation-manifest.json). Початковий план на 820 записів збережено окремо у dataset-annotation-manifest.json.','',
        'Вікно 0,975 с, зовнішній hop 0,5 с; native-rate межі вікон, production resampling до 16 kHz; '
        'mel 96×64, internal patch hop 48 mel frames. Викликається саме `src.models.yamnet.patches`, '
        'а не незалежна реалізація. У межах вікна всі п’ять моделей отримують той самий масив mel. '
        'Кеш mel не використано; SHA-256 кожного фактично поданого mel збережено в raw. '
        'Integration test підтверджує бітову рівність із adapter.preprocess на однаковому аудіо. '
        'Використано всі повні вікна із заданим hop; неповний кінцевий хвіст опускається, короткий запис padding виконує production-код. '
        'Середнє всіх вікон утворює clip-score. Це зафіксоване offline-агрегування, не вимірювання live-UI.','',
        table(['Split','Записів','Збережених production-вікон','Тривалість за manifest, год'],[
            [split,len([r for r in coverage if r['split']==split]),sum(r['windows'] for r in coverage if r['split']==split),
             f"{sum(r['duration_seconds_from_locked_manifest'] for r in coverage if r['split']==split)/3600:.3f}"] for split in SPLITS]),'',
        'Збережено production-округлення меж вікон (`round`) на native sample rate. '
        'Для 44,1 kHz вікно має 42998 samples, після resample — 15601 samples; чинний production patches '
        'тоді утворює два mel-патчі, які adapter усереднює. Для 16/48 kHz — один. Це наявна поведінка '
        'frontend, яку baseline не виправляє; усі п’ять форматів отримують ті самі патчі. '
        'Окремі integration tests звіряють межі з production WindowBuffer для 16/44,1/48 kHz.','',
        'Ранжування використовує всі 522 виходи зі стабільним index tie-break, без поширення міток на предків/нащадків. '
        'Додатковий вихід збережено, але не використано як ціль оцінки якості. Top-k — exact positive-label hit rate. '
        'Unknown ніколи не стає Negative. Фіксований загальний поріг 0,3 взято з чинної Extended LiveThresholdPolicy; '
        'пороги не добиралися. AP/mAP та Top-k не залежать від цього порогу.','',
        '## Достовірність анотацій','',
        'Source: лише source-supported Positive після автоматичного аудиту та protocol-scoped Negative. '
        'Людські рішення перекривають цей шар виключно в review_scope. Human: лише явно перевірені пари; '
        'усі успадковані стани поза scope масковано. Provenance locks, канонічну карту, manifests, policy, queue '
        'і overlay перевірено до інференсу. Початкові анотації не змінено.','',
        'Ручний зріз: 76 завершених записів, 118 пар; 110 підтверджень, 8 змін, confirmation rate 93,22%. '
        'Після рішень: 94 Positive, 19 Negative, 5 Unknown. Confirmation rate характеризує цей цільовий зріз анотацій, '
        'а не якість моделі. Різні source/human когорти не дозволяють приписати різницю hit rate лише якості міток.','',
        f"Це статистика всього батьківського overlay. Фактично оцінено записів зі статусом reviewed: {len(reviewed_selected)}; перевірених пар: {selected_pairs}. Із них "
        f"{sum(len(r['human_positive']) for r in reviewed_selected)} Positive, {sum(len(r['human_negative']) for r in reviewed_selected)} Negative, "
        f"{selected_pairs-sum(len(r['human_positive'])+len(r['human_negative']) for r in reviewed_selected)} Unknown. Усі метрики нижче обчислено лише на фактичному піднаборі.",'',
        'Precision, Micro F1, Macro F1, AP та mAP обчислено лише для класів з обома станами Positive і Negative '
        'в конкретному split/subset/stratum. Micro pooling охоплює лише ці класи. Recall на всіх відомих Positive '
        'подано окремо; для positive-only класів precision/F1/AP — N/A. Маска невідомих і точні списки '
        'придатних класів доступні в manifests, per-class і summary. AP усереднюється макро по придатних класах; '
        'глобальний pooled AP не підміняє mAP.','']
    for split in SPLITS:
        lines += [f'## {split}: пріоритетні категорії, без FMA','']
        for subset,label in [('source','Джерельні мітки + scoped human overlay'),('human','Явно перевірені людські пари')]:
            rr=rows(split,subset)
            lines += [f'### {label}','',table(['Модель','Top-1','Top-3','Top-5','Precision¹','Recall¹','Micro F1¹','Macro F1¹','mAP¹','Recall усіх P'],
                [[title,*[number(r['ranking'][f'top{k}']['value'],True) for k in (1,3,5)],
                  number(r['micro']['precision'],True),number(r['micro']['recall'],True),number(r['micro']['f1'],True),
                  number(r['macro_f1'],True),number(r['mAP'],True),number(r['positive_only_recall'],True)] for title,r in zip(TITLES,rr)]),'',
                table(['Записів із відомими мітками','Незалежних груп','P','N','Unknown²','Класів','Класів із P і N','Top-k записів'],
                    [[rr[0]['records'],rr[0]['groups'],rr[0]['positive'],rr[0]['negative'],rr[0]['unknown'],len(rr[0]['classes']),
                      len(rr[0]['binary_eligible_classes']),rr[0]['ranking']['top1']['records']]]),'',
                '¹ Лише категорії з P і N; їхній support може бути значно меншим за повний рядок support. '
                f"Binary support: {rr[0]['binary_records']} записів, {rr[0]['binary_positive']} P, {rr[0]['binary_negative']} N. "
                '² Unknown включає всі виключені/неперевірені пари в 522-вихідній матриці цього split/stratum.','']
        lines += ['### 95% cluster-bootstrap інтервали Top-1','',table(['Модель','Source','Human'],[
            [title,*['N/A' if r['ranking']['top1']['ci95'] is None else ' — '.join(number(v,True) for v in r['ranking']['top1']['ci95'])
                    for r in (rows(split,'source')[m],rows(split,'human')[m])]] for m,title in enumerate(TITLES)]),'']
    lines += ['## FMA — окрема низькопріоритетна страта','',table(['Split','Модель','Записів з P','Top-1','Top-3','Top-5','mAP'],[
        [s,title,r['ranking']['top1']['records'],*[number(r['ranking'][f'top{k}']['value'],True) for k in (1,3,5)],number(r['mAP'],True)]
        for s in SPLITS for title,r in zip(TITLES,rows(s,'source','FMA'))]),'',
        'FMA не входить до пріоритетних headline-метрик. Наявні музичні записи збережено; жодних нових даних не завантажено.','',
        '## Числові формати проти Extended FP32','',table(['Split','Формат','MAE','RMSE','Max |Δ|','Top-1 agreement','Top-5 overlap','Mean |Δrank|','Clip MAE'],[
            [d['split'],TITLES[MODELS.index(d['model'])],number(d['mae']),number(d['rmse']),number(d['max_absolute']),
             number(d['top1_agreement'],True),number(d['top5_overlap'],True),number(d['mean_absolute_rank_shift']),number(d['clip_mae'])] for d in deviations]),'',
        'Основна числова статистика зважена за вікнами й охоплює всі 522 виходи, включно з FMA. '
        'Score тут — вихід production adapter для вікна після mean внутрішніх патчів. '
        'MAE = mean |score − FP32|; RMSE = sqrt(mean Δ²); Max — максимум по всіх window×class. '
        'Top-1 agreement — тотожність argmax; Top-5 overlap = |перетин списків|/5. '
        'Mean |Δrank| — середній абсолютний зсув рангу серед усіх 522 виходів. '
        'Clip MAE надає альтернативне зважування за записами. Низький MAE не доводить правильну класифікацію. '
        'Ранги дуже малих і нульових оцінок можуть бути нестабільними через квантування та ties. '
        'QAT-trained INT8 має змінені ваги: усі його відмінності не можна приписувати лише квантуванню.','',
        '## Парні порівняння та статистика','',
        'Bootstrap: 2000 повторів, seed 20261213; незалежна одиниця — зв’язна компонента всіх related_group, '
        'parent_recording_id і group_keys. Усі записи компоненти потрапляють у повтор разом; перекривні вікна '
        'не вважаються незалежними. Парні формати використовують ті самі записи та bootstrap-ваги. '
        'За менш ніж 10 групами CI позначено N/A. CI обчислено для Top-1/3/5, Micro F1 та Positive-interval hit. '
        'Для покласового AP і mAP bootstrap CI не розраховували; точкові оцінки не є доказом переваги. '
        'Без поправки на множинність і за малого human support статистичну перевагу не заявляємо.','',
        table(['Split','Subset','Формат','Δ Top-1 vs FP32','95% CI'],[
            [p['split'],p['subset'],TITLES[MODELS.index(p['model'])],delta(p['delta']),
             'N/A' if p['ci95'] is None else ' — '.join(delta(v) for v in p['ci95'])] for p in paired if p['stratum']=='non_FMA']),'',
        '## Часові події','',
        'Часові мітки залишаються джерельними. Людське підтвердження clip-level Positive не означає перевірку меж події. '
        '23 Positive-інтервали у двох TUT-SED2017 записах із clip Unknown виключено. '
        'Оцінено наявність хоча б одного перекривного вікна з оцінкою класу ≥0,3 на придатний Positive-інтервал. '
        'Це Positive-interval hit/localization, а не event-based F1: onset/offset matching, precision та AP — N/A, '
        'оскільки цей протокол не встановлює повноту часових негативів. Перекривне вікно може містити інший звук; '
        'довгі події мають більше шансів на hit. Покриття вікнами й деталі інтервалів збережено в event-level.json.','',
        table(['Split','Subset','Модель','Подій','Записів','Груп','Positive-interval hit'],[
            [r['split'],r['subset'],TITLES[MODELS.index(r['model'])],r['events'],r['records'],r['groups'],number(r['positive_interval_hit_rate'],True)] for r in events]),'',
        '## Support і межі достовірності покласових оцінок','',
        'Нижче — категорії non-FMA Source із ≥10 Positive та ≥10 незалежними групами в обох splits. '
        'Це описовий критерій підтримки, не сертифікація достовірності всіх міток. '
        'Якщо немає придатних Negative, підтримка дозволяє лише positive hit/recall, а не precision/AP.','']
    supported=[]
    for c in per_class:
        if c['model']!=MODELS[0] or c['subset']!='source' or c['stratum']!='non_FMA' or c['split']!='validation':
            continue
        other=next((r for r in per_class if r['model']==MODELS[0] and r['subset']=='source' and r['stratum']=='non_FMA' and r['split']=='development' and r['index']==c['index']),None)
        if other and min(c['positive'],other['positive'],c['positive_groups'],other['positive_groups'])>=10:
            supported.append([c['name'],other['positive'],c['positive'],c['negative'],c['groups'],number(c['recall'],True),'Так' if c['eligible_precision_f1_ap'] else 'N/A'])
    lines += [table(['Категорія','Dev P','Val P','Val N','Val груп','FP32 Val recall','Val precision/AP придатні'],supported) if supported else 'Жодна категорія не досягла цього описового критерію.','',
        'Усі категорії, MID, support, протоколи й N/A доступні в per-class-metrics.csv/json та dataset-annotation-manifest.json. '
        'Не можна переносити ці висновки на всі 522 виходи.','',
        '## Проблеми загальної класифікації та контрприклади','',
        'Наведені помилки мають явні людські Positive/Negative. Пропуск Positive за фіксованим порогом '
        'є false negative цієї пари; перевищення порогу на явному Negative — scoped false positive. '
        'Окремий файл counterexamples.json зберігає Top-k пропуски; його Unknown predictions не названо false positives.','',
        'Найчастіші FP32 пропуски за Source + overlay (джерельні мітки поза human scope не є перевіреними людиною):','',
        table(['Split','Категорія','P','N','P-груп','FN при 0,3','Scoped FP при 0,3'],[
            [c['split'],c['name'],c['positive'],c['negative'],c['positive_groups'],c['fn'],c['fp']]
            for split in SPLITS for c in sorted([c for c in per_class if c['split']==split and c['model']==MODELS[0] and c['stratum']=='non_FMA' and c['subset']=='source'],key=lambda c:-c['fn'])[:10]]),'',
        table(['Split','Формат','Помилки, вже наявні у FP32','Додаткові підтверджені розбіжності','Усього помилкових пар'],[
            [split,title,sum(e['fp32_existing'] and e['wrong'][m] for e in fixed_errors if e['split']==split),
             sum(not e['fp32_existing'] and e['wrong'][m] for e in fixed_errors if e['split']==split),
             sum(e['wrong'][m] for e in fixed_errors if e['split']==split)] for split in SPLITS for m,title in enumerate(TITLES)]),'',
        table(['Запис / split','Клас','Стан','Scores FP32 / FP16 / PTQ / INT16×8 / QAT','Помилка FP32'],[
            [e['record_id']+' / '+e['split'],e['name'],'Positive' if e['truth']==1 else 'Negative',
             ' / '.join(f'{v:.3f}' for v in e['scores']),'Так' if e['fp32_existing'] else 'Ні']
            for split in SPLITS for e in [e for e in representative if e['split']==split][:8]]),'',
        'Контрприклади ідентифіковано manifest record_id та SHA-256 аудіо; копії аудіо в Git не додано. '
        'Людські 8 змін і 5 Unknown свідчать про неповноту/неоднозначність міток, а не автоматично про помилку моделі. '
        'Для решти Unknown-категорій доказів помилки немає. Акустичні причини без нового прослуховування не встановлено.','',
        '## Фактичний desktop benchmark','',table(['Модель','Розмір MiB','Вікон','Pre median/P95 ms','Infer median/P95 ms','E2E median/P95 ms'],[
            [title,f"{next(r['bytes'] for r in manifest if r['model_id']==m)/1048576:.3f}",b['windows'],
             *[' / '.join(f"{b[k][stat]:.3f}" for stat in ('median_ms','p95_ms')) for k in ('preprocessing','inference','end_to_end')]]
             for m,title,b in zip(MODELS,TITLES,bench)]),'',
        'Послідовний окремий вимір після offline-інференсу та regression suite; CPU Intel Core i7-10850H, '
        '2 TFLite threads, 1 BLAS thread, builtin CPU без default delegates; три warmup виклики. '
        'Однакові початкові/середні вікна до восьми записів кожного джерела; порядок моделей ротовано. '
        'Preprocessing виконується для кожної моделі, E2E є фактичним сумарним wall clock. '
        'Decode, завантаження моделі, UI, черги та playback не входять у latency. '
        'Паралельні offline timings у desktop-latency.json — лише діагностичні; вони не є основним benchmark. '
        'Не контролювали power plan, turbo та сторонні процеси ОС. Це не продуктивність ESP32-S3 N16R8; '
        'її апаратна придатність залишається непідтвердженою.','',
        '## Обмеження','',
        '- Незалежність від pretraining не гарантована: немає повного training inventory AudioSet; '
        'можливий непрямий перетин джерел. Джерельна незалежність груп не доводить незалежність від навчання. '
        'AMI speaker-disjoint компоненти можуть використовувати ті самі кімнати й обладнання; повна статистична незалежність не доведена.\n'
        '- Неповна multi-label розмітка, неоднакові джерельні протоколи й вузький scope Negative обмежують precision/F1/AP.\n'
        '- Human subset цільовий і малий; відсутня незалежна міжекспертна перевірка.\n'
        '- Clip mean знижує оцінки коротких подій у довгих записах; висновки залежать від зафіксованої агрегації.\n'
        '- Обробку зупинено за вказівкою користувача; пропущені записи нерівномірні за джерелами й тривалістю. '
        'Неповне покриття та відбір за завершенням обчислень можуть зміщувати оцінки. '
        'Bootstrap CI умовні на зафіксований піднабір і не виправляють це зміщення.\n'
        '- Часові межі не підтверджені людиною; positive interval hit не замінює повний SED benchmark.\n'
        '- QAT є окремим кандидатом зі зміненими вагами. FP32 — числовий еталон, а не еталон істинності.\n'
        '- Raw результати локальні; незалежний backup не підтверджено. Відтворення потребує точних виключених моделей та аудіо.','',
        '## Артефакти та перевірки','',
        'Скрипти: evaluate.py, summarize.py, benchmark.py, document.py, verify.py. '
        'SHA256.json фіксує компактні артефакти; excluded-artifacts.json — шляхи, розміри й SHA-256 raw, '
        'призначення та відновлення. environment.json і requirements-lock.txt фіксують середовище. '
        'protected-before.json та verification.json підтверджують незмінність перевірених попередніх досліджень, '
        'production-коду та моделей. Holdout і combined corpus manifests не читалися навіть для повторного хешування.','',
        'Regression suite: tests + annotation audit + human review analysis. Нові unit/integration тести — test_evaluation.py; '
        'результати у tests-regression.xml та tests-research.xml. Під час роботи моделі, preprocessing, '
        'threshold profiles, розмітка та production UI не змінено; навчання/квантування не виконувалося.','',
        '## Графіки','']
    for name,caption in [('quality-comparison','Порівняння Top-k'),('per-class-recall','Покласова якість і support'),
                         ('numerical-error-distribution','Числові відхилення'),('annotation-subsets','Source та human cohorts'),
                         ('quality-size-latency','Якість, розмір і latency'),('support','Обсяг придатної розмітки')]:
        lines += [f'![{caption}](plots/{name}.png)','']
    validation=rows('validation')
    lines[3:3]=['','FP32 на Validation non-FMA: Top-1 '+number(validation[0]['ranking']['top1']['value'],True)+
        ', Top-5 '+number(validation[0]['ranking']['top5']['value'],True)+'. '+
        'Зміни Top-1 відносно FP32: '+', '.join(title+' '+delta(r['ranking']['top1']['value']-validation[0]['ranking']['top1']['value'])
            for title,r in zip(TITLES[1:],validation[1:]))+' Це описові парні різниці, а не заява про статистичну перевагу.','']
    (HERE/'REPORT.uk.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    (HERE/'README.uk.md').write_text('''# Extended Independent Baseline — 2026-12-13

Результати: [REPORT.uk.md](REPORT.uk.md). Лише Development/Validation, усі п’ять наявних Extended-моделей, 522 виходи. За вказівкою користувача обсяг обмежено вже завершеними записами: 743 (548 Development, 195 Validation), із 820 запланованих. Це не випадкова вибірка. Точні записи — evaluated-records.json; scope-amendment.json фіксує зміну обсягу. Подальший корпусний інференс зупинено; run відтворює лише зафіксований піднабір.

Відтворення з кореня репозиторію у Python 3.11.9 із requirements-lock.txt:

```powershell
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/evaluate.py run
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/summarize.py
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/benchmark.py
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/document.py
.venv/Scripts/python.exe -X utf8 -m pytest tests research/annotation_quality_audit_20261213/test_audit.py research/human_annotation_review_20261213/test_analysis.py --junitxml=research/extended_independent_baseline_20261213/tests-regression.xml
.venv/Scripts/python.exe -X utf8 -m pytest research/extended_independent_baseline_20261213/test_evaluation.py --junitxml=research/extended_independent_baseline_20261213/tests-research.xml
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/normalize_text.py
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/verify.py --seal
```

Спочатку збережіть sealed результати в окреме місце. Скрипти підсумків записують похідні файли лише цього дослідження; не запускайте prepare повторно над sealed baseline. Для нового експерименту використовуйте новий каталог. Для відтворення raw потрібні точні локальні моделі й дозволене аудіо за manifests; SHA-256 перевіряються до обробки. `run` пропускає наявні per-record raw із тотожним record_id; перед resume перевірте їх за excluded-artifacts.json. Не змішуйте raw різних запусків.

JSON null і порожні поля CSV означають N/A. Маска 0 означає Unknown або виключену пару. Локальний .gitattributes зберігає точні байти артефактів для SHA-256 після checkout.

Команда --seal призначена лише для окремого повторного прогону після збереження початкових результатів. Для read-only аудиту початкового baseline запускайте verify.py без --seal; latency і hashes raw із timings при повторному вимірюванні природно зміняться.

Фінальний offline інференс виконано шістьма незалежними процесами `run --worker 0 --workers 6` (також workers 1–5) із неперетинними record indices; послідовний запуск дає ті самі входи й результати. TFLite: 2 threads; BLAS: 1 thread (execution-profile.json). Початковий незавершений прогін із BLAS 12 збережено в diagnostics/initial-raw та повністю виключено з baseline; фінальний прогін виконано заново на всіх записах. Синтетичний integration test перевіряє числову еквівалентність frontend між BLAS 12/1 до 1e-6; сам алгоритм preprocessing незмінний. Паралельні timings лише діагностичні. Основний desktop benchmark виконується окремо, послідовно, після завершення всіх workers і тестів.

Raw `raw/*.npz` виключено з Git: window scores усіх 522 категорій, mel hashes, starts і timings; clip-scores містить агреговані scores і маски. Для кожного файла в excluded-artifacts.json зафіксовано шлях, SHA-256, розмір, призначення та умови відновлення. Backup — лише локальний, незалежний не підтверджено. Моделі та аудіо залишаються за попередніми шляхами й ліцензіями; права на них не змінюються. Нових даних не завантажено.

`protocol.json` і `input-locks.json` — зафіксовані до inference. Human overlay застосовано лише у review_scope; Unknown не є Negative. FMA окремо. Final Holdout не відкривається. Наявні manifests попередніх досліджень, що об’єднують усі splits, навмисно не читаються.
''',encoding='utf-8',newline='\n')
    environment=read(HERE/'environment.json')
    import soundfile as sf
    environment['libsndfile_version']=sf.__libsndfile_version__
    environment['inference_execution_profile']=read(HERE/'execution-profile.json')
    frozen=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    environment['final_dependencies']=frozen.splitlines()
    write('environment.json',environment)
    (HERE/'requirements-lock.txt').write_text(frozen,encoding='utf-8',newline='\n')


if __name__=='__main__':
    document()
