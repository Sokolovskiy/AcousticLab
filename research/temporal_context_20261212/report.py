"""Render measured results and explicit limitations in Ukrainian."""
import csv
import numpy as np
from study import HERE, ROOT, read, write, sha


def load(path):
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(v).replace('|','\\|').replace('\n',' ') for v in row)+' |' for row in rows])


def pct(value):return f'{float(value)*100:.2f}'


def number(value):return '—' if value in (None,'','None') else f'{float(value):.3f}'


def main():
    out=HERE/'run-01';plan=read(out/'plan.json')
    summary=load(out/'summary.csv');event_summary=load(out/'event-summary.csv');events=load(out/'events.csv')
    per=load(out/'per-class.csv');counter=load(out/'counterexamples.csv')
    benchmark=read(out/'benchmark.json');account=read(out/'run-accounting.json');padding=read(out/'padding-results.json')
    impulses=load(out/'impulse-summary.csv')
    delta=read(out/'paired-deltas.json');names=list(plan['models'])
    def score(config,name,scope='clip_FSD'):
        return next(r for r in summary if r['config']==config and r['model']==name and r['scope']==scope)
    def event(config,name,kind='all'):
        return next(r for r in event_summary if r['config']==config and r['model']==name and r['kind']==kind)
    def bench(config,name,key='end_to_end_ms'):
        return np.median([r[key] for r in benchmark['rows'] if r['model']==name and r['config']==config])
    def interval(values):return '['+'; '.join(f'{v*100:+.2f}' for v in values)+']'
    benchmark_summary=[]
    for config in plan['configs']:
        for name in names:
            measured=[r for r in benchmark['rows'] if r['model']==name and r['config']==config['name']]
            ready_config='baseline' if config['name'] in ('reflect_short','repeat_short') else config['name']
            benchmark_summary.append(dict(config=config['name'],model=name,windows=len(measured),input_seconds=measured[0]['input_seconds'],
                preprocessing_median_ms=float(bench(config['name'],name,'preprocessing_ms')),
                inference_median_ms=float(bench(config['name'],name,'inference_ms')),
                direct_e2e_median_ms=float(bench(config['name'],name)),direct_e2e_p95_ms=float(np.percentile([r['end_to_end_ms'] for r in measured],95)),
                scheduled_first_full_prediction_seconds=config['window']+float(bench(ready_config,name))/1000))
    with (out/'benchmark-summary.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(benchmark_summary[0]));writer.writeheader();writer.writerows(benchmark_summary)
    from analyze import plt
    components=load(out/'latency-components.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    configurations=('hop_1.0','baseline','hop_0.25')
    geometry=[next(r for r in components if r['config']==c and r['model']==names[0]) for c in configurations]
    frequencies=[float(r['windows_per_audio_second']) for r in geometry]
    axes[0].plot(frequencies,[float(r['calls_per_audio_second']) for r in geometry],marker='o')
    axes[0].set(xlabel='Predictions per audio second',ylabel='Standalone replay calls per audio second')
    for name in names:
        demand=[float(r['calls_per_audio_second'])*bench(c,name,'inference_ms') for c,r in zip(configurations,geometry)]
        axes[1].plot(frequencies,demand,marker='o',label=name)
    axes[1].set(xlabel='Predictions per audio second',ylabel='Replay compute demand (ms per audio second)')
    axes[1].legend(fontsize=7)
    for ax in axes:ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'figures/load-direct.png',dpi=150);plt.close(fig)
    base=score('baseline','Original_FP32');long=score('context_2.895','Original_FP32')
    be=event('baseline','Original_FP32');le=event('context_2.895','Original_FP32')
    fp_delta=next(r for r in delta if r['config']=='context_2.895' and r['model']=='Original_FP32')
    fp_max_delta=next(r for r in delta if r['config']=='max_2.895' and r['model']=='Original_FP32')
    findings=[]
    for name in names:
        difference=next(r for r in delta if r['config']=='context_2.895' and r['model']==name)
        interval_top=difference['top1_ci']
        verdict='номінально підтверджене зростання Top-1' if interval_top[0]>0 else 'номінально підтверджене падіння Top-1' if interval_top[1]<0 else 'статистично стійкої зміни Top-1 не встановлено'
        findings.append(f"- **{name}:** 2,895 с проти baseline — {verdict}; Δ Top-1 {difference['top1_delta']*100:+.2f} в.п., 95% CI {interval(interval_top)}. Short event recall: {pct(event('baseline',name,'short')['recall'])}% → {pct(event('context_2.895',name,'short')['recall'])}%; long: {pct(event('baseline',name,'long')['recall'])}% → {pct(event('context_2.895',name,'long')['recall'])}%.")
    lines=['# Часовий контекст і аудіовікна базового YAMNet',
        '\nДата: 12 грудня 2026 року. Ізольоване desktop-дослідження, без змін робочого застосунку.',
        f"\nНа повторно використаній вибірці FP32: збільшення зовнішнього вікна з 0,975 до 2,895 с змінило покліповий Top-1 з **{pct(base['top1'])}% до {pct(long['top1'])}%**, mAP з **{pct(base['mAP'])}% до {pct(long['mAP'])}%**. Причинне виявлення анотованих подій змінилося з **{pct(be['recall'])}% до {pct(le['recall'])}%**. Це результати заданих конфігурацій, а не підбір рекомендованих параметрів.",
        f"\nДля жодного формату подовження mean-контексту до 2,895 с не встановило покращення clip Top-1: відповідні CI включають 0. Для FP32 Δ Top-1 = {fp_delta['top1_delta']*100:+.2f} в.п., 95% CI {interval(fp_delta['top1_ci'])}. Водночас зниження загального event recall має номінальний парний CI {interval(fp_delta['event_recall_ci'])} в.п.; в інших форматів цей CI також повністю нижче 0. Це підтримка регресії в межах повторно використаних Strong-джерел, без незалежного підтвердження та поправки на множинність.",
        f"\nНа тому самому довгому наборі патчів FP32 clip F1 становить {pct(long['f1'])}% для mean і {pct(score('max_2.895','Original_FP32')['f1'])}% для max. Baseline F1 = {pct(base['f1'])}%; CI різниці max−baseline {interval(fp_max_delta['f1_ci'])} в.п. Raw clip Top-1 max при цьому дорівнює baseline. Це конкретний ефект оператора агрегації, не збільшення receptive field; CI max−mean окремо не розраховувався. Для FP32 hop 0,25 с підвищує short event recall з {pct(event('baseline','Original_FP32','short')['recall'])}% до {pct(event('hop_0.25','Original_FP32','short')['recall'])}%, але не покращує clip Top-1 і збільшує число викликів приблизно вдвічі.",
        '\n## Методологія та незалежність',
        '\n65 FSD50K eval записів: по п’ять із 13 заздалегідь заданих груп, детермінований SHA-256-порядок ID з попереднього independent_extended піднабору, без перегляду score. 40 AudioSet Strong test записів: до трьох джерел на цільову категорію, далі детерміноване доповнення. Групи FSD — стратифікація джерел, а не штучна заміна багатоміткових оригінальних міток. Сумарна тривалість '+number(account['total_audio_seconds'])+' с.',
        '\n**Усі джерела вже оцінювалися раніше. Це не сліпий незалежний тест.** Невідомі перетини із pretraining AudioSet, дублями та іншими уривками тих самих сесій. Жодні фінальні параметри на цій вибірці не обиралися. Частотні або покласові висновки не поширюються на всі 521 категорію.',
        '\nВраховано independent_extended_20261212 (часткова розмітка, source bootstrap, різні формати), classification_error_audit (raw ranking відрізняється від UI і порогів), quantization_formats_20261212 (FP16 storage і повільний host INT16×8), stale-inference-20261212 (lifecycle захист уже виправлено). Цей дослід не запускає UI/черги та не перевіряє races повторно.',
        '\nМітки записів FSD застосовано **лише до цілих записів**. Top-k — хоча б одна достовірна позитивна мітка серед усіх 521 виходів; це hit rate, не exact-match accuracy. P/R/F1/AP FSD обмежено 188-класним перетином документованого словника FSD з YAMNet; неперевірені виходи не є негативами. mAP — середнє AP лише класів із позитивними прикладами; AP об’єднує ties. P/R/F1 у зведеннях — micro. Нульовий знаменник дає 0.',
        '\nStrong використано окремо: інтервали подій не замінено мітками запису. Для P/R/F1/AP оцінюються лише класи, які мають хоча б одну пряму анотацію в даному джерелі; час поза їхніми інтервалами умовно негативний. Це **умовна** часова діагностика, не вичерпна перевірка false positives усіх 521 класів. Можлива неповнота самих анотацій. Предки класів не додаються.',
        '\nЧасова сітка — середини інтервалів по 100 мс. Прогноз доступний після кінця повного вікна плюс виміряна медіана окремого послідовного desktop E2E benchmark. До першого прогнозу вихід відсутній; надалі останній прогноз утримується до наступного. Для короткого запису padding-прогноз доступний після EOF. Неповний хвіст довгого запису відкинуто, end flush немає. Це offline replay із **модельованим розкладом доступності**, не фізичний streaming latency test. Сирі score фактично виміряні; benchmark latency фактично виміряна; розклад є розрахунковим поєднанням цих вимірювань.',
        '\nПодія виявлена, якщо причинно доступний score її точного класу ≥0,3 хоча б протягом частини анотованого інтервалу. Подія, що закінчилася до першого прогнозу, пропущена. Onset delay — час першого такого перекриття від початку події; уже активний клас дає 0, тому ранні false alarms слід читати разом із precision. Offset delay — час до першого вимкнення після завершення виявленої події; відсутність вимкнення до EOF є right censoring, а не нульовою затримкою. Події, що закінчуються на EOF, не мають спостережуваного offset. Повторні інтервали класу позначено intermittent; short <1 с, medium 1–3 с, long ≥3 с. Ці групи перетинаються з intermittent.',
        '\nЄдиний дослідницький поріг 0,3 узято з попереднього порівняння, без калібрування. Чинні threshold profiles, включно з PTQ 0,085, не змінювалися і не імітуються цими метриками. Score — незалежні sigmoid outputs, не взаємовиключні ймовірності.',
        '\n## Зафіксовані конфігурації',
        '\n[Основний plan](run-01/plan.json) і [protocol-lock](run-01/protocol-lock.json) створено до першого inference. [Доповнення виконання](run-01/execution-amendment.json) змінює лише розподіл джерел між процесами та зберігає завершені raw-файли. [Уточнення readiness](run-01/readiness-amendment.json) до quality analysis визначає послідовний benchmark як джерело compute delay, щоб конкуренція процесів не визначала пропуск коротких подій. Початкові протокол і code-lock не перезаписувалися.',
        '\nВхід кожного виклику мережі незмінний: **[1,96,64]**, 521 вихід. Mono/resample до 16 kHz, незмінна функція src.models.yamnet.patches, внутрішній patch hop **48 mel frames = 0,48 с**. Зовнішнє вікно 0,975 с, mel-патч 96×64 та зовнішній hop 0,5 с — різні величини. Початковий FP32 checkpoint завантажено без зміни ваг; усім форматам подано однаковий float mel, integer I/O має штатну квантизацію.',
        '\nУ quality-досліді весь запис один раз offline resample-иться до 16 kHz перед нарізанням; далі незмінний frontend отримує 16 kHz. Межові FIR-ефекти можуть відрізнятися від production resampling кожного вікна і залежать від сусідніх семплів повного запису. Отже, baseline тут фіксує W/H і спільний frontend, але не є побітовим replay повного production capture pipeline. Causal readiness стосується розкладу виходів, а не доказу строго потокового resampler. В окремому latency benchmark resampling виконується всередині кожного вимірюваного вікна.',
        '\n'+table(['Конфігурація','Вікно, с','Зовнішній hop, с','Overlap, с','Патчів / повне вікно','Агрегація','Padding'],
            [[c['name'],c['window'],c['hop'],f"{max(0,c['window']-c['hop']):.3f}",max(1,int(np.ceil(max(0,round(c['window']*16000)-15600)/7680))+1),c['aggregation'],c['padding']] for c in plan['configs']]),
        '\nOverlap визначається W−H і не є незалежним третім параметром. Порівняння контексту при сталому H та H при сталому W показує обидві залежності; окремий причинний ефект overlap за фіксованих W і H математично не визначений. При W=0,495/H=0,5 є gap 0,005 с, при W=0,975/H=1 — gap 0,025 с. Вікно 0,495 с добивається нулями до одного патча.',
        '\nКожен mel-патч викликає мережу окремо, включно з FP32; mean/max/last застосовано після мережі. Last також рахує всі патчі, тому його виміряне навантаження не дорівнює потенційній оптимізації «рахувати лише останній». Довге вікно не розширює receptive field нейромережі; воно дає кілька локальних прогнозів та їх агрегацію. Класифікація цілого запису — рівновагове середнє прогнозів зовнішніх вікон. Через перекриття патчі в цьому середньому можуть мати різну кратність.',
        '\n## Якість цілих записів: baseline усіх форматів',
        '\n'+table(['Модель','Top-1,%','Top-3,%','Top-5,%','P,%','R,%','F1,%','mAP,%'],[[n]+[pct(score('baseline',n)[k]) for k in ('top1','top3','top5','precision','recall','f1','mAP')] for n in names]),
        '\n## Усі конфігурації та формати',
        '\nПовні Top-1/3/5, P/R/F1/mAP для кожної конфігурації та обох типів оцінки — [summary.csv](run-01/summary.csv). Покласові support, known, AP, P/R/F1 — [per-class.csv](run-01/per-class.csv). Тут FSD clip Top-1 / F1 / mAP, %:',
        '\n'+table(['Конфігурація']+names,[[c['name']]+[' / '.join(pct(score(c['name'],n)[k]) for k in ('top1','f1','mAP')) for n in names] for c in plan['configs']]),
        '\n![Якість залежно від тривалості контексту](run-01/figures/context.png)',
        '\n## Часові події: baseline',
        '\n'+table(['Модель','Top-1,%','Top-3,%','Top-5,%','P,%','R,%','F1,%','mAP,%','Виявлено подій,%'],[[n]+[pct(score('baseline',n,'temporal_conditional_Strong')[k]) for k in ('top1','top3','top5','precision','recall','f1','mAP')]+[pct(event('baseline',n)['recall'])] for n in names]),
        '\nЧасовий Top-k має знаменник лише кадрів із позитивною анотацією та ранжується серед усіх 521 класів; відсутній прогноз не дає hit. P/R/F1/AP використовують також умовно негативні кадри.',
        '\nДля всіх конфігурацій: event recall short / long, %:',
        '\n'+table(['Конфігурація']+names,[[c['name']]+[' / '.join(pct(event(c['name'],n,k)['recall']) for k in ('short','long')) for n in names] for c in plan['configs']]),
        '\nFP32: кількість пропусків, onset/offset серед виявлених та спостережуваних подій:',
        '\n'+table(['Конфігурація','Група','N','Пропущено','Onset median, с','Offset median, с','Offset observed','Offset censored'],[[c['name'],k]+[event(c['name'],'Original_FP32',k)[j] if j not in ('onset_median_seconds','offset_median_seconds') else number(event(c['name'],'Original_FP32',k)[j]) for j in ('n','missed','onset_median_seconds','offset_median_seconds','offset_observed','offset_censored')] for c in plan['configs'][:5] for k in ('short','long','intermittent')]),
        '\nOnset/offset серед detected-only мають selection bias: пропущені події не можна інтерпретувати як нульову затримку. Повні рядки для всіх форматів — [event-summary.csv](run-01/event-summary.csv), кожна подія — [events.csv](run-01/events.csv).',
        '\n![Короткі й тривалі події](run-01/figures/events.png)',
        '\nКороткі події за тривалістю не обов’язково фізично імпульсні. Окремий [impulse-plan](run-01/impulse-plan.json), зафіксований до quality analysis, визначає operational subgroup: <1 с і пряма мітка Cough/Sneeze/Finger snapping/Clapping/Slam/Knock/Tap/Burst, pop/Shatter/Thump, thud/Tick/Thunk/Clang. Це семантична діагностика за анотаціями, без ручного waveform adjudication; можливе обрізання інтервалів. Підгрупа може перетинатися з intermittent. Повні результати — [impulse-summary.csv](run-01/impulse-summary.csv).',
        '\n'+table(['Конфігурація','Модель','Імпульсних подій','Джерел','Пропущено','Recall,%'],[[r['config'],r['model'],r['n'],r['sources'],r['missed'],pct(r['recall']) if r['recall'] else '—'] for r in impulses if r['config'] in ('baseline','context_2.895','hop_0.25')]),
        '\n## Статистична оцінка',
        '\n2000 парних bootstrap-повторів, seed 20261212, resampling цілих джерел, а не залежних вікон. Номінальні 95% CI без поправки на множинні порівняння; це exploratory оцінка на повторно використаних даних. Для event recall resampling охоплює усі події вибраного джерела. Класи з малою підтримкою мають нестійкі результати. CI для mAP тут не розраховано; різниця mAP сама по собі не доводить статистичної переваги.',
        '\nРізниці проти baseline тієї самої моделі, в.п.:',
        '\n'+table(['Конфігурація','Модель','Δ Top-1','95% CI Top-1','95% CI F1','95% CI event recall'],[[r['config'],r['model'],f"{r['top1_delta']*100:+.2f}",interval(r['top1_ci']),interval(r['f1_ci']),interval(r['event_recall_ci'])] for r in delta if r['config'] in ('context_2.895','hop_0.25','hop_1.0','max_2.895','last_2.895')]),
        '\nІнтервал, що перетинає 0, не встановлює покращення або еквівалентність. Інтервал без 0 підтримує лише відповідну номінальну парну різницю в межах цього корпусу. Формальна non-inferiority межа не задавалася. Порівняння форматів не ізолює лише розрядність: PTQ/INT16×8 мають різні calibration recipes, а QAT має окремо навчені ваги.',
        '\n## Фактичні inference calls та desktop latency',
        '\n'+f"Збережена завершена частина основного запуску: **{account['unique_windows']}** унікальних зовнішніх вікон, **{account['actual_calls_per_model']}** викликів кожної моделі, **{account['actual_calls_all_models']}** загалом. Це облік викликів із завершених raw-файлів. Частково обчислений запис при зупинці початкового процесу міг містити додаткові виклики без збереженого результату; їх точне число невідоме і в цей total не включене. Повторне використання ідентичних source/start/window/padding score для hop/агрегацій зменшує фактичне число лабораторних викликів. Таблиця нижче показує також фактично виконані для цієї геометрії calls / сумарну тривалість аудіо, тобто standalone replay demand; його не можна підсумовувати між конфігураціями як реальний загальний запуск.",
        '\n'+table(['Конфігурація','Прогнозів/с аудіо','Calls/с аудіо','Патчів/вікно'],[[c['name']]+[number(next(r for r in load(out/'latency-components.csv') if r['config']==c['name'] and r['model']==names[0])[k]) for k in ('windows_per_audio_second','calls_per_audio_second','patches_per_window')] for c in plan['configs']]),
        '\nСтаціонарна оцінка calls/с = patches/H відрізняється від таблиці через startup і відкидання хвоста. Усі патчі кожного унікального вікна реально виконані, це не рахунок теоретичних MAC. Для cached агрегацій окремих повторних invoke не було; відновлений standalone demand явно відділено від actual execution totals.',
        '\nHost: '+benchmark['platform']+'; '+benchmark['processor']+'; TensorFlow '+benchmark['tensorflow']+'. CPU збережено у hardware.json. TFLite builtin без default delegates, 2 потоки; Original FP32 — tf.function CPU. FP16 означає зберігання ваг, не доказ FP16-обчислень. Warm benchmark: 3 прогріви та 30 виміряних вікон на модель/конфігурацію, послідовно після quality shards і тестів. Source PCM ідентичний, resampling та mel включено; decoding, завантаження і allocation виключено. Median/p95 стосуються цього host, **не ESP32**.',
        '\nBaseline, фактичні медіани, мс; останній стовпець — розрахункове W + виміряна median E2E:',
        '\n'+table(['Модель','Preprocessing','Inference','E2E direct','E2E p95','Перший прогноз, с'],[[n,number(bench('baseline',n,'preprocessing_ms')),number(bench('baseline',n,'inference_ms')),number(bench('baseline',n)),number(np.percentile([r['end_to_end_ms'] for r in benchmark['rows'] if r['model']==n and r['config']=='baseline'],95)),number(.975+bench('baseline',n)/1000)] for n in names]),
        '\nФактична median direct E2E для кожної конфігурації, мс:',
        '\n'+table(['Конфігурація']+names,[[c['name']]+[number(bench(c['name'],n)) for n in names] for c in plan['configs']]),
        '\nReflect/repeat у benchmark отримують контрольний 0,25-секундний реальний уривок, тому їх latency не слід трактувати як повне 0,975-секундне вікно. У головному наборі всі записи довші baseline; там ці padding-політики не змінюють scores. Їх causal replay використовує baseline latency.',
        '\nСирі прямі вимірювання: [benchmark.json](run-01/benchmark.json); зведені preprocessing/inference/E2E median/p95 та розрахунковий час першого повного прогнозу **для кожної конфігурації і моделі** — [benchmark-summary.csv](run-01/benchmark-summary.csv). Перше повне вікно очікує W + median E2E; для запису коротше W прогноз можливий після EOF + compute. Порядок форматів не рандомізовано; тепловий стан CPU та системні фонові процеси не контролювалися, тому це не hard real-time гарантія. Основні per-window timings збережено окремо; через паралельні процеси, а спочатку також regression suite, вони відображають конкуренцію host. Сума виміряних компонентів там явно названа component_sum і **не видається за пряме E2E**. Median resampling цілого запису основного запуску: '+number(account['resampling_median_ms'])+' мс; це offline predecode path, не streaming frontend benchmark.',
        '\n![Навантаження залежно від частоти прогнозів](run-01/figures/load-direct.png)',
        '\nЛіворуч — облік calls/с для standalone replay; праворуч — розрахунковий compute demand, calls/с × фактично виміряна median inference latency послідовного benchmark. Тут усі hop-конфігурації мають один патч на вікно. Це не вимірювання CPU utilization чи енергоспоживання. [Додатковий component-time proxy](run-01/figures/load.png) збережено як діагностику конкурентного основного виконання. Зміна hop сама по собі не змінює патч або його receptive field; змінює число викликів, часову дискретність і overlap.',
        '\n## Padding коротких записів',
        '\nПриродно коротких записів у зафіксованому головному піднаборі: **0**. Це прогалина даних, тому reflect_short/repeat_short у головній clip-оцінці не є незалежним padding-тестом. Окремий [padding-plan](run-01/padding-plan.json) до його inference зафіксував перші 10 Strong-джерел, уривки від початку по 0,25/0,495/0,75 с і zero/reflect/repeat. Сюди не переносили мітку цілого запису: позитивна мітка допустима лише за анотацією, що покриває весь уривок. Негативні класи, P/R/F1/mAP на цих уривках не визначаються.',
        '\n'+table(['Модель','Padding','Уривків із достовірною позитивною міткою','Top-1,%','Top-3,%','Top-5,%','Top-1 agreement із zero,%','MAE із zero'],[[n,policy,len([r for r in padding['rows'] if r['model']==n and r['policy']==policy and r['hits']])]+[pct(np.mean([r['hits'][str(k)] for r in padding['rows'] if r['model']==n and r['policy']==policy and r['hits']])) for k in (1,3,5)]+[pct(np.mean([r['top1_agreement_zero'] for r in padding['rows'] if r['model']==n and r['policy']==policy])),number(np.mean([r['mae_vs_zero'] for r in padding['rows'] if r['model']==n and r['policy']==policy]))] for n in names for policy in ('zero','reflect','repeat')]),
        '\nЦе 30 похідних уривків із 10 джерел, а не 30 незалежних записів. Reflect/repeat штучно продовжують вміст; кращий позитивний Top-k тут не є рекомендацією production padding. Додатково реально виконано '+str(padding['actual_inference_calls'])+' inference calls; benchmark виконав '+str(sum(r['patches'] for r in benchmark['rows'])+sum(max(r['patches'] for r in benchmark['rows'] if r['model']==n and r['config']==c['name'])*3 for n in names for c in plan['configs']))+' викликів із прогрівами (крім ініціалізаційного trace FP32). Основний запуск мав по 10 warm-up calls на модель на кожну з чотирьох ініціалізацій процесу, разом 200 додаткових викликів; trace FP32 не входить у цей облік.',
        '\n## Покласові приклади й контрприклади',
        '\nFSD FP32 baseline → context_2.895; підтримка та AP, без заяви про покласову статистичну значущість:',
        '\n'+table(['Категорія','Позитивних записів','AP baseline,%','AP long,%'],[[label,next((r['support'] for r in per if r['scope']=='clip_FSD' and r['config']=='baseline' and r['model']=='Original_FP32' and r['label']==label),'0'),next((pct(r['AP']) for r in per if r['scope']=='clip_FSD' and r['config']=='baseline' and r['model']=='Original_FP32' and r['label']==label and r['AP']),'—'),next((pct(r['AP']) for r in per if r['scope']=='clip_FSD' and r['config']=='context_2.895' and r['model']=='Original_FP32' and r['label']==label and r['AP']),'—')] for label in plan['target_strong_coverage']]),
        '\nНаявність цільових прямих анотацій у всьому доступному Strong test shard до відбору: '+', '.join(f'{k}: {v}' for k,v in plan['target_strong_coverage'].items())+'. Для Computer keyboard і Vacuum cleaner немає часової перевірки; це не нульовий event recall.',
        '\nПриклади зміни покліпового raw Top-1 (детермінований порядок, не вибір найкращих випадків):',
        '\n'+table(['Модель','Конфігурація','Source ID','Очікувані','Baseline Top-1','Candidate Top-1','Hit до → після'],[[r['model'],r['config'],r['source'],r['expected'],r['baseline_label'],r['candidate_label'],r['baseline_hit']+' → '+r['candidate_hit']] for r in counter if r['config']=='context_2.895'][:10]),
        '\nПовний перелік змін: [counterexamples.csv](run-01/counterexamples.csv). Часові графіки нижче обрано за найкоротшими анотаціями до перегляду score, а не за ефектністю результату. Зелений інтервал — достовірна подія; лінії — held raw scores після availability delay; горизонталь — поріг 0,3.',
        '\n![Часовий приклад 1](run-01/figures/timeline-corrected-1.png)\n\n![Часовий приклад 2](run-01/figures/timeline-corrected-2.png)\n\n![Часовий приклад 3](run-01/figures/timeline-corrected-3.png)',
        '\nЧасові приклади за цільовими класами, перше джерело з відповідною анотацією, без відбору за score:\n\n![Speech](run-01/figures/timeline-speech.png)\n\n![Music](run-01/figures/timeline-music.png)\n\n![Rain](run-01/figures/timeline-rain.png)\n\nДодатково: [Cough](run-01/figures/timeline-cough.png), [Bird](run-01/figures/timeline-bird.png).',
        '\n## Межі висновків',
        '\n'+'\n'.join(findings),
        '\nДовший контекст у цьому експерименті — кілька прогнозів фіксованої мережі та агрегація, не новий receptive field. Mean може розбавляти коротку подію, max зберігати одиничний високий score та фон, last залежати від останнього патча. Відмінності mean/max/last на тому самому наборі патчів безпосередньо показують роль агрегації; між різними W також змінюються startup, хвіст і кратність перекритих патчів.',
        '\nКороткі події можуть завершитися до першого доступного прогнозу або між виходами; довший W збільшує мінімальне очікування W. Довгий контекст та утримання попереднього прогнозу можуть продовжувати активність після завершення події. Таблиці пропусків, onset/offset та censoring слід читати разом: умовна медіана серед detected-only не встановлює загальне поліпшення затримки.',
        '\nЧислові формати оцінено окремо; близькі покліпові середні не гарантують однакових коротких подій. Без парних CI між форматами та без незалежного holdout відмінності між ними залишаються описовими. Події коротші 100 мс можуть не мати жодної точки часової сітки P/R/F1/AP; окремий event recall перевіряє неперервне перекриття held-прогнозу і не має цього grid-обмеження. Рекомендації фінального Window/Hop для production або ESP32 з цих даних не встановлено.',
        '\n## Відтворюваність, артефакти та перевірки',
        '\nПочатковий HEAD: `'+plan['initial_head']+'`. Початковий Git status чистий. Код, плани, compact CSV/JSON, графіки, версії залежностей, manifests та SHA-256 збережено в цьому каталозі. Ваги, production frontend/configuration/UI, profiles, class maps і попередні дослідження не змінювалися; перевірка — [integrity.json](run-01/integrity.json). Детальні команди — [README.uk.md](README.uk.md).',
        '\nФінальний повний актуальний regression suite плюс усі нові unit checks: **157 passed**, 66 warnings, 70,06 с (146 чинних tests + 11 research checks). Початковий повний запуск із першими geometry/padding перевірками: **150 passed**. Окремі research tests: **11 passed** (4 geometry/padding + 7 causal/masking/AP). XML/text журнали збережено; warnings залежностей не приховувалися. Фінальні журнали — final-tests.txt/XML. Окремі перевірки цілісності та повноти evidence — evidence-checks.json та integrity.json.',
        '\nСирі щільні score/timings NPZ залишаються локальними виключеними артефактами; [excluded-artifacts](run-01/excluded-artifacts.json) містить шлях, розмір, SHA-256, призначення й умови відновлення. Компактні підсумки та події збережено в Git. **Незалежну резервну копію виключених артефактів не підтверджено.** Повторний inference відтворює числові входи/протокол; timings відрізнятимуться. Модельні та audio SHA-256 наведено у plan; attribution — [ATTRIBUTION.uk.md](ATTRIBUTION.uk.md).',
        '\nУсі нові скрипти відмовляються перезаписувати завершені JSON/CSV запуски; основний run створює raw лише в новому каталозі. Resume явно пропускає наявні raw-файли. Output SHA-256 manifest створюється після фінальних перевірок; він не може включати власний digest. Commit hash і фінальний Git status надано у фінальному повідомленні, щоб уникнути самопосилання hash усередині коміту. Push не виконувався.'
    ]
    (HERE/'REPORT.uk.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Ukrainian report written')


if __name__=='__main__':main()
