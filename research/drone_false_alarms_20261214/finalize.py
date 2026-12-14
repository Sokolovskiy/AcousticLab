"""Produce Ukrainian evidence report, plots, provenance and artifact inventory."""
from collections import Counter
import argparse
from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
sys.path.insert(0,str(ROOT))
from research.drone_false_alarms_20261214.study import read, save, digest, BASE, PARENT, INTAKE, CONFIG
from research.drone_false_alarms_20261214.temporal import decisions
from research.drone_false_alarms_20261214.analysis import Evaluation


def number(value):
    return '—' if value is None else f'{value:.4f}'


def finalize(name):
    output = LAB/'runs'/name
    analysis = output/'analysis'
    if (LAB/'REPORT.uk.md').exists():
        raise FileExistsError('Completed reports cannot be overwritten')
    methods = read(analysis/'methods.json')
    selected = read(analysis/'selected.json')['candidate']
    records = read(LAB/'manifest.json')
    all_rows = read(output/'windows.json')
    mask = np.array([r['split']=='validation' for r in all_rows])
    rows = [r for r in all_rows if r['split']=='validation']
    base_scores = np.load(output/'features.npz')['baseline'][mask,521]
    candidate_scores = base_scores if selected['head']=='baseline' else np.load(output/selected['head']/'scores.npz')['scores'][mask,521]
    threshold = read(output/'runtime-baseline.json')['threshold']
    base_pred = base_scores>=threshold
    chosen_pred = np.asarray(decisions(rows,candidate_scores,selected['threshold'],selected['rule'],selected['offset']))
    base = Evaluation(rows).metric(base_pred)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots = LAB/'plots'
    plots.mkdir(exist_ok=False)
    provenance = []
    figure, axes = plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
    for ax, family in zip(axes,['speech','drone']):
        ids = sorted({r['recording_id'] for r in rows if r['family']==family},
                     key=lambda key:(-sum(r['recording_id']==key for r in rows),key))
        if not ids:
            ax.text(.1,.5,f'No verified {family} recording'); continue
        recording = ids[0]
        indexes = np.array([i for i,r in enumerate(rows) if r['recording_id']==recording])
        time = [rows[i]['end'] for i in indexes]
        ax.plot(time,base_scores[indexes],label='Baseline raw Drone score')
        if selected['head']!='baseline':
            ax.plot(time,candidate_scores[indexes],label='Candidate raw Drone score')
        ax.axhline(threshold,color='black',ls='--',label=f'Deployed threshold {threshold:.3f}')
        ax.axhline(selected['threshold'],color='tab:orange',ls=':',label=f'Candidate on {selected["threshold"]:.3f}')
        ax.step(time,chosen_pred[indexes].astype(float)*.98,where='post',alpha=.5,label='Confirmed decision (0 / 0.98)')
        ax.set(title=f'{family}: {recording}',xlabel='Source window end (s)',ylabel='Score / decision',ylim=(-.03,1.04))
        ax.legend(fontsize=8)
        provenance.append(dict(family=family,recording_id=recording,selection='Longest validation recording; lexicographic tie break, independent of scores'))
    figure.savefig(plots/'timelines.png',dpi=150)
    plt.close(figure)
    save(plots/'provenance.json',provenance)
    figure, ax = plt.subplots(figsize=(10,5),constrained_layout=True)
    for family in ('speech','fan','engine','transport','drone'):
        values=base_scores[[r['family']==family for r in rows]]
        if len(values):
            sorted_values=np.sort(values)
            ax.plot(sorted_values,np.arange(1,len(values)+1)/len(values),label=f'{family} (n={len(values)})')
    ax.axvline(threshold,color='black',ls='--',label='Deployed threshold')
    ax.set(xlabel='Raw baseline Drone score',ylabel='Empirical cumulative fraction',title='Validation raw scores; scores below threshold are not alarms')
    ax.legend()
    figure.savefig(plots/'score-distributions.png',dpi=150)
    plt.close(figure)
    family_stats = {}
    for family in sorted({r['family'] for r in rows}):
        indexes=np.array([i for i,r in enumerate(rows) if r['family']==family])
        ev=Evaluation([rows[i] for i in indexes])
        family_stats[family]=dict(baseline=ev.metric(base_pred[indexes]),candidate=ev.metric(chosen_pred[indexes]),
            baseline_max_raw_score=float(max(base_scores[indexes])),
            baseline_threshold_exceedances=int(sum(base_pred[indexes])),
            selected_raw_threshold_exceedances=int(sum(candidate_scores[indexes]>=selected['threshold'])),
            groups=sorted({rows[i]['group_id'] for i in indexes}))
    save(analysis/'selected-families.json',family_stats)
    sources=[PARENT/'manifest.json', PARENT/'ATTRIBUTION.uk.md', PARENT/'source-decisions.json',
             PARENT/'acquisition.json', PARENT/'duplicate-audit.json', INTAKE/'development-delta.json',
             INTAKE/'human-overlay.json', INTAKE/'REPORT.uk.md']
    sources += [p for p in (PARENT/'sources').glob('*') if p.is_file()]
    save(LAB/'provenance.json',dict(inputs={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
        annotation='Inherited explicit Drone labels and scoped human review; no new human listening by agent',
        no_downloads=True,no_user_microphone_or_loopback_recordings_supplied=True,
        quarantined_video_not_read=True,final_holdout_not_read=True,new_test_available=False))
    inventory_paths={ROOT/r['path'] for r in records}
    inventory_paths.update(p for p in (LAB/'runs').rglob('*') if p.suffix in ('.npz','.npy','.tflite'))
    inventory_paths.update([ROOT/'models/yamnet-reference.h5',BASE/read(BASE/'model_metadata.json')['exports']['fp32']['filename']])
    inventory=[]
    for path in sorted(inventory_paths):
        audio=path.suffix=='.wav'
        derived=path.is_relative_to(LAB/'runs')
        recovery=('Restore exact bytes using source manifest/provenance and verify hash' if audio else
                  'Restore exact bytes from independent artifact backup (not confirmed); rerun locked code/inputs/environment to regenerate a replacement, without a byte-identity guarantee' if derived else
                  'Restore exact reference/baseline model bytes identified by the parent manifest and verify hash; metadata alone cannot reconstruct lost model bytes')
        inventory.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=digest(path),
            purpose='Exact admitted source audio' if audio else 'Exact model or reproducible inference/training evidence',
            recovery=recovery,
            backup_status='Independent backup not confirmed; only local copy verified',git_included=False))
    save(LAB/'excluded-artifacts.json',inventory)
    old=read(LAB/'initial-state.json')['protected_sha256']
    differences=[p for p,sha in old.items() if not (ROOT/p).exists() or digest(ROOT/p)!=sha]
    assert not differences,differences
    save(LAB/'preservation-verification.json',dict(files=len(old),differences=differences,
        production_models_registry_thresholds_and_prior_tracked_research_unchanged=True))
    table=['| Спосіб | Поріг / правило / hysteresis | FA/год | Event recall | Window P / R | Neg-window fraction | Δ медіана, с | Нові пропуски |',
           '|---|---|---:|---:|---|---:|---:|---:|']
    for method,item in methods.items():
        if 'candidate' not in item:
            table.append(f'| {method} | немає допустимого кандидата | — | — | — | — | — | — |'); continue
        s=item['candidate']
        table.append(f"| {method} | {s['threshold']:.3f} / {s['rule']} / {s['offset']:g} | {number(s['fa_per_hour'])} | {number(s['event_recall'])} | {number(s['window_precision'])} / {number(s['window_recall'])} | {number(s['positive_negative_window_fraction'])} | {number(s['paired']['median_additional_delay_seconds'])} | {len(s['paired']['new_misses'])} |")
    families=['| Сімейство | Вікна | Neg, с | Max raw baseline | Raw ≥ baseline | FA/год baseline → кандидат | Neg-window fraction baseline → кандидат |',
              '|---|---:|---:|---:|---:|---|---|']
    for family,item in family_stats.items():
        a,b=item['baseline'],item['candidate']
        families.append(f"| {family} | {a['windows']} | {a['negative_seconds']:.3f} | {item['baseline_max_raw_score']:.4f} | {item['baseline_threshold_exceedances']} | {number(a['fa_per_hour'])} → {number(b['fa_per_hour'])} | {number(a['positive_negative_window_fraction'])} → {number(b['positive_negative_window_fraction'])} |")
    winning_method=next(v for v in methods.values() if v.get('candidate',{}).get('id')==selected['id'])
    uncertainty=winning_method['uncertainty']
    uncertainty_lines=[f"- `{key}`: 95% CI {value['ci95']}; визначених повторів {value['valid_replicates']}/2000."
                       for key,value in uncertainty['intervals'].items()]
    interpretation=[]
    for method,item in methods.items():
        if method=='baseline':
            continue
        if 'candidate' not in item:
            interpretation.append(f'- `{method}`: жодна перевірена конфігурація не виконала обмеження event recall / затримки.')
            continue
        candidate=item['candidate']
        change=candidate['fa_per_hour']-base['fa_per_hour']
        outcome='менше FA/год на validation' if change<0 else ('такі самі FA/год' if change==0 else 'більше FA/год')
        interpretation.append(f"- `{method}`: {outcome}; ΔFA/год={change:.4f}, Δ частки позитивних негативних вікон={candidate['positive_negative_window_fraction']-base['positive_negative_window_fraction']:+.4f}.")
    speech=family_stats.get('speech',{}).get('baseline',{})
    if speech.get('false_events')==0:
        interpretation.append('- На перевіреному validation-мовленні baseline не мав хибних подій; зменшення мовленнєвих тривог на цих даних довести неможливо, навіть за високих raw scores.')
    if selected['positive_negative_window_fraction']>base['positive_negative_window_fraction']:
        interpretation.append('- Обраний за заданим FA/год кандидат збільшив частку підтверджених негативних вікон. Менше окремих подій тут супроводжується довшим хибним сигналом; це додаткова причина не впроваджувати його без незалежної перевірки.')
    report=f'''# Drone: хибні події на мовленні та побутових звуках

Статус: **development-кандидат; доказів для впровадження недостатньо**.
Початковий HEAD: `{read(LAB/'initial-state.json')['head']}`. Перша перевірка Git перед
створенням пакета показала чисте дерево. `initial-state.json` знято вже після створення
нових файлів цього пакета; його untracked-рядок стосується лише цього дослідження.
Робочі моделі, реєстр, пороги та застосунок не змінено; попередні дослідження збережено.
Final Holdout, старі закриті test і карантинний DJI-ролик не читалися.
Канонічний запуск — `{name}`. `run-01` збережено окремо як діагностичний:
часове нарізання відрізнялося на один семпл у 111 legacy-вікнах при 44.1 kHz.
До відбору його не допущено. У revision 2 вікна формує сам робочий `WindowBuffer`;
старі код, protocol та input-lock збережено у `run-01/source-snapshot` і `input-lock-01.json`.

## Вибір та результат

За зафіксованим правилом вибрано `{selected['id']}`.
Baseline: {base['false_events']} хибних подій за {base['negative_seconds']:.3f} с негативної
експозиції ({number(base['fa_per_hour'])} FA/год), {base['detected_events']}/{base['positive_events']}
виявлених Drone-подій. Кандидат: {selected['false_events']} подій
({number(selected['fa_per_hour'])} FA/год), {selected['detected_events']}/{selected['positive_events']} Drone-подій.
Медіанна додаткова затримка на спільно виявлених подіях:
{number(selected['paired']['median_additional_delay_seconds'])} с.
Нові пропуски: `{selected['paired']['new_misses']}`;
нові виявлення: `{selected['paired']['newly_detected']}`.
Повний список індивідуальних затримок і подій — `runs/{name}/analysis/selected.json`.

{chr(10).join(table)}

Кожен рядок — найкращий допустимий представник за validation, а не незалежна оцінка
узагальнення. Повний перебір усіх {len(CONFIG['rules'])*len(CONFIG['hysteresis_offsets'])*100*4} конфігурацій —
`sweep.csv`, включно з відхиленими; незмінений baseline входив до вибору.
Допустимість: event recall не нижче baseline; медіанна парна додаткова затримка ≤2 с.
Мінімізували FA/год, далі затримку, далі складність. Усі пороги вибрані лише на validation;
сітка 0.01–0.99 із кроком 0.01 плюс чинний поріг, що обмежує точність оптимізації.
Донавчання: C=0.01/0.1/1, незмінні embeddings, лише 1025 параметрів Drone-колонки;
рівні сумарні ваги груп і записів усередині груп, без додаткового class weight.

Що допомогло та що не допомогло за цим validation-протоколом:

{chr(10).join(interpretation)}

## Розмежування scores і подій

Сирий score — sigmoid-оцінка, що зберігається без часового редагування.
Перевищення — `score >= threshold` у float32-семантиці runtime; чинний поріг `{threshold!r}`.
Підтвердження — окремий причинний trailing-предикат. 2/3 поспіль і 2 із 3
потребують відповідно 2/3/3 доступних вікон. Без гістерезису предикат обчислюється
щовікна; із гістерезисом подія тримається до score < max(0,on−0.1), після чого історія очищається.
Безумовного блокування через Speech немає. Наявний застосунок часового підтвердження
Drone не виконує: baseline-події тут — дослідницьке групування суміжних перевищень.
Високий score нижче порога не є хибною тривогою.

## Перевірені сімейства validation

{chr(10).join(families)}

Повні window precision/recall, event recall, абсолютні затримки й списки груп за
сімействами — `selected-families.json` і `methods.json`. Для негативного сімейства
event recall і window recall не визначені; це не нуль. `unresolved_non_drone`
підтверджує лише відсутність Drone, а не чутність конкретного сімейства.
Коротка експозиція не дає надійної оцінки тривалого Live Analysis.

## Дані, походження та прогалини

Manifest: {len(records)} записів, {len({r['group_id'] for r in records})} консервативних груп;
записи за split: `{dict(Counter(r['split'] for r in records))}`;
вікна: `{dict(Counter((r['split']+':'+str(r['label'])) for r in all_rows))}`.
Збережено первинні train/validation splits v2. Три нові людські Drone-негативи intake
додано лише до train; сімейства залишилися Unknown. Підтверджено точні audio SHA,
decoded PCM, відомі master/session identities і NCC повного коротшого запису при 1 kHz
(поріг 0.98) до нарізання. Нових approximate збігів немає.
Часткові перевикладення, монтаж і невідомі сесії можуть лишитися невиявленими.
Validation містить лише {len({r['group_id'] for r in rows})} консервативних груп.

Speech, fan, engine і transport мають успадковані контрольовані метадані.
Частина інших звуків — контрольований replay, а не незалежна польова сесія.
Для телевізора, пилососа, дизеля, вертольота, бензопили та свисту немає
окремого підтвердженого validation support у цьому manifest; назви файлів не замінюють
перевірку чутності. Вітер є у train, але окремого validation support немає.
Позитивні реальні дрони є; підтверджених часових інтервалів Drone **разом із мовленням**
немає. Назва джерельного датасету сама по собі не доводить одночасності.
Користувач не надав нових записів проблемного мікрофона/loopback у цьому завданні.
Карантинний DJI із чотирма Drone-інтервалами не використано через невстановлені права;
мовлення там не розмічено. Прогалини не заповнювалися синтетичними мітками.

## Невизначеність

2000 парних bootstrap-повторів за консервативними source groups, percentile CI:

{chr(10).join(uncertainty_lines)}

Ці інтервали умовні на validation-виборі, не кориговані за множинний пошук.
Вони не встановлюють незалежність джерел. Нового незалежного test із позитивами й
негативами немає; test не відкривався. Навіть сприятливий validation CI не доводить
покращення на незалежному потоці. Невизначеність не оголошується доведеним покращенням.

## Графіки

![Scores і підтвердження на мовленні та дроні](plots/timelines.png)

Обрано найдовші validation-записи відповідних сімейств, при рівності — за ID,
незалежно від scores. Це приклади одного запису, а не доказ покриття всіх умов.

![Розподіли сирих baseline scores](plots/score-distributions.png)

## Фактичний live-шлях і збереження контракту

`WindowBuffer` → immutable `AudioWindow` → worker → `ExtendedYamnetAdapter.predict`
→ mono mean → scipy polyphase resampling 16 kHz → periodic Hann 400 / hop 160,
512 FFT magnitude → 64 mel 125–7500 Hz → log(mel+0.001) → patches 96×64 / hop 48
→ FP32 TFLite builtin CPU без default delegates → mean patch sigmoid scores
→ `LiveThresholdPolicy` → відображення. Window 0.975 с і hop 0.5 с збережено.
Для кожного повного розміченого вікна baseline повторно викликано саме робочий
`Adapter.predict`; для кандидатів повторено той самий patch frontend і усереднення,
включно з можливим другим patch після округлення/resampling довжини.
522 індекси, MID, назви й порядок звірено з канонічною картою.
У кожного експортованого кандидата побітово звірено backbone constants і перші 521
колонку; числову різницю перших 521 scores перевірено на всіх вікнах із допуском 1e−5.
Точні значення — `C-*/preservation.json`; незмінність усіх попередніх tracked-файлів
та робочих моделей — `preservation-verification.json`.

Час виміряно за джерельною шкалою: перший confirmed window end мінус початок
підтвердженого інтервалу. Це не виміряна hardware/wall-clock затримка; обрізаний
інтервал не встановлює фізичний початок польоту. Експозиція — об’єднання повних
негативних вікон; unknown і хвости виключено. Стан скидається на межах записів і
verified intervals: короткі початки після Unknown мають cold start. Тести перевіряють
Stop, source/model/generation/epoch, audio gap, пропущений hop, duplicate/older result.
Це перевірка дослідницького модуля, не перевірка ще не виконаної інтеграції GUI.

## Рекомендація щодо впровадження

Порівняння вище показує фактичний validation-компроміс; нижчі FA/год самі по собі
не встановлюють якість для неперевірених сімейств або Drone на тлі мовлення.
Впровадження зараз не рекомендується. Потрібні реальні негативні сесії проблемного
мікрофона/loopback, підтверджені TV/побутові сімейства й позитиви Drone+Speech.
Наступний незалежний test слід зарезервувати з обома мітками та відомими сесіями,
заморозити рішення до відкриття й виконати одну фінальну оцінку без підбору на ньому.
Після достатніх доказів інтеграція має передавати capture/source/model/generation/epoch
до окремого стану підтвердження, скидати його на Stop/змінах/розриві та зберігати raw scores.
Це окреме наступне завдання; у цьому пакеті production не змінено.

## Відтворення та артефакти

Див. `README.uk.md`. Код, protocol, manifest, attribution, provenance, залежності,
компактні метрики, графіки й SHA-256 збережено в Git. Великі arrays/models/audio
виключено та індивідуально інвентаризовано в `excluded-artifacts.json`.
Незалежний backup не підтверджено; URL не є резервною копією.
Успадковані BY-NC/TUT та mixed-source research обмеження не знято; нові ваги
призначені лише для внутрішнього дослідження. Первинні ліцензійні документи та
атрибуція перелічені з SHA у `provenance.json`; нових прав не припускаємо.
Фактичні результати тестів, pip check, diff check і відтворення — `checks.json`
та відповідні текстові журнали. Один `research:` commit без push; hash надано
у фінальному повідомленні (самореферентний hash у коміт не вбудовується).
'''
    (LAB/'REPORT.uk.md').write_text(report,encoding='utf-8')
    paths=[p for p in LAB.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.npz','.npy','.tflite') and p.name!='SHA256.json']
    save(LAB/'SHA256.json',{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='run-02')
    finalize(parser.parse_args().run_name)
