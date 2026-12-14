"""Write measured Ukrainian results and reproducibility inventories after validation."""
import json
import subprocess
import sys
from xml.etree import ElementTree
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, evaluate, paired_bootstrap, save


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def display(value):
    return '—' if value is None else f'{value:.6f}'


def main():
    if (HERE/'REPORT.uk.md').exists():
        raise FileExistsError('Completed report cannot be overwritten')
    run = HERE/'runs/pilot-03'
    audit, result = read(HERE/'data-audit.json'), read(run/'results.json')
    candidates, baseline = read(run/'candidates.json'), read(run/'baseline.json')['validation']
    previous = read(run/'previous-pilot-validation.json')
    test_summary = ElementTree.parse(HERE/'tests-final.xml').getroot().find('testsuite').attrib
    if int(test_summary['failures']) or int(test_summary['errors']) or int(test_summary['skipped']):
        raise ValueError('Regression checks must pass without skips')
    rows = read(run/'windows.json')
    validation = np.array([r['split']=='validation' for r in rows])
    validation_rows = [r for r in rows if r['split']=='validation']
    comparisons = [('Робочий baseline', baseline), ('Незмінений попередній пілот', previous['validation'])]
    reproduced, paired = [], {}
    previous_values = np.load(run/'previous-pilot-scores.npz')['scores']
    for candidate in candidates:
        directory = ROOT/candidate['directory']
        values = np.load(directory/'scores.npz')
        if evaluate(validation_rows, values['baseline'][validation,521], baseline['threshold']) != baseline:
            raise ValueError('Baseline metrics do not reproduce')
        chosen = candidate['validation']
        if chosen:
            measured = evaluate(validation_rows, values['candidate'][validation,521], chosen['threshold'])
            if measured != chosen:
                raise ValueError('Saved candidate metrics do not reproduce')
            comparisons.append((f"Новий C={candidate['C']:g}", measured))
            paired[str(candidate['C'])] = dict(
                versus_baseline=paired_bootstrap(validation_rows, values['baseline'][validation,521],
                    values['candidate'][validation,521], baseline['threshold'], chosen['threshold']),
                versus_unchanged_previous_pilot=paired_bootstrap(validation_rows, previous_values[:,521],
                    values['candidate'][validation,521], previous['unchanged_threshold'], chosen['threshold']))
        reproduced.append(candidate['C'])
    if evaluate(validation_rows, previous_values[:,521], previous['unchanged_threshold']) != previous['validation']:
        raise ValueError('Previous pilot metrics do not reproduce')
    save(HERE/'paired-comparisons.json', paired)
    save(HERE/'metric-reproduction.json', dict(candidates=reproduced, baseline=True, previous_pilot=True, passed=True,
         method='Recomputed all candidate validation statistics from exact saved scores and windows'))
    table = '\n'.join('| '+name+' | '+' | '.join(display(stats[key]) for key in (
        'threshold','recall','event_recall','precision','event_precision','false_alarms_per_hour',
        'negative_window_rate','negative_seconds','latency_median_seconds'))+' |' for name,stats in comparisons)
    uncertainty = read(run/'validation.json')['paired_group_uncertainty'] if (run/'validation.json').exists() else None
    selection_display = str(result['selected_C']) if result['selected_C'] is not None else 'не вибрано'
    uncertainty_display = json.dumps(uncertainty,ensure_ascii=False) if uncertainty else 'Кандидата не вибрано; інтервали всіх трьох робочих точок наведено нижче.'
    interval_rows = []
    for regularization, comparison in paired.items():
        cells = []
        for metric in ('recall_delta', 'false_alarms_per_hour_delta', 'event_recall_delta'):
            item = comparison['versus_baseline']['intervals'][metric]
            cells.append(('['+', '.join(display(v) for v in item['ci95'])+']') if item['ci95'] else '—')
        interval_rows.append('| '+regularization+' | '+' | '.join(cells)+' |')
    interval_table = '\n'.join(interval_rows)
    text = f'''# Корпус Drone v2: FP32-пілот

Початковий HEAD: `{read(HERE/'initial-state.json')['head']}`. Початкове дерево чисте.
Статус: **{result['status']}**. Покращення на незалежному закритому test **не підтверджене**.
Робочі моделі та реєстр не замінено; Final Holdout не використовувався для інференсу,
навчання, відбору, порогів або аналізу помилок. Окрема перевірка лише ідентифікаційних
метаданих — `reserved-exclusion-check.json`.

## Фактичний корпус і джерела

До manifest допущено **{audit['recordings']} записів**, **{audit['groups']} груп**,
**{audit['seconds']/60:.3f} хв**. Розподіл записів: `{audit['splits']}`;
груп: `{audit['split_groups']}`; повних вікон: `{audit['window_counts']}`.
Це development-пілот: нового незалежного закритого test з обома мітками немає.
Пропорцію 70/15/15 не створювали розривом сесій. Попередні train/validation залишено
development; попередні test-негативи не мають позитивної пари й тепер лише development train.
Для нових польських сесій використано датовані групи, validation відокремлено за містом і датою.

Імпортовано рівно **9** перевірених людських Negative. Перевірено SHA-256,
ідентичності, scope `[521]`, повне прослуховування, статус і часові інтервали.
Усі 521 фонових стани й оцінки сімейств залишено Unknown; ці записи **не доводять**
покриття chainsaw, helicopter, vacuum cleaner або whistle. Атрибуцію і попереднє
використання збережено. Вісім ESC-50 мають індивідуальні CC0/BY/BY-NC; один TUT —
виключно внутрішнє некомерційне наукове використання за оригінальним EULA.

Нові фізичні записи: [Marzena Mięsikowska, Kielce University of Technology](https://zenodo.org/records/15190811),
CC BY 4.0. Документація містить дати, місця, X4/X6 конструкції та Olympus LS 11.
Matrice 300 і Mavic 3 з Kielce 15.03.2023 об’єднано; Mavic Air 2S із Gdańsk
15.04.2023 — інша група. Кожний відібраний WAV обмежено першими 30 с, канал 0;
це нові вихідні записи, не синтетичні варіанти. Повтори одного режиму не рахуються
незалежними сесіями. Різноманіття в межах обмеженої вибірки невелике: не заявляється
покриття всіх відстаней, мікрофонів, FPV або 17 апаратів повного першоджерела.
Первинний протокол присутності апарата не є незалежною слуховою перевіркою кожної секунди.

[NASA Small UAS Flyover](https://data.nasa.gov/dataset/small-uas-flyover-acoustics-data)
перевірено першим: каталог не встановлює ліцензії, API недоступний у цій спробі;
аудіо не допущене. [ITU ARIS](https://zenodo.org/records/22682339), CC BY 4.0:
5491 фрагмент, але **одна** безперервна 3,12-годинна сесія; 50% перекриття.
Первинні метадані не визначають типи апаратів, а background описано як нерозмічені
ділянки. У цьому циклі не допущено без уточнення цільового типу/інтервалів.
[Fraunhofer IDMT](https://zenodo.org/records/17525810), CC BY 4.0, містить DJI і
Align-вертольоти: отримання архіву повернуло 404, жоден WAV цього джерела не допущено.
[UaVirBASE](https://zenodo.org/records/15391924) перевірено за первинними метаданими;
13,8 GB архів не завантажувався, можливий спільний родовід із польським корпусом не ігнорується.
Усі невдалі мережеві спроби збережено в журналах, фактичні успіхи — `acquisition.json`.

Для 11 FPV-фрагментів встановлено чотири первинні сторінки Pixabay, авторів і
заявлену Pixabay Content License. Однак відповідність байтів/часових позицій
стороннього архіву первинним MP3 не доведена; пряме отримання повернуло 403.
Усі 11 залишаються в карантині, включно з людськими 10 Positive та 1 Negative.
Research-only застереження стороннього README не вважається дозволом власника.
Рішення, URLs та обмеження — `source-decisions.json`, `quarantine.json`, `ATTRIBUTION.uk.md`.

## Відео й черга людини

Годинний ролик зберігає підтверджені waveform-повтори, одну консервативну групу та
допоміжний статус. Flying Drone Sound Effect вже використано раніше; права
невстановлені, незалежним test він не є. Посилання на незмінні попередні вимірювання
збережено у `videos.json`; їх не видаємо за нове прослуховування.

Повний [DJI-ролик](https://www.youtube.com/watch?v=QO91wfmHPMo) — 69,079 с.
Підписи перевірено візуально: FPV до переходу в межах 16–17 с, Avata до
31,031–32 с, Mavic 3 до 44,011–45 с, потім Air 2S; на 61,027–65 с чорні кадри.
Це інтервальні межі за кадрами, **не** точна акустична розмітка. Перші 30 с вже
в baseline; весь запис — одна `youtube:QO91wfmHPMo` development-група, без навчання
через невстановлені права. Чотири апарати не створюють чотири сесії.
Інструмент Video Understanding повернув
кадри та аудіо, але активний сеанс не підтримує слухове сприйняття цього аудіо.
Чутні Drone-інтервали, мовлення й неоднозначні ділянки залишено Unknown для людини.

У чинному GUI підготовлено **4** записи: три дизелі Freesound/FSD50K та повний DJI.
Передбачень немає; усі стани спочатку Unknown. Для дизеля 423606 виявлено розбіжність:
архів — BY 3.0, поточне першоджерело — BY-NC 4.0; обмеження збережено окремо,
корпус не поповнюється автоматично. Два інші дизелі — CC0. Звук Diesel не означає
доведену відсутність Drone. Людині потрібно позначити Drone-інтервали, а мовлення й
неоднозначні ділянки окремо описати з часовими межами в коментарі; решта категорій
не редагується. Запуск: `.venv/Scripts/pythonw.exe -X utf8 research/drone_multicopter_v2_20261214/review_queue.py`.

## Навчання, збереження та метрики

Навчено лише 1024 ваги й bias Drone для C=0.01/0.1/1; L2 logistic regression,
seed 20261214, без аугментацій. Backbone, перші 521 категорія та всі 522 виходи,
MID/назви/порядок збережено. Внески груп, а всередині груп — записів вирівняно;
`class_weight=None`, без додаткового множника класового балансування, що порушив би
рівність фактичних внесків. Числові суми збережено у `weight-audit.json`.
Window 0,975 с, hop 0,5 с; чинний frontend 16 kHz / 96×64 / internal hop 48.
Для кількох patch інференс усереднює sigmoid scores; навчання використовує середнє
embedding вікна, як попередній pipeline. Це наближення описано явно.

Робочий baseline і незмінений попередній FP32-пілот повторно оцінено на **цьому самому**
validation. Поріг попереднього пілота збережено. Нові пороги вибрано лише на validation:
максимальна повнота за FA/год і частки негативних вікон не вище робочого baseline;
нічиї — менше хибних подій, менший C, вищий поріг. Без згладжування.

| Модель | Поріг | Window recall | Event recall | Window precision | Event precision | FA/год | Негативна частка | Негативні с | Медіана затримки, с |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

Вибраний C: **{selection_display}**. Причини неприймання: {json.dumps(result['reasons'], ensure_ascii=False)}.
Статистика за групами й типами негативів, PR-криві та старий поріг — у `runs/pilot-03`.
Exposure — об’єднання повних оцінених негативних вікон; Unknown і хвости виключені.
Подія — послідовні рішення з кроком 0,5 с всередині одного підтвердженого інтервалу.
Event precision тут визначено як detected positive intervals / (detected positive intervals + false alarm events).
Затримка — кінець першого позитивного вікна мінус початок анотованого інтервалу;
це не фізична затримка появи апарата. Пропуски цензуровані й обліковуються окремо.

Для кожного експорту порівняно побітово 56 константних tensor backbone та перші 521
колонку/зсув FP32, а також усі їхні виходи на оцінених вікнах із допуском `1e-5`.
Фактичні максимальні похибки: `{[c['old_outputs_max_abs_error'] for c in candidates]}`.
Код, manifest і результати збережено. Кандидата не відібрано, frozen-поріг не створено;
у цьому пілоті test не відкривався. FP16/PTQ/INT16×8/QAT відкладено.

Парний bootstrap: 2000 повторів за групами походження, 95% percentile CI,
невизначені репліки виключено й пораховано. {uncertainty_display}

| C | Δ window recall, 95% CI | Δ FA/год, 95% CI | Δ event recall, 95% CI |
|---|---|---|---|
{interval_table}

Для всіх трьох C парні інтервали проти baseline та незмінного попереднього пілота
збережено також у `paired-comparisons.json`.
Це невизначеність на validation, де обирали поріг, а не незалежне підтвердження.
Мало груп, короткі негативи, невідомий родовід DADS і широкі інтервали обмежують висновок.
Зростання повноти на закритому test без зростання хибних тривог не встановлене;
кандидат не називається покращеним і не підключається до робочого застосунку.

## Відтворення й перевірки

`requirements-lock.txt`, `initial-state.json`, `runs/pilot-03/input-lock.json`,
`SHA256.json` зберігають версії й точні хеші. `excluded-artifacts.json` містить
шляхи, розміри, SHA-256, призначення, відновлення й статус backup великих артефактів.
Незалежної резервної копії **не підтверджено**; URL не є backup.
`duplicate-audit.json` — точні байти, decoded PCM, master/session identities і
gain/polarity-invariant NCC повного коротшого запису при 1 kHz, поріг 0,98,
до нарізання вікон. Часткові/сильно змінені перевикладення можуть залишитися
невиявленими; абсолютна незалежність старих анонімних джерел не заявляється.

Тести: **{test_summary['tests']} passed**, failures=0, errors=0, skipped=0 —
`tests-final.txt` / `tests-final.xml`; перевірено адаптер overlay, карантин,
Unknown, групи/splits, відтворення метрик, ваги внесків і чинний GUI для нової черги.
`metric-reproduction.json` повторює метрики з точних scores/windows.
`preservation-verification.json` перевіряє незмінність попередніх захищених файлів.
`dependency-check.txt` і `diff-check.txt` містять результати відповідних перевірок.
Код відмовляється перезаписувати завершений manifest, frozen run або звіт.
Для іншого експерименту потрібен новий output/run name; помилки майбутнього test
не мають використовуватися для донавчання цього циклу.
'''
    (HERE/'REPORT.uk.md').write_text(text, encoding='utf-8')
    assets = []
    for path in sorted(HERE.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or 'local-review' in path.parts:
            continue
        excluded = subprocess.run(['git','check-ignore','-q',str(path)],cwd=ROOT).returncode == 0
        if excluded:
            assets.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=digest(path),
                purpose='Research audio/source bytes or derived FP32 model/features; never production',
                restore='Use exact manifests/acquisition members, source revision and locked environment; derived caches can be recomputed. Trained model exact bytes require this local artifact; retraining is not an exact backup.',
                backup_status='Independent backup not confirmed'))
    for row in read(HERE/'manifest.json'):
        path = ROOT/row['path']
        if not str(path).startswith(str(HERE)):
            assets.append(dict(path=row['path'],bytes=path.stat().st_size,sha256=row['sha256'],
                purpose='Inherited immutable input audio', restore='Original experiment manifests and exact source bytes; see source_url and license in manifest',
                backup_status='Independent backup not confirmed'))
    save(HERE/'excluded-artifacts.json',assets)
    save(HERE/'SHA256.json',{p.relative_to(HERE).as_posix():digest(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and p.name!='SHA256.json' and '__pycache__' not in p.parts and 'local-review' not in p.parts
        and subprocess.run(['git','check-ignore','-q',str(p)],cwd=ROOT).returncode != 0})


if __name__ == '__main__':
    main()
