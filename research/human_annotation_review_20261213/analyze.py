"""Analyze immutable GUI session snapshots without audio, models or holdout access."""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / 'research/annotation_quality_audit_20261213'
sys.path.insert(0, str(AUDIT))
from audit import SOURCE, inputs, read, sha, write
from reviews import PROTOCOL, export_version, metrics, validate


def event_signature(annotation):
    """Compare semantic event multisets, ignoring order and provenance fields."""
    return collections.Counter((e['index'], e['state'], e['start'], e['end'])
                               for e in annotation['events'])


def summarize(annotations, records):
    result = metrics(annotations, records)
    result['status'] = dict(collections.Counter(a['status'] for a in annotations.values()))
    result['completed_changed_records'] = sum(
        any(a['clip_states'][i] != records[rid]['original_annotation']['clip_states'][i]
            for i in a['review_scope'])
        for rid, a in annotations.items() if a['status'] == 'reviewed')
    transitions = {old: {new: 0 for new in ('Positive', 'Negative', 'Unknown')}
                   for old in ('Positive', 'Negative', 'Unknown')}
    for rid, a in annotations.items():
        if a['status'] == 'reviewed':
            for i in a['review_scope']:
                transitions[records[rid]['original_annotation']['clip_states'][i]][a['clip_states'][i]] += 1
    result['transitions'] = transitions
    return result


def analyze(sessions, queue, mapping, records):
    annotations = {}
    history_count = history_event_changes = 0
    for split, session in sessions.items():
        assert not (annotations.keys() & session['annotations'].keys()), 'Duplicate session identity'
        for rid, a in session['annotations'].items():
            assert rid in records and records[rid]['split'] == split
            validate(a, records[rid])
        annotations.update(session['annotations'])
        for h in session['history']:
            assert h['record_id'] in session['annotations']
            before = h['before'] or records[h['record_id']]['original_annotation']
            history_event_changes += event_signature(before) != event_signature(h['after'])
            history_count += 1
        for rid, a in session['annotations'].items():
            last = [h['after'] for h in session['history'] if h['record_id'] == rid]
            assert last and last[-1] == a, 'Latest history does not match current decision'
    result = summarize(annotations, records)
    result.update(queued=len(records), saved=len(annotations), unsaved=len(records)-len(annotations),
                  unfinished=len(records)-result['reviewed'], history_entries=history_count,
                  history_event_changes=history_event_changes)
    result['by_dataset'] = {}
    result['by_split'] = {}
    for field, target in [('dataset', 'by_dataset'), ('split', 'by_split')]:
        for value in sorted({r[field] for r in records.values()}):
            subset = {rid: a for rid, a in annotations.items() if records[rid][field] == value}
            group = summarize(subset, records)
            group['queued'] = sum(r[field] == value for r in records.values())
            group['unsaved'] = group['queued'] - len(subset)
            result[target][value] = group
    classes = mapping['classes']
    result['by_class'] = []
    for i, category in enumerate(classes):
        subset = {rid: dict(a, review_scope=[i]) for rid, a in annotations.items()
                  if a['status'] == 'reviewed' and i in a['review_scope']}
        if subset:
            result['by_class'].append(dict(index=i, mid=category['mid'], name=category['display_name'],
                                            **summarize(subset, records)))
    result['intervals'] = dict(records_with_original_events=0, original_events=0, reviewed_events=0,
                               changed_records=0, removed_events=0, added_events=0,
                               retained_positive_events_with_unknown_clip=0,
                               records_with_positive_events_unknown_clip=[])
    interval = result['intervals']
    result['record_comparison'] = []
    for rid, a in sorted(annotations.items()):
        if a['status'] != 'reviewed':
            continue
        r = records[rid]
        original = r['original_annotation']
        old, new = event_signature(original), event_signature(a)
        interval['records_with_original_events'] += bool(old)
        interval['original_events'] += sum(old.values())
        interval['reviewed_events'] += sum(new.values())
        interval['changed_records'] += old != new
        interval['removed_events'] += sum((old-new).values())
        interval['added_events'] += sum((new-old).values())
        uncertain = sum(e['state'] == 'Positive' and a['clip_states'][e['index']] == 'Unknown'
                        for e in a['events'])
        interval['retained_positive_events_with_unknown_clip'] += uncertain
        if uncertain:
            interval['records_with_positive_events_unknown_clip'].append(rid)
        changes = [dict(index=i, mid=classes[i]['mid'], category=classes[i]['display_name'],
                        original=original['clip_states'][i], reviewed=a['clip_states'][i])
                   for i in a['review_scope'] if original['clip_states'][i] != a['clip_states'][i]]
        result['record_comparison'].append(dict(record_id=rid, dataset=r['dataset'], split=r['split'],
            source_category=r['source_category'], scope=a['review_scope'], changes=changes,
            comments=a.get('comments', ''), events_changed=old != new,
            original_events=sum(old.values()), reviewed_events=sum(new.values())))
    result['completion_evidence'] = dict(
        reviewer_identifiers=dict(collections.Counter(a['reviewer'] for a in annotations.values() if a['status']=='reviewed')),
        earliest=min(a['reviewed_at'] for a in annotations.values() if a['status']=='reviewed'),
        latest=max(a['reviewed_at'] for a in annotations.values() if a['status']=='reviewed'),
        independent_agreement_available=False)
    return result, annotations


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def report(result):
    """Render the interpretation written for this specific review cohort."""
    r = result
    c = r['counts']
    expected_changes = {
        ('esc50:68630',333,'Positive','Unknown'),
        ('tut-sed2017:b004',0,'Positive','Unknown'),
        ('tut-sed2017:b004',48,'Positive','Unknown'),
        ('tut-sed2017:b004',301,'Positive','Unknown'),
        ('tut-sed2017:a005',0,'Positive','Unknown'),
        ('esc50:32373',419,'Unknown','Positive'),
        ('esc50:88409',0,'Unknown','Positive'),
        ('esc50:158056',485,'Unknown','Positive')}
    actual_changes = {(x['record_id'],ch['index'],ch['original'],ch['reviewed'])
                      for x in r['record_comparison'] for ch in x['changes']}
    if (r['queued'],r['reviewed'],c['checked'],r['history_entries']) != (100,76,118,235) or actual_changes != expected_changes:
        raise ValueError('New review cohort requires a new interpretation; replay the sealed v1 snapshots')
    before = {s: sum(row.values()) for s, row in r['transitions'].items()}
    after = {s: sum(row[s] for row in r['transitions'].values()) for s in before}
    lines = ['# Аналіз фактичних людських перевірок — версія 1', '',
        f"Зріз local-review/default: {r['reviewed']} завершених записів із {r['queued']} у цільовій черзі. "
        f"Завершені рішення охоплюють {c['checked']} пар «запис × категорія». Це аналіз збережених рішень користувача, "
        'без повторного прослуховування, інференсу або навчання.', '',
        '## Походження та межі', '',
        'Вхід: `research/annotation_quality_audit_20261213/local-review/default/` '
        '(`development-reviews.json`, `validation-reviews.json`). Використано лише Development і Validation '
        'з батьківської версії `non-music-20261213-v2`. Final Holdout не відкривався. '
        'Моделі, початкові анотації та split assignments не змінено. '
        'Контракт — YAMNet Extended 522; канонічні індекси, MID, назви й порядок збережено.', '',
        'Черга цільова: відбір за ризиками анотацій, різноманітністю класів/джерел і тривалістю, '
        'без прогнозів моделей. Завершення перевірки також нерівномірне. Частки нижче описують '
        'цей зріз, а не оцінку якості всього корпусу чи точності класифікатора. '
        'Канонічний шар `original_annotation` порівнюється з людським overlay; '
        'джерельні назви наведено для контексту, без приписування всіх розбіжностей помилкам первинного датасету.', '',
        '## Стан виконання', '',
        table(['Стан', 'Записів'], [('Черга',r['queued']), ('Збережено',r['saved']),
            ('Завершено: reviewed',r['reviewed']), ('Позначено: flagged',r['status'].get('flagged',0)),
            ('Збережено: pending',r['status'].get('pending',0)), ('Без збереженого рішення',r['unsaved']),
            ('Усього незавершених',r['unfinished'])]), '',
        'GUI progress показує pending=18: це 6 збережених pending + 12 записів без рішення; '
        'flagged=6 обліковується окремо. Автозбереження та історія не є додатковими перевірками. '
        f"У журналах {r['history_entries']} версій збереження; для підрахунку взято лише останній стан кожного record_id.", '',
        'Кожен reviewed пройшов чинний валідатор: 522 стани, непорожній явний scope, reviewer, '
        'час, версія протоколу, підтвердження повного прослуховування, коректні інтервали, '
        'відсутність змін поза scope. Це перевірка збережених декларацій, а не незалежний доказ прослуховування. '
        f"Ідентифікатори авторів: {r['completion_evidence']['reviewer_identifiers']}; регістр Sokol/sokol "
        'не доводить наявність двох незалежних рецензентів. Міжекспертну узгодженість не оцінено.', '',
        '## Метрики анотацій', '',
        f"Знаменник усіх чотирьох метрик — {c['checked']} явно перевірених пар у reviewed. "
        'Решта 522 виходів кожного запису не входить до знаменника. Формули відповідають '
        'наявному `reviews.metrics`; rejection і ambiguous можуть перетинатися з correction, '
        'тому чотири частки не потрібно складати.', '',
        table(['Метрика','Визначення',f"Кількість / {c['checked']}",'Частка'], [
            ('Annotation confirmation rate','old = new ≠ Unknown',c['confirmed'],f"{100*r['confirmation_rate']:.2f}%"),
            ('Annotation correction rate','old ≠ new',c['corrected'],f"{100*r['correction_rate']:.2f}%"),
            ('Annotation rejection rate','old = Positive, new ≠ Positive',c['rejected'],f"{100*r['rejection_rate']:.2f}%"),
            ('Ambiguous annotation rate','new = Unknown',c['ambiguous'],f"{100*r['ambiguous_rate']:.2f}%")]), '',
        f"На рівні записів: {r['completed_changed_records']}/{r['reviewed']} мають зміну стану "
        f"({100*r['completed_changed_records']/r['reviewed']:.2f}%); "
        f"{r['reviewed']-r['completed_changed_records']}/{r['reviewed']} не мають змін станів або інтервалів. "
        'Це окремий знаменник, не annotation confirmation rate. '
        f"Відхилено {c['rejected']} із {before['Positive']} початкових Positive у scope "
        f"({100*c['rejected']/before['Positive']:.2f}%); усі переведено до Unknown, "
        'жоден — до Negative. Отже «rejection» тут означає зняття впевненого Positive, '
        'а не доведену відсутність звуку.', '',
        '## Positive / Negative / Unknown', '',
        table(['Початковий → перевірений','Positive','Negative','Unknown','Разом'],
            [(old,*t.values(),sum(t.values())) for old,t in r['transitions'].items()]), '',
        f"Обсяг Positive: {before['Positive']} → {after['Positive']}; "
        f"Negative: {before['Negative']} → {after['Negative']}; Unknown: {before['Unknown']} → {after['Unknown']}. "
        'Переходів Positive → Negative, Negative → Positive або Negative → Unknown немає. '
        'Незмінні Unknown не вважаються підтвердженням; у цьому зрізі їх немає.', '',
        '## Порівняння всіх змінених рішень', '',
        table(['Запис','Корпус / джерельна категорія','Категорія Extended (індекс)','Було → стало'],
            [(x['record_id'],x['dataset']+' / '+x['source_category'],
              f"{ch['category']} ({ch['index']})",ch['original']+' → '+ch['reviewed'])
             for x in r['record_comparison'] for ch in x['changes']]), '',
        '## Найпоширеніші спостережувані типи розбіжностей', '',
        table(['Тип','Пар','Записів','Інтерпретація'],[
            ('Зняття Positive до Unknown',5,3,'Непідтверджена або неоднозначна наявність звуку'),
            ('Додавання Positive з Unknown',3,3,'Неповнота канонічної розмітки / додатковий звук'),
            ('Підтверджена протилежна мітка Positive ↔ Negative',0,0,'Не спостерігалося'),
            ('Зміна часових інтервалів',0,0,'Не зафіксовано')]), '',
        'Це класифікація переходів, а не незалежно встановлені акустичні причини. '
        'Наприклад, для джерельного washing_machine додано Drill; '
        'у початковому канонічному шарі цього запису всі 522 стани були Unknown. '
        'Для train додано Speech зі збереженням Train; для mouse_click — Clicking '
        '(початковий канонічний шар також повністю Unknown). '
        'Останній випадок може стосуватися ширшого семантичного рівня, а не окремого джерела. '
        'Коментарі не містять достатнього пояснення причин: для завершених записів '
        'збережено лише «winter wind»; «washing machine» належить flagged і не включено до метрик. '
        'Неоднозначність, маскування, неправильний mapping чи помилку джерела розділити достовірно неможливо.', '',
        '## Часові інтервали', '',
        table(['Показник','Значення'], [(label,r['intervals'][key]) for key,label in [
            ('records_with_original_events','Записи з початковими подіями'),
            ('original_events','Початкові події'),('reviewed_events','Події після перевірки'),
            ('changed_records','Записи зі змінами подій'),('removed_events','Видалені події'),
            ('added_events','Додані події'),
            ('retained_positive_events_with_unknown_clip','Positive-події при clip Unknown')]]), '',
        f"У {r['history_entries']} збереженнях також немає семантичної зміни списків подій: "
        f"{r['history_event_changes']} переходів. Порівнюються мультимножини (індекс, стан, start, end), "
        'зі збереженням дублікатів; порядок рядків і provenance не вважаються зміною інтервалу. '
        'Відповідно, кількість змін початку/кінця, додавань, видалень і змін тривалості — нуль. '
        'Нуль правок не доводить правильність часових меж; MAE/IoU з незалежним еталоном недоступні.', '',
        f"У записах {', '.join(r['intervals']['records_with_positive_events_unknown_clip'])} "
        f"збережено {r['intervals']['retained_positive_events_with_unknown_clip']} Positive-подій для категорій, "
        'чий стан усього запису змінено до Unknown. Валідатор дозволяє таку комбінацію, '
        'але людське підтвердження цих інтервалів не випливає з reviewed. Overlay зберігає фактичні рішення '
        'без автоматичного виправлення; перед використанням як сильного еталона потрібне уточнення користувача.', '',
        '## Статистика за корпусами', '',
        table(['Корпус','Черга','Reviewed','Flagged','Pending збережені','Без рішення','Пар','Confirm','Correct','Reject','Ambiguous'],
            [(name,g['queued'],g['reviewed'],g['status'].get('flagged',0),g['status'].get('pending',0),g['unsaved'],
              *[g['counts'][k] for k in ('checked','confirmed','corrected','rejected','ambiguous')])
             for name,g in r['by_dataset'].items()]), '',
        'ESC-50 становить 63/76 завершених записів (82,89%). Для TUT-SED2017 перевірено лише '
        'два записи: чотири з шести перевірених пар переведено до Unknown. '
        'Це повторюваний сигнал у вибірці, проте недостатня база для оцінки всього TUT-SED2017. '
        'Для інших корпусів відсутність змін у малих підвибірках не гарантує відсутності проблем.', '',
        '## Статистика за split', '',
        table(['Split','Черга','Reviewed','Flagged','Pending збережені','Без рішення','Пар','Correct'],
            [(name,g['queued'],g['reviewed'],g['status'].get('flagged',0),g['status'].get('pending',0),g['unsaved'],
              g['counts']['checked'],g['counts']['corrected']) for name,g in r['by_split'].items()]), '',
        '## Загальні звукові категорії', '',
        'Категорії наведено за канонічною картою Extended, лише в явно перевіреному scope. '
        'Одна пара = один запис для відповідної категорії; багатоміткові записи потрапляють у кілька рядків. '
        'Music і Musical instruments не виділялися як напрям дослідження. '
        'Повні MID та матриці переходів для кожної категорії — у `analysis.json`.', '',
        table(['Індекс','Категорія','Пар','Confirm','Correct','Reject','Ambiguous'],
            [(g['index'],g['name'],*[g['counts'][k] for k in ('checked','confirmed','corrected','rejected','ambiguous')])
             for g in r['by_class']]), '',
        '## Систематичні проблеми та висновки', '',
        'Виявлено локальний повторюваний сигнал завищеної впевненості Positive: '
        'Speech у двох TUT-SED2017, а також Walk, footsteps і Car в одному з них. '
        'В ESC-50 є три доповнення до неповного набору категорій та один Helicopter → Unknown. '
        'Це узгоджується з відомою обмеженістю single-label джерел для багатоміткового опису, '
        'але не доводить систематичну акустичну помилку первинних джерел у масштабі корпусу. '
        'Немає даних про систематичні часові зсуви або неправильні Negative. '
        'Окремий ризик якості overlay — розходження між clip Unknown та успадкованими Positive-подіями. '
        'Автоматично очищати їх або переносити ці висновки на Final Holdout не можна.', '',
        'Рекомендовано продовжити існуючу GUI-чергу з 24 незавершених записів, '
        'уточнити чотири зняті clip-мітки TUT-SED2017 разом із їхніми подіями та '
        'фіксувати причину корекції. Для висновків про весь корпус потрібна окрема обґрунтована '
        'вибірка Development/Validation та незалежні рецензенти.', '',
        '## Версійований експорт і відтворюваність', '',
        '`human-overlay-v1.json` містить рівно 76 reviewed, повні 522 стани та вихідні поля '
        'людських рішень. Pending і flagged не експортовано. Наявність усіх станів у файлі '
        'не означає повної перевірки 522 категорій: застосовувати лише індекси й події в review_scope '
        'до батьківських manifests із відповідними SHA-256. Не застосовувати overlay до іншої версії даних.', '',
        'Точні байти обох локальних session-файлів з історією збережено окремими gzip snapshots '
        'у Git; це також резервна копія на рівні локального Git-коміту, зовнішній backup не підтверджено. '
        'Cursor і progress скопійовано лише як evidence, оригінали не змінено. '
        '`provenance.json` фіксує початковий HEAD, версію Python, час зрізу, шляхи й SHA-256 входів. '
        '`SHA256.json` містить хеші вихідних файлів, крім самого manifest хешів. '
        'Залежності аналізу — лише стандартна бібліотека Python та заблоковані модулі audit.py/reviews.py. '
        'Повторний аналіз snapshot: `python research/human_annotation_review_20261213/analyze.py '
        '--output <new-empty-directory> --replay research/human_annotation_review_20261213/run-01`. '
        'Існуючий output не перезаписується. Інтерпретація у звіті стосується лише цього зрізу; '
        'скрипт відхиляє змінену когорту, для нового зрізу GUI потрібна нова інтерпретація. '
        'Оригінальний local-review/default залишається придатним для продовження роботи в GUI.', '']
    return '\n'.join(lines)


def main(output, replay=None):
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / 'snapshots'
    snapshots.mkdir()
    source_directory = AUDIT / 'local-review/default'
    sessions = {}
    local_hashes = {}
    for name in ('development-reviews.json', 'validation-reviews.json', 'annotation-progress.json', 'cursor.json'):
        raw = (gzip.decompress((replay/'snapshots'/f'{name}.gz').read_bytes()) if replay else
               (source_directory/name).read_bytes())
        (snapshots/f'{name}.gz').write_bytes(gzip.compress(raw, mtime=0))
        local_hashes[(source_directory/name).relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        if name.endswith('-reviews.json'):
            sessions[name.removesuffix('-reviews.json')] = json.loads(raw.decode('utf-8-sig'))
    mapping, all_rows = inputs()
    queue = read(AUDIT/'review-queue.json')
    locks = read(AUDIT/'input-locks.json')
    assert sha(AUDIT/'review-queue.json') == locks['queue_sha256']
    assert sha(SOURCE/'class-mapping.json') == locks['class_mapping_sha256']
    assert mapping['canonical_sha256'] == locks['canonical_sha256']
    for name, expected in locks['manifests'].items():
        assert name in ('development-manifest.json', 'validation-manifest.json')
        assert sha(SOURCE/name) == expected
    queue_ids = {r['record_id'] for r in queue['records']}
    records = {r['record_id']:r for r in all_rows if r['record_id'] in queue_ids}
    assert len(records) == len(queue['records'])
    for split, s in sessions.items():
        assert s['manifest_sha256'] == locks['manifests'][f'{split}-manifest.json']
        assert s['class_map_sha256'] == mapping['canonical_sha256']
        assert s['queue_sha256'] == locks['queue_sha256'] and s['protocol_version'] == PROTOCOL
        for a in s['annotations'].values():
            assert a['source_manifest_sha256'] == s['manifest_sha256']
    result, annotations = analyze(sessions, queue, mapping, records)
    overlay_hash = export_version(output/'human-overlay-v1.json', annotations, records, locks)
    write(output/'analysis.json', result)
    with (output/'reviewed-pairs.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['record_id','split','dataset','index','mid','category','original','reviewed'])
        for rid, a in sorted(annotations.items()):
            if a['status'] == 'reviewed':
                for i in a['review_scope']:
                    category = mapping['classes'][i]
                    writer.writerow([rid,records[rid]['split'],records[rid]['dataset'],i,category['mid'],
                        category['display_name'],records[rid]['original_annotation']['clip_states'][i],a['clip_states'][i]])
    with (output/'queue-status.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['record_id','split','dataset','status','comments'])
        for rid, row in sorted(records.items()):
            a = annotations.get(rid, {})
            writer.writerow([rid,row['split'],row['dataset'],a.get('status','not_saved'),a.get('comments','')])
    (output/'REPORT.uk.md').write_text(report(result), encoding='utf-8', newline='\n')
    input_paths = [AUDIT/'review-queue.json', AUDIT/'input-locks.json', AUDIT/'review-protocol.json',
                   AUDIT/'audit.py', AUDIT/'reviews.py', SOURCE/'class-mapping.json',
                   SOURCE/'development-manifest.json', SOURCE/'validation-manifest.json',
                   ROOT/mapping['canonical_path'], Path(__file__).resolve()]
    write(output/'provenance.json', dict(schema='human-annotation-review-analysis/v1',
        captured_at_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        dependencies='Python standard library; audit.py and reviews.py identified by SHA-256',
        initial_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        replay_of=str(replay) if replay else None, local_review_sha256=local_hashes,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in input_paths},
        overlay_sha256=overlay_hash, external_backup_confirmed=False))
    write(output/'SHA256.json', {p.relative_to(output).as_posix():sha(p)
        for p in sorted(output.rglob('*')) if p.is_file()})
    print(json.dumps(dict(reviewed=result['reviewed'], checked=result['counts']['checked'],
                          overlay_sha256=overlay_hash), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', type=Path)
    arguments = parser.parse_args()
    main(arguments.output, arguments.replay)
