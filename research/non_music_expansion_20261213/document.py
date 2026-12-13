"""Write the Ukrainian report from frozen measured manifests and test results."""
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/independent_audio_dataset_20261213'))
from core import read


def main():
    stats = read(HERE / 'dataset-statistics.json')
    before, after = stats['before'], stats['after']
    duplicate = read(HERE / 'duplicates-report.json')
    overlap = read(HERE / 'overlap-audit.json')
    metrics = read(HERE / 'metric-eligibility.json')
    intervals = read(HERE / 'interval-quarantine.json')['events']
    rows = read(HERE / 'dataset-manifest.json')['records']
    added = rows[before['records']:]
    tests = (HERE / 'tests.txt').read_text(encoding='utf-8-sig').strip()
    assert 'failed' not in tests.lower() and 'passed' in tests
    lines = [
        '# Немузичне розширення аудіокорпусу — 13.12.2026', '',
        f"Додано **{len(added)}** першоджерел: {dict(Counter(row['dataset'] for row in added))}. "
        f"Підсумок — **{after['records']}** записів. Обов’язкової кількості не встановлювали.", '',
        'Джерела, визначення подій і ліцензії: [SOURCES.uk.md](SOURCES.uk.md); команди відтворення: [README.uk.md](README.uk.md).', '',
        'Версія: `non-music-20261213-v2`. Батьківський зріз: `independent_audio_dataset_expansion_20261213/v2`. '
        'Усі попередні 1156 рядків збережено без зміни JSON-значень, аудіобайтів та split assignments. '
        'Попередніх досліджень не перезаписано. Початковий HEAD: `4a9141d3abf02469880cd7ca83fe53fb6721d49e`.', '',
        '## Фактичне порівняння до / після', '',
        '| Показник | До | Після |', '| --- | ---: | ---: |']
    for title, key in [('Першоджерела', 'records'), ('Відомі групи', 'independent_known_groups'),
                       ('Категорії з Positive', 'supported_classes'), ('Multi-label записи (канонічні Positive ≥ 2)', 'multilabel_records'),
                       ('Записи з прийнятими часовими анотаціями', 'timed_records'), ('Канонічні часові сегменти/події', 'mapped_events')]:
        lines.append(f'| {title} | {before[key]} | {after[key]} |')
    for state in ('Positive', 'Negative', 'Unknown'):
        lines.append(f"| {state} (пари запис–клас) | {before['states'][state]} | {after['states'][state]} |")
    lines.extend([f"| Класи з можливими метриками у визначеній джерельній області | {metrics['before_scoped_classes']} | {metrics['after_scoped_classes']} |",
                  f"| Класи з Positive і Negative в усіх трьох split у такій області | {metrics['before_all_split_classes']} | {metrics['after_all_split_classes']} |", '',
                  'Це облік анотацій, а не результати моделей. Positive/Negative достовірні в межах '
                  'людського протоколу джерела; додаткової перевірки AcousticLab слуханням не виконано. '
                  'Ручна перевірка AcousticLab: **0**. Unknown не використано як Negative.', '',
                  '| Загальна категорія (незмінний набір канонічних індексів) | До | Після |', '| --- | ---: | ---: |'])
    for item in read(HERE / 'general-category-coverage.json')['families']:
        if item['family'] not in ('Music', 'Musical instruments'):
            lines.append(f"| {item['family']} | {item['before']} | {item['after']} |")
    lines.extend(['', 'Сімейства повторюють точні індекси v2 для зіставності, тому не охоплюють усі можливі '
                  'побутові механізми. Повний облік усіх 522 виходів, включно з Door, Water, Doorbell, Keys jangling, '
                  'Toilet flush і Computer keyboard, — `class-coverage.csv/json`. Музичні записи й класи збережено; нових музичних корпусів немає.', '',
                  '## Часова розмітка та незалежні групи', '',
                  '| Split | Записи до → після | Групи до → після | Нові групи | Групи з часовими мітками до → після |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for split, item in overlap['splits'].items():
        lines.append(f"| {split} | {item['before_records']} → {item['after_records']} | {item['before_groups']} → {item['after_groups']} | {item['new_groups']} | {item['before_timed_groups']} → {item['after_timed_groups']} |")
    lines.extend(['', 'RealDESED: поділ видавця за авторами збережено; creator IDs отримано тільки з явного '
                  '`annotator_is_creator=True`, неоднозначні/відсутні IDs не прийнято. Вибір цілих авторських '
                  'груп — фіксований SHA-256 modulo 16, без використання класових міток. Train прийнято лише з '
                  'accepted review. У Validation/test усі опубліковані ground-truth анотації перевірені видавцем.', '',
                  'AMI: лише природні nonscenario meetings. За всіма метаданими корпусу об’єднано транзитивні '
                  'зв’язки спільних учасників. Одна найкоротша повна зустріч на компоненту; наявний allocator '
                  'розділяє компоненти. Уривки не видаються за нові незалежні першоджерела. Спільні кімнати/обладнання '
                  'залишають доменні залежності: це відсутність відомих перетинів груп, не доказ статистичної незалежності.', '',
                  'Conversation підтверджено на рівні повного запису; точних event boundaries для цього класу не заявляємо. '
                  'Speech отримує ручні transcriber segments з лексичними словами. Це межі мовленнєвих сегментів із '
                  'можливими короткими паузами, не forced-aligned word timestamps. EN2003a має попередження видавця '
                  'про timing: часові проєкції повністю відхилено, clip-level мітки та сирі XML збережено.', '',
                  f"У temporal-карантині **{len(intervals)}** проєкцій, включно з попередженнями видавця та числовими порушеннями меж. "
                  'Жодних інтервалів не обрізали й не підміняли розрахованими межами. Повний перелік — `interval-quarantine.json`.', '',
                  'Final Holdout не слухали й не використовували для інференсу, порогів, навчання, вибору моделей '
                  'або контрприкладів. Відбір і mapping не оптимізували за ним. Виконано цілісність, пошук витоків '
                  'і запитаний агрегований облік анотацій.', '',
                  '## Область Positive, Negative і майбутніх метрик', '',
                  'RealDESED має вичерпну людську розмітку тільки 15 target classes. Прямі й ширші Positive '
                  'перенесено явно через `policy.json`; невідповідні класи лишилися Unknown. `cutlery_dishes` '
                  'не дає двох позитивів; `running_water` не стає Water tap; `phone_ringing` включає notifications '
                  'і не стає Telephone bell ringing. Відсутність вузького target не дає Negative для широкого предка.', '',
                  'Дозволені Negative лише для чотирьох точних проєкцій нижче. `microwave` за Appendix A '
                  'включає інші прилади й залишається Unknown для Microwave oven; `bell_ringing` означає Doorbell. '
                  'Відхилений підготовчий зріз збережено в `draft-before-guideline-review/`; фінальний корпус — у корені. '
                  'Позначення P/N — кількість записів '
                  'із підтвердженою присутністю/відсутністю в target-протоколі RealDESED. Усі інші джерела та Unknown '
                  'не розширюють знаменники цих метрик.', '',
                  '| Канонічний клас | Development P/N | Validation P/N | Holdout P/N |', '| --- | ---: | ---: | ---: |'])
    for item in metrics['realdesed_classes']:
        values = [f"{item['by_split'][split]['Positive']}/{item['by_split'][split]['Negative']}" for split in ('development', 'validation', 'holdout')]
        lines.append('| ' + item['display_name'] + ' | ' + ' | '.join(values) + ' |')
    lines.extend(['', 'Precision/Recall/F1/AP математично можливі лише на known-label піднаборі відповідного '
                  'джерельного протоколу після фіксації одиниці оцінювання та правил подій. Наявність обох '
                  'станів не гарантує достатньої статистичної потужності; support за незалежними групами — '
                  '`metric-eligibility.json`. Старі 8 scoped TUT-класів залишаються у своїй області. '
                  'Реальні метрики моделей не обчислювалися; необмежених метрик для всіх 522 класів немає.', '',
                  '## Історичні перетини, артефакти та перевірки', '',
                  f"Звірено **{duplicate['historical_references']}** історичних/батьківських аудіопосилань за SHA-256; "
                  f"нових кандидатів **{duplicate['candidates']}**, прийнято **{duplicate['accepted']}**, "
                  f"карантин записів **{len(duplicate['quarantine'])}**. Кореляційних порівнянь: **{duplicate['correlation_comparisons']}**.", '',
                  'Використано попередній native PCM hash і mean-spectrum top10 retrieval (поріг 0,95), '
                  'із наявною стабільною кореляцією невироджених вікон (0,985). Порогів не підбирали на нових даних. '
                  'Будь-який підтверджений дубль карантинує всю споріднену нову групу. Retrieval approximate: '
                  'часткові перетини, інші кодеки, швидкість, фонові домішки та reuploads можуть приховати копії. '
                  'Recall пошуку не виміряно. Невідомий pretraining та архівні джерела без надійних IDs '
                  'не дозволяють заявити абсолютну історичну незалежність.', '',
                  'Збережено версійовані full/split manifests, canonical map, policy, усі сирі source labels/events, '
                  'поіменну атрибуцію/ліцензії, залежності, SHA-256 та перелік виключених великих файлів. '
                  'Архіви RealDESED перевірені через member CRC32 та локальний SHA-256, не через MD5 цілого ZIP. '
                  'AMI отримано цілими оригінальними WAV. Незалежної резервної копії немає. '
                  'Неповні кеші з перерваної підготовки збережені локально як `.interrupted` і не використовуються.', '',
                  'Команда перевірок:', '', '```powershell',
                  '.venv/Scripts/python.exe -m pytest research/non_music_expansion_20261213/test_non_music.py -q',
                  '.venv/Scripts/python.exe -m pytest research/independent_audio_dataset_expansion_20261213/test_expansion.py -q',
                  '.venv/Scripts/python.exe -m pytest research/independent_audio_dataset_20261213/test_tooling.py -q',
                  '```', '', '```text', tests, '```', '',
                  'Набори запускаються окремими процесами: перший спільний запуск дав 37 passed / 1 ImportError '
                  'через однакові назви legacy-модулів і зміну sys.path у старих тестах. Цей журнал збережено '
                  'як `tests-combined-initial.*`; жодного тесту не пропускали. Фінальні окремі прогони наведені вище.', '',
                  '`verify.py` звіряє всі аудіобайти, незмінні старі рядки, 522 індекси/MID/назви/порядок, '
                  'split manifests, відсутність відомих group/parent/PCM-конфліктів та 1436 захищених файлів, '
                  'зокрема 68 файлів моделей. Підсумок — `verification.json`. Повний model regression не запускався, '
                  'оскільки завдання прямо забороняє інференс; усі релевантні model-free тести виконано без обходу.', '',
                  '## Невиконані критерії та обмеження', '',
                  '- Немає нового різноманітного природного корпусу з надійною сильною розміткою; support Environmental/Animal не збільшився.',
                  '- Широке промислове/транспортне механічне покриття не розширено; додані переважно домашні прилади, предмети й офісні дії.',
                  '- Conversation має лише сім незалежних першоджерел та clip-level Positive, без Negative чи точних меж Conversation; репрезентативності широких соціальних умов немає.',
                  '- Повної достовірної multi-label розмітки всіх 522 класів, незалежної ручної перевірки AcousticLab, доведеної абсолютної незалежності та незалежного backup немає.',
                  '- Малий support окремих класів/груп обмежує стабільність майбутніх метрик; відсутні стани у split не компенсували синтетичними даними чи довільними негативами.', '',
                  'Моделі, production configuration і застосункові параметри незмінні. Інференс, навчання '
                  'та квантування не виконувалися. Push не виконано. Окремий Git-коміт і фінальний status '
                  'наводяться у фінальному повідомленні; commit hash не вписується всередину власного коміту.', ''])
    with (HERE / 'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))


if __name__ == '__main__':
    main()
