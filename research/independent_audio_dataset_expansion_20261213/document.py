"""Render Ukrainian reports from measured manifests and completed checks."""
import json
from pathlib import Path

from build import HERE, read
DATA=HERE/'v2' if (HERE/'v2/dataset-manifest.json').exists() else HERE


def save(name, content):
    with (HERE/name).open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(content.strip()+'\n')


def main():
    statistics=read(DATA/'dataset-statistics.json')
    before,after=statistics['before'],statistics['after']
    coverage=read(DATA/'class-coverage.json')
    duplicates=read(DATA/'duplicates-report.json')
    quality=read(DATA/'annotation-quality.json')
    comparison='\n'.join(f'| {title} | {before[key]} | {after[key]} |' for title,key in [
        ('Унікальні відомі першоджерела','known_parent_ids'),('Відомі групи','independent_known_groups'),
        ('Тривалість, с','duration_seconds'),('Класи з Positive','supported_classes'),
        ('Multi-label записи','multilabel_records'),('Записи з часовими подіями','timed_records'),
        ('Події з канонічним mapping','mapped_events'),('Ручна перевірка AcousticLab','manually_reviewed')])
    state_rows='\n'.join(f"| {state} | {before['states'].get(state,0)} | {after['states'].get(state,0)} |" for state in ('Positive','Negative','Unknown'))
    bucket_rows='\n'.join(f"| {key} | {coverage['buckets_before'][key]} | {coverage['buckets_after'][key]} |" for key in coverage['buckets_before'])
    family_rows='\n'.join(f"| {item['family']} | {item['before']} | {item['after']} |" for item in read(DATA/'general-category-coverage.json')['families'])
    eligible='\n'.join(f"- {item['name']}: {item['positive']} Positive, {item['negative']} Negative; split support — `annotation-quality.json`." for item in quality['metric_eligible'])
    save('REPORT.uk.md',f'''
# Розширення незалежного аудіокорпусу, 13.12.2026

Фактичний корпус: **{after['records']} першоджерел**, додано **{after['records']-before['records']}**.
Отримано {duplicates['acquired']} кандидатів; карантин: {len(duplicates['quarantine'])}.
Мінімальна ціль 1000: **{'виконано' if after['records']>=1000 else 'не виконано'}**.
Склад після аудиту: `{json.dumps(after['corpora'],ensure_ascii=False)}`.
Це підготовка даних; інференс, навчання, квантування й обчислення метрик моделей
на новому корпусі не виконувалися. Контракт Extended 522 і параметри застосунку незмінні.
Остаточна версія — **v2/**; первинний зріз v1 у корені збережено окремо.
Після уточнення пріоритету музичні джерела не завантажувалися: вже отримані
FMA записи залишено, додаткові ресурси спрямовано на дім і житлові вулиці TUT 2016.
Цей пріоритет зафіксовано в AGENTS.md. Мінімального support музичних класів немає.
Назви manifests, статистики, coverage, annotation-quality, duplicates та overlap
нижче стосуються каталогу `v2/`; історичний код і первинні джерельні документи —
у корені цього етапу. У v1 лишилося 1129 джерел; усі його призначення теж збережено.

## Порівняння виміряних показників

| Показник | До | Після |
| --- | ---: | ---: |
{comparison}
| Кількість корпусів | {len(before['corpora'])} | {len(after['corpora'])} |
{state_rows}

Development / Validation / Final Holdout до: `{before['splits']}`; після: `{after['splits']}`.
Усі попередні 677 записи та їхні поля/призначення збережено дослівно як JSON-значення.
Попередні manifests не перезаписувалися. Нові manifests мають version
`expansion-20261213-v2` і SHA-256 батьківського v1 manifest; v1 посилається на початкові 677.
Ціль 40/20/40 застосована до цілих нових груп; точні частки не гарантовані.
Final Holdout закритий у GUI; його не використовували для інференсу або розробки.
Хешування/пошук копій усіх вхідних файлів виконано лише для цілісності та розмежування джерел.

## Покриття

| Позитивний support класу | Класів до | Класів після |
| --- | ---: | ---: |
{bucket_rows}

Повна таблиця всіх 522 класів із MID, індексом, назвою, P/N/U та support за
кожною частиною: `class-coverage.csv` і `class-coverage.json`.
Канонічна карта скопійована без змін; нові прямі відповідності — `source-class-mapping.json`.
Мітки FMA Music та п’ять точних жанрових відповідностей спираються на каталог
музичних записів і кураторський genre_top. Жодних міток інструментів або голосу
з жанру не виводили; неописані класи залишили Unknown.

| Загальна категорія | Записів до | Записів після |
| --- | ---: | ---: |
{family_rows}

Це об’єднання явно перелічених канонічних класів, а не повна оцінка сімейств
або розмітка акустичних сцен. Конкретні індекси — `general-category-coverage.json`.
Повноцінного покриття всіх 522 класів немає.

![Покриття](v2/figures/coverage.png)
![Розподіли](v2/figures/distributions.png)

## Якість розмітки та часові події

Оригінальні метадані/події збережено окремо від канонічних у
`source_original_annotation`; mapped P/N/U й mapped події — в `original_annotation`.
Додатковий `human-reviewed-annotations.json` порожній, ручна перевірка — 0.
Впевненість не вигадувалася: `annotation_confidence=null`.
Попередні ESC-50 поля залишилися в попередньому форматі для незмінності.

Сирих часових подій: {after['original_events']}; канонічних: {after['mapped_events']};
неперенесених до канонічних часових подій: {quality['unmapped_events']}. Сирі події не видалено.
Перекривних пар mapped-подій: {after['overlapping_event_pairs']}.
Кожен mapped onset/offset перевірено на скінченність, порядок і межі фактично
декодованого аудіо. Мапінг: car → Car, people walking → Walk, footsteps,
people speaking → Speech. children / large vehicle / brakes squeaking залишено
без canonical mapping: неоднозначне семантичне зіставлення.
Цей короткий словник стосується TUT 2017. Для TUT 2016 використано повні
людські `meta_full`; додатковий словник — `v2/supplement-source-mapping.json`.
Поточний піднабір не забезпечує різноманітного перевіреного temporal support
для всіх класів. TUT 2016 додає короткі/переривчасті побутові події, тривалі
природні фони й перекриття. Розподіл тривалості подій — `v2/event-statistics.json`.
Вихідні класи сирих подій не підмінено. `v2/interval-quarantine.json` містить
канонічні кандидати з межами за тривалістю аудіо: вони не обрізалися автоматично,
збережено лише достовірну clip-level присутність; сирі інтервали не змінено.
`v2/source-interval-audit.json` перевіряє також unmapped та відхилені джерела.
Точність самих часових меж слуханням AcousticLab не перевірена.

Negative дозволено для відсутніх Car/Walk у TUT 2017 та точних цільових
класів відповідної сцени TUT 2016 (див. `v2/supplement-source-mapping.json`) за
документованим протоколом усіх чутних подій. Це твердження про анотацію
в конкретному протоколі, а не фізичну відсутність нечутного джерела.
Для Speech негативи не створювалися: клас children включає також дитяче мовлення.
Single-label ESC/LibriSpeech не перетворені на повністю розмічені multi-label записи.

### Придатність майбутніх метрик

{eligible}

Для цих класів можливі Precision, Recall, F1 і AP **лише на повністю
анотованому TUT піднаборі у відповідній області та одиниці оцінювання**,
після фіксації clip/event protocol. Позитивні ESC мітки не розширюють область
достовірних негативів. Support надто малий для стабільних загальних висновків.
TUT тримається однією групою, тому не має незалежного support в усіх трьох частинах.
Для інших класів Unknown не можна вважати Negative; необмежені Precision/F1/AP
та вичерпний Recall обґрунтувати не можна. Фактичні метрики моделей не обчислювалися.

## Незалежність, дублікати та відтворюваність

Розширено historical source inventory: кореневий `historical-sources.json` та
версійоване `v2/historical-inventory-extension.json` з IDs, групами, частинами й ролями нових джерел.
Перевірено {duplicates['historical_references']} історичних/попередніх аудіопосилань,
зокрема 677 попередніх джерел. Окремо звірено оригінальні байти та заголовки
6084 повторно використаних кешів: `historical-cache-verification.json`.
Нові parent IDs просторів fma/librispeech/tut не ототожнювалися з числовими Freesound IDs.
SHA-256 файлу, native PCM hash, спектральний top10-пошук і кореляція повторно
використані. Кореляційних порівнянь v1: {duplicates['correlation_comparisons']}.
Діагностика трьох прапорців v1 виявила числові хибні спрацьовування: від’ємна
через округлення variance на ділянках тиші дає нульовий denominator і штучне 1.0.
Це не три підтверджені дублікати. Їх консервативний карантин v1 збережено;
`duplicate-validation.json` містить незалежну перевірку, максимальна кореляція
на невироджених вікнах становить 0.048–0.067. Для нових TUT 2016 прапорців
додано окремий guard `duplicate_diagnostics.py`; історичний core не змінено.
У карантині залишено оригінали; відхилені записи не враховано як розширення.
Точні причини й збіги — `duplicates-report.json`; межі аудиту — `overlap-audit.json`.

Тести підтверджують gain/polarity/shift та вкладений уривок, а також документують
пропуски часткового перекриття і сигналів коротших за 1 с. Recall retrieval top10
на реальних даних не виміряно; важкі кодеки, зміни швидкості й фонові домішки
можуть приховувати копії. Абсолютну незалежність від AudioSet pretraining,
невідомих reuploads або первинних сесій не заявляємо. Архівне історичне аудіо,
не представлене в loose-file кеші, покривається лише доступними IDs/хешами.

Відомі споріднення об’єднано транзитивно: FMA artist/album, LibriSpeech
speaker/book/chapter. TUT обох років об’єднано цілком через невідомі сесії;
нові споріднені записи успадковують Development без переміщення старих.
Відомі групи — це консервативні компоненти, а не доведена статистична незалежність.
Конфлікти заморожених груп підлягають карантину; старі призначення не змінюються.

Аудіо, архіви, великі вихідні metadata та кеші виключено з Git.
Шляхи, SHA-256, розміри, призначення, відновлення та backup status —
`excluded-artifacts.json`; умови джерел — `SOURCES.uk.md`, `ATTRIBUTION.uk.md`.
Незалежна резервна копія **не підтверджена**. Локальні hardlinks повторно
використовують незмінні ESC байти; це не нові першоджерела і не backup.
FMA перевірено через ZIP member CRC + локальний SHA-256, не повний SHA архіву.
У частини FMA назв ліцензій версію не вказано; невідоме значення збережено.

## Перевірки й невиконані критерії

Regression: 146 passed; попередній dataset tooling: 15 passed.
Нові unit/integration: **13 passed**, див. `v2/tooling-final.txt` та XML.
Нативний Windows GUI smoke: **PASS**, `v2/gui-smoke-native.json` та screenshot.
Offscreen smoke також пройшов функціонально, але його шрифти не відобразилися;
перевірка читабельності виконана на нативному screenshot.
Smoke перевіряє завантаження, waveform/spectrogram, playback/pause/seek,
збереження pending, часові події та блокування Holdout; це не ручне слухання.
Моделі та попередні дослідження звіряються з `protected-before.json` у `verify.py`.
Початковий зріз містить 1320 захищених файлів; дозволена зміна лише `AGENTS.md`
за прямим уточненням користувача, очікуваний новий хеш — `authorized-changes.json`.
Фінальна перевірка підтвердила незмінність усіх **68 файлів моделей** у цьому зрізі.
П’ять підтверджених точних повторів і три консервативні числові false positives
розмежовано у `v2/quality-summary.json`. Із 958 неперенесених сирих подій 6
пропущено через межі аудіо, 952 не мають прийнятого семантичного mapping.
Загальний підсумок перевірки й commit workflow — фінальне повідомлення та журнали.

Не виконано: ручна перевірка; Conversation; широке репрезентативне
розширення офісних/механічних/тваринних сцен; повні multi-label
негативи для 522 класів; незалежна резервна
копія; абсолютна історична незалежність; репрезентативне покриття усіх класів.
Чотири досліджені, але не отримані як аудіо корпуси не зараховано до обсягу.
Ціль обсягу не підміняє ці прогалини. Крок наступного етапу — людська
перевірка Development/Validation та цільовий пошук корпусів із документованими
Conversation/побутовими/природними/механічними часовими мітками без доступу до Holdout.
Musical instrument не отримав підтвердженого support; відповідно до уточненого
пріоритету це зафіксована прогалина без плану спеціалізованого музичного збору.
''')
    save('README.uk.md','''
# Незалежний аудіокорпус: розширення 13.12.2026

Результат і всі обмеження — [REPORT.uk.md](REPORT.uk.md). Джерела та права —
[SOURCES.uk.md](SOURCES.uk.md), [ATTRIBUTION.uk.md](ATTRIBUTION.uk.md).
Це підготовка корпусу для YAMNet Extended 522 без нового інференсу.
Первинні невеликі документи/анотації джерел збережено byte-exact у
`sources/text-artifacts.json` із SHA-256 кожного файла, включно з оригінальними
CRLF та пробілами. `source_texts.py` відновлює їх до локальних шляхів без
перезапису; `verify.py` автоматично перевіряє/відновлює цей контейнер.
Остаточний зріз — `v2/`; незмінний початковий v1 збережено в корені цього етапу.
Пріоритет із AGENTS.md: повсякденні, природні, побутові, людські та механічні
звуки. Спеціалізовані музичні корпуси більше не завантажуються; вже наявні
FMA записи й природний музичний фон залишені. Музичні класи залишаються у 522.

## Вхідні й вихідні дані

Батьківський етап `../independent_audio_dataset_20261213/` не змінюється.
`v2/dataset-manifest.json` містить старі 677 рядків та прийняті нові першоджерела;
split manifests у `v2/` мають версію `expansion-20261213-v2`. Канонічна карта незмінна.
Сирі/канонічні/людські анотації розмежовані; джерельні мітки не є ручною
перевіркою AcousticLab. Нерозмічені класи — Unknown.

Команди з кореня репозиторію, середовище `.venv` та `dependencies-lock.txt`:

```powershell
.venv/Scripts/python.exe research/independent_audio_dataset_expansion_20261213/verify.py
.venv/Scripts/python.exe research/independent_audio_dataset_expansion_20261213/restore.py
.venv/Scripts/python.exe research/independent_audio_dataset_expansion_20261213/annotate_expansion.py
.venv/Scripts/python.exe -m pytest research/independent_audio_dataset_expansion_20261213/test_expansion.py -q
```

GUI повторно використовує попередній `AnnotationWindow` через окремий адаптер:
імпорт подій, provenance і CSV-експорт; історичний код не змінено.
Стандартний запуск відкриває лише Development/Validation. Reviews зберігаються
локально окремо, ніколи не змінюють manifests; для статусу reviewed потрібен reviewer.
Після зміни manual annotations результати цього замороженого звіту не оновлюються
автоматично — потрібен новий версійований зріз.

## Відтворення та збереження

`acquire.py` збережено як історичний код першого зрізу; його музичний entrypoint
заблоковано після уточнення пріоритету. `build.py` повторно використовує
історичні inventory/core/cache. `acquire_household.py` і `extend_household.py`
отримують та додають немузичні TUT 2016 дані, не перезаписуючи v1.
Для нового запуску потрібен **окремий каталог**, початковий HEAD і незмінні
батьківські результати/кеші; скрипт не перезаписує готовий dataset manifest.
Існуючі великі `sources/tracks.csv` та аудіо не зберігаються у звичайному Git.
`restore.py` відновлює відсутнє прийняте аудіо за заблокованим SHA-256; доступність
серверів у майбутньому не гарантована. На наявних файлах виконується перевірка.
`summarize.py` та `document.py` створюють нові результати лише один раз.
Для графіків застосовано попередні plotting deps, версії — `plot-requirements.txt`.
PDF EULA прочитано pypdf 6.4.1 в ізольованому локальному deps; ваги не завантажувалися.
`SHA256.json` блокує компактні результати/код/ліцензії; `v2/excluded-artifacts.json`
описує великі локальні файли. Незалежний backup не підтверджено.

Тести: основний regression `tests/`, попередній `test_tooling.py`, новий
`test_expansion.py`; GUI smoke запускається `gui_smoke.py`, приглушує лише
власний аудіовихід і автоматично закривається. Системна гучність не змінюється.
Нативний smoke запускається з `--native`; фінальний результат —
`v2/gui-smoke-native.json`. Offscreen screenshot має проблему шрифтів,
тому читабельність підтверджено окремим нативним запуском.
Інференс regression-тестів застосовується лише до їхніх старих fixtures;
новий корпус і Final Holdout у model evaluation не передаються.
''')
    save('ANNOTATION_QUALITY.uk.md',f'''
# Якість анотацій

Кількісні дані: `annotation-quality.json`, `class-coverage.json`.
Ручна перевірка AcousticLab: 0/{after['records']}. Статус усіх записів pending.
Первинні анотації, канонічний mapping і порожній human-reviewed store розділено.
{after['original_events']} сирих подій → {after['mapped_events']} mapped;
{quality['unmapped_events']} залишено без припущень про canonical labels.
Часові інтервали виміряної тривалості валідні, але не перевірені слуханням.

{eligible}

Ці класи придатні лише для умовних метрик на TUT у його цільовому словнику;
незалежного support за всіма частинами немає. Для решти класів не вистачає
достовірних негативів. Unknown маскується, а не перетворюється на Negative.
Детальний протокол, семантичні обмеження та прогалини — `REPORT.uk.md`.
''')


if __name__=='__main__':
    main()
