"""Render the Ukrainian audit report from measured metadata artifacts."""
from audit import HERE, read


def main():
    audit = read(HERE/'annotation-audit.json')
    coverage = read(HERE/'coverage-report.json')
    text = f'''# Аудит достовірності розмітки, 13.12.2026

Автоматичну частину виконано для **{audit['records']}** записів версії
`non-music-20261213-v2`: 549 Development і 271 Validation. Ручна перевірка
AcousticLab: **0**. Акустична правильність розмітки залишається непідтвердженою.
Початковий HEAD: `1240a0422514a86b874a14725f4f5eff7a976711`.

## Виміряні результати

| Показник | Значення |
| --- | ---: |
| Positive / Negative / Unknown у перевірених частинах | 1197 / 435 / 426408 |
| Структурні помилки, дублікати подій, clip/event суперечності | {audit['structural_problems']} |
| Відхилення Negative від документованих правил | {audit['problematic_negatives']} |
| Некоректні активні mapped-інтервали | {audit['invalid_active_intervals']} |
| Попередження про сирі інтервали поза тривалістю | 27 |
| Семантичні неоднозначності, рядків issues | {audit['semantic_ambiguities']} |
| Усього попереджень / записів із попередженнями | 1197 / 794 |
| Черга ручної перевірки | {coverage['queue_records']} |
| Сумарна тривалість, с / хв | {coverage['duration_seconds']:.6f} / {coverage['duration_seconds']/60:.3f} |
| Категорій із вихідним Positive у черзі | {coverage['positive_classes']} |
| Людських перевірок | 0 |

1197 попереджень не означають 1197 помилкових міток. Одиниця обліку —
рядок доказу: на один запис може припадати декілька. Рівень `warning`
означає обмеження або кандидата на прослуховування; `error` — порушення
структури чи зафіксованої політики. Поточних `error` немає.

Розподіл: scope — 622, semantic_ambiguity — 494, provenance — 50,
source_interval — 27, temporal_precision — 4. CSV містить record_id,
split, джерело, індекс (де застосовно), докази, критичність і дію.

## Що встановлено й що залишається невідомим

Канонічні 522 індекси, MID, назви та порядок звірено з байтами canonical CSV.
Мітки перевірено відносно source labels і консервативних джерельних правил.
Перевірено Positive/Negative/Unknown, дублікати подій (з урахуванням speaker),
скінченність та межі інтервалів, походження активних TUT/RealDESED подій,
clip/event суперечності, Negative scopes, publisher review RealDESED.
Відсутність вузького класу не використовується як Negative ширшого предка.
Множинні різні тривалі події не вважаються дублікатами тільки через перекриття.

**27 сирих інтервалів:** 15 RealDESED і 12 TUT 2016 виходять за тривалість.
Вони вже не входять до активної mapped-розмітки батьківського корпусу.
Оригінальні координати збережені у source annotations, доказах CSV та
попередньому quarantine. Обрізання або заміни часових меж не виконано.

**Семантика:** невідображені washing_machine, mouse_click, drinking_sipping,
can_opening ESC-50, нееквівалентні/диз'юнктивні RealDESED labels та частина
вільного TUT словника залишаються невизначеними. TUT 2016 object/activity
labels cupboard, drawer, cutlery, dishes, microwave running позначено для
прослуховування відповідних канонічних подій. Наявна проєкція не є незалежним
доказом правильності; перевірка повторює політику та додає ці консервативні
зауваження. Повного акустичного або нового ontology-аудиту це не замінює.

**Походження:** ESC-50 має один цільовий label, а не повну розмітку фону;
LibriSpeech підтверджує читане мовлення походженням, але manifest не містить
самого тексту кожного utterance; FMA жанр треку не доводить жанр уривка.
FMA перевірено лише як уже наявні метадані; додаткової жанрової роботи немає.
AMI transcriber segments можуть містити паузи; Conversation часових меж немає.

`annotation-eligibility.json` відокремлює Positive, підтримані джерельною
політикою, індекси для ручного семантичного уточнення та протокольно обмежені
Negative. Це дозвіл на попередній source-label аналіз із явно зазначеними
обмеженнями, а не сертифікат акустичної достовірності. Для підтвердженої
AcousticLab оцінки потрібні людські рішення. Unknown виключаються з Negative.

## Джерельні протоколи

Використано заблоковані локальні документи, без нових завантажень:
`../independent_audio_dataset_20261213/SOURCES.uk.md`,
`../independent_audio_dataset_expansion_20261213/SOURCES.uk.md`,
`../non_music_expansion_20261213/SOURCES.uk.md`, `policy.json` того корпусу,
`sources/Data_Annotation_Guidelines.pdf.txt` (особливо Appendix A).
Хеші цих документів і історичних правил входять до protected-before.json.

| Корпус | Правило та обмеження |
| --- | --- |
| ESC-50 | Кураторський clip label; лише пряма/безпечна ширша Positive проєкція, жодних Negative |
| LibriSpeech | Speech, без Conversation та Negative; текст не підміняє прослуховування |
| TUT 2017 | Активні події лише car / people walking / people speaking; Negative лише Car / Walk у цільовому протоколі; точність часу не підтверджена |
| TUT 2016 | meta_full для Positive; Negative лише scene-specific meta target vocabulary; вільні object labels потребують слухання |
| RealDESED | Reviewed majority-vote; train має accepted review; bell_ringing = Doorbell; microwave включає інші прилади; phone_ringing включає notifications/vibration; диз'юнкції не розділяються на два Positive |
| AMI | nonscenario, Conversation і Speech; manual transcriber segments; жодних Negative; відомі timing warnings не відновлюються |
| FMA | Існуючі музичні метадані; без Negative та без ручної черги |

RealDESED Negative дозволені лише для Doorbell, Computer keyboard,
Toilet flush, Vacuum cleaner у документованому 15-target scope. Door, Water,
Keys jangling не отримують Negative через відсутність вужчої події.
Це залежить від повноти розмітки видавця, яка слуханням тут не доведена.

## Відбір черги

100 унікальних parent_recording_id; 66 Development, 34 Validation.
ESC-50 — 69, RealDESED — 10, LibriSpeech — 4, TUT 2016 — 13,
TUT 2017 — 3, AMI — 1. 73 записи до 10 с, 27 довших;
21 запис із Negative, 31 із semantic_ambiguity, 20 з перекриттями різних
канонічних подій. Перекриття визначено за джерельними інтервалами,
а не новим вимірюванням кількості чутних звуків.

Greedy відбір покриває нові dataset/split/source-category/class features,
короткі/довгі записи, неоднозначність, Negative та перекриття. Вага нового
корпусу — 100, ambiguous/negative/overlap — 10, інших ознак — 1; вартість
тривалості — `1 + duration/300`; жорсткий бюджет — 7200 с. SHA-256 із seed
`AcousticLab/annotation-quality/20261213/v1` вирішує рівні оцінки.
Після покриття ознак порядок визначає seed. Лише Development/Validation,
FMA виключено, природний музичний фон збережено. Моделі не використовуються.
10 записів детерміновано призначено для незалежного другого огляду.
Ця цільова черга не є випадковою репрезентативною вибіркою всього корпусу.

## GUI та версії

Повторно використано наявні annotate.py / annotate_expansion.py через окремий
підклас. Production UI та завершені дослідження не змінені. Перегляд черги,
waveform, spectrogram, playback/pause/seek, незмінні джерельні мітки,
редагування clip/event, scope, коментар, reviewer, status, дата і протокол
працюють у новому адаптері. Автозбереження кожні 5 с, при переході та закритті;
атомарні файли з історією before/after, provenance locks і cursor для resume.
Невалідний scope/interval або статус reviewed без reviewer, scope і підтвердження
повного прослуховування блокують збереження. Scope можна звузити й розширити;
не потрібно перевіряти всі 522 класи. Зміни поза scope заборонені.

Original source і canonical mapped розмітки залишаються в parent manifests,
заблокованих SHA-256; issues окремо; human decisions — лише local-review.
Експорт створює новий незмінний JSON overlay тільки для reviewed, прив'язаний
до parent/queue/class locks. Він містить усі стани для порівняння; застосовувати
лише review_scope та події цих класів, решту успадковувати від parent.
Файл не перезаписується; нове ім'я означає нову версію. Pending/flagged
до перевіреного overlay не входять. Аудіо не копіюється й не змінюється.

## Людські метрики та незавершені критерії

Confirmation/correction/rejection/ambiguous rate: **N/A**. Узгодженість: **N/A**.
Немає людських рішень; автоматичні GUI-тести не є людською валідацією.
`reviews.metrics()` рахує частки серед явно перевірених record-class пар:
confirmation — незмінний не-Unknown; correction — будь-яка зміна;
rejection — вихідний Positive, що став не-Positive; ambiguous — кінцевий Unknown.
Rejection може одночасно бути correction; частки не мають сумуватися до 1.
Збережено diff індексів; temporal diff доступний через before/after історію.
`reviews.agreement()` рахує observed agreement і Cohen's kappa для спільних
scope індексів двох різних reviewer; при відсутності пар або виродженні — N/A.
Незалежність другого огляду забезпечується окремими каталогами та організацією
роботи людей, не автоматичним доказом незалежності в програмі.

Очікується фактична участь людини, за можливості другого анотатора, та
розгляд розбіжностей. Ручна частина не оголошується завершеною.

## Перевірки та цілісність

10 нових unit/integration тестів; 34 model-free regression тести.
Чотири старі інтеграційні перевірки, що читають реальні dataset/holdout
annotations, не запускалися: вони поза дозволеним scope. Їх замінено новим
integration rebuild із guard проти читання holdout/dataset як JSON та
байтовою перевіркою попередніх файлів. Model/inference тести не запускалися.
Native й offscreen GUI smoke — шість немузичних корпусів; audio output
лише застосунку приглушено, системну гучність не змінено. Чернетки smoke
тимчасові й не додають людських результатів. Фінальний smoke:
`smoke-complete/gui-smoke-native.json`; screenshot збережено поряд.

`protected-before.json` блокує 1506 попередніх tracked файлів і локальних
моделей tflite/h5/pt/pth/onnx. `verify.py` звіряє їх після роботи, 69 locks
попереднього дослідження, чергу, карту та новий SHA256.json. Перевірено
SHA-256 аудіо всіх 820 дозволених записів. Для Holdout перевірено лише байти
файлів через існуючі locks: його анотації не парсилися, аудіо не відкривалося.
Контракт усіх п'яти Extended форматів збережений; інференс, навчання,
квантування, зміна порогів чи preprocessing не виконувалися.

Нові компактні артефакти залишаються у Git; local-review виключений через
персональні робочі сесії. Після завершення людиною export JSON і його SHA-256
слід додати окремим завданням. Локальні аудіо відновлюються за попереднім
excluded-artifacts manifest та source URL/SHA-256; незалежний backup
не підтверджено. Нових великих моделей/аудіо тут немає. Push не виконувався.
'''
    with (HERE/'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)


if __name__ == '__main__':
    main()
