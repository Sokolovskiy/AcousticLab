# Джерела, права та рішення

Перевірено 13.12.2026. Власний збір AcousticLab і нова ручна перевірка не виконувалися.
Приймаємо опубліковану людську розмітку з явним provenance, без вигаданої впевненості.

## RealDESED

[Видавець, Zenodo 20056072](https://zenodo.org/records/20056072),
[опис протоколу](https://arxiv.org/html/2607.16736v1),
[репозиторій авторів](https://github.com/fschmid56/RealDESED).
Автори: Florian Schmid, Paul Primus, Alexander Fichtinger, Tara Jadidi, Tobias Morocutti, Gerhard Widmer.

Реальні домашні сцени; люди позначали всі чутні події 15 цільових класів, включно з перекриттями.
Validation/test перевірені рецензентами; у train прийнято лише файли з `accepted` review.
Використано опублікований `annotations.csv` після review та majority vote; сирі рішення збережено окремо.
Більшість голосів може приховувати розбіжності: це еталон видавця, а не доказ абсолютної істини.
Creator ID відновлюється лише з `annotator_is_creator=True`; відсутні/неоднозначні IDs відхиляються.
Автор запису, а не довільний annotator/reviewer, визначає групу. Рекомендований поділ видавця збережено.

Аудіо й відповідні метадані мають пофайлову ліцензію CC0 або CC-BY з автором у `metadata.csv`.
Точний рядок прав/імені автора збережено у кожному прийнятому рядку та `acquired.json`.
Інша розмітка/метадані — CC BY 4.0; первинне формулювання міститься у `sources/zenodo-record.json`.
ZIP отримані через bounded HTTP Range; перевірено CRC32 кожного члена та локальний SHA-256.
Повні ZIP не отримувалися, тому publisher MD5 цілих архівів не заявляємо перевіреним.

`cutlery_dishes` і `wardrobe_drawer_open_close` — диз’юнктивні класи: вони не дають
двох Positive для конкретних об’єктів. `phone_ringing` охоплює також notifications, тому
не переноситься на Telephone bell ringing. `running_water` дає лише Water, а не Water tap.
Door/Water/Walk, footsteps/Keys jangling отримують лише Positive; відсутність вузької джерельної події
не доводить відсутність ширшого канонічного класу. Чотири дозволені Negative-проєкції
перелічені в `policy.json`; це область цільового протоколу, не повна розмітка 522 класів.
Мовлення заборонялося протоколом записування: цього недостатньо для автоматичного Speech Negative.

У первинній підготовці назви двох класів були надто буквально перенесені. Після читання
Appendix A `Data_Annotation_Guidelines.pdf` виправлено: `bell_ringing` означає саме дверний дзвінок
(включно з електронним) → Doorbell; `microwave` включає інші настільні кухонні прилади → Unknown
для Microwave oven. `keychain` не є вичерпною розміткою будь-яких ключів → Keys jangling тільки Positive.
Первинний зріз із неприйнятими проєкціями збережено окремо як draft; використовувати його для оцінювання не можна.
Інструкції та extraction збережено в `sources/Data_*_Guidelines.pdf` і відповідних `.txt`;
publisher MD5 і локальний SHA-256 — `source-documents.json`.

## AMI

[Офіційне завантаження](https://groups.inf.ed.ac.uk/ami/download/),
[опис корпусу](https://groups.inf.ed.ac.uk/ami/corpus/).
Атрибуція: AMI Consortium; Jean Carletta et al., «The AMI Meeting Corpus: A Pre-announcement», MLMI 2005.
Сигнали/транскрипти — CC BY 4.0; читабельний текст `sources/LICENSE-AMI.txt`.
Точні байти оригінальних LICENCE/README з архіву видавця збережено в `sources/additional-text-artifacts.json`;
читабельні копії нормалізовано лише за whitespace.
Використано public manual archive за URL `ami_public_manual_1.6.2.zip`; внутрішній README називає реліз 1.7
від 16.06.2014. Цю різницю назв збережено, не виправлено припущенням.

Лише `type=nonscenario`: природні зустрічі, а не сценарні рольові завдання.
За повним `meetings.xml` усі спільні `global_name` учасників об’єднано транзитивно;
із кожної компоненти взято найкоротшу повну зустріч. Тривалість використана лише для
обмеження ресурсів; вибір не залежить від класових міток або моделей.
Наявний allocator призначає цілі компоненти до частин без перенесення старих даних.
Спільні приміщення/обладнання можливі: speaker-disjoint групи не доводять незалежність усіх акустичних умов.

Conversation — clip-level Positive з походження природної багатосторонньої зустрічі.
Speech — Positive і часові сегменти `transcriber_start/transcriber_end`, що містять лексичні слова.
Автоматичні word-alignment timestamps не використано. Межі сегментів не є точними
межами окремих звукових подій; вони можуть включати короткі паузи. Для Conversation часові межі не вигадано.
README попереджає про проблеми timing у TS3009c, EN2002a/c та EN2003a: для вибраного EN2003a
всі часові проєкції вилучено, а clip-level мітки й оригінальні XML збережено.
Жодних Negative з транскриптів не виводимо.

## Інші перевірені кандидати

[MAESTRO Real](https://zenodo.org/records/7244360): природні сцени, але ймовірнісні soft labels
і походження від TUT 2016 створюють ризик історичного перетину. Не отримувався як аудіо,
не перетворювали soft labels на достовірні Positive/Negative підбором порога.
[DESED public eval](https://zenodo.org/records/4560759): сильні мітки та реальні YouTube-уривки;
у цьому етапі віддано перевагу первинним домашнім записам RealDESED з документованими creator IDs.
DESED audio не завантажувався. Спеціалізованих музичних корпусів не завантажено.
