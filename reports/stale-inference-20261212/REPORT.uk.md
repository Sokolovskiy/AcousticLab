# Відхилення застарілих асинхронних результатів

Дата: 12 грудня 2026 року. Початковий HEAD: `64cd6a5f8cce066d76debe2a2b28580568ce2152`.
Початкове робоче дерево чисте; сторонніх незакомічених змін не було. Повідомлення коміту: `fix: reject stale asynchronous inference results`. Push не виконується. Hash створеного коміту та фінальний Git status наведено в супровідному повідомленні після commit.

## Першопричини обох дефектів

FileSource зберігав epoch лише як локальну змінну потоку декодування. `seek()` лише ставив позицію в чергу, тому UI не мав актуальної ідентичності нового контексту до наступного декодованого блока. `receive()` перевіряв epoch лише для CaptureSource.

Вимкнення панелі змінювало `worker.enabled` та очищувало pending queue. Уже запущений predict не скасовувався, а сигнал, переданий у Qt event queue, вже не належав worker queue. Після швидкого повторного ввімкнення перевірки одного enabled недостатньо: старий результат знову виглядав допустимим. Крім того, старий receive записував відхилені capture/stop результати до traces та міг оновити журнал порогів до перевірки актуальності.

## Попередня поведінка

Старий file interval після seek міг замінити latest, таблицю та mel. Queued result вимкненої панелі міг встановити ACTIVE. Початкові докази збережено без редагування у `research/classification_error_audit/`, зокрема characterization tests і журнали попереднього аудиту.

## Реалізоване виправлення

- `FileSource.epoch` починається з 0 й збільшується синхронно при кожному запиті seek під наявним lock. Декодер бере pending seek і відповідний epoch разом. Кілька об'єднаних seek можуть пропустити номери epoch; це коректно, вони ніколи не повертаються назад. Блок, який читався до seek, зберігає старий epoch та буде відхилений.
- Worker фіксує generation під час submit разом із незмінним AudioWindow. Зміна enabled збільшує generation й очищує pending queue під коротким lock. Predict працює поза lock. Повернений Prediction отримує generation запиту, а не покоління на момент завершення. Старі результати та помилки попереднього покоління не публікуються worker. Якщо перемикання відбулося після перевірки worker або сигнал уже у Qt queue, остаточний захист виконує receive.
- Панель зберігає processing_generation; Start синхронізує його з новим worker. Toggle синхронізує його з worker або змінює локально за відсутності engine. Панелі мають незалежні покоління, а новий Start — окрему session.
- Receive відхиляє неправильну session, stopped/stop-pending, невідому модель, disabled панель, старий generation, file epoch або capture epoch/activity **до** будь-якого запису журналу, latest, таблиць, mel, traces чи стану панелі. Для прийнятого capture-результату наявне оновлення capture display виконується після guard, перед відображенням нового результату.

Нейромережевий predict, frontend, параметри window/hop, threshold profiles, ваги та карти класів не змінено. Поле generation — лише транспортний контекст Prediction. Історичний Prediction у панелі при disable залишається збереженим, як і раніше; нові результати його не змінюють, DISABLED зберігається.

## Схема життєвого циклу результату

```mermaid
flowchart TD
 A[Start: нова session] --> B[AudioBlock із source epoch]
 B --> C[AudioWindow без зміни PCM]
 C --> D[Submit: зафіксувати generation worker]
 D --> E[Predict поза lock]
 E --> F[Prediction із generation запиту]
 F --> G{Worker: enabled, generation, stop}
 G -->|актуальний| H[Qt queued signal із session]
 H --> I{Receive: session, stop, enabled, generation, source epoch/activity}
 I -->|актуальний| J[Журнал, latest, панель, score table, mel, traces]
 G -->|застарілий| K[Відхилення]
 I -->|застарілий| K
 L[Seek: негайно збільшити epoch] --> I
 M[Disable/Enable: збільшити generation] --> G
 M --> I
```

## Змінені файли

- `src/audio.py`: оприлюднений epoch і його фіксація при seek.
- `src/engine.py`: generation запиту, синхронізація enabled/submit, відхилення старого завершення.
- `src/models/base.py`: поле generation з початковим значенням 0.
- `src/ui/widgets.py`: покоління панелі.
- `src/ui/main_window.py`: синхронізація поколінь та ранні guards.
- `tests/test_stale_inference.py`: 14 детермінованих regression cases.
- `tests/test_baseline_recovery.py`, `tests/stale-inference-reference.json`: актуальні SHA двох дозволених до зміни файлів та додаткова AST-перевірка незмінності всього Engine, CaptureSource, WindowBuffer, AudioBlock, AudioWindow, LatestQueue, input_devices.
- Новий каталог `reports/stale-inference-20261212/`: цей звіт, код GUI smoke та integrity verification, SHA-256 manifests, фактичні версії залежностей, XML/text результати й знімок GUI. У нових текстових журналах нормалізовано закінчення рядків і прибрано кінцеві пробіли; результати та діагностика збережені.

Історичний `tests/baseline-reference.json` не змінено. Новий manifest явно пов'язує попередні SHA з поточними. Перевірки числових frozen outputs, frontend, профілів, моделей і попередніх evidence залишаються чинними. Це явне оновлення актуального контракту двох lifecycle-файлів, а не пропуск baseline test.

## Regression tests

Synthetic predictions мають контрольовані score, epoch, generation та completion timestamps. Перевіряються звичайний результат; seek до завершення інференсу, включно з проміжком до читання нового блока; кілька seek і старий результат після нового; decoder з об'єднаними seek; disable in-flight; явно queued Qt signal; три швидкі disable/enable; новий результат після enable; дві незалежні панелі; фактичні методи Stop/Start з контрольованими engine/source; попередня session; microphone/loopback із застарілим epoch або idle activity. Реальні worker-тести керуються threading.Event; окремий тест проводить queued signal реального worker через toggle_model та receive.

Snapshot перевіряє latest, prediction, state/top1/timing/completed_times, score table, Classes, mel bytes, class curve, traces, effective thresholds та байти журналу. Після відхилення жоден із цих станів не змінюється. Старий generation відхиляється також після прийняття нового.

## Результати перевірок

- Остаточний повний актуальний suite: **146 passed**, 66 warnings; `verified.txt`, `verified.xml`. Warnings походять із наявних залежностей.
- Нові тести окремо: **14 passed**; `targeted-final.txt`, `targeted-final.xml`.
- Попередній запуск до оновлення baseline-контракту: 144 passed / 1 failed через SHA всього audio.py; журнал `regression.txt` збережено. Після оновлення контракту: 145 passed; `regression-final.txt`. Після додавання інтеграційного worker/Qt regression — остаточні 146.
- Незмінені історичні characterization tests: **4 passed / 2 failed**; `historical.txt`, `historical.xml`. Disabled test очікує дефектне прийняття late result. File test створює FileSource через `__new__` без epoch, тому тепер завершується AttributeError. Ці історичні тести не позначено xfail, не редаговано й не приховано; нові тести створюють повноцінний FileSource та перевіряють виправлену семантику.
- GUI smoke: **PASS**, native Qt platform `windows`, усі 6 вкладок, disable/enable, відхилення старого та прийняття нового результату, закриття. `gui-smoke.txt`, `gui-smoke.png`. Знімок переглянуто; production layout не змінено. Інтеграційний GUI/file pipeline з реальним адаптером також входить до повного suite.
- Integrity: **2379 захищених файлів незмінні**, з них **1815 research-файлів**; **30 моделей registry** перевірено за pinned SHA-256. Єдина навмисна зміна серед before-snapshot — актуальний baseline test; його початковий SHA додатково звірено з початковим HEAD. П'ять цільових production-файлів виключено зі snapshot; їхні кінцеві SHA записано окремо. Попередні tracked evidence та значущі локальні артефакти охоплено списком попереднього аудиту плюс початковим git ls-files. Результат: `integrity.json`.
- Diff переглянуто. Перевірка whitespace враховує CRLF у вже наявному main_window.py: `git -c core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol diff --check`; аналогічно для cached diff. Звичайний diff --check інтерпретує CR у цьому історичному файлі як trailing whitespace; формат рядків збережено.

## Відтворення

З кореня репозиторію, у наявному середовищі Python 3.11.9:

```powershell
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe -m pytest -q tests/test_stale_inference.py
.venv/Scripts/python.exe -m pytest -q research/classification_error_audit/test_ui_diagnostics.py
.venv/Scripts/python.exe reports/stale-inference-20261212/gui_smoke.py
.venv/Scripts/python.exe reports/stale-inference-20261212/verify.py
```

Третя команда навмисно демонструє несумісність історичних тестів із виправленою реалізацією, очікуваний exit code 1. Для нового запуску збережіть нові журнали окремо. `environment.txt` містить фактичний pip freeze; кореневі requirements/lock не змінено, залежності не встановлювалися. `protected-before.json`, `integrity.json`, `output-sha256.json` забезпечують перевірюваність байтів. Повторний verify перезаписує лише підсумкові manifests цього виправлення.

## Відомі обмеження

Апаратні аудіовимірювання не виконувалися: GUI smoke та нові regressions використовують synthetic data; file integration використовує контрольований файл. Це не вимірювання фізичного мікрофона чи WASAPI-пристрою. Частоту race у реальному користуванні не оцінювали.

Інференс, що вже працює, фізично не переривається: його застарілий результат відхиляється. Для захисту контексту використано короткі locks на метадані та чергу, без очікування predict у UI thread, без sleep чи затримок як способу усунення race. Незалежний backup старих виключених артефактів не створювався; чинні обмеження baseline artifacts залишаються актуальними.
