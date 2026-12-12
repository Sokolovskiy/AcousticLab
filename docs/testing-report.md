# Звіт про фактично виконане тестування

**Розширена перевірка на реальних записах:** [звіт](yamnet-real-audio-validation.md) показав суттєві розбіжності поточного INT8 v2 з FP32 — 35/52 збігів Top-1 по файлах, 222/477 по live-вікнах. Успішні функціональні тести нижче не слід трактувати як підтвердження коректності числових score.

**Останнє оновлення:** PTQ v2, XNNPACK вимкнено, Classification History видалено; **41 тест пройшов**. Актуальні характеристики/benchmark — [model-verification.json](model-verification.json), причини й перевірки — [yamnet-score-fix.md](yamnet-score-fix.md). Початкові таблиці нижче стосуються PTQ v1 і збережені для простежуваності: [model-verification-v1.json](model-verification-v1.json).

Дата: **10 грудня 2026**. Середовище: Windows x64 build 26300 (Python platform string `Windows-10-10.0.26300-SP0`), Python **3.11.9**, локальна `.venv`. Прямі залежності перевірено за PyPI metadata для Python 3.11 / Windows перед реалізацією; встановлений повний набір зафіксовано у `requirements-lock.txt`. `pip check`: **No broken requirements found**.

## Автоматизовані тести

Виконано `python -m pytest -q --junitxml=reports/pytest.xml`: **32 passed**, без skipped/failed. Зафіксований прогін — близько 15 s. Консольний протокол: `reports/pytest.txt`, JUnit: `reports/pytest.xml`. Попередження походять від deprecated STFT/autocast/ConvNormActivation API офіційного EfficientAT та PyTorch, і не означають використання іншої архітектури.

Перевірено:

- Stereo downmix, тривалість/частоту ресемплінгу, амплітуду й рівні.
- Декодування **WAV, MP3, FLAC, OGG**, спектральне збереження частоти тестового сигналу.
- Bounded shared buffer, точні source timestamps, immutable model windows, reset на gap/seek, завершальне неповне вікно короткого файла.
- Неблокувальні обмежені черги, збереження останніх вікон, підрахунок фактично відкинутих PCM samples.
- Розподіл одного джерела незалежним workers: повільний worker не затримує швидкий; clean thread shutdown.
- FileSource pause, seek, stereo, epoch та завершення потоку без відтворення на hardware.
- Capture callback/discontinuity шлях на контрольованих PCM, без відкриття пристроїв.
- YAMNet periodic Hann/magnitude/HTK mel проти офіційного Google front end, patch count/padding.
- INT8 input saturation без integer wrapping, dequantization, відсутність float tensors у локальному INT8.
- Повні оригінальні class maps: 521 / 527, спільні 521 MID, MN04 **983 599** параметрів.
- MID зіставлення незалежно від порядкових індексів, відхилення порівняння різних source intervals.
- Вимірювання mean/min/max/P50/P95/P99, відомі очікувані multi-label Precision/Recall/F1/AP, null AP для класів без positives.
- Збереження та перевірку Settings.
- Справжній inference **обох** моделей, роботу із забороненим network connection, benchmark та evaluation зі справжніми моделями.
- GUI з реальним stereo FLAC FileSource: спільний конвеєр, два результати, заповнену history/comparison, 521 клас у Classes, clean close.

Тестові doubles використовуються лише в unit-тесті незалежності потоків. У робочому застосунку й integration smoke tests немає фіктивних прогнозів.

## Еталонні моделі

Запущено `scripts/verify_models.py`. Повні числа: [model-verification.json](model-verification.json), характеристики й пояснення: [model-provenance.md](model-provenance.md).

| Фрагмент | Google FP32 Top-1 | Перевірений INT8 Top-1 | Mean absolute error | Max absolute error |
|---|---|---|---:|---:|
| Цифрова тиша, 1 s | Silence | Silence | 0.000967 | 0.500000 |
| Seeded noise, 1 s | White noise | Speech | 0.004634 | 0.505952 |
| Офіційний metro clip, 10 s | Vehicle | Vehicle | 0.003442 | 0.288584 |
| Google speech/whistling, 4.92 s | Whistle | Whistle | 0.001899 | 0.304450 |

Ці розбіжності збережено, а не приховано. Середня похибка по 521 класу може бути малою при суттєвій зміні найбільших оцінок. Перевірка підтверджує походження локального INT8 та працездатність inference; **не підтверджує еквівалентну FP32 точність**. Потрібне оцінювання на репрезентативних розмічених записах. Квантування використовує синтетичну калібровку без навчання.

EfficientAT adapter порівняно з окремо створеним офіційним `get_model(width_mult=0.4)` / `AugmentMelSTFT.eval()` та тим самим checkpoint на однаковому PCM: максимальна абсолютна різниця score **0.0** для всіх чотирьох фрагментів. Це перевірка адаптера проти vendored офіційного inference, не незалежне відтворення навчання чи AudioSet mAP.

Окремий audit-тест виявляє непідтверджені classifier weights Hugging Face артефакту. Він проходить, коли невідповідність **виявлено**, а не коли підозрілий файл визнано коректним. За рішенням користувача його замінено за замовчуванням на явно позначений verified local INT8.

## Benchmark

Виміряно три режими, по **3 warmup + 10 measured passes**, той самий 4.92 s speech/whistling clip, CPU, PyTorch/TFLite threads=2:

| Режим | Модель | Mean total, ms | P95 total, ms | RTF |
|---|---|---:|---:|---:|
| YAMNet only | YAMNet INT8 | 14.09 | 15.66 | 0.002864 |
| EfficientAT only | MN04 FP32 | 26.82 | 31.42 | 0.005450 |
| Both simultaneously | YAMNet INT8 | 20.62 | 23.64 | 0.004191 |
| Both simultaneously | MN04 FP32 | 28.32 | 34.26 | 0.005756 |

Це конкретні desktop-вимірювання на поточному комп'ютері; повторні прогони відрізнятимуться. Вимірювання охоплює всі patches YAMNet для source window. RSS діагностичного процесу близько 682–689 MiB; процес додатково містить Google FP32 reference, published audit model та окремий EfficientAT reference, тому ці цифри **не є RAM одного адаптера або чистого production-процесу**. CPU >100% можливий через багатопотокові native libraries. Ваги, RSS та execution memory не ототожнюються; arena/embedded memory не вимірювалися.

## GUI та пристрої

Відрендерено всі сім вкладок на реальних результатах Google reference audio; скриншоти у `reports/ui-*.png`. Візуально перевірено live-панелі, класи, MID-порівняння та input Mel images. У GUI автоматичний тест проходить файловий аналіз через два inference workers. Нативний Windows запуск перевірено окремо; жодного автоматичного microphone/loopback capture.

Перерахування пристроїв успішне: **13 input devices** (включно з різними host APIs) та **1 WASAPI loopback endpoint**. Це не 13 фізичних мікрофонів. Фізичне захоплення **не тестувалося**, оскільки користувач має запускати його явною кнопкою Start. Реальні Windows privacy permissions, якість драйверів та звучання file playback потребують перевірки користувачем на вибраному пристрої.

Повторний повний прогін через `scripts/install.ps1 -RunTests`: **32 passed** за 15.33 s; `reports/install-test.log`. Після виправлення high-DPI layout окремо повторено GUI integration test: **1 passed**; `reports/gui-regression.txt`. Нативний renderer підтвердив запуск при 125% scaling (1536 × 844 logical pixels); для нижчих екранів Live Analysis має вертикальне прокручування. Offscreen renderer зберіг усі сім вкладок при 1536 × 1020 logical pixels.

## Відомі обмеження

1. INT8 PTQ має значну похибку окремих score та може змінювати Top-1; синтетичне калібрування не замінює реальний evaluation dataset.
2. Користувацького розміченого набору не надано. Пакетний режим і метрики перевірено smoke-тестом на цифровій тиші; звіту про точність моделей на реальному тестовому наборі немає.
3. Фізичний microphone/loopback capture та чутне playback ще потребують ручного Start/Stop. Підтримка реалізована, але hardware end-to-end результат не заявляється.
4. Довільні hardware loss counts API не повідомляє: відображаються capture overflow events та окремо відомі втрати у програмній черзі. Source timestamps базуються на відліках PCM; невідому тривалість hardware gap не вигадуємо.
5. Live context типово 0.975 s з hop 0.24 s. Це скорочує пам'ять про попередні звуки, але змінює умови MN04, навченого на 10 s clips. Дуже короткі recordings аналізуються при EOF; YAMNet доповнює крайні неповні patches тишею. Вхідні межі та padding показано окремо; різні моделі можуть по-різному агрегувати час.
6. Process CPU/RSS не атрибутуються окремим моделям. Disabled model залишає weights у RAM. Benchmarks вимірюють sampled RSS, а не точний allocation peak або execution arena.
7. FileSource декодує підтримувані libsndfile файли; пошкоджені/нестандартні codecs можуть бути відхилені з повідомленням. Окремого offline installer bundle з усіма Python wheels немає; offline робота підтримується після першого встановлення.
8. Застосунок призначений для запуску з вихідної папки. Підписаного `.exe` / MSI installer, ESP32-порту та оцінки пам'яті мікроконтролера не створювали.

## Виправлення застиглих loopback-детекцій

Після повідомлення користувача додано watchdog: коли callback не доставляє нових PCM blocks 0.5 s, поточні детекції, Input Mels і signal plots очищуються, статус стає NO AUDIO. Старі результати зберігаються в History; навіть inference, що завершився під час паузи або після Stop, не відновлює їх як поточні. Після поновлення loopback змінюється epoch, і контекст накопичується заново. Відсутні packets не підміняються синтетичним PCM або прогнозом Silence.

Регресійні тести відтворюють переривання callback, поновлення, запізнілий inference попереднього epoch та Stop. GUI тест використовує справжній YAMNet і контрольовані callback data без відкриття hardware capture. Стан відрендерено у `reports/ui-loopback-idle-fixed.png`.

## Зменшення затримки live-аналізу

Попередні defaults 10 s context / 1 s hop / 2 pending windows замінено на **0.975 s / 0.24 s / 1 pending window**. Нове default вікно точно відповідає одному YAMNet patch без padding. Показники Queue та Audio age використовують monotonic timestamp останнього sample; Audio age враховує затримку перед inference, якої не видно з самого result age. Внутрішній буфер драйвера цими показниками не вимірюється. Налаштування, які користувач раніше зберіг вручну, залишаються чинними.

Додатково перевірено latest-only scheduling при повільному worker, точне перенесення capture timestamp з поправкою на позицію в аудіоблоці та вимірювання queue wait. Повний прогін після обох виправлень: **38 passed, 8 warnings, 15.27 s**, `reports/pytest-live-fixes.txt`, JUnit `reports/pytest-live-fixes.xml`. Після уточнення watchdog для джерела, що ще не доставило жодного блока, повторено відповідні unit/GUI тести: `reports/pytest-watchdog-final.txt`. Фізичний Start/Stop loopback повторно не запускався автоматично.
