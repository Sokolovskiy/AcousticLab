# Acoustic Model Lab

Оновлення 11 грудня: виконано real-audio PTQ та source-disjoint holdout. Кандидат зменшив похибку score, але не пройшов умови заміни у live-режимі; production не змінено. [Результати й відтворення](docs/yamnet-real-ptq-results.md).

Локальний desktop-застосунок для Windows 10/11 на **Python 3.11 x64 / PySide6**. Одне джерело аудіо одночасно аналізують справжні **YAMNet Mel INT8** та **EfficientAT MN04**. Інтерфейс побудований за наданим темним інженерним макетом. Робочий режим не використовує фіктивних прогнозів.

**Важлива зміна, погоджена з користувачем:** опублікований Hugging Face YAMNet INT8 не пройшов перевірку походження classifier weights. За замовчуванням використовується окремий перевірений INT8, локально сконвертований з оригінальних Google ваг без навчання. Опублікований файл збережено для аудиту. Подробиці й фактичні похибки: [походження моделей](docs/model-provenance.md).

**Результат розширеної перевірки:** поточний local INT8 v2 не пройшов перевірку близькості до оригінального FP32 на реальних записах: Top-1 збіг 35/52 повних файлів та 222/477 live-вікон, великі відхилення окремих score. Позначка verified стосується походження ваг, а не еквівалентності оцінок. [Повний звіт і CSV](docs/yamnet-real-audio-validation.md). Виправлення `0.500` не є доказом точності INT8.

## Запуск

Потрібні Windows 10/11 x64, Python **3.11** x64 з Python Launcher (`py`) та інтернет для першого встановлення. Перевірено на Python 3.11.9. Python 3.14 для цього набору залежностей не підтримується. Бажано 4 GB вільної RAM та 3 GB на диску для середовища/бібліотек. За потреби встановіть Microsoft Visual C++ Redistributable x64.

У PowerShell:

```powershell
cd C:\Projects\AcousticLab
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -RunTests
.\scripts\run.ps1
```

Скрипт створює `.venv`, встановлює зафіксовані залежності, перевіряє їхню сумісність, завантажує оригінальні ваги, mappings і два публічні reference audio clips, перевіряє SHA256 та готує локальний INT8. Перша конвертація може тривати близько хвилини. `-SkipModels` встановлює лише бібліотеки; ваги потім можна завантажити через **Model Manager → Download / verify models → Initialize local models**.

Середовище та ваги вже підготовлено в цій робочій папці. Для поточного комп'ютера достатньо `scripts\run.ps1`. Захоплення автоматично не запускається.

## Аналіз звуку

1. Дочекайтеся статусу обох моделей **READY**. Якщо ваг немає, відкрийте **Model Manager**.
2. Виберіть **Microphone**, **Windows Loopback** або **Audio File**. Для microphone/loopback виберіть пристрій; кнопка `↻` оновлює список без захоплення. Loopback використовує native sample rate вихідного WASAPI-пристрою та захоплює всі його канали.
3. Для файла натисніть **Open File…**. Підтримуються WAV, MP3, FLAC, OGG через libsndfile. Після **Start** файл відтворюється через системний вихід; **Pause / Play**, повзунок позиції та **Stop** керують відтворенням. У Settings можна вимкнути чутне відтворення, зберігши темп реального часу.
4. Натисніть **Start**. Типово накопичується **0,975 с** спільного контексту — один повний YAMNet patch, нове вікно надходить кожні **0,5 с** (2 оновлення/с). Реакція на зміну звуку залежить від довжини контексту, hop та часу обробки. EfficientAT навчався на 10-секундних кліпах; коротший live-контекст може змінювати оцінки. Для довшого контексту задайте 10 s / 1 s у Settings → Audio. Збережені вручну налаштування не перезаписуються. Наприкінці короткого файла аналізується неповний фрагмент.

Якщо capture не надсилає нових PCM blocks понад **0,5 с**, поточні детекції, графіки та рівні очищуються, статус змінюється на **No incoming audio**. Це очікування джерела, а не прогноз класу Silence. При відновленні loopback починається новий контекст. Кнопка Stop також очищує поточні показники. Реальна цифрова тиша, доставлена capture callback, продовжує аналізуватися моделями.

**Queue** показує час від надходження останнього sample вікна до початку обробки. **Audio age** враховує чергу, inference та час після inference; це відрізняється від **result age**, який рахується від завершення inference. Обидва показники не враховують невідому внутрішню затримку аудіодрайвера. Типово залишається одне найновіше очікуване вікно, щоб повільний worker не відтворював чергу старих детекцій.
5. Перемикач **Enabled** незалежно припиняє inference відповідної моделі. Ваги залишаються в RAM; це дає вимірювання додаткового CPU-навантаження, але не звільнення всієї пам'яті моделі.

Waveform, FFT, Spectrogram, RMS/peak/dBFS показують фактичний mono PCM; original channel count відображається окремо. Зведення stereo → mono — середнє каналів. Audio context однаковий для моделей, їхні ресемплінг/мел-препроцесинги незалежні. Оцінки multi-label використовують sigmoid; сума оцінок не зобов'язана дорівнювати одиниці.

У панелях моделей доступні **Top-5 / Top-10 / All classes**, latency, update rate, вік прогнозу, фактичні вхідні межі та додана тиша. **Classes** містить оригінальні індекси, AudioSet MID, пошук, сортування та динаміку вибраного класу. **Input Mels** показує фактичний останній YAMNet patch та повне нормалізоване вхідне Mel-вікно EfficientAT; осі й шкали різні.

За запитом користувача **Classification History видалено з головного екрана**. **Comparison** зіставляє лише однакові вихідні фрагменти `(epoch, start, end)` за **MID**, показує Top-1 agreement, спільні Top-5 і відсутні класи. Вищий score не доводить кращої точності; збіг моделей не доводить правильності. Після seek/gap контекст скидається. Capture overflow показується як подія з невідомою кількістю втрачених hardware frames; відомі втрати у програмній черзі рахуються за фактично відкинутими samples.

**Виправлення score 0.500:** verified local INT8 тепер має версію **PTQ v2**, точніший крок logits перед sigmoid та використовує стандартні integer kernels TFLite без XNNPACK. Файл v1 оновлюється автоматично під час ініціалізації, без навчання й без зміни constant weight buffers. Контрольна тиша дає `Silence = 0.99609375`; відображення оцінок не масштабується штучно. Порівняння бекендів, обґрунтування та обмеження: [yamnet-score-fix.md](docs/yamnet-score-fix.md).

## Benchmark

Зупиніть live analysis, відкрийте **Benchmark**, виберіть режим **YAMNet only / EfficientAT only / Both simultaneously**, число повторів та аудіофайл тривалістю хоча б 1 s. Аналізуються перші до 10 секунд; три прогріви виключено. Вимірюються preprocessing/inference/total latency, mean/min/max/P50/P95/P99, RTF, process CPU та sampled RSS. Повний звіт експортується у JSON.

**RTF = processing seconds / source audio seconds**. Processing rate — кількість фактично отриманих прогнозів за секунду, не швидкість GUI. CPU 100% означає одне ядро; на багатоядерному CPU показник може перевищувати 100%. Обидва набори ваг можуть залишатися завантаженими і в single-model benchmark. RAM — усього Python-процесу, не окремої моделі; sampled RSS не є точним піком коротких алокацій. Execution arena не вимірюється і не використовується як прогноз RAM ESP32. Offline benchmark не має capture queue; dropped audio frames та queue depth у ньому дорівнюють нулю за конструкцією.

## Evaluation

Потрібна власна еталонна розмітка **в термінах AudioSet MID**, а не текстових назв. Accuracy без розмітки не обчислюється. У **Evaluation** імпортуйте JSON або CSV:

```json
[
  {"file": "audio/talk.wav", "mids": ["/m/09x0r"]},
  {"file": "audio/music.flac", "mids": ["/m/04rlf"]},
  {"file": "audio/mixed.wav", "mids": ["/m/09x0r", "/m/04rlf"]}
]
```

```csv
file,mids
audio/talk.wav,/m/09x0r
audio/mixed.wav,/m/09x0r;/m/04rlf
```

Шляхи відносні до annotation-файла або абсолютні. Обидві моделі отримують той самий набір. Використовуються не перекривані вікна до 10 s, duration-weighted mean оцінок на рівні файла; YAMNet усереднює patches всередині кожного вікна. Результати містять micro Precision/Recall/F1, macro F1, AP/per-class metrics, mAP лише за класами з позитивною підтримкою, помилкові прогнози, unsupported gold та всі score vectors. Метрики обчислюються окремо для native classes і спільних MID. AP без позитивних прикладів — `null`, а не вигадана оцінка. Поріг задано в **Settings → Performance**. Він не калібрує score моделей. Кнопка Cancel завершує задачу після поточного inference; повний результат зберігається лише при успішному завершенні.

## Налаштування та offline

Settings містить Audio, Visualization, YAMNet, EfficientAT, Performance, Models. Параметри зберігаються в `%LOCALAPPDATA%\AcousticModelLab\settings.json`; **Restore Defaults → Save** відновлює стандартні значення. Після зміни налаштувань адаптери переініціалізуються у фоні. Критичні параметри модельного front end зафіксовано відповідно до оригіналів. Вибір published YAMNet доступний з явною позначкою про непідтверджені ваги.

Після встановлення та підготовки моделей усі режими inference/evaluation працюють offline. Кеш типово `models/`; можна вибрати інший у Settings → Models. SHA256 оригінальних завантажень зафіксовані в `assets.lock.json`, локально створеного INT8 — у його JSON manifest. У разі пошкодження оригінального файла використайте **Download / verify**. Для повторної конвертації локального INT8 видаліть лише його `.tflite` і однойменний `.json`, потім Initialize; reference weights не потрібно завантажувати повторно.

## Тести та документація

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/pytest.xml
.\.venv\Scripts\python.exe scripts/verify_models.py
```

Другий скрипт відтворює reference checks і всі три режими benchmark, записує `docs/model-verification.json`. Hardware microphone/loopback цими командами не запускаються. Для фізичної перевірки потрібні явні Start/Stop у GUI; дозволи Windows **Privacy → Microphone → Let desktop apps access your microphone** можуть знадобитися.

- [Фактично виконане тестування та обмеження](docs/testing-report.md).
- [Походження, характеристики та проблема Hugging Face артефакту](docs/model-provenance.md).
- [Архітектура з Mermaid-діаграмою](docs/architecture.md).
- [Машинний звіт числових перевірок і benchmark](docs/model-verification.json).
- [Прямі залежності](requirements.txt), [повний lock Windows/Python 3.11](requirements-lock.txt).

`main.py` — entry point; `src/audio.py`, `engine.py`, `dsp.py` — конвеєр; `src/models/` — адаптери/кеш; `src/research.py` — порівняння, benchmark, evaluation; `src/ui/` — GUI; `scripts/` — PowerShell і підготовка/перевірка моделей; `tests/` — автоматизовані тести. Vendored офіційні реалізації та ліцензії збережені у `vendor/`.

Продукт не містить CLAP, STT/VAD, навчання, ESP32-прошивок або зовнішніх інтеграцій. Python process RSS і desktop timings не слід переносити на embedded-платформи. Публічні reference clips використовуються лише для числових smoke tests; репрезентативного розміченого цивільного набору користувача не надано, тому висновку про якість моделей немає.
