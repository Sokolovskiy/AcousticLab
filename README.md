# Acoustic Model Lab — YAMNet INT8

За замовчуванням застосунок завантажує **YAMNet Extended V1/V2 FP32 [BASELINE]**. Extended INT8 V1/V2 доступний у Model Manager. Ваги, preprocessing і пороги baseline не змінені: Drone FP32=0,781, INT8=0,768; інші класи Extended=0,3. `BASELINE` означає робочу конфігурацію, а не підтвердження незалежної якості Drone.

Єдиний реєстр — [models/registry.json](models/registry.json). За замовчуванням допускаються `BASELINE` або `ACCEPTED`; три окремо дозволені формати Extended FP16, INT16×8 та QAT-trained INT8 доступні як `[EXPERIMENTAL]` лише через ручний вибір та Initialize local model. За замовчуванням залишається Extended V1/V2 FP32. Усі шість Extended V3 мають статус `REJECTED` і блокуються також при ручному виборі. Перед runtime перевіряється SHA256. Ручний `research/drone_only_v3/launch_candidate.py` завершується з повідомленням про блокування.

Нові формати використовують незмінну карту 522 класів і preprocessing. Пороги успадковані без нового підбору: 0,3 для початкових класів, Drone 0,781 для FP16/INT16×8 і 0,768 для QAT INT8. Це не нова live-валідація. Навчений QAT має відомі регресії; [порівняльний звіт](research/extended_formats_20261212/REPORT.uk.md) збережено як історичний результат офлайн-досліду. Нові моделі не завантажуються автоматично; апаратна сумісність ESP32 не підтверджена.

Панель моделі показує версію, precision, статус і перші 12 символів SHA256; повний SHA256, Model ID та фактичний шлях доступні у підказці й Model Manager. Сесії журналюються у `%LOCALAPPDATA%/AcousticModelLab/sessions/<UUID>.jsonl`; шлях поточного журналу видно у Model Manager. Журнал містить налаштування, залежності/runtime, завантажені моделі, джерело, sample rate, window/hop, ефективні пороги та зміни режиму відображення. Аудіо мікрофона/loopback журнал не записує.

Звіт відновлення: [reports/baseline-recovery-20261212/REPORT.uk.md](reports/baseline-recovery-20261212/REPORT.uk.md). Незалежний final test для V3 відсутній; переглянуті дані й перекривні вікна не є незалежною валідацією.

Розширення до **522 класів із Drone (індекс 521)**, команди відтворення та методичні обмеження описані в [документації](docs/yamnet_extended.md) і [фактичному звіті](reports/yamnet_extended/REPORT.md). Чинний INT8-реліз збережено як типовий еталон.

Для перенесення на ESP32-S3 N16R8 підготовлено окремий [покращений INT8-пакет](models/yamnet-live-improved-int8/README.md): **4 044 176 байтів**, усі 521 класи. На тому самому розміченому live-тесті micro-F1 зріс із 34.54% до **40.84%** (FP32: 44.04%). [Повний звіт, пороги та межі перевірки](docs/yamnet-live-int8-improved.md). На самій платі RAM і latency ще не виміряні.

Live Analysis використовує перевірений [профіль коротких вікон](profiles/live-thresholds.json) для 0.975 с / 0.5 с / 48 kHz. Поріг покращеного YAMNet — **0.085**. Область перевіреної валідації — 103 класи; для інших класів діє ручний поріг. На прохання користувача в поточних налаштуваннях ручний поріг YAMNet також встановлено в **0.085**; це не поширює валідацію на решту класів. [Результати покращеного INT8](docs/yamnet-live-int8-improved.md).

Основний список показує детекції вище порога; `Show below-threshold scores` відкриває сирі оцінки зі статусом. Профіль можна вимкнути в Settings → Audio; ручний поріг — у вкладці YAMNet. Поріг офлайн Evaluation є окремим налаштуванням.

## Запуск

Windows 10/11 x64, Python **3.11 x64**, зафіксовані `requirements.txt` / `requirements-lock.txt`.

```powershell
cd C:\Projects\AcousticLab
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -RunTests
.\scripts\run.ps1
```

У поточній папці середовище й ваги вже готові. Перший installer завантажує оригінальні weights і mappings із SHA256 verify. `-SkipModels` пропускає завантаження; воно доступне через Model Manager. Після встановлення inference працює offline. Додаткова PTQ-конвертація не потрібна.

## Аналіз

Виберіть Microphone, Windows Loopback або Audio File і натисніть Start. Автоматичне захоплення вимкнено. Loopback використовує native sample rate endpoint; усі канали зводяться до mono для аналізу. WAV, MP3, FLAC, OGG; для файлів є Pause/Play, Stop та seek.

Live defaults: **0.975 s context, 0.5 s hop, одне найновіше pending window**. Окремий worker виконує YAMNet inference. Enabled вимикає inference, але залишає weights у RAM.

Без capture packets понад 0.5 s поточні прогнози й графіки очищуються, статус No incoming audio. При поновленні loopback створюється новий epoch/context. Stop також очищує поточні результати. Classification History видалено.

- Live Analysis: реальний PCM, waveform/FFT/spectrogram, RMS/peak/dBFS, Top-K, latency, queue delay, audio age.
- Classes: усі оригінальні індекси/MID, пошук, сортування, динаміка класу.
- Input Mels: фактичний log-mel input YAMNet.
- Benchmark: warmup, prep/inference/total YAMNet, percentiles, RTF та process CPU/RSS. Process RSS не є прогнозом ESP32 memory.
- Evaluation: JSON/CSV `file,mids`, multi-label Precision/Recall/F1/AP, per-class errors, export JSON. CSV MIDs розділяються `;`, file paths відносні до annotations.
- Model Manager: перевірка локального INT8-пакета, cache, фактичні sizes, precision і provenance.

Settings у `%LOCALAPPDATA%\AcousticModelLab\settings.json`. Старі значення вибору YAMNet мігрують на покращений INT8. TFLite threads задаються у Performance. Restore Defaults → Save відновлює defaults.

## Активна модель

YAMNet: покращений integer-only TFLite з оригінальних Google ваг, **4 044 176 bytes**, 521 клас, Apache-2.0. BatchNorm folding, позитивне вирівнювання каналів, real-audio PTQ. Frontend: mono16k, periodic Hann400/hop160/FFT512 magnitude, 64 HTK Mel bands125–7500, log offset .001, 96×64 patches/hop48. INT8 input/output; independent sigmoid scores деквантуються для показу й усереднюються між патчами. Використовуються builtin integer kernels без XNNPACK. Перетворення ваг при запуску відсутнє.

## Перевірка

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/compare_fp32_models.py
```

Результати порівняння — `docs/fp32-model-comparison.md`; чистий CPU benchmark — `docs/fp32-model-benchmark.json`; CSV та всі вектори — `reports/fp32-model-comparison/`. Перевірено 52 реальні записи та 477 live-вікон. Тести включають відповідність оригінальному Google waveform model, GUI file pipeline, idle/resume, codecs, queues/timestamps, MID та settings migration.

Фізичне microphone/loopback capture і чутне playback автоматично не запускаються; потрібні Start та дозволи Windows на вашому пристрої. Застосунок запускається з вихідної папки; MSI/EXE installer та ESP32-порт не створювалися. Попередній README збережено у `docs/README-legacy-int8.md`; старі INT8 звіти не описують поточний активний YAMNet.


## Git Research Baseline — 2026-12-12

Репозиторій: `https://github.com/Sokolovskiy/AcousticLab.git`, основна гілка
`main`. Baseline фіксує поточний desktop-застосунок і завершені дослідження;
він не є новим дослідженням або підтвердженням якості моделей.
Поточний default визначає `models/registry.json`: `extended_fp32` (V1/V2).
Раніші секції про «активну» Improved INT8 описують історичний 521-класовий
пакет; актуальний стан вибору моделей описаний на початку цього README.

### Структура

| Каталог / файл | Призначення |
| --- | --- |
| `main.py`, `src/` | PySide6 UI, аудіоджерела, inference та реєстр моделей |
| `tests/` | unit/integration/GUI перевірки |
| `scripts/` | встановлення, запуск, завантаження та дослідницькі утиліти |
| `vendor/` | сторонній код YAMNet та EfficientAT із ліцензіями |
| `profiles/` | профілі порогів та конфігурації |
| `models/` | manifests, registry, mappings; локальні ваги й validation-дані поза Git |
| `research/` | скрипти, конфігурації, звіти та метадані окремих досліджень |
| `reports/`, `docs/` | завершені звіти, компактні результати, документація |
| `docs/baseline/` | аудит, контрольні хеші, інвентар артефактів, результати перевірок |
| `.venv/`, `tmp/`, `output/` | локальне середовище та відтворювані артефакти поза Git |

### Відновлення середовища та запуск із нового checkout

Потрібні Windows 10/11 x64, Python 3.11 x64 і PowerShell. Основні залежності
зафіксовані в `requirements-lock.txt`; опис пакета — `pyproject.toml`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

`requirements-research.txt` додає pyarrow для відповідного дослідження;
деякі інші дослідження мають власні вимоги та локальні `deps` (див. їх README).
Для ESP32 benchmark потрібен окремий ESP-IDF 6.1 із зафіксованими компонентами.

Installer і `scripts/download_models.py` відновлюють вихідні завантажувані
assets, але **не весь набір похідних research-моделей**, зокрема default
Extended FP32. Перед запуском відновіть точні файли за шляхами з
`models/registry.json` і `docs/baseline/excluded-artifacts.csv`, перевірте SHA-256.
Не запускайте навчання чи конвертацію замість відновлення історичних байтів.
За відсутності резервної копії повне відтворення baseline на іншому ПК не гарантовано.

```powershell
.\scripts\run.ps1
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/baseline_audit.py verify
```

Остання команда перевіряє історичні файли, включно з локальними виключеними
артефактами; у checkout без них вона очікувано повідомить про відсутні файли.
Тести моделей і датасетів також потребують локальних assets. Baseline перевірено
наявним середовищем, без нового встановлення залежностей. GUI smoke test і тести
не замінюють перевірку фізичного мікрофона, loopback, playback чи ESP32.

### Організація досліджень і великих файлів

`research/` містить `yamnet_extended`, `drone_only_v3`,
`independent_extended_20261212`, `final_baseline_20261212`,
`quantization_formats_20261212`, `qat_household_20261212`,
`extended_formats_20261212` та `esp32s3_benchmark_20261212`.
Завершені run-каталоги не перезаписувати; нові роботи створюють окремий run.
Git зберігає код, reports, configs, locks, manifests і компактні метрики;
ваги, аудіо, checkpoints, великі числові масиви та build outputs виключені.

[Стратегія артефактів і резервного зберігання](docs/baseline/ARTIFACTS.uk.md),
[ліцензії та attribution](docs/THIRD_PARTY.uk.md),
[звіт аудиту](docs/baseline/REPORT.uk.md).
Правила наступних завдань — у `AGENTS.md`; push виконується лише за окремим дозволом.
