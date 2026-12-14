# Stage 2 — відтворення діагностики

Результати й обмеження: [REPORT.uk.md](REPORT.uk.md).
Весь стенд окремий: попередні firmware, результати та working models незмінні.
Команди нижче запускаються з `C:/Projects/AcousticLab`. Використовуйте **нові**
каталоги: preparation/build/analysis відмовляються перезаписувати наявні результати.

## Програмна підготовка

Desktop Python — `.venv/Scripts/python.exe`, Python 3.11.9,
TensorFlow 2.15.1, NumPy 1.26.4; точні залежності — `desktop-pip-lock.txt`.

```powershell
.venv/Scripts/python.exe research/esp32s3_stage2_20261214/prepare.py research/esp32s3_stage2_20261214/prepared-new
.venv/Scripts/python.exe research/esp32s3_stage2_20261214/compare_formats.py research/esp32s3_stage2_20261214/formats-new
```

`prepare.py` копіює незмінну зареєстровану модель, звіряє SHA, бере точні
Stage 1 input bytes і додає zero/ramp/random (NumPy seed 20261214).
Для кожного виходу вузла зберігає desktop reference та FNV-1a, по два повтори,
BUILTIN_REF, один потік, без delegates, preserve-all-tensors.
`compare_formats.py` повторно використовує незмінний desktop frontend і
ті самі шість WAV Stage 1, перевіряє SHA, порівнює всі 522 виходи.
Жодного доступу до нового Final Holdout немає.

Для незалежних controls `prepare_controls.py` використовує `prepared-01`
і створює новий output-каталог, переданий аргументом. Для іншого базового
каталогу змініть його шлях **у новій копії скрипту**, зберігши SHA джерел.
Граф контролів містить п’ять незалежних стандартних операторів із незмінними
параметрами, а не нову working model для застосунку.

```powershell
.venv/Scripts/python.exe research/esp32s3_stage2_20261214/prepare_controls.py research/esp32s3_stage2_20261214/controls-new
```

Для точного повторення A/B та small-arena payload використайте модель із
`prepared-01`, перші 12288 bytes `inputs.bin` і відповідні frozen
`run-04/bench_data.h` або `run-07/bench_data.h`; SHA — у manifest.
A/B: один sample, 3 Invoke, `BENCH_RELOAD_INPUT=0`, snapshot node 3.
Small-arena: один sample, 2 Invoke, refill, arena 524288 bytes, snapshot -1.
Окремі заголовки та reference metadata збережено в `no-reload-01` і
`small-arena-01`; це конфігурації досліду, не зміни моделі.

## Збірка

```powershell
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
$env:PYTHONUTF8='1'
& research/esp32s3_stage2_20261214/build.ps1 -Prepared research/esp32s3_stage2_20261214/prepared-new -Run research/esp32s3_stage2_20261214/run-new
```

Проєкт використовує зафіксовані локальні managed components попереднього
benchmark: esp-tflite-micro 1.4.4, esp-nn 1.6.0. Їхній source dispatch SHA
перевіряється за `source-review/manifest.json`; locks і sdkconfig кожної
серії збережено. Якщо components відсутні, відновіть точні версії за
Stage 1 README/locks та звірте component source hashes перед збіркою.
Налаштований build cache — `run-01/build`; архіви кожної завершеної збірки
копіюються в окремий run. Для незалежного cache змініть шлях у копії
`build.ps1`, не використовуйте старі завершені результати як output.

`build.ps1` перевіряє SHA-256 embedded model/input безпосередньо в ELF,
архівує точний source/header, BIN/ELF/MAP, bootloader, partitions,
size.json, sdkconfig та locks. `run-02`/`run-03` використовують ранню версію
`diagnostics.cc`, архівовану в цих каталогах; наступні серії також мають
input before/after hashes. Для відновлення ранньої версії використовуйте
копію firmware-проєкту з відповідним frozen source, не перезаписуйте
основний source чи завершені серії. Сам rebuild не гарантує тотожний BIN
через timestamp, абсолютні шляхи та інші build metadata; точні архіви
інвентаризовано SHA-256.

## Апаратне виконання

Перед першим записом перевірено PnP CH343 COM42 та прочитано всю Flash:
`pre-stage2-flash.bin` (16 МБ), SHA у `initial-state.json`.
Перевіряйте, що порт належить саме цільовій лабораторній платі.
Команда нижче прошиває bootloader/partitions/app з **архіву обраної серії**,
а не з build cache, і збирає один cold-reset boot до complete плюс 5 секунд.

```powershell
& research/esp32s3_stage2_20261214/run_frozen.ps1 -Run research/esp32s3_stage2_20261214/run-new -Timeout 1500
```

ESP32-S3 N16R8, UART 115200 / flashing 921600; CPU 240 MHz,
Flash DIO 80 MHz, octal PSRAM 80 MHz. Watchdog увімкнений, panic, 60 с;
reset watchdog між завершеними Invoke. Арена PSRAM; модель й inputs Flash.
Snapshot buffer 196608 bytes PSRAM виділяється тільки коли snapshot node ≥0.
Мікрофон, I²S, Wi-Fi та frontend на пристрої відсутні.

Після Stage 2 на платі залишено `run-07`. Відновлення pre-Stage-2 Flash,
якщо потрібне, виконується точними байтами backup через esptool
`write-flash 0 pre-stage2-flash.bin` після звіряння SHA і порту.
Незалежна резервна копія не підтверджена; Git не містить великих бінарних файлів.

## Аналіз та серії

```powershell
.venv/Scripts/python.exe research/esp32s3_stage2_20261214/analyze_runs.py --run research/esp32s3_stage2_20261214/run-new --prepared research/esp32s3_stage2_20261214/prepared-new
```

| Серія | Payload | Призначення |
| --- | --- | --- |
| run-01/build | активний cache | початкова компіляція; не окрема hardware серія |
| run-02 | prepared-01 | 9 входів × 2, full-model INT16×8, refill |
| run-03 | controls-01 | початковий граф зі зв’язками між операторами; не незалежний контроль |
| run-04 | no-reload-01 | 1 вхід × 3, без refill між Invoke, reshape snapshots |
| run-05 | formats-02/extended_int8 | 6 звуків × 2, PTQ INT8 |
| run-06 | formats-02/extended_qat_int8 | 6 звуків × 2, QAT INT8 |
| run-07 | small-arena-01 | 1 вхід × 2, INT16×8, arena 512 KiB, refill |
| run-08 | controls-02 | 3 незалежні набори × 2, 5 операторів з окремими входами, Conv snapshots |
| run-09 | no-reload-02 | 1 вхід × 4 без refill, повний порядок Invoke Stage 1 |
| run-10 | internal-ptq-01 | PTQ INT8, 6 звуків × 2, arena 256 KiB internal SRAM |
| run-11 | internal-qat-01 | QAT INT8, 6 звуків × 2, arena 256 KiB internal SRAM |

Порядок hardware: run-02 → run-04 → run-03 → run-05 → run-06 → run-07 → run-09 → run-08 → run-10 → run-11;
після run-11 повторно прошито незмінний архів run-07 (окрема flash verification,
без повторного використання старих спостережень як нових вимірювань).
Початковий controls-01 мав спільні activation tensors між операторами;
controls-02 виправляє структуру діагностичного графа, зберігаючи параметри.
`formats-01` — порожній локальний output невдалої початкової підготовки:
integer-only quantize helper відхилив FP32; для floating inputs додано
коректний float cast, повний результат збережено окремо в `formats-02`.

`collect.py` вимагає complete, один boot, точні model/input SHA, усі
повтори/вузли/outputs без дублювань і відсутність failure/watchdog.
Hash/tensor diagnostics поза kernel timer; Invoke timer містить їхні накладні
витрати. Немає warm-up. `analyze_runs.py` додатково порівнює повні виходи,
snapshots та запускає desktop на фактичному вході A/B-контролю.
Розбіжність у негативному A/B не вважається допустимою помилкою classifier.

## Перевірки та незмінність

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe research/esp32s3_stage2_20261214/test_collect.py
.venv/Scripts/python.exe research/esp32s3_stage1_20261214/test_collect.py
.venv/Scripts/python.exe research/esp32s3_benchmark_20261212/test_collect.py
```

Аудит джерел: `audit_sources.py` створює новий `source-review` і фіксує
upstream commit SHA. Для повторного аудиту використовуйте новий каталог у
копії скрипту. Знімки документації нормалізовано лише за trailing whitespace
і LF; upstream raw SHA також збережено. Ліцензії source-файлів Apache-2.0
залишені у заголовках; README та operator matrix мають attribution через
immutable URL у manifest. Ці знімки призначені для перевірки підтримки,
не компілюються у firmware.

`freeze.py` перевіряє hashes зареєстрованих Extended моделей, відсутність
Git diff у захищених старих каталогах і формує `evidence-manifest.json`.
Великі snapshots UART у run-03/run-04/run-08/run-09 залишаються локально; компактні
апаратні результати, профілі, конфігурації та hashes входять до Git.
Final Git checks, tests, scope і commit workflow — `validation.json`.

Для внутрішньої SRAM payload зберігає model/inputs/reference байти INT8 серій;
у новому bench_data.h встановлено BENCH_ARENA_BYTES=262144 і
BENCH_ARENA_INTERNAL=1. Моделі та їхнє квантування не змінюються.

`compare_desktop_paths.py --run <run> --prepared <payload>` окремо порівнює
Micro з desktop BUILTIN_REF та BUILTIN_WITHOUT_DEFAULT_DELEGATES; результат
зберігає в новому desktop-path-comparison.json. Це важливо для INT8,
де optimized FullyConnected може відрізнятися від reference.

Фінальна перевірка фізичних доказів: `.venv/Scripts/python.exe
research/esp32s3_stage2_20261214/verify.py`. Вона також перевіряє незалежність
входів controls-02, SHA сирих UART captures і фінальний Flash-артефакт.

Оригінальні UART файли run-05 та run-10 мають trailing spaces у службовому
ESP-IDF boot banner. Їхні байти не змінено: raw файли залишені локально й
інвентаризовані SHA-256. У Git збережено device-transcript.txt зі стандартними
LF і без trailing whitespace; transcript-manifest.json зв’язує обидва SHA.
Вміст усіх BENCH JSON events тотожний, що перевіряє verify.py. Правила
whitespace checks не послаблювалися. Для нових серій таку похідну копію
створює canonicalize_transcripts.py --run <run>.
