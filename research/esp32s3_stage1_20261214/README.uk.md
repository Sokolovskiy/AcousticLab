# Stage 1 — Extended INT16×8

Результати й межі висновків: [REPORT.uk.md](REPORT.uk.md).
Використано наявний ESP-IDF-проєкт `../esp32s3_benchmark_20261212/firmware`.
Новий прапорець `BENCH_STAGE1` додає перевірку контракту Extended,
таймер ініціалізації, підписку benchmark-task на watchdog і звільнення arena.
Старі звіти, конфігурації, результати та моделі збережені.

Підготовка виконується на ПК у наявному Python 3.11 / TensorFlow 2.15.1:

```powershell
.venv/Scripts/python.exe research/esp32s3_stage1_20261214/prepare.py research/esp32s3_stage1_20261214/prepared-new
```

Скрипт звіряє модель із registry та export manifest, карту всіх 522 класів,
SHA-256 вихідних WAV. Викликає незмінний desktop frontend; на платі frontend
відсутній. Використано тільки давній ESC-50 `household-fold5-01/plan.json:test`;
Final Holdout нового корпусу не читається. FP32 працює лише на ПК на тих самих
float mel patches; INT16 PC/device використовують ідентичні квантизовані байти.
Top-5 — діагностика загальної класифікації без нових порогів і без заяви про
достовірність розмітки. ESC-50: CC BY-NC 3.0; attribution, URL та SHA у manifest
і в первинному дослідженні `../quantization_formats_20261212`.

Після активації ESP-IDF 6.1:

```powershell
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
$env:PYTHONUTF8 = '1'
& research/esp32s3_stage1_20261214/build.ps1 -Prepared C:/Projects/AcousticLab/research/esp32s3_stage1_20261214/prepared-new -Run C:/Projects/AcousticLab/research/esp32s3_stage1_20261214/run-new
```

Використовуйте нові директорії; скрипти відмовляються перезаписувати результати.
Build перевіряє SHA-256 моделі та входів безпосередньо в ELF; записує BIN size,
SHA, size.json і dependencies.lock. Точні конфігурації поточного запуску — у
`run-03/sdkconfig`, початкові параметри — `sdkconfig.defaults`.
Фінальні BIN/ELF/MAP архівуються безпосередньо в `run-03`.
Поточний запуск повторно використав generated build `run-02/build` через
`-BuildDirectory`; попередні діагностичні BIN/ELF/MAP збережено в `run-02`.

Плата підключена через USB–UART CH343: основна консоль UART 115200,
додаткова — USB Serial/JTAG. Flash автоматично відображається через MMU;
PSRAM ініціалізує ESP-IDF із memory test. Модель і входи залишаються у Flash;
tensor arena резервується у PSRAM, 6 MiB із вирівнюванням 16 байтів.
Це місткість arena, не доведений мінімум.

Для обраної лабораторної плати (COM-порт треба звірити):

```powershell
python -m esptool --port COM42 --baud 921600 read-flash 0 0x1000000 preexisting-flash-new.bin
python $env:IDF_PATH/tools/idf.py -C research/esp32s3_benchmark_20261212/firmware -B research/esp32s3_stage1_20261214/run-new/build -p COM42 -b 921600 flash
python research/esp32s3_stage1_20261214/capture.py --port COM42 --timeout 1800 --out research/esp32s3_stage1_20261214/run-new/device.txt
```

Flash перезаписує прошивку і partition table лабораторної плати. Поточний
backup збережено локально; зовнішня резервна копія не підтверджена.
Відновлення початкового вмісту (якщо знадобиться): `python -m esptool
--port COM42 --baud 921600 write-flash 0 research/esp32s3_stage1_20261214/run-01/preexisting-flash.bin`.
Зберігайте сирий журнал, включно з boot та помилками. `capture.py` робить reset
і читає один запуск, продовжуючи спостереження 5 секунд після complete.

Після capture, з desktop Python:

```powershell
.venv/Scripts/python.exe research/esp32s3_stage1_20261214/collect.py --prepared research/esp32s3_stage1_20261214/prepared-new --log research/esp32s3_stage1_20261214/run-new/device.txt --out research/esp32s3_stage1_20261214/run-new/device-results.json
.venv/Scripts/python.exe research/esp32s3_stage1_20261214/test_collect.py
.venv/Scripts/python.exe research/esp32s3_benchmark_20261212/test_collect.py
.venv/Scripts/python.exe research/esp32s3_stage1_20261214/validate_desktop.py --prepared research/esp32s3_stage1_20261214/prepared-new --out desktop-check-new.json
.venv/Scripts/python.exe research/esp32s3_stage1_20261214/validate_desktop.py --prepared research/esp32s3_stage1_20261214/prepared-new --resolver reference --out desktop-reference-check-new.json
```

Тести Stage 1 використовують збережений `prepared-05` як payload fixture;
штучні timing/log events не є апаратними результатами.
Одна warm-up і 3 timed Invoke для кожного з 6 входів; 18 вимірювань.
Це невелика вибірка; P95 є описовою статистикою цих 18 викликів.
`complete=true` у колекторі означає повноту протоколу, а не прийнятність
числової похибки. `hardware_measured=false` у prepared/build manifests
описує лише етап підготовки/компіляції; апаратні факти містяться в device-results.
Початковий протокол із 10 викликами на вхід (`prepared-04`, `run-02`)
зупинено після двох вимірювань близько 43,54 с. Його неповні дані
збережено окремо та не змішано з фінальною серією.
Таймер inference виключає memcpy, serial та `vTaskDelay(1)` між викликами.
Init timer: від входу в app_main до AllocateTensors/отримання тензорів,
включає службовий друк baseline; ранній boot/PSRAM memory test не включені.
Task watchdog увімкнений, panic, 60 секунд; benchmark-task та idle tasks
контролюються, reset watchdog відбувається лише між завершеними Invoke.
Затримку понад 60 секунд потрібно трактувати як watchdog failure цього режиму.

Heap memory подається окремо для SRAM/PSRAM: total, free, minimum free,
largest free block. Peak heap usage = total − minimum free; статичні секції
з size.json подаються окремо. Порівняння free після кожного входу виявляє
короткочасний drift, але не доводить відсутності тривалих витоків.
Сумісність операторів: `operator-audit.json`, signatures у manifest;
це source dispatch audit без встановленого on-device per-op profiler.
