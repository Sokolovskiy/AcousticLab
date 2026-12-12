# Ізольований benchmark ESP32-S3 N16R8

Результати: [REPORT.uk.md](REPORT.uk.md). Це окремий ESP-IDF проєкт, без
мікрофона, мережевих викликів, сповіщень або інтеграції з AcousticLab.
Використано лише наявні 521-класові моделі. Скрипти не навчають і не конвертують моделі.

## Відтворення на цьому робочому місці

Початкова директорія — `C:/Projects/AcousticLab`. Desktop Python — наявний
`.venv` (Python 3.11, TensorFlow 2.15.1). Потрібні існуючі артефакти попередніх
досліджень і їхні локальні WAV; мережеве завантаження аудіо не реалізоване.

```powershell
.venv/Scripts/python.exe research/esp32s3_benchmark_20261212/verify.py --prepared research/esp32s3_benchmark_20261212/prepared-02 --out research/esp32s3_benchmark_20261212/verification-new.json
.venv/Scripts/python.exe research/esp32s3_benchmark_20261212/test_collect.py
```

Для незалежної підготовки виберіть нову директорію:

```powershell
.venv/Scripts/python.exe research/esp32s3_benchmark_20261212/prepare.py --out research/esp32s3_benchmark_20261212/prepared-new
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
$env:PYTHONUTF8 = '1'
& research/esp32s3_benchmark_20261212/build_all.ps1 -Prepared C:/Projects/AcousticLab/research/esp32s3_benchmark_20261212/prepared-new -Output C:/Projects/AcousticLab/research/esp32s3_benchmark_20261212/build-results-new
```

На іншому комп'ютері активуйте власну інсталяцію ESP-IDF 6.1. Вихідний commit
цього запуску: `fff9895c82d744c7237be8847347bdd1b07c6643`. Компоненти зафіксовані
в `firmware/dependencies.lock`: esp-tflite-micro 1.4.4, esp-nn 1.6.0.
Початкова збірка потребує доступу до ESP Component Registry; прошивка мережі не використовує.
`build_all.ps1` виконуйте послідовно: він повторно використовує одну директорію
збірки, зберігаючи окремо ELF, BIN, MAP, sdkconfig, lockfile і журнали кожної моделі.
Вихідна директорія повинна бути новою; результати попередніх запусків не видаляйте.

## Вхідні дані та desktop reference

П'ять записів ESC-50: стукіт у двері, клавіатура, пилосос, наливання води,
кашель. Вибір визначений категоріями, без перегляду передбачень. Береться
перше вікно 46800 відліків при 48 кГц і перший mel patch 96×64.
Це ресурсний і числовий smoke benchmark, не оцінювання точності класифікації.

Для FP32, FP16, INT16×8 та QAT збережено існуючий official frontend;
для Improved PTQ — існуючий native frontend. Обидві реалізації викликаються
без змін лише під час підготовки. Квантування використовує існуючу функцію
`quantize`. На ESP32 є лише memcpy готових байтів входу.
Між форматами не порівнюється якість на різних frontend; числове порівняння
відбувається окремо для кожної моделі на ідентичних desktop/device байтах.

`prepared-02/manifest.json` містить джерела, хеші, форми, типи, scale/zero-point,
сигнатури та версії операторів. `inputs.bin` — п'ять послідовних тензорів;
`desktop-outputs.npy` — сирі виходи TFLite builtin runtime без делегатів,
один CPU-потік. Модель FP32 — вже наявний `FP32_TFLite.tflite` з оригінальними
вагами, а не H5, який TFLM не читає. Нової конвертації немає.

Аудіо/похідні тензори зберігають умови ESC-50 CC BY-NC 3.0;
джерела та attribution є у manifest і вихідному наборі даних.

## Запуск на фізичній платі

Прошивайте лише окрему лабораторну плату: partition table займає всю Flash,
без OTA. Це перезаписує її попередню прошивку. Виберіть потрібну модель
і реальний COM-порт самостійно. Приклад у активованому ESP-IDF:

```powershell
$lab = 'C:/Projects/AcousticLab/research/esp32s3_benchmark_20261212'
python $env:IDF_PATH/tools/idf.py -C "$lab/firmware" -B "$lab/build" -DBENCH_DATA="$lab/prepared-02/Improved_PTQ_INT8" -DBENCH_ARENA_BYTES=6291456 -DBENCH_ARENA_INTERNAL=0 build
python $env:IDF_PATH/tools/idf.py -C "$lab/firmware" -B "$lab/build" -p COM7 flash
python $env:IDF_PATH/tools/idf.py -C "$lab/firmware" -B "$lab/build" -p COM7 monitor --no-reset
```

Збережіть сирий serial log рівно одного завантаження; за потреби почніть
serial capture до натискання Reset. Для TFLM-помилок потрібен повний журнал,
не лише рядки `BENCH`. Приклад аналізу з кореня репозиторію:

```powershell
.venv/Scripts/python.exe research/esp32s3_benchmark_20261212/collect.py --prepared research/esp32s3_benchmark_20261212/prepared-02 --model Improved_PTQ_INT8 --log device-ptq.log --out device-ptq-results.json
```

Колектор відхиляє хибні хеші, повторні boot, відсутні виходи та неповні
timing-серії. Неповний запуск/помилка не стає успішним результатом.
Порівнюються сирі виходи та деквантовані значення: bit exact, max/mean absolute
error, RMSE, max LSB для цілих типів та top-1 agreement. Числовий допуск для
production тут не задається; жодні пороги класифікації не змінюються.

## Що саме вимірює прошивка

Модель та входи залишаються у Flash. За замовчуванням резервується 6 MiB
Tensor Arena у PSRAM з вирівнюванням 16 байтів. `arena_used_bytes()` після
AllocateTensors показує використану arena; це не доведений мінімальний розмір.
Для пошуку межі запускайте нові збірки з різними `BENCH_ARENA_BYTES`, щоразу
після холодного reset, перевіряючи AllocateTensors та всі Invoke. Окремий
режим SRAM доступний через `BENCH_ARENA_INTERNAL=1` з відповідно меншим розміром.
Невдала алокація 6 MiB не доводить неможливість роботи з меншою arena.

На кожний із п'яти входів: один warm-up і десять вимірюваних Invoke.
Таймер охоплює тільки Invoke, виключає memcpy, preprocessing, serial output,
завантаження та AllocateTensors. Зберігаються всі 50 тривалостей; aggregate
містить mean, median, p95, min/max. Це прогрітий cache benchmark, не cold-start.

Heap local minimum monitor ESP-IDF активний від початку app_main. Окремо
виводяться total/free/minimum/largest block для внутрішньої SRAM і PSRAM,
а також stack high-water mark у байтах. `total - minimum_free` дає peak
використання відповідної heap-групи; baseline-free мінус minimum-free — приріст
відносно початку benchmark. Незалежні піки SRAM/PSRAM не означають одночасний
сумарний пік. Метрики включають службові витрати benchmark, зокрема printf.
Вони не охоплюють ранній boot. Статичні SRAM/IRAM з MAP потрібно показувати
окремо від heap; їх не можна вважати повною RAM-потребою моделі.

Для Flash показуйте розмір повного app BIN, bootloader і partition table
та межу app partition 0xff0000. Розмір `.tflite` сам по собі не дорівнює Flash
прошивки. У цьому запуску апаратні вимірювання відсутні.
