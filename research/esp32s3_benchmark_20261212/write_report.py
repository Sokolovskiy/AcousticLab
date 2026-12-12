"""Generate Ukrainian report from build evidence without inventing device metrics."""
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--builds', type=Path, default=HERE/'build-results-02')
    ap.add_argument('--prepared', type=Path, default=HERE/'prepared-02')
    ap.add_argument('--out', type=Path, default=HERE/'REPORT.uk.md')
    args = ap.parse_args()
    builds = read(args.builds/'build-summary.json')
    manifest = read(args.prepared/'manifest.json')
    audit = read(HERE/'source-audit/audit.json')
    assert len(builds) == len(manifest['models']) == 5
    results = {}
    rows, memory_rows = [], []
    for build in builds:
        name = build['model']
        spec = manifest['models'][name]
        folder = args.builds/name
        record = dict(model_bytes=spec['model_bytes'], sha256=spec['sha256'],
            compile_pass=build['build_pass'], source_compatibility=audit['conclusions'][name],
            desktop_allocate='pass', desktop_invoke='pass',
            hardware=dict(AllocateTensors=None, Invoke=None, internal_sram_heap_peak_bytes=None,
                psram_heap_peak_bytes=None, arena_used_bytes=None, minimum_arena_bytes=None,
                inference_us=None, numerical_vs_desktop=None),
            configured_arena_capacity_bytes=build['arena_capacity'])
        if build['build_pass']:
            size = read(folder/'size.json')
            embed = read(folder/'embedded-integrity.json')
            assert all(x['matches_prepared'] for x in embed.values())
            layout = {x['name']:x for x in size['layout']}
            record.update(app_binary_bytes=build['app_binary_bytes'], app_sha256=build['app_sha256'],
                flash_partition_bytes=0xff0000, partition_free_bytes=0xff0000-build['app_binary_bytes'],
                bootloader_bytes=(folder/'bootloader.bin').stat().st_size,
                partition_table_bytes=(folder/'partition-table.bin').stat().st_size,
                static_internal_sram_bytes=sum(layout[k]['used'] for k in ('DIRAM','IRAM')),
                static_diram_data_bss_bytes=sum(layout['DIRAM']['parts'][k]['size'] for k in ('.data','.bss')),
                static_rtc_bytes=sum(layout[k]['used'] for k in ('RTC SLOW','RTC FAST')),
                size_layout=size['layout'], embedded_integrity=embed)
            assert record['partition_free_bytes'] >= 0
        results[name] = record
        status = 'так' if build['build_pass'] else 'ні'
        rows.append(f'| {name} | {spec["model_bytes"]:,} | {status} | {record.get("app_binary_bytes", "—"):,} | {record.get("partition_free_bytes", "—"):,} |')
        memory_rows.append(f'| {name} | {record.get("static_internal_sram_bytes", "—")} | {record.get("static_diram_data_bss_bytes", "—")} | Н/В | Н/В | Н/В | Н/В |')
    text = '''# ESP32-S3 N16R8: лабораторний benchmark базових YAMNet

Дата: 12 грудня 2026 року. **Плата недоступна: апаратна ресурсна придатність
жодного формату не підтверджена.** Виконано аудит графів і вихідного коду
операторів, збірки ESP32-S3 та desktop-перевірки на фіксованих тензорах.
Н/В означає «не виміряно», а не нуль і не помилку виконання.

## Умови та відтворюваність

Ізольований каталог дослідження, окремий ESP-IDF проєкт. Основний застосунок,
моделі, ваги, пороги та preprocessing не редагувалися; нових форматів немає.
Підготовка копіює наявні TFLite-файли без конвертації. FP32 — існуючий
`research/quantization_formats_20261212/runs/household-fold5-01/FP32_TFLite.tflite`,
тобто TFLite-представлення оригінальної базової мережі з 521 виходом.
H5 не є форматом виконання TFLM. Extended-моделі не використовувалися.

ESP-IDF 6.1.0, commit `fff9895c82d744c7237be8847347bdd1b07c6643`,
Xtensa GCC 15.2.0 (`esp-15.2.0_20251204`), CMake 4.0.3,
esp-tflite-micro **1.4.4**, esp-nn **1.6.0**. Точні component hashes — у
`firmware/dependencies.lock`. Конфігурація: ESP32-S3, Flash 16 MiB DIO 80 МГц,
CPU 240 МГц, Octal PSRAM 80 МГц, ESP-NN увімкнено, оптимізація O2.
Це параметри збірки, не виміряні частоти фізичного пристрою.
Версію компонента перевірено в [Espressif Component Registry](https://components.espressif.com/components/espressif/esp-tflite-micro/versions/1.4.4).

П'ять збережених входів: стукіт у двері, клавіатура, пилосос, наливання води,
кашель. Джерела ESC-50, SHA-256 WAV, вибір вікна/patch і хеші всіх входів
збережені в `prepared-02/manifest.json`. Перші 0.975 с, перший mel patch 96×64.
Використані існуючі official/native frontend відповідно до наявного desktop
шляху кожної моделі; на платі preprocessing відсутній. Передається точний
готовий float32/int8/int16 тензор. Мікрофон, мережеві функції та сповіщення
не запускаються. Для ESC-50 зберігаються CC BY-NC 3.0 та attribution джерел.

## Flash і успішність збірки

Усі числа нижче — байти. App BIN включає код runtime, модель, п'ять входів,
вирівнювання та заголовки. App partition починається з 0x10000, її розмір
0xff0000 = 16 711 680 байтів; OTA немає. Це вимірювання файлів результатів
збірки та перевірка linker/partition tools, а не фізичний Flash benchmark.
Resolver однаковий для всіх форматів і містить 10 потрібних операторів;
це фіксована лабораторна прошивка, без мінімізації resolver для кожної моделі.

| Формат | TFLite | Збірка | App BIN | Вільно в app partition |
|---|---:|:---:|---:|---:|
'''+ '\n'.join(rows)+'''

Для кожної фінальної збірки збережено ELF, BIN, MAP, sdkconfig, dependency lock,
журнал і `size.json`. `embedded-integrity.json` перевіряє SHA-256 моделі та
входів безпосередньо в ELF, а також вирівнювання на 16 байтів. Отже, модель
не змінювалася при вбудовуванні. Повні розміри bootloader/partition table,
їхній внесок окремо від app, а також хеші BIN наведені в `results.json`.

## Сумісність операторів

Базові графи містять RESHAPE, 14 CONV_2D, 13 DEPTHWISE_CONV_2D, MEAN,
FULLY_CONNECTED та LOGISTIC. FP16 додатково містить 56 DEQUANTIZE.
QAT додатково містить SHAPE, STRIDED_SLICE та PACK. Повний перелік версій
і вхідних/вихідних типів — `prepared-02/manifest.json`, поле `graph`.

| Формат | Висновок аудиту зафіксованого Espressif TFLM |
|---|---|
| Original FP32 | FP32-гілки основних kernels наявні; target AllocateTensors/Invoke не перевірено. |
| FP16 | **Не підтримується без змін runtime/моделі:** DEQUANTIZE Prepare відхиляє FLOAT16, Eval не має такої гілки. |
| Improved PTQ INT8 | Потрібні INT8-гілки наявні; target AllocateTensors/Invoke не перевірено. |
| INT16×8 | Є INT16 activation / INT8 weight гілки, включно з INT64 bias; успіх на платі не доведений. |
| QAT-trained INT8 | Додаткові shape-оператори зареєстровано; їхні INT32-шляхи наявні, виконання всього графа на платі не перевірено. |

Доказ FP16: `source-audit/tensorflow/lite/micro/kernels/dequantize_common.cc`,
рядки 42–45, та `dequantize.cc`, switch у Eval. Підтримуються лише INT8,
INT16, UINT8 → FLOAT32. Це статично встановлена причина несумісності,
не вигаданий serial log і не спостережена помилка плати.

Для інших форматів «гілка є» не дорівнює підтвердженій підтримці всього графа:
ще мають пройти перевірки параметрів, планування arena і фактичний Invoke.
INT16×8 може використовувати reference paths; прискорення ESP-NN для нього
не стверджується. FP16-зберігання не доводить FP16-обчислення або меншу
пам'ять активацій. Нові kernels, деквантування ваг наперед чи перетворення
моделі тут не реалізовувалися.

## SRAM, PSRAM, Tensor Arena та час

Статична внутрішня SRAM = зайняті DIRAM + IRAM з MAP; окремий стовпець
показує лише DIRAM data+bss. Код в IRAM також займає внутрішню SRAM.
RTC-пам'ять винесено окремо в JSON. Ці числа не включають heap і стек RTOS.

| Формат | Статична SRAM | З неї data+bss | Peak SRAM heap | Peak PSRAM heap | Arena used | Invoke time |
|---|---:|---:|---|---|---|---|
'''+ '\n'.join(memory_rows)+'''

Налаштована місткість arena — **6 291 456 байтів у PSRAM**. Це лише параметр
прошивки: ні успішну фізичну алокацію, ні необхідний мінімум він не доводить.
У цій конфігурації немає статичних об'єктів у PSRAM; її динамічне використання
не виміряне. AllocateTensors, Invoke, фактичний arena_used_bytes, піки heap,
стек і час на ESP32-S3 для **всіх п'яти форматів залишаються Н/В**.

Прошивка містить local heap low-water monitor окремо для SRAM/PSRAM,
виведення largest free block та stack high-water mark. Вона виконує один
warm-up і десять timed Invoke на кожний вхід, загалом 50 timed calls.
Серіалізація виходів, memcpy, frontend та AllocateTensors не входять у час
Invoke. Показники враховують службові витрати benchmark; це не вимір раннього
boot. Незалежні максимуми різних heaps не слід видавати за одночасний пік.

Інвентаризація `serial-inventory.json` показала лише два Bluetooth COM-порти;
`usb-board-inventory.json` не виявила підключених Espressif або типових USB-UART
пристроїв. ESP32-плата не виявлена. Нічого не прошивалося. Дані desktop latency,
аналітичні оцінки arena чи розміри констант не підставлялися замість
апаратних вимірювань.

## Числова перевірка

Desktop TFLite 2.15.1 builtin runtime без делегатів, один CPU-потік:
AllocateTensors та Invoke успішні для кожної моделі на всіх п'яти входах.
Незалежна повторна перевірка відтворила всі виходи побітово; це перевірка
desktop-відтворюваності, **не відповідність ESP32 desktop runtime**.

Порівняння device/desktop: Н/В для всіх форматів. Для майбутнього запуску
`collect.py` перевіряє ідентичність моделі/входів і порівнює сирі виходи,
max/mean absolute error, RMSE, max LSB та top-1 agreement. Перелік необхідних
подій, 50 timing-записів і всі виходи обов'язкові; частковий запуск не
позначається завершеним. Синтетичні protocol tests відокремлені від
апаратних даних і підтверджують обробку пошкоджених/неповних журналів.
Пороги класифікації та нові критерії прийнятності моделі не задавалися.

## Висновок та артефакти

Обидва INT8-артефакти найкомпактніші серед цих файлів. Успіх збірки й
розміщення у Flash не встановлює достатність SRAM/PSRAM або прийнятну
затримку. FP16 має конкретний блокер у наявному runtime. Для решти форматів
остаточне рішення про придатність потребує запуску на ESP32-S3 N16R8.

Команди відтворення, запуску, зміни місткості arena та збору serial log —
у [README.md](README.md). Основні докази: `prepared-02/manifest.json`,
`source-audit/audit.json`, `verification.json`, `collector-tests.txt`,
`environment.json`, `results.json` і каталог фінальних збірок `build-results-02`.
Початкові діагностичні спроби зберігаються окремо і не є фінальними результатами.
'''
    with args.out.open('x', encoding='utf-8') as f:
        f.write(text)
    with (args.out.parent/'results.json').open('x', encoding='utf-8') as f:
        json.dump(dict(hardware_measured=False, models=results), f, indent=2, ensure_ascii=False)

if __name__ == '__main__':
    main()
