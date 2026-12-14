"""Render the Ukrainian report exclusively from completed physical measurements."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run-03'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    result = load(RUN / 'device-results.json')
    assert result['complete'] and not result['failures']
    manifest = load(HERE / 'prepared-05/manifest.json')
    model = manifest['models']['Extended_INT16x8']
    build = load(RUN / 'build-summary.json')
    size = load(RUN / 'size.json')
    latency = result['latency']
    numerical = result['numerical']
    memory = result['memory_events']
    baseline = next(row for row in memory if row['stage'] == 'baseline')
    allocated = next(row for row in memory if row['stage'] == 'allocated')
    completed = next(row for row in memory if row['stage'] == 'complete')
    timing_rows = '\n'.join(f'| {label} | {latency[key]/1e6:.6f} |' for key, label in
                            [('min', 'Мінімум'), ('mean', 'Середнє'), ('median', 'Медіана'), ('p95', 'P95'), ('max', 'Максимум')])
    memory_rows = []
    for kind, label in [('internal', 'Внутрішня SRAM heap'), ('psram', 'PSRAM heap')]:
        memory_rows.append(f'| {label} | {baseline[kind+"_total"]} | {baseline[kind+"_free"]} | '
            f'{allocated[kind+"_free"]} | {completed[kind+"_free"]} | '
            f'{min(row[kind+"_min_free"] for row in memory)} | '
            f'{completed[kind+"_largest"]} | {result["heap_peak_used_bytes"][kind]} |')
    memory_table = '\n'.join(memory_rows)
    static_rows = '\n'.join(f'| {row["name"]} | {row["used"]} |' for row in size['layout'] if row['name'] not in ('Flash Code', 'Flash Data'))
    op_rows = '\n'.join(f'| {row["name"]} | {row["version"]} | {model["graph"]["counts"][row["name"]]} | '
                        f'{", ".join(row["inputs"])} → {", ".join(row["outputs"])} |' for row in model['graph']['signatures'])
    classes = list(csv.DictReader((HERE / 'prepared-05/yamnet_extended_class_map.csv').open(encoding='utf-8-sig')))
    events = [json.loads(line[6:]) for line in (RUN / 'device.txt').read_text(encoding='utf-8').splitlines() if line.startswith('BENCH ')]
    predictions = []
    for event in events:
        if event['event'] == 'output':
            scores = np.frombuffer(bytes.fromhex(event['hex']), dtype='<i2')
            index = int(scores.argmax())
            predictions.append(f'| {manifest["samples"][event["sample"]]["category"]} | {index} | '
                               f'{classes[index]["display_name"]} | {(int(scores[index])-model["output"]["zero"])*model["output"]["scale"]:.6f} |')
    prediction_rows = '\n'.join(predictions)
    fp = manifest['fp32_comparison']
    report = f'''# Stage 1 — ESP32-S3 N16R8, YAMNet Extended INT16×8

Дата: 14 грудня 2026 року, Europe/Kyiv. Початковий HEAD:
`14a8c8543d5b095b2679320e7b0f8a3ad0bac996`. Початкове робоче дерево чисте.

**Фізичне виконання моделі підтверджено. Для поточного застосунку з hop 0,5 с
ця реалізація непридатна до роботи в реальному часі:** середній Invoke
{latency['mean']/1e6:.3f} с, тобто {latency['mean']/500000:.1f} інтервалів hop.
Це співвідношення розраховане з фактичного часу, а не окреме вимірювання.
Висновок стосується зафіксованих моделі, реалізацій операторів і memory placement.
Успішні AllocateTensors/Invoke та місткість пам'яті підтверджено.
Числову еквівалентність потрібно оцінювати окремо за наведеними нижче
фактичними розбіжностями; якість загального розпізнавання цим ресурсним
smoke benchmark не підтверджена.

## Платформа та залежності

Фізична ESP32-S3 QFN56 rev. 0.2, embedded PSRAM 8 МБ AP_3v3, Flash 16 МБ;
Flash ID manufacturer 0x68, device 0x4018. Підключення USB–UART CH343,
COM42, консоль 115200 baud; прошивання 921600 baud. Початковий Win32_SerialPort
показував тільки Bluetooth-порти; повторний PnP inventory та esptool виявили плату.
Ідентифікація Flash: [flash-id.txt](run-01/flash-id.txt), USB inventory:
[usb-inventory.json](run-01/usb-inventory.json).

CPU 240 МГц; Flash DIO 80 МГц; octal PSRAM 80 МГц із boot memory test.
ESP-IDF 6.1.0 commit `fff9895c82d744c7237be8847347bdd1b07c6643`;
Xtensa GCC 15.2.0 `esp-15.2.0_20251204`; CMake 4.0.3; build Python 3.14.6;
esp-tflite-micro 1.4.4; esp-nn 1.6.0. SDK не має змінених tracked-файлів,
лише generated untracked `tools/requirements/requirements.merged.txt`.
Desktop: Python 3.11.9, TensorFlow 2.15.1, NumPy 1.26.4;
TFLite builtin без default delegates, один CPU-потік.
Повні pip snapshots та component hashes збережено в `run-03/*lock*`.
Task watchdog увімкнений із panic, timeout 60 с, підписані benchmark-task
та idle tasks; його reset і `vTaskDelay(1)` відбуваються між завершеними Invoke.

## Аудит моделі та повторне використання

Використано наявний ESP-IDF-проєкт, resolver, embedding через assembler incbin,
memory telemetry, ELF verifier і числовий колектор. Додано окремий Stage 1
прапорець, sdkconfig і параметризовану кількість повторів без дублювання компонентів.
Попереднє дослідження 2026-12-12 стосувалося 521 класу та не мало апаратних
вимірювань; його результати не переносилися на Extended.

Модель: `{model['source']}`; версія `{model['version']}`;
SHA-256 `{model['sha256']}`; {model['model_bytes']} байти.
Хеш збігається з `models/registry.json`, export manifest та payload у фінальному ELF.
Архітектуру, ваги, квантування й класифікаційні пороги не змінювали.
Карта зберігає всі 522 індекси, MID, назви та порядок, включно з `521: Drone`;
SHA-256 `{manifest['class_map_sha256']}`.

| Тензор | Форма | Тип | Байти | Scale | Zero point |
| --- | --- | --- | ---: | ---: | ---: |
| Вхід | [1,96,64] | INT16 | 12288 | {model['input']['scale']:.17g} | 0 |
| Вихід | [1,522] | INT16 | 1044 | {model['output']['scale']:.17g} | 0 |

На платі перевірено типи, rank/dims, byte counts, scale та zero point;
інакше прошивка завершує benchmark як помилковий. Сирі виходи збережено повністю.

| Оператор | Версія | Кількість | Типи входів → виходів |
| --- | ---: | ---: | --- |
{op_rows}

Усі ці оператори зареєстровані наявним resolver і фактично виконані на платі.
INT16×8 Conv2D, DepthwiseConv2D, FullyConnected з INT64 bias проходять
reference integer paths; Logistic INT16 також reference; Mean INT16 використовує
common helper. ESP-NN s8 fast paths призначені для INT8 і до цих INT16 входів
не застосовуються. SHAPE/STRIDED_SLICE/PACK/RESHAPE — стандартні micro kernels.
Докази dispatch, рядки та SHA локальних джерел: [operator-audit.json](operator-audit.json).
Per-operator апаратний профайлер не встановлювався; частки часу окремих вузлів невідомі.

## Компіляція та Flash

Фінальний `run-03`: build exit {build['build_exit']}, ELF payload verification PASS,
esptool write verification PASS. App BIN: {build['app_bytes']} байти;
SHA-256 `{build['app_sha256']}`. Bootloader {(RUN/'bootloader.bin').stat().st_size}
байт, partition table {(RUN/'partition-table.bin').stat().st_size} байти.
Factory partition 0x10000…0xffffff, місткість 0xff0000 байт. Модель й входи
відображаються з Flash; FP32-модель на плату не переносили.

Статичні memory regions за MAP/esp-idf-size, окремо від heap:

| Region | Використано, байт |
| --- | ---: |
{static_rows}

## Апаратні вимірювання

Джерела: [сирий журнал](run-03/device.txt), [машиночитані результати](run-03/device-results.json).
Один reset, шість різних входів, один warm-up на кожен, потім три timed Invoke:
18 вимірюваних плюс 6 прогрівальних виконань. Init: {result['init_us']/1000:.3f} мс
від app_main до отримання тензорів, включно зі службовим baseline printf;
ранній boot і PSRAM memory test не включені. Це не чистий час AllocateTensors.
Inference timer охоплює тільки Invoke; memcpy, frontend, serial та затримки
між викликами виключені. P95 — NumPy percentile з лінійною інтерполяцією;
описує лише цю невелику серію.

| Статистика inference | Секунди |
| --- | ---: |
{timing_rows}

Tensor arena у PSRAM: резерв {result['start']['arena_capacity']} байт,
TFLM `arena_used_bytes()` {result['allocated'][0]['arena_used']} байт.
Мінімально працездатний резерв не шукався; невикористана частина зарезервованої
arena залишається недоступною загальному heap.

| Heap | Total | Free baseline | Free allocated | Free complete | Minimum free | Largest block complete | Peak used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{memory_table}

Усі значення — байти. Peak used = total − minimum free. Незалежні піки SRAM
та PSRAM не означають одночасний сумарний пік; статичні секції не входять до
heap-таблиці. Monitor працює від app_main, ранній boot не охоплено.
Найменший stack watermark: {min(row['stack_min_free_bytes'] for row in memory)} байт.
Largest blocks та всі проміжні free/minimum значення збережено в сирому журналі.
Heap drift між першим і останнім завершеним входом:
SRAM {result['memory_drift_bytes']['internal']} байт,
PSRAM {result['memory_drift_bytes']['psram']} байт.
Це короткочасне спостереження, не доказ відсутності довготривалих витоків.
Помилок Invoke/ініціалізації та watchdog reset у фінальній серії не виявлено;
reset reason {result['reset_reason']} (POWERON після EN reset), один boot у capture,
додаткове спостереження 5 с після complete. Watchdog fault injection не проводився.

## Числова відповідність і загальні звуки

Шість існуючих нейтральних записів ESC-50: стукіт, клавіатура, пилосос,
наливання води, кашель, краплі води. Використано перше вікно 0,975 с та
незмінний desktop frontend із resampling 16 кГц, patch 96×64 та internal hop 48.
Аудіофронтенду, мікрофона, I²S, Wi-Fi і змін desktop-застосунку немає.
Входи PC/device однакові побайтово, SHA-256
`{model['inputs_sha256']}`; перевірені в ELF.
Final Holdout нового корпусу не відкривався і не використовувався.
ESC-50 має CC BY-NC 3.0; джерела, attribution та WAV SHA — у prepared manifest.

Порівняння всіх 6 × 522 сирих виходів ESP32 із desktop INT16×8:
bit exact **{numerical['bit_exact']}**, max LSB {numerical['max_lsb']},
max absolute error {numerical['max_abs']:.12g}, mean absolute error {numerical['mean_abs']:.12g},
RMSE {numerical['rmse']:.12g}, top-1 agreement {numerical['top1_agreement']:.6f}.
Production numerical tolerance не задавався й не підбирався.
{'Числова еквівалентність не підтверджена: спостерігаються розбіжності сирих виходів та/або ranking. Це невирішена проблема відповідності PC/device; прийнятність похибки зміною порогів не встановлювалася.' if not numerical['bit_exact'] else 'Сирі виходи побайтово збігаються на цих шести входах.'}
Перевірки SHA джерела, ELF payload та esptool flash verification пройшли;
контракт форми/типу/квантування на платі збігається. Це звужує проблему,
але не встановлює причину: runtime, окремі оператори та робота з пам'яттю
потребують подальшої локалізації; доведеного дефекту конкретного kernel немає.
Незалежно повторено 24 desktop Invoke із заморожених inputs.bin та ще
24 через TFLite BUILTIN_REF: обидва режими побайтово відтворюють збережені
desktop-виходи. Результати: [desktop-revalidation.json](desktop-revalidation.json),
[desktop-reference-revalidation.json](desktop-reference-revalidation.json).
Отже, кількість повторів на ПК і вибір builtin/reference desktop kernels
не пояснюють спостережувані розбіжності.
Підміна runtime-залежностей або виправлення зовнішніх kernels у цьому етапі
не виконувалися. Для локалізації потрібне окреме порівняння проміжних активацій.

Фактичний top-1 ESP32 (діагностика без порогів):

| Вхід | Індекс | Категорія моделі | Score |
| --- | ---: | --- | ---: |
{prediction_rows}

Extended FP32 використано лише на ПК як числовий еталон на тих самих float mel
patches: max abs {fp['max_abs']:.9f}, mean abs {fp['mean_abs']:.9f},
top-1 agreement із desktop INT16×8 {fp['top1_agreement']:.6f}.
Це порівняння форматів, а не перевірка правильності назв класів.
Наприклад, desktop top-1 Drone для клавіатури/пилососа та Animal для кашлю демонструє,
що числова відповідність не доводить коректну загальну класифікацію.
Пороги та модель для виправлення цих випадків не змінювалися.

## Помилки, обмеження та відтворення

Початкова збірка `run-01` була відхилена compiler format checks через `%d`
для `int32_t`; виправлено явними приведеннями до int без обходу перевірок.
Основну консоль перемкнуто на фактично підключений USB–UART CH343.
Збір журналу `run-02` із 10 timed Invoke на вхід зупинено після двох вимірювань
43,539475 та 43,539660 с; це неповний діагностичний capture, не успішна серія.
Через тривалість inference фінальний протокол заздалегідь скорочено до
трьох повторів на вхід; його дані не змішувалися з run-02.
Початкові невдалі підготовки збережено локально як scratch; валідні manifests
prepared-04/05 фіксують відповідні протоколи.

Підтверджено виконання з пам'яттю цієї плати, але поточний час набагато
перевищує 0,975 с window і 0,5 с hop. Придатність до безперервної загальної
класифікації в конфігурації застосунку **не підтверджена; за latency — непридатна**.
Можливе лише повільне виконання готових тензорів у зафіксованій конфігурації.
Не досліджувалися мінімальна arena, інші placements, оптимізації операторів,
довготривалі витоки, температурна стабільність, енергоспоживання чи аудіотракт.

Відтворення: [README.uk.md](README.uk.md). Незмінні моделі, конфігурації,
код, версії та SHA: [evidence-manifest.json](evidence-manifest.json).
Перед прошиванням прочитано всі 16 МБ початкової Flash до
`run-01/preexisting-flash.bin`; SHA-256
`bfb9e51e2c50c9753ebb1aa92ad88e136f2421c69d62af45584b9766d09b8419`.
Фінальну benchmark-прошивку залишено на платі. Моделі, WAV, tensor arrays,
BIN/ELF/MAP і backup не включені до звичайного Git; шляхи, SHA, призначення
та відновлення наведені в evidence manifest. Незалежна зовнішня резервна
копія цих виключених артефактів не підтверджена.

Автоматичні перевірки: 7 Stage 1 collector tests і 6 попередніх collector tests
PASS; Python syntax checks PASS; ESP-IDF build PASS; ELF payload integrity PASS;
physical flash verify PASS; повний physical capture PASS;
PC/device comparison виконано, його числові результати наведені вище без
автоматичного прийняття розбіжностей як допустимих.
Фінальні Git-перевірки та список змінених файлів: [validation.json](validation.json),
[CHANGED_FILES.txt](CHANGED_FILES.txt). Push не виконувався.
'''
    with (HERE / 'REPORT.uk.md').open('x', encoding='utf-8') as stream:
        stream.write(report)


if __name__ == '__main__':
    main()
