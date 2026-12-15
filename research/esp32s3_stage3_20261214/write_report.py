"""Render the Ukrainian report from validated physical observations."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    summary = json.loads((ROOT / 'summary.json').read_text())
    order = ['espdl-w8a8', 'espdl-w8a16', 'espdl-w16a16', 'tflm-w8a8', 'tflm-w8a16']
    timing_rows, memory_rows, numeric_rows, repeat_rows = [], [], [], []
    for name in order:
        result = summary[name]
        runs = result['cold_boots']
        reference = json.loads((ROOT / 'references' / f'{name}.json').read_text())
        events = [json.loads(line[6:]) for path in sorted((ROOT / 'runs' / name).glob('device-*.txt'))
                  for line in path.read_text().splitlines() if line.startswith('BENCH ')]
        times = np.array([e['us'] for e in events if e['event'] == 'invoke']) / 1000
        init = np.mean([r['init_us'] for r in runs]) / 1000
        timing_rows.append(f'| {name} | {reference["model_bytes"]} | {result["builds"]["app_bytes"]} | {init:.4f} | {times.mean():.6f} | {times.min():.3f} | {times.max():.3f} | {np.percentile(times,95):.3f} |')
        layout = json.loads((ROOT / 'runs' / name / 'size.json').read_text())['layout']
        static = sum(x['used'] for x in layout if x['name'] in ['DIRAM', 'IRAM'])
        first = runs[0]
        baseline = first['memory'][0]
        allocated = first['allocated']
        memory_rows.append(f'| {name} | {static} | {baseline["internal_free"]} | {first["heap_delta_initialized_bytes"]["internal"]} | {first["heap_delta_initialized_bytes"]["psram"]} | {allocated.get("arena_used", "—")} |')
        numeric_rows.append(f'| {name} | {max(r["max_error_lsb"] for r in runs)} | {first["max_absolute_error_vs_fp32"]:.10g} | {first["rmse_vs_fp32"]:.10g} | {first["output_at_dtype_limit_fraction"]:.3%} |')
        means = [r['latency_us']['mean'] / 1000 for r in runs]
        repeat_rows.append(f'| {name} | ' + ' / '.join(f'{v:.6f}' for v in means) + f' | {max(means)-min(means):.6f} | так |')
    timing = '\n'.join(timing_rows)
    memory = '\n'.join(memory_rows)
    numeric = '\n'.join(numeric_rows)
    repeat = '\n'.join(repeat_rows)
    text = f'''# Stage 3 — придатність ESP-DL для ESP32-S3 N16R8

Дослід розпочато 14 грудня, завершено 15 грудня 2026 року, Europe/Kyiv.
Початковий HEAD: `f1b3f28b99b806534b82b2146c9478970be3fa44`; `main`, чисте
робоче дерево. Всі нові файли — тільки в `research/esp32s3_stage3_20261214`.

## Висновок

**ESP-DL доцільно залишити кандидатом для окремого досліду загальної
класифікації звуків.** На фізичній платі працюють W8A8, змішаний W8A16
та W16A16; усі 2400 виміряних inference дали точні integer-виходи
відповідного desktop runtime, з повторенням після трьох апаратних скидань.
Найшвидший у цьому нейтральному графі — ESP-DL W16A16, 1,917835 мс у
середньому. ESP-DL W8A16 — 2,661338 мс. Водночас ESP-DL W8A8 — 11,131669 мс,
повільніше за TFLM W8A8 — 8,216848 мс. Універсальної переваги runtime немає.

Цей стенд **не встановлює якість розпізнавання побутових, природних звуків
чи людської мови**, не виконує ASR та не підтверджує придатність Extended
для плати. Він перевіряє виконання, пам'ять і числову відтворюваність малого
спільного CNN. Для вирішення акустичної задачі потрібен окремий експеримент
із погодженою загальною моделлю та дозволеним набором Development/Evaluation.
Final Holdout залишається зарезервованим.

## Джерела та зафіксовані версії

Переглянуто актуальні офіційні документацію й код 14.12.2026:

- ESP-DL **3.3.17**, Git `e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a`;
- ESP-PPQ **1.3.16**, Git `8af54796548b9b43c0b55420499ad9a300b1bc8c`;
- ESP-IDF **6.1**, Git `fff9895c82d744c7237be8847347bdd1b07c6643`;
- esp-tflite-micro **1.4.4**, ESP-NN **1.6.0**, dl_fft **0.8.0**,
  esp_new_jpeg **1.0.2**; компонентні locks збережені;
- desktop: Python 3.11.9, PyTorch 2.5.1 CPU, TensorFlow 2.15.1,
  NumPy 1.26.4; toolchain: Python 3.14.6, Xtensa GCC 15.2.0.

Офіційні посилання: [таблиця операторів pinned ESP-DL](https://github.com/espressif/esp-dl/blob/e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a/operator_support_state.md),
[quantizer pinned ESP-PPQ](https://github.com/espressif/esp-ppq/blob/8af54796548b9b43c0b55420499ad9a300b1bc8c/esp_ppq/quantization/quantizer/EspdlQuantizer.py),
[експорт моделі](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html),
[запуск](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_run_model.html),
[завантаження і пам'ять](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_load_test_profile_model.html).
URLs `latest` можуть змінитися; нормалізовані знімки, upstream SHA-256,
SHA-256 знімків та pinned URLs збережено в `source-review` і
`source-manifest.json`. Вихідні checkout ESP-DL/ESP-PPQ та tracked ESP-IDF
не модифіковані. Частина FBS loader надається як precompiled
`libfbs_model.a`; його SHA-256 зафіксовано, повного source-level аудиту
цієї бібліотеки не заявляємо.

## Сумісність та обчислювальний контракт

ESP32-S3 є підтримуваною ціллю з PIE V1. ESP-DL завантажує `.espdl`, а не
незмінний `.tflite`. Типовий шлях: PyTorch/ONNX → ESP-PPQ PTQ для
`target='esp32s3'` → `.espdl` → `dl::Model`. TensorFlow потребує шляху через
ONNX. Ваги й структура експорту мають відповідати runtime та конкретному
чипу; артефакти ESP32-P4 не слід підміняти артефактами ESP32-S3.

S3 використовує симетричне per-tensor квантування, scale = 2^exponent,
zero point = 0, округлення half-up. В актуальному quantizer для S3
задані 20-бітні обмеження накопичення W8A8 та 40-бітні для 16-бітних
активацій. Це інший контракт від довільних affine scales/zero points,
per-channel ваг та integer multipliers/shifts TFLite. Позначення INT16×8
не робить два експорти bit-exact еквівалентними між runtime.

| Оператор / група | W8A8 | W16A16 | Особливість W8A16 та межа перевірки |
| --- | --- | --- | --- |
| Conv 1D/2D, group=1 | так | так | W8A16 із static weights; Conv2D перевірено на платі |
| Depthwise Conv | так | так | у цьому exporter W8A16 підвищує **ваги depthwise до INT16**; перевірено |
| Gemm / fully connected | так | так | static weights W8A16; перевірено |
| MatMul | так | так | W8A16 тільки static input1; на платі цього стенда не перевірено |
| ReLU | так | так | у тестовому експорті злитий із Conv; перевірено |
| ReduceMean / GlobalAveragePool | так | так | тут ReduceMean S8/S16, окремий W8A16 не потрібен; ReduceMean перевірено |
| Add/Mul, Concat, Reshape, Transpose | так | так | підтримка залежить від атрибутів/форм; лише source review |
| Sigmoid | так | так | LUT/квантування потрібно перевіряти на конкретному експорті; тут не виміряно |
| Softmax | integer-вхід | integer-вхід | вихід FP32 за контрактом; у цьому стенді не використовується |

Повна офіційна таблиця не гарантує підтримку кожної ONNX-архітектури:
Conv groups допускають 1 або input_channels; depth multiplier цього
контрольного графа — 1. Обмеження pooling, broadcasting, layout, axes,
динамічних форм та nonlinear LUT слід звіряти для кожного конкретного
експорту. BatchNorm зазвичай потребує fusion на етапі експорту; успіх
такого перетворення для Extended у цьому досліді не перевіряли.
STFT/resampling/log-mel, streaming frontend та класифікація аудіо тут не
тестувалися; наявність audio utilities ESP-DL не підтверджує відповідність
фронтенду AcousticLab.

Формати W8A16 підтримуються актуальною гілкою; їхній анонс з v3.3.11 не
означає, що будь-який layer матиме 8-бітні ваги. Фактичний
`export-descriptions/w8a16.info` містить W8A16 Conv/Gemm, S16 depthwise,
S16 ReduceMean і INT64 biases. W16A16 має INT16 ваги; активації W8A16
та W16A16 займають однакову кількість байтів за однакової форми.

FP32-модель і FP32-еталон запускаються тільки на ПК; усі модельні
активації, входи та виходи пристрою — INT8/INT16, що перевірено за
export description і TFLite tensor metadata. Це **не твердження про
відсутність будь-якої float-арифметики всередині integer kernels**:
наприклад, штатний ESP-DL ReduceMean використовує float при масштабуванні
integer-суми. Runtime не модифіковано. Якщо потрібна суворо цілочисельна
реалізація кожної внутрішньої операції, цей контракт потребує окремого
узгодження й аудиту; тут FP32 inference-граф на MCU не запускався.

## Ізольована нейтральна задача

Використано дозволений нейтральний граф, а не pretrained акустичну модель.
`prepare.py` генерує спільні фіксовані ваги без оптимізації/навчання:
вхід 1×96×64×1 → Conv 3×3 stride 2 valid, 8 каналів → ReLU → depthwise
3×3 stride 2 valid → ReLU → mean по просторових осях → dense 8→4.
Усього 196 параметрів із biases, приблизно 0,130 млн MAC без reductions.
Чотири виходи — нейтральні числа, а не категорії AcousticLab.

FP32 реалізації PyTorch та Keras використовують ті самі ваги й padding;
максимальна різниця на восьми входах — **1,1920928955078125×10⁻⁷**
(`fp32-equivalence.json`). Це фіксує спільну вихідну задачу до PTQ.
Експорти після PTQ мають різні ваги/scales/biases і правила requantization.
Порівняння нижче описує **кінцеві deployment-шляхи спільного графа**;
це не чистий вимір різниці runtime на тотожному integer артефакті.

Калібрування — 32 синтетичні uniform(-1,1) тензори із seed 271828;
оцінювання — інший seed 161803, 8 тензорів, зокрема нуль, константи +1/−1
та ramp. Постійні входи навмисно перевіряють поведінку поза типовим
розподілом калібрування. Дані не є репрезентативною акустичною вибіркою.
TFLite desktop reference — TensorFlow Lite BUILTIN_REF; ESP-DL reference —
ESP-PPQ TorchExecutor після відповідного PTQ. На кожному шляху desktop
одержує ті самі квантовані значення, що записані у Flash плати.

Дві FP32 реалізації та п'ять квантованих артефактів збережено окремо від
наявних моделей. Extended, 522 виходи/карта/MID/порядок, production-конфіг,
пороги, ваги й desktop-застосунок не змінені. Stage 1/2 не перезаписані.
Не було мікрофона, запису аудіо, цільового навчання категорій або доступу
до Final Holdout.

## Апаратний протокол

ESP32-S3 N16R8, rev. 0.2, ідентифіковано через COM42;
апаратні повідомлення підтверджують 16777216 bytes Flash, 8388608 bytes
PSRAM та CPU 240 MHz. Flash DIO 80 MHz, octal PSRAM 80 MHz, performance
build ESP-IDF. Код не запускає Wi-Fi, BLE чи мікрофон. ESP-DL виконується
single core, TFLM — у тому самому main-task протоколі, SRAM-бюджет 128 KiB.

На кожний формат: три апаратні reset/boot без вимикання живлення,
8 входів × 20 timed inference = 480 вимірювань; додатково 48 warm-up.
Разом: **15 серій, 2400 timed inference та 240 warm-up**.
Після кожного reset модель ініціалізується заново.
Вхід відновлюється через memcpy та перевіряється memcmp перед кожним
inference. Timed region містить лише `model.run()` / `model.Invoke()`;
refill, перевірка входу, UART і delay перебувають поза ним.
Після inference зберігаються всі чотири integer-виходи.
Розподіл P95 обчислено по всіх 480 часах формату, NumPy linear percentile.
Роздільність esp_timer — мікросекунда; накладні витрати двох читань таймера
не віднімали. Час ініціалізації не включає boot/PSRAM test/хешування Flash.

Моделі та вхідні buffers звірено SHA-256 безпосередньо на MCU, а потім
незалежно за символами ELF. Вхід і вихід кожного варіанта фактично лежать
у внутрішній RAM (`input_external=false`, `output_external=false`).
Пошкоджені, неповні, повторені, stale-input captures аналізатор відхиляє.

## Фактичні розміри та швидкодія

Усі розміри — bytes, усі часи — ms. Рядок — однаковий variant із трьома boots.

| Шлях | Модель | App BIN | Init mean | Inference mean | Min | Max | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{timing}

App BIN — фактичний повний application image, що включає runtime,
модель, незмінні тестові входи й діагностику; це не розмір runtime окремо.
Bootloader — 21120 bytes, partition table — 3072 bytes, окремо від App BIN.
ESP-DL `.espdl` тут містить `export_test_values=True`: один вбудований
desktop self-test input/output. TFLite такого дубліката не має, тому
різниця розміру моделей **не дорівнює різниці пакування лише ваг**.
ESP-DL compile stripping вимкнено: розмір не є оптимізованим мінімумом.
Сам нейтральний граф значно менший за практичну загальну звукову модель.

У межах спільної архітектури W16A16 та змішаний W8A16 ESP-DL швидші
за TFLM INT16×8; W8A8 TFLM швидший за W8A8 ESP-DL. Формати й PTQ
контракти відрізняються, тож це не оцінка чистого runtime speedup.
Причину конкретного порядку W16A16 < W8A16 < W8A8 на ESP-DL не
профілювали по kernels; мала геометрія та kernel dispatch не дозволяють
екстраполювати цей порядок на іншу мережу. Пряме порівняння цих чисел
зі Stage 2 Extended некоректне.

## SRAM, PSRAM та Flash

| Шлях | Linker static SRAM | Heap SRAM до init | Δ heap SRAM після init | Δ heap PSRAM після init | TFLM arena used |
| --- | ---: | ---: | ---: | ---: | ---: |
{memory}

Linker static SRAM — сума `DIRAM.used + IRAM.used` з `size.json`, включно
з code/data/bss у внутрішній пам'яті. Це інша метрика, ніж heap occupancy;
не слід просто вважати її сумою пам'яті всієї системи без heap/tasks/стеків.
Δ — виміряна різниця free heap між baseline та initialized; усі три boots
мають ті самі initialized deltas. Повні free/largest/min значення до init,
після init та після inference наведено в `summary.json` і UART.

TFLM резервує 131072 bytes внутрішньої arena; used 38924/36588 bytes
не є знайденим мінімумом. ESP-DL отримує internal budget 131072 bytes
та greedy planner; його Δ включає metadata та ініціалізацію runtime.
У цьому стенді пам'ять під активації переважно внутрішня; мізерне PSRAM
споживання цього малого графа не доводить, що велика модель не потребує
PSRAM чи поміститься в SRAM. Arena/бюджет не оптимізували по мінімуму.

`internal_min`/`psram_min` ESP-IDF — lifetime low-water marks, включно
з попередніми фазами boot/hash/init. Поле
`heap_peak_from_baseline_bytes` — baseline free мінус lifetime minimum;
це консервативна діагностична величина, **не ізольований inference peak**.
Для вимірювання піка лише inference потрібен окремий локальний heap
monitor. У звіті фактичне споживання не підмінено розміром арени.

Flash містить `.espdl` у вирівняній rodata; завантаження з окремої
partition/SD також є API ESP-DL, але тут не вимірювалися.
`param_copy=true` дозволяє копіювати параметри у RAM за політикою runtime;
`param_copy=false` залишає їх у Flash з іншим компромісом доступу.
Місткість PSRAM не замінює internal SRAM, а частота/кеш/розміщення даних
впливають на час. Flash-only parameters, PSRAM-арени, cache tuning,
dual-core та мінімальний internal budget не benchmark-увалися.

## Числова відповідність та повторюваність

| Шлях | Max LSB проти свого desktop | Max abs проти спільного FP32 | RMSE проти FP32 | Виходи на межі dtype |
| --- | ---: | ---: | ---: | ---: |
{numeric}

Для всіх 2400 invocation **кожний** із чотирьох integer-виходів збігся
з відповідним desktop reference: max absolute device-vs-desktop error
= 0, top-1 agreement = 100%. Виходи відтворюються між repeats та boots.
Top-1 тут — узгодженість обчислень, а не точність класифікації звуків.
FP32 error включає квантування входу, ваг, проміжних активацій і виходу.
Значення на межі dtype є індикатором clipping; для INT8 synthetic stress
входів це суттєво. Збіг device з desktop не виправляє PTQ saturation.

TFLM INT16×8 зберігає значну помилку на стресових входах у цьому експорті:
більша розрядність активацій не гарантує достатнього calibrated range.
Це не ознака дефекту його kernels: device точно відтворює desktop.
ESP-DL W16A16 дає найменшу помилку цього контрольного набору, W8A16 —
проміжну. Перевага за цими числами не переноситься на AudioSet/Extended
чи достовірність розмітки; семантичної оцінки не виконували.

| Шлях | Mean inference по трьох boots, ms | Розмах mean, ms | Integer-виходи однакові |
| --- | --- | ---: | --- |
{repeat}

Це короткий відтворюваний прогін на одній платі та одному firmware build
на формат. Тривалий stress, температурний дрейф, різні плати/живлення,
sleep/wake, оновлення firmware та power-cycle не перевірялися.

## Перспективи та рішення

W8A16 вартий наступного окремого експерименту: у цього графа він
поєднує 16-бітні активації з 8-бітними вагами Conv/Gemm та числово
точно виконує свій desktop-контракт. Для depthwise-heavy архітектури
слід заздалегідь врахувати INT16 fallback ваг, інший обсяг параметрів,
int64 bias та спеціальні layouts. Перенесення незмінного TFLite INT16×8
за назвою формату не зберігає його обчислювальний контракт.

W16A16 також технічно придатний для подальшого дослідження: найнижча
числова помилка та найменший час саме цього стенда. На великих моделях
16-бітні ваги збільшують потребу в Flash/RAM та трафік; поточний результат
не встановлює універсального компромісу й не гарантує такої швидкодії.

Практичний наступний крок — окремий дозвіл на дослід загальної
акустичної моделі з незмінною FP32-архітектурою, дозволеним calibration
subset та окремою evaluation-частиною поза Final Holdout. Потрібні
перевірка всіх операторів/експортованих dtype, повних виходів, frontend
еквівалентності, реальної RAM з великими активаціями та акустичних метрик.
Для AcousticLab параметри window 0,975 с, hop 0,5 с, 16 kHz, patch 96×64,
internal hop 48 залишаються незмінними. **Рішення про заміну production
runtime або придатність Extended за результатами Stage 3 не приймається.**

## Артефакти, перевірки та стан плати

Код стенда, UART-події, конфігурації, компактні references/метрики,
operator/export descriptions, locks, ліцензії та manifests зберігаються
в Git. Бінарні експорти, входи, ELF/BIN/MAP, raw UART та повні образи Flash
зареєстровані з SHA-256, призначенням і відновленням у
`excluded-artifacts.json`; незалежний backup не підтверджено.

9 тестів Stage 3 аналізатора пройдено; регресійні аналізатори
Stage 2 — 8, Stage 1 — 7, першого benchmark — 6 тестів пройдено.
Загальні тести репозиторію: **146 passed, 66 warnings**, exit 0.
ELF payloads п'яти firmware, SHA моделей/входів і integer tensor metadata
перевірено окремо (`integrity.json`). Підсумкові перевірки scope, hashes,
whitespace та Git зафіксовано у `validation.json`.

Попередні 16 MiB Flash зчитано до першого запису. Після від'єднання плати
невдала спроба відновлення не відкрила порт і не записала Flash; після
повторного підключення перевірено MAC тієї самої плати та виконано
відновлення. Підсумок повного readback і SHA-256 —
`final-device-state.json`; фінальний звіт приймається лише після
`restored_exact_pre_stage3_flash=true`.
Автоматичного push немає.
'''
    (ROOT / 'REPORT.uk.md').write_text(text, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
