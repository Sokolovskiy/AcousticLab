"""Render the Ukrainian report from frozen measured evidence."""
from common import HERE, read


def main():
    summary = read(HERE / 'summary.json')
    schemes = ['w8a8', 'w8a16', 'w16a16']
    hardware = summary['hardware']
    desktop = summary['desktop']
    lines = ['''# Stage 4 — ESP-DL, повнорозмірна стандартна YAMNet

Дата: 15 грудня 2026 року, Europe/Kyiv. Початковий HEAD і фінальний Stage 3:
`b54711cdc373bf93c7ad272af0709563fb411633`; `main`, чисте робоче дерево.
Усі нові файли — `research/esp32s3_stage4_20261215`; Stage 1–3, production
Extended, конфігурації моделей і desktop-застосунок не змінені.

## Висновок

Усі три формати **фізично виконуються** на ESP32-S3 N16R8 у перевіреній
конфігурації з вагами у Flash. Проте успіх завантаження й швидкодія самі
по собі не підтверджують числову або акустичну придатність. Нижче окремо
наведено точність до FP32, відповідність desktop/device та повторюваність.
**Production-формат для AcousticLab цим дослідом не схвалено.**

Найперспективніший виміряний компроміс для подальшого дослідження —
**W8A16**: близько 364 ms, модель 3,89 MB, desktop Top-1 agreement 82,64%.
Він потребує з'ясування розбіжності desktop/device до 0,071777 у score.
W8A8 швидший, але деградує до 22,22% Top-1 agreement із FP32. W16A16
найточніший на desktop (89,58%), але близько 606 ms перевищує hop 500 ms
і має власну desktop/device розбіжність до 0,011292. Енергетичний оптимум
визначити неможливо без вимірювання енергоспоживання.

Це повний стандартний класифікатор із 521 категорією. Результати **не
підтверджують автоматично придатність Extended із 522 категоріями** та
не переносяться на його ваги, PTQ, конфігурації чи результати Stage 1–2.

## Модель та незмінність задачі

Оригінальні публічні ваги Google YAMNet:
`13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`,
15 296 092 bytes. Strict topology loading без `skip_mismatch`, без навчання.
FP32 Keras має 3 751 369 параметрів із BatchNorm statistics. Усі 27 Conv,
27 BatchNorm/27 ReLU, global average, Dense 1024→521 та sigmoid збережені.
BatchNorm folding і ReLU fusion — штатні алгебраїчні перетворення експорту;
backbone, ширина й категорії не скорочені. Карта `classes.json` містить
усі індекси, MID, назви й порядок 521 стандартної категорії.

Числове порівняння FP32 Keras/PyTorch на 336 реальних патчах:
max abs 2,1457672×10⁻⁶; Keras/ONNX Runtime: max abs 2,5629997×10⁻⁶.
Перевірки `allclose(atol=2e-5, rtol=2e-4)` пройшли. Докази:
`fp32-equivalence.json`, `onnx-fp32-equivalence.json`, `fp32-source.json`.
FP32 inference виконувався тільки на ПК.

Вхід класифікатора — log-mel 96×64, batch=1. Canonical TensorFlow YAMNet
frontend на ПК; mono, resampling 16 kHz, вікно 0,975 s; internal patch hop
48 mel frames. Пристрій одержує готовий quantized NHWC patch. Застосунок
із hop 0,5 s не змінювався. STFT/resampling, waveform API, embedding та
повна потокова аудіосистема на MCU не benchmark-увалися. Мікрофон/LoRa
не підключалися.

## Дані й метрики

Лише існуючий **Development**: 64 calibration clips (12 speech, 26 nature,
26 other/побутові) і 48 evaluation clips (8 speech, 20 nature, 20 other).
По три рівномірно розташованих вікна на clip: 192 calibration та
144 evaluation patches. Group union за source/uploader, speaker, book,
chapter; детермінований SHA-256 поділ та наперед задані квоти. Групи,
файлові SHA-256 і decoded PCM hashes між вибірками не перетинаються.
Final Holdout не читали, не використовували для PTQ/порогів/аналізу.
Спеціалізовані музичні дані не завантажували; наявні оригінали не змінювали.

Це обмежена research-вибірка Development, не фінальна оцінка generalization.
У 43 із 48 evaluation clips є хоча б одна publisher Positive серед 521
категорії. Розмітка clip-level, не синхронізована з окремими вікнами;
прослуховування/нової ручної розмітки не було. Scores трьох вікон
усереднюються на clip. Unknown не є Negative. Відомих label entries — 106;
негативні мітки дуже розріджені. Masked precision/F1 не слід тлумачити як
повну якість розпізнавання 521 категорії. Поріг 0,5 фіксований, не підбирався.

Top-1 agreement — збіг argmax; Top-5 — середнє |A∩B|/5, додатково збережено
exact set agreement. Стабільне сортування розв'язує ties за індексом.
Усі помилки scores рахуються по всіх 144×521 виходах відносно FP32
на початкових, неквантованих входах; тому включають input PTQ error.

| Формат | MAE | RMSE | Max abs | Top-1 agreement | Top-5 overlap | Exact Top-5 set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |''']
    for scheme in schemes:
        m = desktop[f'espdl-{scheme}']['comparison']
        lines.append(f'| {scheme} | {m["mae"]:.9f} | {m["rmse"]:.9f} | {m["maximum_absolute_error"]:.9f} | {m["top1_agreement"]:.2%} | {m["top5_set_agreement"]:.2%} | {m["top5_exact_set_agreement"]:.2%} |')
    lines.extend(['', '| Модель | Clip Positive hit@1 | hit@5 | Masked TP/FP/FN | Masked recall | Masked F1 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for name in ['fp32'] + [f'espdl-{s}' for s in schemes]:
        m = desktop[name]['classification']
        lines.append(f'| {name} | {m["positive_label_hit_at_1"]:.2%} | {m["positive_label_hit_at_5"]:.2%} | {m["masked_tp"]}/{m["masked_fp"]}/{m["masked_fn"]} | {m["masked_recall"]:.2%} | {m["masked_f1"]:.6f} |')
    lines.append('''
FP32 є числовим еталоном форматів, а не еталоном достовірності розмітки.
Відмінності невеликої clip-вибірки не доводять перевагу PTQ над FP32.

## Контракт ESP-DL та аудит

Зафіксовано ESP-DL 3.3.17 (`e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a`),
ESP-PPQ 1.3.16 (`8af54796548b9b43c0b55420499ad9a300b1bc8c`), ESP-IDF 6.1
(`fff9895c82d744c7237be8847347bdd1b07c6643`). Знімки пакетів, dependency locks,
версії й хеші — у каталозі. Upstream checkout не модифіковані.

S3: symmetric per-tensor, power-of-two scales, zero point=0, half-up.
Конфігурації всіх tensor inputs/outputs, bits/scales/ranges/rounding/state —
`audit-*.json`; фактичний FlatBuffer — `binary-audit-*.json` та
`export-descriptions/*.info`. У serialized графах 27 Conv, ReduceMean,
Gemm і Sigmoid/LUT; ReLU fused. Всі оператори успішно виконалися на MCU.
FP32 graph tensors або FP32 fallback не виявлено. Це не означає відсутність
будь-якої float-арифметики всередині integer kernels: зокрема штатний
ReduceMean використовує float для масштабування integer-суми.

| Запитаний формат | Ваги звичайних Conv / Gemm | Depthwise | Активації | Bias |
| --- | --- | --- | --- | --- |
| W8A8 | INT8 | INT8 | INT8 | INT32 |
| W8A16 | INT8 | **INT16** | INT16 | INT64 |
| W16A16 | INT16 | INT16 | INT16 | INT64 |

INT32/INT64 у колонці Bias — фізичний storage dtype; точні quantization
bits і допустимі ranges кожного bias наведені окремо в layer audit.

W8A16 — змішаний контракт, а не всі ваги INT8. Depthwise fallback тут є
переходом до INT16 kernels, не FP32. Sigmoid експортується LUT (для INT16
`int16_lut_step=32`); LUT/rounding є частиною числового контракту.
**Числову еквівалентність W8A16 і TFLite INT16×8 не встановлено**;
TFLite для цієї повнорозмірної моделі в Stage 4 не benchmark-увався.

Перші exports затрималися на `.info` із текстовим дампом мільйонів ваг;
незавершені спроби збережені в `attempts`. Фінальний шлях використовує
штатний `export_config=False`; незалежний audit читає metadata без дампу
значень. Моделі для benchmark не містять `export_test_values` payload.

### Clipping та saturation

Вхідне clipping evaluation — 0% для всіх форматів. Parameter clipping
виміряне проти початкових fused FP32 ONNX initializers, до integer cast.
Boundary occupancy квантованих layer outputs наведена по кожному шару;
вона не дорівнює prequant clipping і не доводить overflow accumulator.
Intermediate prequant clipping та внутрішню saturation накопичувачів
kernel instrumentation не вимірював; відповідні величини — **невиміряні**.

| Формат | Clipped parameter elements / 3 729 481 | Scores рівно 0 або 1 |
| --- | ---: | ---: |''')
    for scheme in schemes:
        m = desktop[f'espdl-{scheme}']
        lines.append(f'| {scheme} | {m["parameter_clipping"]["clipped"]} | {m["score_boundary_0_1_fraction"]:.2%} |')
    lines.append('''
Жодних scores за межами [0,1] не виявлено. Повні дані:
`saturation-*.json`, `parameter-clipping-*.json`. Слабкий W8A8 не можна
пояснити лише кількістю clipped weights; причинність не локалізовано.

## Фізичний benchmark

COM42, ESP32-S3 rev. 0.2, 16 777 216 bytes Flash, 8 388 608 bytes PSRAM.
CPU 240 MHz, Flash DIO 80 MHz, octal PSRAM 80 MHz. `param_copy=false`:
ваги у Flash, greedy memory manager, internal activation budget 131 072 bytes,
single-core inference. Compile stripping не оптимізували. Ні Wi-Fi/BLE,
ні мікрофон/LoRa не запускаються. Вивчено саме цю конфігурацію; глобального
оптимуму за cache/частотами/dual-core/розміщенням ваг не встановлено.

На формат: три апаратні reset/boot, 8 evaluation patches × 5 timed calls
= 120 inference, 24 warm-ups і 3 додаткові профільні проходи. Разом 360
timed inference. Живлення між reset не вимикали. Перед **кожним** проходом,
включно з warm-up і profiling, memcpy + memcmp відновлюють вхід із Flash.
Timed region — тільки model.run(); UART/refill/delay виключено.
P95 — NumPy linear percentile, роздільність таймера 1 µs; overhead двох
читань не віднімали. Init не включає boot/PSRAM test/хешування Flash.

Усі 521 integer-виходи кожного timed inference збережені в UART. SHA-256
моделей/входів перевірено на MCU й незалежно за символами ELF, alignment=16.
Розміри нижче — фактичні bytes; App BIN включає runtime, модель, 8 входів
та діагностику, але не bootloader/partition table. Моделі окремо — `.espdl`.

| Формат | Модель, bytes | App BIN, bytes | Init mean, ms | Min, ms | Mean, ms | Median, ms | P95, ms | Max, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |''')
    for scheme in schemes:
        h = hardware[f'espdl-{scheme}']
        t = h['inference_us']
        init = sum(b['allocated']['init_us'] for b in h['boots']) / 3000
        lines.append(f'| {scheme} | {h["model_bytes"]} | {h["firmware"]["app_bytes"]} | {init:.3f} | {t["min"]/1000:.3f} | {t["mean"]/1000:.3f} | {t["median"]/1000:.3f} | {t["p95"]/1000:.3f} | {t["max"]/1000:.3f} |')
    lines.extend(['', '| Формат | Static SRAM | Δ heap SRAM init | Δ heap PSRAM init | Δ heap PSRAM після inference | Min free SRAM | Min free PSRAM |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for scheme in schemes:
        h = hardware[f'espdl-{scheme}']
        boot = h['boots'][0]
        stages = {m['stage']: m for m in boot['memory']}
        b, i, c = stages['baseline'], stages['initialized'], stages['complete']
        lines.append(f'| {scheme} | {h["static_sram_bytes"]} | {b["internal_free"]-i["internal_free"]} | {b["psram_free"]-i["psram_free"]} | {b["psram_free"]-c["psram_free"]} | {min(m["internal_min"] for x in h["boots"] for m in x["memory"])} | {min(m["psram_min"] for x in h["boots"] for m in x["memory"])} |')
    lines.append('''
Static SRAM = linker DIRAM.used + IRAM.used. Heap deltas є виміряною
зміною free heap від baseline; бюджет 128 KiB не підміняє фактичну пам'ять.
Low-water marks — lifetime minimum включно з boot/hash/init, а не
ізольований inference peak. Вимірювання `complete` зроблено після timed
inference, до додаткового профілю. Повні memory snapshots по всіх boots,
free/largest blocks та розміщення input/output — у `summary.json`.
Ваги не копіюються в PSRAM, тому таблиця не доводить, що `param_copy=true`
для всіх форматів поміститься або матиме таку саму швидкодію.

**Енергоспоживання — невиміряне:** наявність відповідного вимірювального
обладнання не встановлена. Час не перераховується у струм/енергію.

## Числова відповідність і повторюваність

| Формат | Max desktop/device LSB | Max score difference | Desktop/device Top-1 agreement | Повторюваність усіх outputs після reset |
| --- | ---: | ---: | ---: | --- |''')
    for scheme in schemes:
        h = hardware[f'espdl-{scheme}']
        m = h['device_desktop_comparison']
        lines.append(f'| {scheme} | {h["maximum_desktop_device_lsb"]} | {m["maximum_absolute_error"]:.9f} | {m["top1_agreement"]:.2%} | {"так" if h["repeatable_across_resets"] else "ні"} |')
    lines.append('''
Desktop reference — ESP-PPQ TorchExecutor після відповідного PTQ на тих
самих квантованих значеннях, які вбудовано у Flash. Bit-exact критерій:
усі 521 outputs усіх 120 викликів повинні збігатися без допуску. Розбіжність
не маскується усередненням або tolerance. Відмінні моделі/входи виключені
перевіркою SHA-256 на пристрої й за ELF. Першопричину розбіжностей у
повному графі до конкретного kernel/rounding step не локалізовано.
Детермінованість після reset сама по собі не є числовою коректністю.
Device-vs-FP32 метрики для 8 device patches — у `summary.json`; вони не
підміняють повне desktop evaluation на 144 патчах.

## Обмеження швидкодії та рішення

Додатковий per-module profiling — по одному проходу з відновленим першим
входом на boot; одиниці µs. Це діагностика, а не окремі P95 по операторах.
Найповільніші модулі першого boot:
''')
    for scheme in schemes:
        h = hardware[f'espdl-{scheme}']
        top = sorted([e for e in h['boots'][0]['profile'] if e['name'] != 'total'], key=lambda e: -e['latency'])[:3]
        lines.append(f'- {scheme}: ' + '; '.join(f'`{e["name"]}` ({e["type"]}) {e["latency"]/1000:.3f} ms' for e in top) + '.')
    lines.extend(['', 'Порівняння з незмінним hop 500 ms (лише classifier):'])
    for scheme in schemes:
        h = hardware[f'espdl-{scheme}']
        lines.append(f'- {scheme}: max {h["inference_us"]["max"]/1000:.3f} ms; ' + ('вкладається у 500 ms.' if h['realtime_500ms_hop'] else 'не вкладається у 500 ms.'))
    lines.append('''
Це перспектива лише для model.run(): frontend, планування streaming і
енергоспоживання не виміряні. 0,975 s window не слід підміняти допустимим
часом 975 ms, оскільки новий результат потрібен кожні 500 ms.

W8A8 має суттєву втрату числової точності проти FP32 і не є прийнятним
компромісом за цим PTQ. W8A16 поліпшує desktop accuracy при меншому Flash,
ніж W16A16; W16A16 має найкращі desktop MAE/RMSE/Top-1 agreement серед
перевірених форматів. Однак вибір deployment вимагає врахування також
таблиці desktop/device: жоден формат із розбіжністю не можна оголосити
числово підтвердженим. Наперед узгоджених порогів допустимої втрати
акустичної якості немає, тому вони не вигадуються постфактум.

Подальше дослідження ESP-DL **виправдане як дослідницький напрям**:
повна стандартна модель поміщається, доступні kernel execution і профілі.
Пріоритет — локалізація desktop/device розбіжності на незмінному повному
графі, перевірка LUT/накопичення/rounding і числової деградації PTQ, після
чого окреме end-to-end та енергетичне вимірювання. Скорочення backbone,
цільове навчання категорій або зміна Extended цим висновком не дозволені.

## Перевірки та збереження

146 repository tests пройшли; 7 regression tests аналізатора пройшли.
FP32 equivalence, binary audit, ELF payload checks та повнота 9 UART
captures перевірені. Числові невідповідності залишені як результати,
а не замінені розрахунками. Git diff/whitespace перевіряються перед commit.
Після експерименту відновлено повний попередній Flash; SHA-256 після
повторного читання має збігатися з backup (`final-device-state.json`).

Код, компактні метрики, карта категорій, manifests, locks, notices,
attribution та UART — у Git. Моделі, аудіо, firmware BIN/ELF/MAP, масиви
і початковий Flash — локальні виключені артефакти з SHA-256 у
`excluded-artifacts.json`. Незалежного backup не підтверджено; сам commit
не забезпечує відновлення унікального попереднього Flash.

Джерела: [оригінальна YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet),
[офіційні ваги](https://storage.googleapis.com/audioset/yamnet.h5),
[оператори pinned ESP-DL](https://github.com/espressif/esp-dl/blob/e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a/operator_support_state.md),
[контракт quantization](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html).
Точні upstream версії — у source manifest; `latest` документація може змінюватися.
''')
    (HERE / 'REPORT.uk.md').write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
