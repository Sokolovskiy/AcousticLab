# Stage 5 — числова узгодженість ESP-DL на ESP32-S3

Дата: 15 грудня 2026 року, Europe/Kyiv. Початковий HEAD і фінальний Stage 4:
`e6e5509ad96c86b866163d18e602ea9cd0263e90`, гілка `main`, чисте дерево.

## Висновок

На перевірених нейтральних входах причину розбіжності локалізовано:
**FP32-накопичення desktop ESP-PPQ втрачає молодші біти перед квантуванням
INT16**, тоді як ESP-DL виконує integer MAC та HALF_UP requantization.
Мала похибка біля межі округлення дає 1 LSB на ранньому Conv, поширюється
графом і може перемістити logits через межу комірки sigmoid LUT.

Усі **720 фактично знятих проміжних тензорів** — 3 формати × 4 входи ×
30 операторів × 2 режими — збіглися за SHA-256 з desktop-діагностикою,
яка зберігає FP64 до quantization boundary. Зміни ваг, scales, bias,
кількості категорій, LUT чи serialized моделей для цього не було.

Підтвердженого дефекту **ESP-DL runtime** на цих контролях не виявлено.
Його результати відповідають перевіреному контракту integer-обчислення,
HALF_UP і nearest-neighbor LUT. Стандартна FP32-симуляція ESP-PPQ не є
побітовим еталоном INT16. Це висновок для зафіксованих версій і перевірених
входів, а не доказ коректності всього runtime для всіх можливих графів.

## Незмінність і відтворення Stage 4

Перевірено SHA-256 та розміри **131 evidence-файлу і 118 виключених артефактів**
Stage 4. Жоден файл Stage 1–4 не змінено. Використані незмінні `.espdl`,
Flash inputs і готові BIN/bootloader/partition table Stage 4.

Для baseline дозволено лише повторне виконання вже зафіксованих восьми
квантованих входів Stage 4. Нові акустичні дані не читалися; повторного
калібрування або навчання немає. Desktop-граф відновлено з `audit-*.json`
та frozen ONNX initializers. TorchExecutor відтворив усі 8 × 521 desktop
виходів кожного формату. На платі виконано по одному новому reset/boot,
8 входів × 5 вимірюваних викликів; усі 120 нових device-векторів точно
збіглися з відповідними векторами першого boot Stage 4. Три старі boots
Stage 4 залишаються окремим незмінним доказом, їх не видаємо за нові.

| Формат | Нові baseline-виклики | Max LSB | Max score difference | Збіг зі Stage 4 |
| --- | ---: | ---: | ---: | --- |
| W8A8 | 40 | 0 | 0 | усі виходи |
| W8A16 | 40 | 1176 | 0,07177734375 | усі виходи |
| W16A16 | 40 | 185 | 0,01129150390625 | усі виходи |

Докази: `stage4-integrity.json`, `baseline-*.txt`, `baseline-summary-*.json`.

ESP-DL 3.3.17, commit `e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a`;
ESP-PPQ 1.3.16, commit `8af54796548b9b43c0b55420499ad9a300b1bc8c`;
ESP-IDF 6.1, commit `fff9895c82d744c7237be8847347bdd1b07c6643`.
Параметри плати: COM42, ESP32-S3 N16R8, 240 MHz, DIO Flash 80 MHz,
octal PSRAM 80 MHz, single-core inference, greedy manager, 128 KiB budget,
`param_copy=false`. Scales — power-of-two, zero point 0, symmetric per-tensor.
Джерела, перевірка installed ESP-PPQ, locks і SHA — `source-review.json`.

## Нейтральні входи й локалізація

Нові входи — log-mel-shaped числові патчі 1×96×64×1, без аудіокорпусу:
нуль; стала −1; градієнт −1…1 у порядку row-major; uniform noise −1…1,
NumPy PCG64 seed 20261215. Квантування за frozen input scale Stage 4.
Вони призначені для числового контролю, не для оцінювання акустичної якості.

Діагностична прошивка виконує **той самий serialized граф із 30 операторів**,
зупиняючись після кожного через штатний `Model::run(30, index)`.
Тензор читається до повторного використання greedy-буфера. Перед кожним
повним проходом вхід відновлюється. В режимі isolated перед оператором
подається попередній desktop-тензор: похибка його входу від інших операторів
усунена лише в діагностичному експерименті, результат deployment не коригується.
Плата перевіряє SHA-256 моделі, всього набору inputs і expected tensors;
для кожного actual tensor записує SHA-256, число відмінних елементів,
max LSB і до восьми прикладів. Усі bytes порівнюються без tolerance.

Нижче індекси операторів **від 1**; машинні JSON використовують індекси від 0.
Перша розбіжність — після serialized Conv із fused ReLU. Оскільки witness
значення додатні, ReLU не є її причиною.

| Формат / вхід | Перший оператор | Перший max LSB | Кінцевий max LSB |
| --- | --- | ---: | ---: |
| W8A8 / усі 4 | немає | 0 | 0 |
| W8A16 / нуль, стала | немає | 0 | 0 |
| W8A16 / градієнт | №6, depthwise `/backbone/backbone.21/Conv` | 1 | 1176 |
| W8A16 / шум | №6, той самий depthwise Conv | 1 | 0 |
| W16A16 / нуль | №11, pointwise `/backbone/backbone.41/Conv` | 1 | 482 |
| W16A16 / стала | №7, pointwise `/backbone/backbone.25/Conv` | 1 | 26 |
| W16A16 / градієнт | №1, `/backbone/backbone.1/Conv` | 1 | 185 |
| W16A16 / шум | №1, той самий Conv | 1 | 10 |

Єдиного першого оператора для всіх входів немає. Кінцевий збіг на шумі
W8A16 приховує реальну проміжну розбіжність. На нульовому W16A16 score
різниця 482/16384 = 0,0294189453125; це окремий новий контроль, не заміна
baseline max 185. Початок розходження на восьми акустичних baseline-входах
не трасували: новий пошук причини обмежений нейтральними даними.

Докази: `audit-*.txt`, `audit-summary-*.json`, `desktop-*.json`.

## Доказ походження похибки

Для першої розбіжності W8A16 на градієнті, NHWC index 9693,
координати [4,11,93], точна сума дев'яти integer-добутків із serialized bias:

```
acc = 84369402
bias = -23197476
input scale = 2^-11; weight scale = 2^-14; bias scale = 2^-25
output scale = 2^-11; requantization shift = 14
acc mod 16384 = 8186; half = 8192
HALF_UP(acc / 16384) = 5149
device = 5149
desktop FP32 accumulator, expressed in integer units = 84369408
desktop output = 5150
```

FP32 зміщує суму на 6 одиниць до межі округлення. Зміни правила округлення
для пояснення не потрібно: обидві сторони використовують HALF_UP.
Другий градієнтний witness і перший шумовий witness підтверджують той самий
механізм. Усі 16 збережених witnesses W16A16 теж збігаються з integer
HALF_UP; немає saturation у наведених значеннях. Bias для scalar-розрахунку
читається безпосередньо з незмінного FlatBuffer, не виводиться зі score.
Повні добутки, scales, суми, FP32-значення і координати —
`witness-verified-w8a16.json`, `witness-verified-w16a16.json` (один Torch thread
і contiguous NCHW, як у baseline). Для всіх цих witnesses raw FP32 replay
після HALF_UP відтворює саме desktop output. Старі `witness-details-*` і
`witness-final-*` збережено як діагностику: у першому наборі thread count
явно не фіксувався, а в обох replay мав інший memory layout. Вони не
використовуються як фінальний доказ порядку FP32 accumulation.

Окремо виконано діагностику TorchExecutor з **тими самими конфігураціями
квантування**, але FP64 для всіх операторів до округлення. Змінено тільки
desktop execution platform flag у пам'яті; повторної квантізації або експорту
немає. Це розрахунковий контроль, його результат не називається вимірюванням.
На платі виміряні actual SHA точно збіглися з цим контролем для всіх 720
тензорів як у повному, так і в isolated проході. Для цих Conv/Gemm розміри
integer-сум вкладаються в точне представлення FP64; додатково наведені
scalar witnesses з Python integer арифметикою.

Перший exploratory FP64-прогін переводив лише Conv/Gemm; passive Conv→ReLU
boundary повертав результат до FP32 перед квантуванням, тому він не був
контролем точного накопичення. Його `precision-*.json` залишено як діагностику
невдалої методики. **Фінальні** результати — `precision-all-*.json`.

## Контракти Conv, ReduceMean та LUT

У pinned ESP-PPQ `executor/torch.py` звичайні платформи виконують FP32;
FP64 дозволено для `ESPDL_S3_H_PRE_INT16`. `default.py` використовує
`torch.conv2d` / `matmul`; `qfunction/linear.py` та `utils/round.py` виконують
масштабування й HALF_UP. У поєднанні з FP32 MAC це не гарантує integer exact.

У pinned ESP-DL S3 Conv використовує integer kernels; INT16 та W8A16 bias
мають INT64 storage і пакуються в S3 40-bit layout штатним
`TensorBase::reset_bias_layout`. Shift визначено як
`output_exponent − input_exponent − weight_exponent`; результат насичується
в INT8/INT16. W8A16 depthwise штатно використовує INT16 weights/kernel.
Це підтверджена особливість підтримки операторів, не FP32 fallback.
На перевірених тензорах ознак помилки пакування або accumulator overflow немає.

ReduceMean застосовує float-масштабування integer-суми. Для конкретного
графа це усереднення шести просторових значень на канал; isolated результати
збіглися з desktop. Внутрішнє використання float саме по собі не є дефектом.

INT16 sigmoid представлено frozen LUT із **2049 логічних entries**, step 32.
Контракт `dl_base_lut.hpp/cpp` та S3 assembly: signed→unsigned index,
HALF_UP(index/32), nearest-neighbor lookup. **Лінійної інтерполяції для цього
power-of-two шляху немає**. Код ESP-PPQ `espdl_lut.py` симулює той самий
контракт. В isolated режимі LUT збіглася для всіх входів. Тому стрибок
кінцевого W8A16 score до 1176 LSB — поширення ранніх похибок та дискретизація
LUT, а не підтверджена неправильна таблиця чи неправильне LUT rounding.

Документація [ESP-DL quantization](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html)
підтверджує symmetric power-of-two, S3 HALF_UP, depthwise fallback та окремий
`debug=True` для high-precision W16A16. Її загальне твердження про узгодження
ESP-PPQ/device потребує застереження щодо FP32 симуляції: без debug побітовий
збіг INT16 цим експериментом спростовано. Документований `debug` стосується
W16A16; для W8A16 у цьому аудиті використано лише діагностичне керування
precision, без твердження про офіційний mixed-precision debug API.
`latest` може змінюватися; обчислювальний висновок прив'язаний до pinned коду.

## Незалежний мінімальний тест

`minimal_reference.py` і `firmware/main/minimal.cc` не потребують YAMNet,
ONNX, ваг чи аудіоданих. Conv 1×1: 8 input і 8 output channels,
input=32767, сталі weights, однаковий bias; S3 bias layout готується штатним API.

| Тест | Weight | Bias | Shift | Точна сума | Integer HALF_UP / MCU | FP32 / FP64 desktop |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| W8A16 | 127 | 3063 | 12 | 33294335 | 8128 | 8129 / 8128 |
| W16A16 | 32767 | 262135 | 19 | 8589672447 | 16383 | 16384 / 16383 |

Також синтетична LUT перевіряє step 32, aligned і unaligned paths,
довжини 521 і 65535, включно з HALF_UP ties та останнім logical entry.
Це 132112 фактичних lookup-порівнянь. Дані й UART — `minimal-desktop.json`,
`audit-minimal-fixed.txt`. Фінальний результат контролю перевіряється
автоматично без допуску.

Початкова версія прямого base-API Conv тесту пропускала підготовку S3 bias
layout; частина каналів була неправильною. Це помилка harness, не доказ
дефекту runtime. Початкові BIN/ELF, UART `audit-minimal.txt` і невдалий
`audit-tests.txt` збережено. Виправлення — виклик `reset_bias_layout`, як у
штатному module Conv; повторна фізична перевірка і фінальний test log окремі.

## Статус гіпотез та відкриті питання

| Гіпотеза | Статус / підстава |
| --- | --- |
| Інші ваги, модель або inputs | виключено SHA-256, baseline replay, 521 outputs |
| Невірний zero point / scale / rounding policy | не підтверджено; frozen audit і integer witnesses узгоджені |
| Недостатня точність звичайного ESP-PPQ FP32 MAC | підтверджено точними sums, FP64 та незалежним тестом |
| LUT table або HALF_UP kernel дефектні | не підтверджено; isolated граф і незалежний LUT тест збігаються |
| Integer overflow / невірний S3 bias layout у моделі | не підтверджено; усі нейтральні tensors збігаються з широким еталоном |
| Помилка прямого API в першому minimal harness | підтверджено; виправлена в тесті, старі evidence збережені |
| Узгодження на всіх можливих входах | не встановлено; це не exhaustive kernel verification |

Відкриті питання: upstream політика числової точності desktop simulation
для W8A16; чи потрібно робити FP64 типовим або видавати попередження;
повна область допустимих accumulator magnitudes; інші розміри/оператори,
dual-core, cache/memory configurations і LUT step ≠32. Не виконано нових
акустичних оцінок чи аналізу baseline-контрприкладів. Квантування стандартної
W8A8 лишається слабким за Stage 4; числова узгодженість не виправляє втрату
акустичної якості PTQ.

Extended і production-моделі, thresholds, 522-class contract та Final Holdout
не змінювались і не використовувались. Стандартна публічна YAMNet має всі
521 категорію. Результат не переноситься автоматично на Extended. Мікрофон,
LoRa та навчання не застосовувались. Постобробки для компенсації немає.

## Відтворення, перевірки й збереження

Порядок команд — `README.uk.md`; pinned dependencies — locks; фактичний
Flash повертається до SHA-256 `847ad7d24e86c7efbd36216cc1508e0430a53964ecca988d85b32a1be71c436d`
із повним read-back. Фінальний доказ після останнього тесту —
`restore-final-device-state.json`.

146 repository tests і 7 Stage 4 regression tests пройшли. Фінальні 8 Stage 5
evidence/regression tests пройшли після corrected minimal capture;
результат — `audit-tests-verified.txt` і `validation.json`.
Git diff, cached diff і whitespace перевіряються перед окремим commit;
push не виконується.

Код, UART, звіт, компактні метрики, source/dependency manifests і ліцензії
залишаються у Git. Великі arrays, firmware і Flash локально виключені:
`excluded-artifacts.json` містить bytes, SHA-256, призначення, recovery та
backup status. **Незалежний backup не підтверджено.** Модель і категорії
посилаються на незмінні Stage 4 manifests. `evidence-manifest.json` фіксує
фінальні компактні артефакти Stage 5.

Для Git у текстових файлах нормалізовано лише CRLF/CR→LF, trailing ASCII
spaces/tabs та порожні рядки в кінці файлу. Значення конфігурацій не змінено.
Первісні байти збережено в локальних `.raw` із SHA-256; відповідність —
`normalization-provenance.json`. JSON records і числові результати не змінено.
