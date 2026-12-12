# YAMNet Extended: FP16, INT16×8 та навчений QAT INT8

Дата: 12 грудня 2026. Завершений запуск: `extended-04`. Усі нові артефакти **експериментальні**, не зареєстровані й автоматично не підключаються. Апаратна сумісність з ESP32-S3 N16R8 **не перевірена**.

## Результат і незмінний контракт

Створено три окремі TFLite-файли: FP16, INT16×8 та **реально навчений** QAT INT8. Усі мають один mel-вхід `[1,96,64]` та один вихід `[1,522]`, independent sigmoid. Карта класів поелементно зберігає назви, MID, індекси й порядок початкових 521 категорій; останній клас — `521,custom:drone,Drone`. Карта скопійована побайтово. Drone походить із наявної навченої колонки, не є заглушкою.

FP32 Keras-граф відновлено з оригінальних Google ваг та `drone_column.npz`, без повторного навчання Drone. До QAT його звірено з фактичним Extended FP32 на 540 train-патчах: max error **3.8892031e-06**. Додаткова перевірка на всіх оцінених вікнах вимагає max error <1e-4. Початкові 521 Dense-колонки та Drone-колонку перевірено на точну рівність до експорту.

Усі моделі отримують **ідентичні** mel-патчі через чинний `src.models.yamnet.patches`; frontend не замінено офіційним TF-варіантом із попереднього досліду. Збережено resample, magnitude log-mel, 96×64, внутрішній patch hop 48 frames, зовнішнє вікно 0,975 с і hop 0,5 с. Усереднення scores вікон використовується лише для покліпової оцінки. Пороги не підбирались і не змінювались; snapshot налаштувань міститься в plan.json.

Захищений знімок охопив **7582 файлів**: наявні моделі, source/vendor, звіти, попередні Extended/Drone та quantization/QAT досліди, залежності попередніх дослідів і налаштування застосунку. Після запуску: `unchanged=True`, змінених шляхів: 0. Незалежний verifier повторно перевірив 479 релевантних файлів. Перезапису наявних моделей немає.

## Походження та повторне використання попередніх досліджень

Використано recipe конвертації FP16/16×8 та graph audit із [досліду форматів 521-класного YAMNet](../quantization_formats_20261212/REPORT.uk.md), робочий стек TF-MOT 0.7.5 і виправлене явне виключення BatchNorm з оптимізатора з [побутового QAT-пілота](../qat_household_20261212/REPORT.uk.md). Ваги його 521-класної QAT-моделі не переносились. Дані й розділення успадковано явно, а frontend залишено Extended.

Стек: TensorFlow **2.15.1**, TF-MOT **0.7.5**, Python 3.11, Windows x64, builtin CPU kernels, **2 потоки**, default delegates/XNNPACK вимкнено, oneDNN вимкнено. Детерміновані TF-операції та seed 20261212. [Базові залежності](dependencies.txt), [повний план](runs/extended-04/plan.json). Нові залежності в робоче середовище не встановлювалися.

Навчання завершилося в `extended-03`, але запис Drone-метаданих після успішного експорту натрапив на `SymbolicTensor` у TF-MOT. Виправлено читання optimizer-tracked variable; у новий `extended-04` побайтово скопійовано експорти та checkpoint, перевірено всі trainable arrays і незмінність BN, і лише тоді вперше обчислено test/guard. Adam не продовжувався, повторний вибір за test не виконувався. [recovery-lineage.json](runs/extended-04/recovery-lineage.json) містить хеші вихідних і скопійованих артефактів; оригінальний навчальний скрипт і traceback збережені. Основний скрипт уже містить виправлення для повного відтворення.

## Розмір і швидкість на ПК

Фактичні байти FlatBuffer; MiB = 1 048 576 байтів. Послідовний benchmark після навчання й оцінки: 10 warm-up та 100 вимірювань на один збережений реальний patch. Час включає quantize/dequantize I/O, set/invoke/get; виключає frontend, завантаження й allocation. Це вимірювання конкретного ПК, без висновків про MCU.

| Модель | Байти | MiB | Медіана, мс | p95, мс |
|---|---|---|---|---|
| Extended FP32 | 14938916 | 14.247 | 7.105 | 15.200 |
| Extended PTQ INT8 | 4045200 | 3.858 | 10.850 | 27.452 |
| Extended FP16 | 7488500 | 7.142 | 7.241 | 16.986 |
| Extended INT16×8 | 4183152 | 3.989 | 58.565 | 86.330 |
| Extended QAT-trained INT8 | 4050960 | 3.863 | 10.440 | 21.710 |

FP16 зменшує файл на 49.87% проти FP32. Зменшення файла не гарантує прискорення чи зменшення RAM. [Сирі timings](runs/extended-04/benchmark.json), [точний benchmark-input](runs/extended-04/benchmark-input.npy). Host: **Intel(R) Core(TM) i7-10850H CPU @ 2.70GHz**, 6 ядер / 12 логічних процесорів, Windows x64. [Опис ПК](host.json).

У цьому вимірюванні медіана INT16×8 у **5.40 раза** вища за PTQ INT8. FP16 близький за часом до FP32. Незначні відмінності між двома INT8-графами не встановлюють стабільної переваги: це один host run із помітною варіативністю p95, без оцінки енергії чи MCU kernels.

## Типи тензорів, оператори та версії

| Модель | Вхід → вихід | Усі типи тензорів | Оператори (кількість) |
|---|---|---|---|
| Extended FP32 | float32 → float32 | FLOAT32×88, INT32×2 | RESHAPE×1, CONV_2D×14, DEPTHWISE_CONV_2D×13, MEAN×1, FULLY_CONNECTED×1, LOGISTIC×1 |
| Extended PTQ INT8 | int8 → int8 | INT8×60, INT32×30 | RESHAPE×1, CONV_2D×14, DEPTHWISE_CONV_2D×13, MEAN×1, FULLY_CONNECTED×1, LOGISTIC×1 |
| Extended FP16 | float32 → float32 | FLOAT32×88, INT32×9, FLOAT16×56 | DEQUANTIZE×56, SHAPE×1, STRIDED_SLICE×1, PACK×1, RESHAPE×1, CONV_2D×14, DEPTHWISE_CONV_2D×13, MEAN×1, FULLY_CONNECTED×1, LOGISTIC×1 |
| Extended INT16×8 | int16 → int16 | INT16×32, INT64×28, INT8×28, INT32×9 | SHAPE×1, STRIDED_SLICE×1, PACK×1, RESHAPE×1, CONV_2D×14, DEPTHWISE_CONV_2D×13, MEAN×1, FULLY_CONNECTED×1, LOGISTIC×1 |
| Extended QAT-trained INT8 | int8 → int8 | INT8×60, INT32×37 | SHAPE×1, STRIDED_SLICE×1, PACK×1, RESHAPE×1, CONV_2D×14, DEPTHWISE_CONV_2D×13, MEAN×1, FULLY_CONNECTED×1, LOGISTIC×1 |

- **Extended FP32**: CONV_2D v1, DEPTHWISE_CONV_2D v1, FULLY_CONNECTED v1, LOGISTIC v1, MEAN v1, RESHAPE v1.
- **Extended PTQ INT8**: CONV_2D v3, DEPTHWISE_CONV_2D v3, FULLY_CONNECTED v4, LOGISTIC v2, MEAN v2, RESHAPE v1.
- **Extended FP16**: CONV_2D v1, DEPTHWISE_CONV_2D v1, DEQUANTIZE v3, FULLY_CONNECTED v1, LOGISTIC v1, MEAN v1, PACK v1, RESHAPE v1, SHAPE v1, STRIDED_SLICE v1.
- **Extended INT16×8**: CONV_2D v3, DEPTHWISE_CONV_2D v3, FULLY_CONNECTED v4, LOGISTIC v2, MEAN v2, PACK v2, RESHAPE v1, SHAPE v1, STRIDED_SLICE v2.
- **Extended QAT-trained INT8**: CONV_2D v3, DEPTHWISE_CONV_2D v3, FULLY_CONNECTED v4, LOGISTIC v2, MEAN v2, PACK v1, RESHAPE v1, SHAPE v1, STRIDED_SLICE v1.

FP16 означає зберігання ваг у FLOAT16 з деквантуванням у FLOAT32; активації й CPU compute залишаються FLOAT32. INT16×8 — INT8 weights, INT16 activations та INT64 biases. Обидва INT8-види мають integer-only графи. У нових integer-експортах FLOAT fallback відхиляється автоматично. Усі фактичні I/O scales/zero-points, форми, SHA256 та типові operator signatures наведено в [graph-audit.json](runs/extended-04/graph-audit.json). Конвертація, AllocateTensors і Invoke на ПК перевірені для всіх файлів.

## Статичні вимоги до пам’яті

| Модель | Constant payload, B | Найбільший nonconstant, B | Сума nonconstant, B | Conv/Dense MAC/patch |
|---|---|---|---|---|
| Extended FP32 | 14922048 | 393216 | 2527312 | 69166080 |
| Extended PTQ INT8 | 3764928 | 98304 | 631828 | 69166080 |
| Extended FP16 | 7461040 | 4194304 | 17449368 | 69166080 |
| Extended INT16×8 | 3810796 | 196608 | 1263688 | 69166080 |
| Extended QAT-trained INT8 | 3764932 | 98304 | 631860 | 69166080 |

Це облік логічних тензорів FlatBuffer, **не вимірювання пікової RAM, tensor arena чи PSRAM**. Сума не враховує lifetime reuse, aliasing/alignment, scratch, runtime metadata, стек, frontend та firmware. У FP16 до nonconstant входять результати деквантування ваг: найбільший із них не є активацією. На CPU FP16 не обов’язково економить RAM. INT16 активації приблизно удвічі більші за INT8; INT64 biases також збільшують файл. Flash-файл та runtime arena — різні бюджети.

## Дані, навчання та межі оцінки

| Частина | Кліпи | Джерела | Вікна оцінки / train-патчі |
|---|---|---|---|
| train | 60 | 57 | 540 train-патчів |
| validation | 20 | 20 | 180 |
| test | 20 | 20 | 180 |
| forgetting_guard | 60 | 60 | 360 |

ESC-50: train folds 1+2 для наявних 20 побутових категорій, validation fold 3, test fold 4; mapping зафіксовано раніше. Окремий FSD50K forgetting guard: до 60 джерел із різними uploader та додатковим покриттям непобутових MID, лише після вибору checkpoint. Plan зберігає шляхи, byte/decoded-PCM SHA256, source IDs, ліцензії та дозволені YAMNet labels. Відомі перетини між цими частинами за source/file/PCM відсутні. Поблизькі акустичні дублі чи спільні первинні сесії не виключені.

Це повторне використання вже досліджених локальних наборів, **не новий сліпий зовнішній тест**. Невідомий перетин із початковим AudioSet pretraining. ESC-50 має слабкі positive clip labels; незазначені класи не позначаються негативними. FSD50K annotations також можуть бути неповними. Тому Top-1/Top-5 — hit rate дозволених міток серед усіх 522 виходів, а не повна multilabel accuracy/precision/F1. Повної оцінки якості всіх 522 класів немає.

ESC-50: колекція CC BY-NC 3.0, [ліцензія та атрибуції pinned revision](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE). FSD50K — per-clip Freesound licenses у плані. Drone diagnostics — існуючі CC0-1.0 записи попереднього Extended-досліду. Нові аудіокопії не створено, аудіо не публікувалось.

## Якість загальної аудіокласифікації

### validation: 20 кліпів, 180 вікон, 35 розмічених індексів

| Модель | Top-1 | Top-5 | Top-1, % | Top-5, % |
|---|---|---|---|---|
| Extended FP32 | 2 | 11 | 10.00 | 55.00 |
| Extended PTQ INT8 | 1 | 8 | 5.00 | 40.00 |
| Extended FP16 | 2 | 11 | 10.00 | 55.00 |
| Extended INT16×8 | 2 | 11 | 10.00 | 55.00 |
| Extended QAT-trained INT8 | 4 | 14 | 20.00 | 70.00 |
| QAT_untrained_control | 2 | 11 | 10.00 | 55.00 |

### test: 20 кліпів, 180 вікон, 35 розмічених індексів

| Модель | Top-1 | Top-5 | Top-1, % | Top-5, % |
|---|---|---|---|---|
| Extended FP32 | 4 | 12 | 20.00 | 60.00 |
| Extended PTQ INT8 | 4 | 11 | 20.00 | 55.00 |
| Extended FP16 | 4 | 12 | 20.00 | 60.00 |
| Extended INT16×8 | 4 | 13 | 20.00 | 65.00 |
| Extended QAT-trained INT8 | 5 | 14 | 25.00 | 70.00 |
| QAT_untrained_control | 3 | 11 | 15.00 | 55.00 |

### forgetting_guard: 60 кліпів, 360 вікон, 94 розмічених індексів

| Модель | Top-1 | Top-5 | Top-1, % | Top-5, % |
|---|---|---|---|---|
| Extended FP32 | 20 | 40 | 33.33 | 66.67 |
| Extended PTQ INT8 | 13 | 39 | 21.67 | 65.00 |
| Extended FP16 | 20 | 40 | 33.33 | 66.67 |
| Extended INT16×8 | 20 | 40 | 33.33 | 66.67 |
| Extended QAT-trained INT8 | 15 | 39 | 25.00 | 65.00 |
| QAT_untrained_control | 15 | 38 | 25.00 | 63.33 |

Ненавчений QAT-контроль отримує лише train-only range warmup, **0 optimizer steps**. Це діагностичний baseline, не готова модель. Покласові результати для всіх наборів збережені в evaluation.json.

### Вплив Drone на рейтинг загальних звуків

| Набір | Модель | Top-1 серед 522 | Top-1 лише серед 521 | Drone є Top-1 |
|---|---|---|---|---|
| test | Extended FP32 | 4 | 5 | 5 |
| test | Extended PTQ INT8 | 4 | 5 | 8 |
| test | Extended FP16 | 4 | 5 | 5 |
| test | Extended INT16×8 | 4 | 5 | 5 |
| test | Extended QAT-trained INT8 | 5 | 6 | 3 |
| forgetting_guard | Extended FP32 | 20 | 31 | 28 |
| forgetting_guard | Extended PTQ INT8 | 13 | 28 | 39 |
| forgetting_guard | Extended FP16 | 20 | 31 | 28 |
| forgetting_guard | Extended INT16×8 | 20 | 31 | 28 |
| forgetting_guard | Extended QAT-trained INT8 | 15 | 31 | 36 |

Рейтинг лише серед 521 — додаткова діагностика з тих самих scores, не зміна deployment-контракту. Основні метрики залишають усі 522 виходи. Drone може конкурувати з початковими класами навіть у FP32; тому результати 521-класного попереднього досліду не можна прямо прирівнювати до цього Extended-порівняння. Кількість Drone Top-1 на частково розмічених загальних кліпах не названа false-positive rate: відсутність Drone не була окремо перевірена.

Парна різниця Top-1 навченого QAT, процентні пункти. Bootstrap за source ID: 10 000 повторів, seed 20261212; вікна одного запису не вважаються незалежними спостереженнями.

| Набір | Порівняння з | Різниця, в.п. | 95% CI, в.п. |
|---|---|---|---|
| test | Extended FP32 | +5.00 | [+0.00; +15.00] |
| test | Extended PTQ INT8 | +5.00 | [+0.00; +15.00] |
| test | QAT_untrained_control | +10.00 | [+0.00; +25.00] |
| forgetting_guard | Extended FP32 | -8.33 | [-16.67; +0.00] |
| forgetting_guard | Extended PTQ INT8 | +3.33 | [-5.00; +13.33] |
| forgetting_guard | QAT_untrained_control | +0.00 | [-8.33; +8.33] |

Навіть позитивний результат цього малого пілота не доводить покращення всіх AudioSet-категорій або відсутності forgetting. Відмінності recipe/даних між наявним Extended PTQ INT8 і новими кандидатами не дозволяють приписати весь ефект лише розрядності чи QAT.

Фактичний навчений QAT має Top-1 **5/20** на побутовому test та **15/60** на guard. Різниця з FP32: відповідно +5.00 та -8.33 в.п. Оцінювати ці числа слід разом із наведеними CI та покласовими регресіями, а не як підтвердження загального покращення.

## Числова відповідність Extended FP32

Порівняння на **всіх вікнах**, без приховування відхилень через clip averaging. MAE усереднюється по класах; Top-5 union MAE допомагає побачити похибки активних виходів. FP32 — числовий еталон, не ground truth.

### test

| Модель | MAE 522 | MAE 521 | Max error 522 | Top-1 agreement, % | Top-5 union MAE | Drone MAE / max |
|---|---|---|---|---|---|---|
| Extended FP32 | 0 | 0 | 0 | 100.00 | 0 | 0 / 0 |
| Extended PTQ INT8 | 0.004084857 | 0.003907249 | 0.9979378 | 61.11 | 0.1411487 | 0.09661876 / 0.5040851 |
| Extended FP16 | 1.112962e-05 | 1.047202e-05 | 0.008061826 | 99.44 | 0.0005597868 | 0.0003537346 / 0.002289116 |
| Extended INT16×8 | 0.0003281482 | 0.0003030235 | 0.1565802 | 91.67 | 0.01486023 | 0.01341815 / 0.07467997 |
| Extended QAT-trained INT8 | 0.002691471 | 0.002535088 | 0.8716416 | 73.33 | 0.1136966 | 0.08416675 / 0.4856352 |

### forgetting_guard

| Модель | MAE 522 | MAE 521 | Max error 522 | Top-1 agreement, % | Top-5 union MAE | Drone MAE / max |
|---|---|---|---|---|---|---|
| Extended FP32 | 0 | 0 | 0 | 100.00 | 0 | 0 / 0 |
| Extended PTQ INT8 | 0.004127071 | 0.003927862 | 0.9960938 | 64.72 | 0.1403595 | 0.1079153 / 0.5061834 |
| Extended FP16 | 1.287143e-05 | 1.198967e-05 | 0.008848861 | 99.72 | 0.0006976036 | 0.0004722686 / 0.003138423 |
| Extended INT16×8 | 0.0003034868 | 0.0002808306 | 0.129033 | 96.67 | 0.01478662 | 0.01210737 / 0.06654543 |
| Extended QAT-trained INT8 | 0.003370303 | 0.003216221 | 0.8713716 | 69.72 | 0.1262612 | 0.08364717 / 0.4919888 |

### drone_diagnostic

| Модель | MAE 522 | MAE 521 | Max error 522 | Top-1 agreement, % | Top-5 union MAE | Drone MAE / max |
|---|---|---|---|---|---|---|
| Extended FP32 | 0 | 0 | 0 | 100.00 | 0 | 0 / 0 |
| Extended PTQ INT8 | 0.004387058 | 0.004173058 | 0.871326 | 61.61 | 0.1324567 | 0.1158816 / 0.4701006 |
| Extended FP16 | 1.459128e-05 | 1.367213e-05 | 0.009829074 | 99.69 | 0.000692266 | 0.0004934672 / 0.003526881 |
| Extended INT16×8 | 0.0003131786 | 0.0002906007 | 0.1885523 | 96.28 | 0.01405714 | 0.01207625 / 0.08944957 |
| Extended QAT-trained INT8 | 0.004374368 | 0.004187717 | 0.8287687 | 70.90 | 0.1220142 | 0.1016191 / 0.4710916 |

Clip-level відповідність, RMSE, p95 error, Top-5 overlap та reconstructed Keras/fake-quant controls збережені в [evaluation.json](runs/extended-04/evaluation.json). Сирі матриці всіх 522 scores для кожного кліпа та вікна — у NPZ поруч; вони дозволяють незалежний перерахунок.

## QAT: реальні зміни ваг

Проведено **180 Adam optimizer steps** за 3 епохи. Вибрано епоху **1**, що відповідає 60 крокам, виключно за найменшим validation objective серед епох 1–3 (при рівності — раніша). Epoch 0 служить контролем і не претендує на статус trained. Test, forgetting guard і Drone diagnostic не використовуються для вибору.

Loss = `10 × BCE(Extended FP32 soft targets, QAT outputs)` по всіх **522** виходах + `0.1 × positive-bag NLL` лише для відомих початкових побутових міток. Batch — один вихідний кліп з усіма його вікнами. Adam learning rate `1e-5`, clipnorm `1`. Відсутні окрема Drone-ціль, Drone-аудіо в train, негативні мітки для невідомих класів чи новий поріг. Soft targets регуляризують збереження teacher, але не замінюють незалежну розмітку.

| Епоха | Optimizer steps | Train objective | Validation objective |
|---|---|---|---|
| 0 | 0 | — | 0.59247113 |
| 1 | 60 | 0.32391621 | 0.29558224 |
| 2 | 120 | 0.23082231 | 0.30122445 |
| 3 | 180 | 0.20021965 | 0.29626384 |

У вибраному checkpoint змінено **29/29 trainable tensors**, 2,575,399 елементів. **Усі 81 BN-тензорів збережені точно**: статистики та affine parameters заморожені й виключені з optimizer variable list. Fake-quant ranges є додатковим службовим станом, не доказом навчання самі по собі.

General QAT змінює shared backbone та голову, тому може змінювати Drone навіть без цільового навчання. У самій Drone-колонці max зміна kernel = **0.00034289807**, зміна bias = **0.00031816959** через рівноправну distillation-ціль. Це задокументована зміна ваг, не незмінність FP32-масивів після QAT.

| Тензор | Змінених / усіх елементів | Max |Δ| | L2 Δ |
|---|---|---|---|
| layer1/conv/kernel:0 | 288 / 288 | 0.00020344497 | 0.0011097216 |
| layer2/depthwise_conv/depthwise_kernel:0 | 288 / 288 | 0.00020562857 | 0.0011454837 |
| layer2/pointwise_conv/kernel:0 | 2048 / 2048 | 0.00022830255 | 0.0031877025 |
| layer3/depthwise_conv/depthwise_kernel:0 | 576 / 576 | 0.00023457245 | 0.001729831 |
| layer3/pointwise_conv/kernel:0 | 8192 / 8192 | 0.00031077303 | 0.0066042845 |
| layer4/depthwise_conv/depthwise_kernel:0 | 1152 / 1152 | 0.00021551829 | 0.0024477148 |
| layer4/pointwise_conv/kernel:0 | 16382 / 16384 | 0.00028556911 | 0.009578798 |
| layer5/depthwise_conv/depthwise_kernel:0 | 1152 / 1152 | 0.00027185306 | 0.0026862503 |
| layer5/pointwise_conv/kernel:0 | 32768 / 32768 | 0.00032976549 | 0.014410305 |
| layer6/depthwise_conv/depthwise_kernel:0 | 2304 / 2304 | 0.00023096427 | 0.003622402 |
| layer6/pointwise_conv/kernel:0 | 65536 / 65536 | 0.00032865303 | 0.020319257 |
| layer7/depthwise_conv/depthwise_kernel:0 | 2304 / 2304 | 0.00027613319 | 0.0037786802 |
| layer7/pointwise_conv/kernel:0 | 131069 / 131072 | 0.00036317483 | 0.029362088 |
| layer8/depthwise_conv/depthwise_kernel:0 | 4608 / 4608 | 0.00026298128 | 0.0054958821 |
| layer8/pointwise_conv/kernel:0 | 262140 / 262144 | 0.00033966824 | 0.041168198 |
| layer9/depthwise_conv/depthwise_kernel:0 | 4608 / 4608 | 0.00029092934 | 0.0053683966 |
| layer9/pointwise_conv/kernel:0 | 262139 / 262144 | 0.00033186376 | 0.042103704 |
| layer10/depthwise_conv/depthwise_kernel:0 | 4608 / 4608 | 0.00028591417 | 0.0055886921 |
| layer10/pointwise_conv/kernel:0 | 261631 / 262144 | 0.00035125017 | 0.042180002 |
| layer11/depthwise_conv/depthwise_kernel:0 | 4599 / 4608 | 0.00029635429 | 0.0056072646 |
| layer11/pointwise_conv/kernel:0 | 252825 / 262144 | 0.00035685673 | 0.043132413 |
| layer12/depthwise_conv/depthwise_kernel:0 | 4455 / 4608 | 0.0002882015 | 0.0060338611 |
| layer12/pointwise_conv/kernel:0 | 217062 / 262144 | 0.00032865535 | 0.042738058 |
| layer13/depthwise_conv/depthwise_kernel:0 | 3726 / 4608 | 0.00031952374 | 0.0059436136 |
| layer13/pointwise_conv/kernel:0 | 251140 / 524288 | 0.00036024302 | 0.044218395 |
| layer14/depthwise_conv/depthwise_kernel:0 | 5089 / 9216 | 0.00030999724 | 0.0073143952 |
| layer14/pointwise_conv/kernel:0 | 476464 / 1048576 | 0.00030132988 | 0.046513211 |
| extended_classifier/kernel:0 | 295724 / 534528 | 0.00035455078 | 0.030057194 |
| extended_classifier/bias:0 | 522 / 522 | 0.00032177567 | 0.0032002102 |

До/після масиви збережені в `initial-trainable-weights.npz` і `selected-trainable-weights.npz`; SHA256 кожного тензора й checkpoint міститься в training-result.json. Всі три epoch checkpoints збережено. Це weight checkpoints, не повний Adam resume. Скрипт відтворює повний запуск із seed; точна побітова відповідність між версіями/платформами не гарантується. Навчений TFLite export є strict integer-only та окремо перевірений на реальному invoke.

## Збереження Drone: лише діагностика

Після вибору QAT checkpoint використано 17 наявних original Extended test-кліпів (323 вікон): Drone, Background, Helicopter. Ці дані вже використовувалися попереднім дослідом; відсутня доведена незалежність за parent sessions. Вони не дають незалежної сертифікації Drone і не використовувались для поточного навчання чи selection.

Показано confusion counts для **обох наявних** Drone-порогів 0,781 (FP32) та 0,768 (PTQ INT8), без нового налаштування і без призначення порога новим моделям у застосунку.

| Модель | Поріг | TP | FP | FN | TN |
|---|---|---|---|---|---|
| Extended FP32 | 0.781 | 1 | 0 | 5 | 11 |
| Extended FP32 | 0.768 | 2 | 0 | 4 | 11 |
| Extended PTQ INT8 | 0.781 | 1 | 0 | 5 | 11 |
| Extended PTQ INT8 | 0.768 | 1 | 0 | 5 | 11 |
| Extended FP16 | 0.781 | 1 | 0 | 5 | 11 |
| Extended FP16 | 0.768 | 2 | 0 | 4 | 11 |
| Extended INT16×8 | 0.781 | 1 | 0 | 5 | 11 |
| Extended INT16×8 | 0.768 | 2 | 0 | 4 | 11 |
| Extended QAT-trained INT8 | 0.781 | 1 | 0 | 5 | 11 |
| Extended QAT-trained INT8 | 0.768 | 1 | 0 | 5 | 11 |

Позитивний clip-level результат не виключає погіршення окремих вікон чи live-умов. Для цього поруч наведено Drone MAE/max на вікнах. Інші 521 класи не мають достовірної розмітки на цих Drone-кліпах і не використовуються як negatives.

На незмінних порогах у цьому window-aggregated діагностичному протоколі є пропуски Drone вже у FP32. Збереження збігів/порога не означає високу чутливість. Числова відповідність FP16/16×8 не є новою незалежною валідацією Drone; навчений QAT також не усуває це обмеження. Окреме цільове перенавчання Drone відповідно до вимоги не виконувалось.

## TensorFlow Lite Micro та ESP32-S3 N16R8

Повторно використано pinned статичний аудит upstream TFLM commit `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1`; [manifest і хеші джерел](../quantization_formats_20261212/upstream-tflm/manifest.json). Це аналіз source/type branches, не запуск TFLM чи ESP-NN. Версії операторів цього експерименту наведено вище; підтримку цих версій resolver конкретної firmware не перевірено.

Через unspecified batch у Keras нові графи також мають SHAPE, STRIDED_SLICE та PACK для роботи з формою; вони явно включені у operator inventory. Host allocation та всі обчислення виконано з batch 1, без runtime resize. Додатково переглянуто pinned джерела цих операторів: SHAPE читає dimensions і повертає INT32, PACK і STRIDED_SLICE мають потрібні INT32-гілки. Це не перевіряє динамічні форми на MCU. [Окремий аудит і локальні джерела](runs/extended-04/micro-audit.json).

| Формат | Відомий стан / обмеження |
|---|---|
| FP32 | Потрібні FLOAT32 reference kernels; великий файл і активації. Цільова збірка не перевірена. |
| PTQ INT8 / QAT-trained INT8 | Фактичні типи й оператори мають INT8 гілки reference kernels. Остаточні resolver, quantization parameters, arena/scratch і optimized kernels треба перевірити. |
| FP16 | Конкретний експорт містить FLOAT16 → FLOAT32 DEQUANTIZE v3. Переглянутий DequantizePrepare приймає лише INT8/INT16/UINT8: конкретний блокер для цього графа. |
| INT16×8 | У потрібних reference kernels знайдено INT16 activations / INT8 filters / INT64 biases. Наявність гілок не доводить підтримки конкретної ESP-NN збірки чи продуктивності. |

Підтвердження FP16-блокера: [pinned DequantizePrepare](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/kernels/dequantize_common.cc). Висновок стосується саме цього source snapshot і FlatBuffer, а не будь-якої можливої FP16-реалізації. Метод QAT: [офіційний TF-MOT guide](https://www.tensorflow.org/model_optimization/guide/quantization/training).

**ESP32-S3 N16R8: не перевірено для кожної моделі.** Не виміряні arena/scratch, peak RAM, stack, Flash firmware, PSRAM bandwidth, frontend на платі, latency або енергія. Потрібні pinned ESP-IDF/esp-tflite-micro/ESP-NN, resolver під точний граф, апаратні AllocateTensors/Invoke, звірка на збережених mel-патчах і фактичні вимірювання пам’яті/часу. Вміщення файла у Flash саме по собі не є підтвердженням сумісності.

## Перевірка та відтворення

Незалежний verifier перевірив 32 комбінацій scores/model/split: shapes 522, finite/range, window→clip averaging, Top-1/Top-5, MAE, Drone confusion, вибір checkpoint і зміни ваг; повторно виконав усі 6 deployment-графів на збереженому вході з точною відповідністю scores. [verification.json](runs/extended-04/verification.json) зв’язує докази SHA256-хешами. [artifact_manifest.json](runs/extended-04/artifact_manifest.json) описує три нові моделі та незмінний контракт.

```powershell
cd C:\Projects\AcousticLab
.venv/Scripts/python.exe research/extended_formats_20261212/run_experiment.py --run-name extended-05
.venv/Scripts/python.exe research/extended_formats_20261212/audit_tflm.py --run-name extended-05
.venv/Scripts/python.exe research/extended_formats_20261212/verify_experiment.py --run-name extended-05
.venv/Scripts/python.exe research/extended_formats_20261212/write_report.py --run-name extended-05 --output REPORT-extended-05.uk.md
```

Назва запуску та назва звіту мають бути новими. [README](README.md) містить передумови й ліцензії; [run_experiment.py](run_experiment.py), [audit_tflm.py](audit_tflm.py), [verify_experiment.py](verify_experiment.py), [write_report.py](write_report.py) — повний workflow. `extended-01` зупинено до QAT через знайдене під час review обмеження старої метрики на 521 вихід; `extended-02` завершився помилкою успадкованого graph audit на scalar shape. У `extended-03` числова метрика явно підтримує 521/522, а локальний graph audit коректно рахує scalars. Попередні traceback і діагностичні артефакти збережені. Незавершені файли не подані як готові моделі.

### Нові експериментальні артефакти

- [Extended FP16](runs/extended-04/Extended-FP16.tflite) — SHA256 `2ec32e4a2c058c6a11a0643bbaf102ea926b0c832d6ce5b44f26acda6e202037`.
- [Extended INT16×8](runs/extended-04/Extended-INT16x8.tflite) — SHA256 `07e9925e43217215a64ef629431ad0e87b5ae86a834b4d2251b77b8ffc442c80`.
- [Extended QAT-trained INT8](runs/extended-04/Extended-QAT-trained-INT8.tflite) — SHA256 `9a2f478186ea400c718db48576614aefb7b0d4f77e20136fd537db7cb7553871`.
- [Карта 522 класів](runs/extended-04/yamnet_extended_class_map.csv), [training-result](runs/extended-04/training-result.json), [graph-audit](runs/extended-04/graph-audit.json), [evaluation](runs/extended-04/evaluation.json).

FP16 дає компактніше зберігання зі збереженням FLOAT32 compute; 16×8 має більші активації та потребує власного runtime/board дослідження; QAT тут є навченою пілотною моделлю з прозорими змінами ваг, але мала/часткова оцінка не встановлює загальну перевагу. Жоден кандидат не просувався автоматично в робочий застосунок.
