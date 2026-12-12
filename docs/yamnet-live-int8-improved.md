# Покращений YAMNet INT8 для ESP32-S3 N16R8

**F1 micro: 34.54% → 40.84%**, покращення **6.31 в.п.** Розмір **4,044,176 байтів = 4.044 MB = 3.857 MiB**. Збережено всі **521 оригінальні класи**. FP32 на тому самому тесті: **44.04%**; залишковий розрив **3.20 в.п.**, скорочено **66.3%** початкового розриву.

## Тестові результати

Незмінний тест: **361 відео / 6768 live-вікон**, **103 розмічених класів**. Контекст 0.975 s, hop 0.5 s, source 48 kHz; той самий PCM, WindowBuffer, MID mapping та часова розмітка. Пороги кожної моделі вибрані на окремій валідації, не на тесті.

| Модель | Поріг | Precision micro | Recall micro | F1 micro | F1 macro | mAP |
|---|---:|---:|---:|---:|---:|---:|
| Old INT8 | 0.035 | 34.75% | 34.32% | 34.54% | 15.32% | 14.72% |
| Improved INT8 | 0.085 | 44.05% | 38.08% | 40.84% | 20.45% | 22.87% |
| FP32 | 0.049 | 45.71% | 42.49% | 44.04% | 23.59% | 27.94% |

95% paired video-bootstrap CI покращення над старим INT8: **[+5.03; +7.74] в.п.** Для розриву FP32 − новий INT8: **[+2.21; +4.12] в.п.** 2000 парних вибірок цілих відео, seed 20261211. Перекривані вікна одного відео залишаються разом. Інтервали умовні на зафіксованих порогах. Поліпшення підтверджене, еквівалентність FP32 не досягнута.

## Speech

| Модель | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|
| Old INT8 | 51.20% | 80.53% | 62.60% | 68.18% |
| Improved INT8 | 72.45% | 80.29% | 76.17% | 78.85% |
| FP32 | 74.15% | 83.09% | 78.37% | 86.47% |

Для Speech використовуються ті самі глобальні пороги; окремого підбору за тестовими Speech-вікнами не було.

## Числова близькість до FP32

| Модель | Top-1 збіг з FP32 | MAE об’єднання Top-5 |
|---|---:|---:|
| Old INT8 | 56.91% | 0.12761 |
| Improved INT8 | 69.80% | 0.10080 |

Ці два показники вимірюють збіг із FP32, а не accuracy відносно розмітки; основні Precision/Recall/F1 вище обчислені саме за часовою розміткою.

## Що змінилося в моделі

- Оригінальні Google ваги збережено як джерело. BatchNorm алгебраїчно згорнуто в convolutions; застосовано позитивне поканальне вирівнювання за реальними максимумами активацій і вагами наступного шару. Перед PTQ перевірено збереження FP32-функції на 12 калібрувальних входах (max error < 0.0001).
- Нове PTQ: 1845 реальних mel-патчів з 369 окремих AudioSet-відео плюс один digital-zero idle вхід. Для observer використано 200 рівномірно вибраних входів. Немає gradient training або QAT.
- Фінальний INT8 logit range перед sigmoid обмежено [-8, 7.9375], щоб уникнути втрати роздільності поблизу нуля. Це не вирівнювання score у UI; ваги, bias та активації справді обчислюються integer kernels. Вихід sigmoid має штатний scale 1/256 і zero point −128.
- NN входи/виходи, ваги й активації — INT8; bias і службові тензори — integer INT32. Float-тензорів у TFLite-графі немає. Mel frontend знаходиться поза моделлю й не оголошується цілочисельним.

## Вибір за валідацією

Калібрування взято із train shard 00001 незмінної ревізії AudioSet Strong; валидація і тест залишилися у старих shard 00000. Перевірено нульовий перетин за video ID і точними audio SHA-256. Розмітка калібрувальних кліпів не використовувалася. Валідація: 369 відео / 6875 вікон.

| Рецепт | Розмір, байтів | Найкращий val-поріг | Val F1 micro | Top-5 union MAE до FP32 на val |
|---|---:|---:|---:|---:|
| activation_bounded | 4,044,176 | 0.085 | 39.11% | 0.09160 |
| convhead_activation_bounded | 4,057,112 | 0.101 | 38.94% | 0.09535 |
| real_raw | 4,045,416 | 0.003 | 14.97% | 0.13430 |
| convhead_real_bounded | 4,058,784 | 0.003 | 11.61% | 0.13259 |
| real_bounded | 4,045,456 | 0.003 | 11.29% | 0.13125 |
| cle_bounded | 4,044,176 | 0.000 | 5.77% | 0.13382 |

Обрано **activation_bounded** за максимумом micro-F1 на повній валідації; при рівності передбачено меншу Top-5 MAE. Обмеження — 4 200 000 байтів і всі 521 класи. Поріг шукався на сітці 0..1 з кроком 0.001; при рівності F1 обирався вищий поріг. Файл моделі, SHA-256 і поріг зафіксовано до інференсу кандидата на тесті.

Додатково перевірена еквівалентна convolutional classifier head з per-class weight quantization. Вона не перевершила вибраний рецепт на валідації й не входить до релізу. Тест не використовувався для виправлення цього вибору.

## Пакет для ESP32-S3 N16R8

- [TFLite-модель](../models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite)
- [Deployment JSON: scale/zero point, frontend, MID scope, оператори](../models/yamnet-live-improved-int8/deployment.json)
- [C++ contract: параметри й пороги, не повна прошивка](../models/yamnet-live-improved-int8/inference_contract.h)
- [Оригінальний class map](../models/yamnet-live-improved-int8/yamnet_class_map.csv)
- [Bundle manifest із хешами файлів](../models/yamnet-live-improved-int8/bundle-manifest.json)

Валідований поріг **0.085** відповідає порівнянню raw int8 output **≥ -106** для перевірених 103 MID. Для решти виходів contract використовує ручний 0.3 (raw cutoff -51); їхній робочий поріг не валідований цим дослідженням.

Модель займає близько 24.1% номінальної 16 MiB Flash N16R8. Найбільший окремий nonconstant tensor — 96 KiB. Це не tensor arena, scratch або повна RAM. Параметри зберігання й розмір графа виміряні на ПК.

Склад операторів:

- CONV_2D v3 × 14
- DEPTHWISE_CONV_2D v3 × 13
- FULLY_CONNECTED v4 × 1
- LOGISTIC v2 × 1
- MEAN v2 × 1
- RESHAPE v1 × 1

## Перевірки й межі

- Прямим підрахунком TP/FP/FN підтверджено тестові Precision/Recall/F1. Валідаційний максимум незалежно перевірено повним перебором усіх 1001 порога.
- На 20 калібрувальних входах TFLite BUILTIN_REF і оптимізовані builtin kernels мали max score difference **0.01171875** (3 вихідних INT8 кроки), mean patch-max error 0.00156250. Результати не є bit-exact між цими бекендами; це не перевірка ESP-NN на платі.
- Повний pytest: 74 passed; у тому числі перевірка всіх 256 можливих raw score для еквівалентності embedded cutoff і float-порога, integer-only graph, native shape і SHA-256.
- Реального запуску на ESP32-S3 не було. Потрібно перевірити конкретну версію ESP-IDF/TFLM/ESP-NN, operator versions, tensor arena та scratch, frontend, SRAM/PSRAM і час обробки. Повний конвеєр має встигати за кроком 0.5 s; це ще не виміряно.
- Основні F1 стосуються 103 раніше визначених класів із часовими labels; наявність усіх 521 виходів не означає перевірку якості кожного з них. Мітка вікна означає присутність події будь-де в 0.975 s контексті, а не точність onset/offset.
- Той самий тест уже був відомий з попередніх порівнянь; він не називається новим сліпим набором. Оцінки цього кандидата на ньому не використовувалися для вибору рецепта/порога.
- Старий root INT8 і оригінальний FP32 не перезаписані. Застосунок залишається на FP32; новий файл є окремим компактним артефактом для наступного етапу перенесення.

## Відтворення

```powershell
.\.venv\Scripts\python.exe scripts/prepare_live_int8_calibration.py
.\.venv\Scripts\python.exe scripts/build_live_ptq_candidates.py
.\.venv\Scripts\python.exe scripts/build_live_convhead_candidates.py
.\.venv\Scripts\python.exe scripts/finalize_live_int8_candidate.py
.\.venv\Scripts\python.exe scripts/package_live_int8_candidate.py
.\.venv\Scripts\python.exe scripts/summarize_improved_live_int8.py
```

- [Calibration manifest](../reports/yamnet-int8-improved/calibration.json)
- [Зафіксований кандидат](../reports/yamnet-int8-improved/frozen-candidate.json)
- [Повні результати](../reports/yamnet-int8-improved/results.json)
- [Покласові результати](../reports/yamnet-int8-improved/per-class.csv)
- [Незалежний аудит](../reports/yamnet-int8-improved/audit.json)
- [Тести](../reports/yamnet-int8-improved/tests.log)

Джерела методів: [Google integer PTQ](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization), [Nagel et al., cross-layer equalization](https://openaccess.thecvf.com/content_ICCV_2019/papers/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.pdf). Власна реалізація не оголошується повним відтворенням статті. Ваги походять із [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet); часова розмітка — [AudioSet Strong](https://research.google.com/audioset/download_strong.html).
