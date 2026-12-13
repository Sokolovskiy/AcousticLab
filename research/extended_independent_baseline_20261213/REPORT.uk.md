# Незалежний baseline п’яти форматів YAMNet Extended

Виконано фактичний інференс усіх п’яти незмінених Extended-моделей на 548 Development і 195 Validation записах. Версія корпусу — `non-music-20261213-v2`; усі 522 виходи збережено. Final Holdout (502 записи) не відкривався. Це baseline у межах наявної неповної розмітки, а не повна accuracy 522 класів.

FP32 на Validation non-FMA: Top-1 20.47%, Top-5 74.02%. Зміни Top-1 відносно FP32: FP16 +0.00 в.п., PTQ INT8 -5.51 в.п., INT16×8 +0.00 в.п., QAT INT8 -2.36 в.п. Це описові парні різниці, а не заява про статистичну перевагу.


За прямою вказівкою користувача подальшу обробку зупинено на вже завершених записах: 743 із 820 запланованих. Точний склад — evaluated-records.json; зміна обсягу — scope-amendment.json. Це піднабір за моментом завершення обчислень, а не випадкова вибірка; повне покриття дозволеного корпусу не заявляється. Записи не відбиралися за значеннями метрик або якістю прогнозів.

## Зафіксований протокол

Початковий HEAD: `1481f9e6d1d1ba5a5ec5e1351a07ab31ecc7a0c6`. Точна конфігурація — [protocol.json](protocol.json); моделі та контракти — [model-manifest.json](model-manifest.json); аудіо, групи, MID, назви й маски — [evaluated-annotation-manifest.json](evaluated-annotation-manifest.json). Початковий план на 820 записів збережено окремо у dataset-annotation-manifest.json.

Вікно 0,975 с, зовнішній hop 0,5 с; native-rate межі вікон, production resampling до 16 kHz; mel 96×64, internal patch hop 48 mel frames. Викликається саме `src.models.yamnet.patches`, а не незалежна реалізація. У межах вікна всі п’ять моделей отримують той самий масив mel. Кеш mel не використано; SHA-256 кожного фактично поданого mel збережено в raw. Integration test підтверджує бітову рівність із adapter.preprocess на однаковому аудіо. Використано всі повні вікна із заданим hop; неповний кінцевий хвіст опускається, короткий запис padding виконує production-код. Середнє всіх вікон утворює clip-score. Це зафіксоване offline-агрегування, не вимірювання live-UI.

| Split | Записів | Збережених production-вікон | Тривалість за manifest, год |
| --- | --- | --- | --- |
| development | 548 | 36828 | 5.199 |
| validation | 195 | 5222 | 0.755 |

Збережено production-округлення меж вікон (`round`) на native sample rate. Для 44,1 kHz вікно має 42998 samples, після resample — 15601 samples; чинний production patches тоді утворює два mel-патчі, які adapter усереднює. Для 16/48 kHz — один. Це наявна поведінка frontend, яку baseline не виправляє; усі п’ять форматів отримують ті самі патчі. Окремі integration tests звіряють межі з production WindowBuffer для 16/44,1/48 kHz.

Ранжування використовує всі 522 виходи зі стабільним index tie-break, без поширення міток на предків/нащадків. Додатковий вихід збережено, але не використано як ціль оцінки якості. Top-k — exact positive-label hit rate. Unknown ніколи не стає Negative. Фіксований загальний поріг 0,3 взято з чинної Extended LiveThresholdPolicy; пороги не добиралися. AP/mAP та Top-k не залежать від цього порогу.

## Достовірність анотацій

Source: лише source-supported Positive після автоматичного аудиту та protocol-scoped Negative. Людські рішення перекривають цей шар виключно в review_scope. Human: лише явно перевірені пари; усі успадковані стани поза scope масковано. Provenance locks, канонічну карту, manifests, policy, queue і overlay перевірено до інференсу. Початкові анотації не змінено.

Ручний зріз: 76 завершених записів, 118 пар; 110 підтверджень, 8 змін, confirmation rate 93,22%. Після рішень: 94 Positive, 19 Negative, 5 Unknown. Confirmation rate характеризує цей цільовий зріз анотацій, а не якість моделі. Різні source/human когорти не дозволяють приписати різницю hit rate лише якості міток.

Це статистика всього батьківського overlay. Фактично оцінено записів зі статусом reviewed: 71; перевірених пар: 108. Із них 88 Positive, 15 Negative, 5 Unknown. Усі метрики нижче обчислено лише на фактичному піднаборі.

Precision, Micro F1, Macro F1, AP та mAP обчислено лише для класів з обома станами Positive і Negative в конкретному split/subset/stratum. Micro pooling охоплює лише ці класи. Recall на всіх відомих Positive подано окремо; для positive-only класів precision/F1/AP — N/A. Маска невідомих і точні списки придатних класів доступні в manifests, per-class і summary. AP усереднюється макро по придатних класах; глобальний pooled AP не підміняє mAP.

## development: пріоритетні категорії, без FMA

### Джерельні мітки + scoped human overlay

| Модель | Top-1 | Top-3 | Top-5 | Precision¹ | Recall¹ | Micro F1¹ | Macro F1¹ | mAP¹ | Recall усіх P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 14.33% | 43.26% | 67.13% | 100.00% | 11.27% | 20.25% | 16.24% | 79.71% | 23.22% |
| FP16 | 14.33% | 43.26% | 67.13% | 100.00% | 11.27% | 20.25% | 16.24% | 79.72% | 23.22% |
| PTQ INT8 | 13.48% | 37.36% | 56.74% | 100.00% | 2.82% | 5.48% | 6.11% | 82.56% | 14.07% |
| INT16×8 | 14.61% | 42.70% | 66.85% | 100.00% | 10.56% | 19.11% | 14.93% | 78.90% | 22.71% |
| QAT INT8 | 16.29% | 46.07% | 64.33% | 100.00% | 13.38% | 23.60% | 19.91% | 78.82% | 24.41% |

| Записів із відомими мітками | Незалежних груп | P | N | Unknown² | Класів | Класів із P і N | Top-k записів |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 365 | 164 | 590 | 273 | 211069 | 76 | 10 | 356 |

¹ Лише категорії з P і N; їхній support може бути значно меншим за повний рядок support. Binary support: 123 записів, 142 P, 259 N. ² Unknown включає всі виключені/неперевірені пари в 522-вихідній матриці цього split/stratum.

### Явно перевірені людські пари

| Модель | Top-1 | Top-3 | Top-5 | Precision¹ | Recall¹ | Micro F1¹ | Macro F1¹ | mAP¹ | Recall усіх P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 20.45% | 63.64% | 81.82% | 100.00% | 28.57% | 44.44% | 40.00% | 92.78% | 31.67% |
| FP16 | 20.45% | 63.64% | 81.82% | 100.00% | 28.57% | 44.44% | 40.00% | 92.78% | 31.67% |
| PTQ INT8 | 15.91% | 52.27% | 59.09% | 100.00% | 28.57% | 44.44% | 40.00% | 92.78% | 20.00% |
| INT16×8 | 20.45% | 63.64% | 79.55% | 100.00% | 28.57% | 44.44% | 40.00% | 92.78% | 30.00% |
| QAT INT8 | 18.18% | 63.64% | 81.82% | 100.00% | 28.57% | 44.44% | 40.00% | 98.33% | 33.33% |

| Записів із відомими мітками | Незалежних груп | P | N | Unknown² | Класів | Класів із P і N | Top-k записів |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 44 | 35 | 60 | 8 | 211864 | 46 | 5 | 44 |

¹ Лише категорії з P і N; їхній support може бути значно меншим за повний рядок support. Binary support: 7 записів, 7 P, 8 N. ² Unknown включає всі виключені/неперевірені пари в 522-вихідній матриці цього split/stratum.

### 95% cluster-bootstrap інтервали Top-1

| Модель | Source | Human |
| --- | --- | --- |
| FP32 | 9.00% — 21.14% | 9.09% — 32.43% |
| FP16 | 9.00% — 21.14% | 9.09% — 32.43% |
| PTQ INT8 | 8.25% — 19.93% | 6.00% — 27.69% |
| INT16×8 | 9.01% — 21.45% | 9.09% — 32.43% |
| QAT INT8 | 10.57% — 23.33% | 7.69% — 29.42% |

## validation: пріоритетні категорії, без FMA

### Джерельні мітки + scoped human overlay

| Модель | Top-1 | Top-3 | Top-5 | Precision¹ | Recall¹ | Micro F1¹ | Macro F1¹ | mAP¹ | Recall усіх P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 20.47% | 48.82% | 74.02% | 100.00% | 23.53% | 38.10% | 25.00% | 98.17% | 37.84% |
| FP16 | 20.47% | 48.82% | 74.02% | 100.00% | 23.53% | 38.10% | 25.00% | 98.17% | 37.84% |
| PTQ INT8 | 14.96% | 37.80% | 61.42% | 100.00% | 5.88% | 11.11% | 10.00% | 96.46% | 21.62% |
| INT16×8 | 20.47% | 50.39% | 71.65% | 100.00% | 23.53% | 38.10% | 25.00% | 98.17% | 37.16% |
| QAT INT8 | 18.11% | 55.91% | 70.87% | 100.00% | 41.18% | 58.33% | 43.18% | 96.90% | 41.22% |

| Записів із відомими мітками | Незалежних груп | P | N | Unknown² | Класів | Класів із P і N | Top-k записів |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 85 | 148 | 80 | 75984 | 47 | 4 | 127 |

¹ Лише категорії з P і N; їхній support може бути значно меншим за повний рядок support. Binary support: 28 записів, 17 P, 80 N. ² Unknown включає всі виключені/неперевірені пари в 522-вихідній матриці цього split/stratum.

### Явно перевірені людські пари

| Модель | Top-1 | Top-3 | Top-5 | Precision¹ | Recall¹ | Micro F1¹ | Macro F1¹ | mAP¹ | Recall усіх P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 20.00% | 48.00% | 72.00% | N/A | 0.00% | 0.00% | 0.00% | 100.00% | 42.86% |
| FP16 | 20.00% | 48.00% | 72.00% | N/A | 0.00% | 0.00% | 0.00% | 100.00% | 42.86% |
| PTQ INT8 | 12.00% | 28.00% | 60.00% | N/A | 0.00% | 0.00% | 0.00% | 100.00% | 21.43% |
| INT16×8 | 24.00% | 48.00% | 72.00% | N/A | 0.00% | 0.00% | 0.00% | 100.00% | 42.86% |
| QAT INT8 | 20.00% | 56.00% | 72.00% | N/A | 0.00% | 0.00% | 0.00% | 100.00% | 35.71% |

| Записів із відомими мітками | Незалежних груп | P | N | Unknown² | Класів | Класів із P і N | Top-k записів |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 25 | 28 | 7 | 76177 | 29 | 1 | 25 |

¹ Лише категорії з P і N; їхній support може бути значно меншим за повний рядок support. Binary support: 2 записів, 1 P, 1 N. ² Unknown включає всі виключені/неперевірені пари в 522-вихідній матриці цього split/stratum.

### 95% cluster-bootstrap інтервали Top-1

| Модель | Source | Human |
| --- | --- | --- |
| FP32 | 13.29% — 29.27% | 5.00% — 37.50% |
| FP16 | 13.29% — 29.27% | 5.00% — 37.50% |
| PTQ INT8 | 8.53% — 22.82% | 0.00% — 27.27% |
| INT16×8 | 13.24% — 29.83% | 8.33% — 42.86% |
| QAT INT8 | 11.28% — 27.10% | 4.99% — 36.37% |

## FMA — окрема низькопріоритетна страта

| Split | Модель | Записів з P | Top-1 | Top-3 | Top-5 | mAP |
| --- | --- | --- | --- | --- | --- | --- |
| development | FP32 | 142 | 79.58% | 93.66% | 94.37% | N/A |
| development | FP16 | 142 | 79.58% | 93.66% | 94.37% | N/A |
| development | PTQ INT8 | 142 | 67.61% | 93.66% | 94.37% | N/A |
| development | INT16×8 | 142 | 78.87% | 93.66% | 94.37% | N/A |
| development | QAT INT8 | 142 | 46.48% | 90.85% | 93.66% | N/A |
| validation | FP32 | 49 | 79.59% | 95.92% | 95.92% | N/A |
| validation | FP16 | 49 | 79.59% | 95.92% | 95.92% | N/A |
| validation | PTQ INT8 | 49 | 75.51% | 95.92% | 95.92% | N/A |
| validation | INT16×8 | 49 | 79.59% | 95.92% | 95.92% | N/A |
| validation | QAT INT8 | 49 | 36.73% | 95.92% | 95.92% | N/A |

FMA не входить до пріоритетних headline-метрик. Наявні музичні записи збережено; жодних нових даних не завантажено.

## Числові формати проти Extended FP32

| Split | Формат | MAE | RMSE | Max |Δ| | Top-1 agreement | Top-5 overlap | Mean |Δrank| | Clip MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | FP16 | 7.5417e-06 | 6.44e-05 | 0.01163 | 99.95% | 99.81% | 0.33351 | 5.7232e-06 |
| development | PTQ INT8 | 0.0027247 | 0.015998 | 1 | 84.70% | 66.55% | 106.63 | 0.0030395 |
| development | INT16×8 | 0.00019354 | 0.0015487 | 0.31575 | 98.54% | 91.81% | 79.659 | 0.00017792 |
| development | QAT INT8 | 0.0028335 | 0.018176 | 0.94265 | 78.80% | 63.46% | 115.46 | 0.0028091 |
| validation | FP16 | 7.8249e-06 | 7.0006e-05 | 0.0080475 | 99.92% | 99.83% | 0.28345 | 6.0144e-06 |
| validation | PTQ INT8 | 0.0030022 | 0.018234 | 0.99359 | 78.53% | 66.48% | 108.6 | 0.003034 |
| validation | INT16×8 | 0.00022292 | 0.0018078 | 0.18397 | 97.72% | 94.34% | 74.966 | 0.00017733 |
| validation | QAT INT8 | 0.0030012 | 0.018406 | 0.91375 | 69.76% | 66.09% | 118.18 | 0.00271 |

Основна числова статистика зважена за вікнами й охоплює всі 522 виходи, включно з FMA. Score тут — вихід production adapter для вікна після mean внутрішніх патчів. MAE = mean |score − FP32|; RMSE = sqrt(mean Δ²); Max — максимум по всіх window×class. Top-1 agreement — тотожність argmax; Top-5 overlap = |перетин списків|/5. Mean |Δrank| — середній абсолютний зсув рангу серед усіх 522 виходів. Clip MAE надає альтернативне зважування за записами. Низький MAE не доводить правильну класифікацію. Ранги дуже малих і нульових оцінок можуть бути нестабільними через квантування та ties. QAT-trained INT8 має змінені ваги: усі його відмінності не можна приписувати лише квантуванню.

## Парні порівняння та статистика

Bootstrap: 2000 повторів, seed 20261213; незалежна одиниця — зв’язна компонента всіх related_group, parent_recording_id і group_keys. Усі записи компоненти потрапляють у повтор разом; перекривні вікна не вважаються незалежними. Парні формати використовують ті самі записи та bootstrap-ваги. За менш ніж 10 групами CI позначено N/A. CI обчислено для Top-1/3/5, Micro F1 та Positive-interval hit. Для покласового AP і mAP bootstrap CI не розраховували; точкові оцінки не є доказом переваги. Без поправки на множинність і за малого human support статистичну перевагу не заявляємо.

| Split | Subset | Формат | Δ Top-1 vs FP32 | 95% CI |
| --- | --- | --- | --- | --- |
| development | source | FP16 | +0.00 в.п. | +0.00 в.п. — +0.00 в.п. |
| development | source | PTQ INT8 | -0.84 в.п. | -2.52 в.п. — +0.58 в.п. |
| development | source | INT16×8 | +0.28 в.п. | +0.00 в.п. — +0.95 в.п. |
| development | source | QAT INT8 | +1.97 в.п. | -0.25 в.п. — +4.18 в.п. |
| development | human | FP16 | +0.00 в.п. | +0.00 в.п. — +0.00 в.п. |
| development | human | PTQ INT8 | -4.55 в.п. | -10.00 в.п. — +0.00 в.п. |
| development | human | INT16×8 | +0.00 в.п. | +0.00 в.п. — +0.00 в.п. |
| development | human | QAT INT8 | -2.27 в.п. | -7.02 в.п. — +0.00 в.п. |
| validation | source | FP16 | +0.00 в.п. | +0.00 в.п. — +0.00 в.п. |
| validation | source | PTQ INT8 | -5.51 в.п. | -10.00 в.п. — -1.72 в.п. |
| validation | source | INT16×8 | +0.00 в.п. | -2.22 в.п. — +2.34 в.п. |
| validation | source | QAT INT8 | -2.36 в.п. | -7.14 в.п. — +2.21 в.п. |
| validation | human | FP16 | +0.00 в.п. | +0.00 в.п. — +0.00 в.п. |
| validation | human | PTQ INT8 | -8.00 в.п. | -20.02 в.п. — +0.00 в.п. |
| validation | human | INT16×8 | +4.00 в.п. | +0.00 в.п. — +13.05 в.п. |
| validation | human | QAT INT8 | +0.00 в.п. | -16.67 в.п. — +16.00 в.п. |

## Часові події

Часові мітки залишаються джерельними. Людське підтвердження clip-level Positive не означає перевірку меж події. 23 Positive-інтервали у двох TUT-SED2017 записах із clip Unknown виключено. Оцінено наявність хоча б одного перекривного вікна з оцінкою класу ≥0,3 на придатний Positive-інтервал. Це Positive-interval hit/localization, а не event-based F1: onset/offset matching, precision та AP — N/A, оскільки цей протокол не встановлює повноту часових негативів. Перекривне вікно може містити інший звук; довгі події мають більше шансів на hit. Покриття вікнами й деталі інтервалів збережено в event-level.json.

| Split | Subset | Модель | Подій | Записів | Груп | Positive-interval hit |
| --- | --- | --- | --- | --- | --- | --- |
| development | source | FP32 | 1882 | 88 | 11 | 40.97% |
| development | source | FP16 | 1882 | 88 | 11 | 40.97% |
| development | source | PTQ INT8 | 1882 | 88 | 11 | 40.60% |
| development | source | INT16×8 | 1882 | 88 | 11 | 40.81% |
| development | source | QAT INT8 | 1882 | 88 | 11 | 40.86% |
| development | human_clip_positive | FP32 | 373 | 5 | 3 | 74.53% |
| development | human_clip_positive | FP16 | 373 | 5 | 3 | 74.53% |
| development | human_clip_positive | PTQ INT8 | 373 | 5 | 3 | 74.80% |
| development | human_clip_positive | INT16×8 | 373 | 5 | 3 | 74.53% |
| development | human_clip_positive | QAT INT8 | 373 | 5 | 3 | 74.53% |
| validation | source | FP32 | 72 | 22 | 5 | 40.28% |
| validation | source | FP16 | 72 | 22 | 5 | 40.28% |
| validation | source | PTQ INT8 | 72 | 22 | 5 | 38.89% |
| validation | source | INT16×8 | 72 | 22 | 5 | 40.28% |
| validation | source | QAT INT8 | 72 | 22 | 5 | 48.61% |
| validation | human_clip_positive | FP32 | 4 | 2 | 2 | 75.00% |
| validation | human_clip_positive | FP16 | 4 | 2 | 2 | 75.00% |
| validation | human_clip_positive | PTQ INT8 | 4 | 2 | 2 | 50.00% |
| validation | human_clip_positive | INT16×8 | 4 | 2 | 2 | 75.00% |
| validation | human_clip_positive | QAT INT8 | 4 | 2 | 2 | 75.00% |

## Support і межі достовірності покласових оцінок

Нижче — категорії non-FMA Source із ≥10 Positive та ≥10 незалежними групами в обох splits. Це описовий критерій підтримки, не сертифікація достовірності всіх міток. Якщо немає придатних Negative, підтримка дозволяє лише positive hit/recall, а не precision/AP.

Жодна категорія не досягла цього описового критерію.

Усі категорії, MID, support, протоколи й N/A доступні в per-class-metrics.csv/json та dataset-annotation-manifest.json. Не можна переносити ці висновки на всі 522 виходи.

## Проблеми загальної класифікації та контрприклади

Наведені помилки мають явні людські Positive/Negative. Пропуск Positive за фіксованим порогом є false negative цієї пари; перевищення порогу на явному Negative — scoped false positive. Окремий файл counterexamples.json зберігає Top-k пропуски; його Unknown predictions не названо false positives.

Найчастіші FP32 пропуски за Source + overlay (джерельні мітки поза human scope не є перевіреними людиною):

| Split | Категорія | P | N | P-груп | FN при 0,3 | Scoped FP при 0,3 |
| --- | --- | --- | --- | --- | --- | --- |
| development | Walk, footsteps | 63 | 7 | 12 | 62 | 0 |
| development | Door | 25 | 0 | 8 | 25 | 0 |
| development | Bird vocalization, bird call, bird song | 22 | 0 | 6 | 17 | 0 |
| development | Speech | 50 | 0 | 18 | 15 | 0 |
| development | Rattle | 13 | 0 | 1 | 13 | 0 |
| development | Water | 14 | 0 | 8 | 13 | 0 |
| development | Pour | 13 | 0 | 5 | 13 | 0 |
| development | Breathing | 12 | 0 | 6 | 12 | 0 |
| development | Keys jangling | 11 | 0 | 7 | 11 | 0 |
| development | Wind | 12 | 9 | 5 | 10 | 0 |
| validation | Walk, footsteps | 16 | 0 | 6 | 15 | 0 |
| validation | Door | 7 | 0 | 4 | 7 | 0 |
| validation | Water | 7 | 0 | 4 | 5 | 0 |
| validation | Toilet flush | 5 | 19 | 5 | 5 | 0 |
| validation | Computer keyboard | 7 | 18 | 5 | 4 | 0 |
| validation | Snoring | 4 | 0 | 4 | 3 | 0 |
| validation | Cattle, bovinae | 3 | 0 | 3 | 3 | 0 |
| validation | Church bell | 5 | 0 | 5 | 3 | 0 |
| validation | Wind | 3 | 0 | 2 | 3 | 0 |
| validation | Rain | 4 | 0 | 4 | 3 | 0 |

| Split | Формат | Помилки, вже наявні у FP32 | Додаткові підтверджені розбіжності | Усього помилкових пар |
| --- | --- | --- | --- | --- |
| development | FP32 | 41 | 0 | 41 |
| development | FP16 | 41 | 0 | 41 |
| development | PTQ INT8 | 40 | 8 | 48 |
| development | INT16×8 | 41 | 1 | 42 |
| development | QAT INT8 | 39 | 1 | 40 |
| validation | FP32 | 16 | 0 | 16 |
| validation | FP16 | 16 | 0 | 16 |
| validation | PTQ INT8 | 16 | 6 | 22 |
| validation | INT16×8 | 16 | 0 | 16 |
| validation | QAT INT8 | 16 | 2 | 18 |

| Запис / split | Клас | Стан | Scores FP32 / FP16 / PTQ / INT16×8 / QAT | Помилка FP32 |
| --- | --- | --- | --- | --- |
| esc50:12654 / development | Drip | Positive | 0.065 / 0.065 / 0.044 / 0.057 / 0.128 | Так |
| esc50:17970 / development | Frog | Positive | 0.383 / 0.383 / 0.214 / 0.372 / 0.408 | Ні |
| esc50:40967 / development | Snoring | Positive | 0.490 / 0.490 / 0.286 / 0.484 / 0.463 | Ні |
| esc50:48298 / development | Church bell | Positive | 0.300 / 0.300 / 0.129 / 0.301 / 0.293 | Ні |
| esc50:51035 / development | Wind | Positive | 0.389 / 0.388 / 0.248 / 0.380 / 0.356 | Ні |
| esc50:7456 / development | Cricket | Positive | 0.004 / 0.004 / 0.018 / 0.004 / 0.028 | Так |
| esc50:91359 / development | Waves, surf | Positive | 0.116 / 0.115 / 0.118 / 0.097 / 0.197 | Так |
| esc50:108761 / development | Bird vocalization, bird call, bird song | Positive | 0.194 / 0.194 / 0.127 / 0.192 / 0.158 | Так |
| esc50:19898 / validation | Chainsaw | Positive | 0.352 / 0.352 / 0.248 / 0.342 / 0.277 | Ні |
| esc50:24524 / validation | Thunderstorm | Positive | 0.231 / 0.231 / 0.040 / 0.229 / 0.242 | Так |
| esc50:32373 / validation | Drill | Positive | 0.001 / 0.001 / 0.019 / 0.001 / 0.007 | Так |
| esc50:34497 / validation | Bird vocalization, bird call, bird song | Positive | 0.241 / 0.241 / 0.139 / 0.238 / 0.247 | Так |
| esc50:88409 / validation | Speech | Positive | 0.338 / 0.338 / 0.276 / 0.351 / 0.153 | Ні |
| esc50:88409 / validation | Train | Positive | 0.059 / 0.059 / 0.058 / 0.055 / 0.051 | Так |
| esc50:128465 / validation | Vehicle horn, car horn, honking | Positive | 0.048 / 0.048 / 0.053 / 0.048 / 0.103 | Так |
| esc50:66637 / validation | Baby cry, infant cry | Positive | 0.327 / 0.327 / 0.167 / 0.320 / 0.492 | Ні |

Контрприклади ідентифіковано manifest record_id та SHA-256 аудіо; копії аудіо в Git не додано. Людські 8 змін і 5 Unknown свідчать про неповноту/неоднозначність міток, а не автоматично про помилку моделі. Для решти Unknown-категорій доказів помилки немає. Акустичні причини без нового прослуховування не встановлено.

## Фактичний desktop benchmark

| Модель | Розмір MiB | Вікон | Pre median/P95 ms | Infer median/P95 ms | E2E median/P95 ms |
| --- | --- | --- | --- | --- | --- |
| FP32 | 14.247 | 100 | 3.032 / 3.753 | 13.593 / 29.780 | 16.827 / 32.668 |
| FP16 | 7.142 | 100 | 2.896 / 3.526 | 13.012 / 25.472 | 16.107 / 28.589 |
| PTQ INT8 | 3.858 | 100 | 2.929 / 3.722 | 18.723 / 42.386 | 21.779 / 45.265 |
| INT16×8 | 3.989 | 100 | 3.143 / 3.711 | 112.392 / 125.494 | 115.657 / 129.816 |
| QAT INT8 | 3.863 | 100 | 3.139 / 3.737 | 19.066 / 33.291 | 22.226 / 35.065 |

Послідовний окремий вимір після offline-інференсу та regression suite; CPU Intel Core i7-10850H, 2 TFLite threads, 1 BLAS thread, builtin CPU без default delegates; три warmup виклики. Однакові початкові/середні вікна до восьми записів кожного джерела; порядок моделей ротовано. Preprocessing виконується для кожної моделі, E2E є фактичним сумарним wall clock. Decode, завантаження моделі, UI, черги та playback не входять у latency. Паралельні offline timings у desktop-latency.json — лише діагностичні; вони не є основним benchmark. Не контролювали power plan, turbo та сторонні процеси ОС. Це не продуктивність ESP32-S3 N16R8; її апаратна придатність залишається непідтвердженою.

## Обмеження

- Незалежність від pretraining не гарантована: немає повного training inventory AudioSet; можливий непрямий перетин джерел. Джерельна незалежність груп не доводить незалежність від навчання. AMI speaker-disjoint компоненти можуть використовувати ті самі кімнати й обладнання; повна статистична незалежність не доведена.
- Неповна multi-label розмітка, неоднакові джерельні протоколи й вузький scope Negative обмежують precision/F1/AP.
- Human subset цільовий і малий; відсутня незалежна міжекспертна перевірка.
- Clip mean знижує оцінки коротких подій у довгих записах; висновки залежать від зафіксованої агрегації.
- Обробку зупинено за вказівкою користувача; пропущені записи нерівномірні за джерелами й тривалістю. Неповне покриття та відбір за завершенням обчислень можуть зміщувати оцінки. Bootstrap CI умовні на зафіксований піднабір і не виправляють це зміщення.
- Часові межі не підтверджені людиною; positive interval hit не замінює повний SED benchmark.
- QAT є окремим кандидатом зі зміненими вагами. FP32 — числовий еталон, а не еталон істинності.
- Raw результати локальні; незалежний backup не підтверджено. Відтворення потребує точних виключених моделей та аудіо.

## Артефакти та перевірки

Скрипти: evaluate.py, summarize.py, benchmark.py, document.py, verify.py. SHA256.json фіксує компактні артефакти; excluded-artifacts.json — шляхи, розміри й SHA-256 raw, призначення та відновлення. environment.json і requirements-lock.txt фіксують середовище. protected-before.json та verification.json підтверджують незмінність перевірених попередніх досліджень, production-коду та моделей. Holdout і combined corpus manifests не читалися навіть для повторного хешування.

Regression suite: tests + annotation audit + human review analysis. Нові unit/integration тести — test_evaluation.py; результати у tests-regression.xml та tests-research.xml. Під час роботи моделі, preprocessing, threshold profiles, розмітка та production UI не змінено; навчання/квантування не виконувалося.

## Графіки

![Порівняння Top-k](plots/quality-comparison.png)

![Покласова якість і support](plots/per-class-recall.png)

![Числові відхилення](plots/numerical-error-distribution.png)

![Source та human cohorts](plots/annotation-subsets.png)

![Якість, розмір і latency](plots/quality-size-latency.png)

![Обсяг придатної розмітки](plots/support.png)
