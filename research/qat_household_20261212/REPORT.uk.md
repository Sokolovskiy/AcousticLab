# AcousticLab: QAT INT8 для базового 521-класного YAMNet

Дата: 12 грудня 2026 року. Ізольований дослідницький пілот; автоматичного встановлення моделі немає.

Виконано фактичне QAT fine-tuning: **180 кроків Adam**, 3 епохи. За validation обрано епоху **3**. Отримано окремий [навчений INT8-артефакт](runs/pilot-03/QAT-trained-INT8.tflite). На 20 тестових побутових записах його Top-1 — **8/20**, Top-5 — **15/20**; Improved INT8 — 3/20 і 11/20; Original FP32 — 5/20 і 14/20.

На guard із 60 джерел QAT має Top-1 **30/60**, Original FP32 — **31/60**, ненавчений QAT-контроль — **25/60**. Це обмежена перевірка збереження поведінки, а не доказ відсутності catastrophic forgetting усіх початкових класів. Розгортання цієї моделі не рекомендовано на підставі одного малого пілоту.

Числова MAE QAT відносно FP32 на test менша, ніж у Improved INT8. Якість за мітками оцінюється окремо: різниця Top-1 QAT проти Improved — +25.0 в.п. Порівняння за одним малим набором не доводить загального покращення; відхилення на guard потребують окремої уваги перед будь-яким розгортанням.

QAT не відновив числову поведінку FP32: на test збіг Top-1 із FP32 — 80.0%, максимальна абсолютна похибка — 0.6175. FP16 та INT16×8 лишаються суттєво ближчими чисельно. Покращення класифікації за household-мітками не слід ототожнювати з відновленням FP32 scores.

## Придатність наявних даних

Аудит не підміняє ground truth виходами FP32. [Інвентаризація](data-inventory.json) охоплює наявні ESC-50, FSD50K, AudioSet-Strong та drone/background дані.

| Дані | Наявність і мітки | Використання та обмеження |
|---|---|---|
| ESC-50 | Fold 1: 50 записів; fold 2: 100; folds 3 і 4: по 50. 50 початкових категорій | Надійні позитивні категорії цілого запису; немає повної 521-класної або часової розмітки. Відібрано 20 побутових категорій. Каталог esc50 дублює fold 1 і не додає незалежних джерел. |
| FSD50K | 4170 локальних WAV офіційного validation; 200 AudioSet MID | Точне зіставлення ontology, але не всі відсутні мітки є негативами. Офіційний eval з архівів не використано для навчання; 60 локальних val джерел — лише guard. |
| AudioSet-Strong | 369 validation і 361 test FLAC, часові мітки та YouTube IDs | Наявні набори вже служать оцінюванню/калібруванню. Перетин з AudioSet-pretraining YAMNet не встановлено; у цей пілот не включено. |
| Drone/background | Спеціалізовані мітки | Не дають достовірної розмітки загальних побутових 521 класів; виключено. Extended не змінювався. |

Висновок щодо даних: їх достатньо для вузького технічно коректного пілоту, але недостатньо для обґрунтування загального покращення YAMNet. Три навчальні записи на категорію, частково зі спільних джерел, не представляють різноманітність акустичних умов.

## Джерела та незалежність

| Роль | Записи | Першоджерела | Правило |
|---|---:|---:|---|
| train | 60 | 57 | ESC-50 folds 1–2, лише 20 household categories |
| validation | 20 | 20 | ESC-50 fold 3; лише вибір checkpoint |
| test | 20 | 20 | ESC-50 fold 4; лише остаточна оцінка |
| forgetting_guard | 60 | 60 | FSD50K official val; не використовується для вибору |

Між усіма парами ролей немає спільних Freesound/ESC `src_file`, SHA-256 файлів або SHA-256 декодованого PCM з sample rate. Усі вікна одного запису залишаються разом; три повторні джерела всередині train не вважаються новими незалежними прикладами. Bootstrap групує фрагменти за першоджерелом.

Guard вибрано без scores за зростанням Freesound ID: різні uploader, нове покриття MID поза household mapping, максимум 60 записів. Його 94 відомі мітки не входять до 35 індексів навчального mapping. Записи можуть мати додаткові/спільні звукові події; це не гарантія чистих взаємовиключних категорій.

Відомі межі незалежності: ESC не надає достатньо локальних uploader/session даних для перевірки незалежності авторів або сесій. Exact source/hash перевірки не виявляють усі акустичні near-duplicates. Перетин з оригінальним AudioSet-pretraining не можна довести або виключити. Ці локальні ESC/FSD набори вже використовувалися попередніми дослідженнями: test цього запуску ізольований від поточного навчання й підбору, але не є новим зовнішнім benchmark.

До навчання збережено [plan.json](runs/pilot-03/plan.json): записи, хеші, labels, правила, seed і параметри. Вибір не залежить від результатів моделей. ESC-50 походить із pinned revision `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`; FSD мітки звірено з локальним офіційним ZIP. Нові audio не завантажувалися.

## Метод навчання та відтворення

Завантажено original `models/yamnet-reference.h5`; mel-input голову перенесено з поелементною перевіркою ваг. Збережено всі 521 sigmoid outputs та базову архітектуру. TF-MOT 0.7.5 додає fake quantization; після fine-tuning окремий converter створює фактичний integer FlatBuffer. Самі fake-quant операції не означають integer runtime. [Принцип QAT у TensorFlow](https://www.tensorflow.org/model_optimization/guide/quantization/training).

Loss = `10 × mean BCE(FP32 soft targets, QAT scores) + 0.1 × positive bag NLL`. Для позитивної цілі в кожному вікні береться максимум серед дозволених синонімічних labels, потім середнє вікон і `−log`. Це слабке clip-level навчання, а не призначення категорії кожному часовому фрейму. Усі невідомі класи не перетворюються на негативну ground truth. FP32 teacher є регуляризатором поведінки, його передбачення не видаються за достовірні мітки.

Adam: learning rate `1e-5`, clipnorm `1`, 3 епохи, один запис з усіма його вікнами на крок. Усі Conv/Depthwise/Dense trainable weights доступні для fine-tuning. Original BatchNorm statistics та affine parameters заморожені. Seed `20261212`, deterministic CPU ops, TensorFlow 2.15.1/Python 3.11, 2 потоки. Перед навчанням один прохід лише train ініціалізує quantizer ranges; тоді експортується ненавчений контроль. Валідація виконується з `training=False`. Вибір — мінімальний validation objective серед епох 1–3; жодного пошуку learning rate, порога чи мапінгу за test/guard немає.

| Епоха | Кроки optimizer | Train objective | Validation objective |
|---|---:|---:|---:|
| 0 | 0 | — | 0.609308 |
| 1 | 60 | 0.308105 | 0.288622 |
| 2 | 120 | 0.218231 | 0.302453 |
| 3 | 180 | 0.200912 | 0.272722 |

Змінилися 29 із 29 trainable tensors; 81 BatchNorm tensors лишилися поелементно незмінними. Перевірено скінченність градієнтів. Контроль epoch 0 не є кандидатом на «навчений» checkpoint; тому нижчий objective epoch 0, якщо він є, треба трактувати як ознаку відсутності користі обраного training recipe.

Короткий training budget і лише один recipe обмежують висновок. Один range warm-up pass і 180 optimizer steps не доводять збіжність moving-average quantizer ranges або оптимальність QAT. Результат цього пілоту не є доказом загальної непридатності QAT.

## Оцінювання за мітками

На всіх форматах використано однаковий незмінний official frontend та однакові вікна 0,975 с / hop 0,5 с. ESC має 9 вікон на запис; FSD guard — до 9 рівномірно розташованих вікон. Scores усереднено на рівні запису. Ranking завжди серед усіх 521 класів. Це контрольоване порівняння classifier heads; native frontend Improved INT8 і наскрізний live pipeline тут не змінюються й не benchmark-яться.

Top-1/Top-5 означають потрапляння в відомі позитивні labels. Для ESC застосовано той самий наперед визначений mapping попереднього дослідження, включно з dog/cat vocalizations; конкретні назви та індекси наведено нижче. Предки не зараховуються автоматично. Для FSD застосовано точний MID. Через неповноту міток не наводяться звичайні multilabel precision/F1/false-positive rates. Пороги застосунку не змінено; основні метрики не потребують порога.

| Модель | Test Top-1 /20 | Test Top-5 /20 | Guard Top-1 /60 | Guard Top-5 /60 |
|---|---:|---:|---:|---:|
| Original FP32 | 5 (25.0%) | 14 | 31 (51.7%) | 40 |
| FP32 TFLite — контроль | 5 (25.0%) | 14 | 31 (51.7%) | 40 |
| Improved PTQ INT8 | 3 (15.0%) | 11 | 29 (48.3%) | 45 |
| FP16 | 5 (25.0%) | 14 | 31 (51.7%) | 40 |
| INT16×8 | 5 (25.0%) | 14 | 31 (51.7%) | 41 |
| QAT INT8 — без optimizer | 3 (15.0%) | 10 | 25 (41.7%) | 40 |
| QAT — fake quant у Keras | 7 (35.0%) | 16 | 29 (48.3%) | 42 |
| QAT INT8 — навчений експорт | 8 (40.0%) | 15 | 30 (50.0%) | 40 |

Парні різниці Top-1 для навченого QAT; 95% percentile bootstrap, 10 000 повторів, resampling першоджерел:

| Набір | Порівняння | Різниця, в.п. | 95% інтервал, в.п. |
|---|---|---:|---:|
| test | QAT − Original FP32 | +15.0 | [+0.0; +30.0] |
| test | QAT − Improved PTQ INT8 | +25.0 | [+10.0; +45.0] |
| test | QAT − QAT INT8 — без optimizer | +25.0 | [+10.0; +45.0] |
| forgetting_guard | QAT − Original FP32 | -1.7 | [-10.0; +6.7] |
| forgetting_guard | QAT − Improved PTQ INT8 | +1.7 | [-10.0; +13.3] |
| forgetting_guard | QAT − QAT INT8 — без optimizer | +8.3 | [+0.0; +18.3] |

Малі вибірки дають широкі інтервали; це не підтвердження переваги для всіх побутових звуків. Старі результати fold 5 з попереднього дослідження не змішуються з новим fold 4 test.

### Побутові категорії: test

| ESC категорія | Original FP32 Top-1/Top-5 | Improved INT8 | FP16 | INT16×8 | QAT INT8 |
|---|---:|---:|---:|---:|---:|
| breathing | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 |
| brushing_teeth | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| cat | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| clapping | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| clock_alarm | 1/1 | 0/1 | 1/1 | 1/1 | 1/1 |
| clock_tick | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| coughing | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| crying_baby | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| dog | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| door_wood_creaks | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| door_wood_knock | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| footsteps | 0/1 | 0/0 | 0/1 | 0/1 | 1/1 |
| glass_breaking | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| keyboard_typing | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| laughing | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| pouring_water | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 |
| sneezing | 0/1 | 0/0 | 0/1 | 0/1 | 0/1 |
| toilet_flush | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| vacuum_cleaner | 0/1 | 0/0 | 0/1 | 0/1 | 1/1 |
| water_drops | 1/1 | 0/1 | 1/1 | 1/1 | 1/1 |

Кожна категорія має один test-запис; показники окремих класів не є надійною оцінкою population accuracy.

## Числова близькість до FP32 — окрема вісь

FP32 тут лише числовий еталон. MAE усіх 521 scores може маскувати помилки активних класів, тому додатково наведено MAE об’єднання Top-5 та збіг Top-1. Обидва типи оцінки збережено на рівні запису й вікон.

| Набір | Модель | MAE 521 | MAE Top-5 union | Збіг Top-1 з FP32 | Max abs error |
|---|---|---:|---:|---:|---:|
| test | FP32 TFLite — контроль | 0.000000 | 0.000000 | 100.0% | 0.0000 |
| test | Improved PTQ INT8 | 0.002919 | 0.098974 | 75.0% | 0.7597 |
| test | FP16 | 0.000007 | 0.000263 | 100.0% | 0.0030 |
| test | INT16×8 | 0.000216 | 0.006907 | 100.0% | 0.0496 |
| test | QAT INT8 — без optimizer | 0.002113 | 0.091626 | 80.0% | 0.5657 |
| test | QAT — fake quant у Keras | 0.002244 | 0.083588 | 85.0% | 0.5633 |
| test | QAT INT8 — навчений експорт | 0.002284 | 0.083516 | 80.0% | 0.6175 |
| forgetting_guard | FP32 TFLite — контроль | 0.000000 | 0.000000 | 100.0% | 0.0000 |
| forgetting_guard | Improved PTQ INT8 | 0.003431 | 0.088956 | 63.3% | 0.6986 |
| forgetting_guard | FP16 | 0.000010 | 0.000448 | 100.0% | 0.0035 |
| forgetting_guard | INT16×8 | 0.000253 | 0.009314 | 98.3% | 0.0977 |
| forgetting_guard | QAT INT8 — без optimizer | 0.002492 | 0.108338 | 61.7% | 0.9384 |
| forgetting_guard | QAT — fake quant у Keras | 0.003404 | 0.102183 | 70.0% | 0.8870 |
| forgetting_guard | QAT INT8 — навчений експорт | 0.003163 | 0.098730 | 65.0% | 0.8865 |

Після supervised fine-tuning відхилення QAT від Original FP32 містить і ефект зміни ваг, і похибку квантування. Рядки fake quant та integer export показують поведінку одного навченого checkpoint; різниця з ненавченим контролем містить також оновлення quantizer ranges. Цей контроль не ізолює чистий ефект градієнтних оновлень від range adaptation; окремого range-only три-епохового ablation не проведено.

## Catastrophic forgetting

Основна перевірка — відомі позитивні labels guard та їхня зміна відносно FP32 і ненавченого QAT. Покращення household Top-1 не компенсує автоматично втрат на guard. Зниження відносно FP32 може походити як від квантування, так і від fine-tuning; порівняння з untrained control частково розділяє ці причини.

Guard має 94 позанавчальні відомі labels, а не повне тестове покриття 521 класу. FP32 distillation виконується лише на household train і не є широким rehearsal. Немає надійних даних для підтвердження збереження решти початкових категорій або оцінки forgetting у різних умовах запису. Ризик лишається невиключеним; потрібні широкі source-independent train/replay, validation і test із достовірними MID-мітками.

## Артефакти, оператори й host latency

| Deployment | Байтів | MiB | Медіана, мс | p95, мс | Типи тензорів |
|---|---:|---:|---:|---:|---|
| FP32 TFLite — контроль | 14,934,340 | 14.242 | 6.39 | 7.88 | FLOAT32, INT32 |
| Improved PTQ INT8 | 4,044,176 | 3.857 | 9.67 | 11.05 | INT8, INT32 |
| FP16 | 7,484,192 | 7.137 | 6.55 | 8.63 | FLOAT32, INT32, FLOAT16 |
| INT16×8 | 4,180,096 | 3.986 | 52.11 | 55.83 | INT16, INT64, INT8, INT32 |
| QAT INT8 — без optimizer | 4,049,496 | 3.862 | 9.58 | 13.91 | INT8, INT32 |
| QAT INT8 — навчений експорт | 4,049,496 | 3.862 | 10.16 | 27.98 | INT8, INT32 |

Latency виміряно послідовно після training/inference: Windows x64, Intel Core i7-10850H, TFLite builtin CPU kernels, 2 потоки, без XNNPACK/default delegates; 10 warm-up і 100 повторів одного реального train mel-patch. Включено quantize/dequantize I/O, set/invoke/get; виключено frontend, allocation, loading. Original eager FP32 не порівнюється з TFLite за часом; для цього є FP32 TFLite. Це host latency, без висновків про ESP32, MCU, енергію або peak RAM.

Навчений QAT: input `[1,96,64]` INT8, output `[1,521]` INT8; tensor types: `{'INT8': 60, 'INT32': 37}`. Оператори: `{'SHAPE': 1, 'STRIDED_SLICE': 1, 'PACK': 1, 'RESHAPE': 1, 'CONV_2D': 14, 'DEPTHWISE_CONV_2D': 13, 'MEAN': 1, 'FULLY_CONNECTED': 1, 'LOGISTIC': 1}`. Незалежна перевірка всіх FlatBuffer subgraphs підтвердила відсутність FLOAT16/FLOAT32/FLOAT64/BFLOAT16, Custom/Flex і DEQUANTIZE; **float fallback у classifier graph відсутній**. Зовнішній waveform→log-mel frontend залишається float за початковим дизайном і не входить до цього твердження.

SHA-256 навченого INT8: `0c4c53562bd9fcacba834b409f24ea3ce922cdd9088daa0173e8d6af1b3e6f12`. Розмір — фактичний FlatBuffer, а не HDF5 checkpoint. FP16 має float32 runtime activations/DEQUANTIZE, INT16×8 — integer tensors з INT64 biases; повні сигнатури й operator versions містяться у graph-audit.json.

## Відтворюваність та незмінність робочого стану

[Незалежна перевірка](runs/pilot-03/verification.json): `passed=True`. Класифікаційні метрики й MAE повторно розраховано з raw scores іншим ranking-кодом. Перевірено checkpoint selection, кількість optimizer steps та всі підграфи INT8. [Контроль цілісності](runs/pilot-03/integrity-result.json) охоплює **6670 файлів**: models, src, vendor, profiles, reports, Extended/drone research, попереднє quantization research, main/assets і наявні user settings; змін немає.

- [Frozen plan і записи](runs/pilot-03/plan.json)
- [Training history](runs/pilot-03/training-history.json), [training result](runs/pilot-03/training-result.json)
- [Evaluation: classification, numerical, CI](runs/pilot-03/evaluation.json)
- [Predictions CSV](runs/pilot-03/predictions.csv)
- [Graph audit](runs/pilot-03/graph-audit.json), [raw latency](runs/pilot-03/benchmark.json)
- Scores: `runs/pilot-03/{validation,test,forgetting_guard}-{clip,window}-scores.npz`.
- Запуск і перевірка: [README](README.md), [training script](run_experiment.py), [independent verifier](verify_experiment.py).

Усі 3 epoch checkpoints і ненавчений контроль збережено. Повтор потребує нового run-name; наявні експерименти не перезаписуються. Повний запуск відтворюється з seed; відновлення проміжного Adam optimizer state не реалізовано. Bitwise збіг між різними версіями TensorFlow або CPU не обіцяється.

### Mapping 20 побутових категорій

| ESC | Дозволені початкові YAMNet labels |
|---|---|
| dog | 69: Dog; 70: Bark; 71: Yip; 72: Howl; 73: Bow-wow; 74: Growling; 75: Whimper (dog) |
| cat | 76: Cat; 77: Purr; 78: Meow; 79: Hiss; 80: Caterwaul |
| brushing_teeth | 369: Toothbrush; 370: Electric toothbrush |
| toilet_flush | 368: Toilet flush |
| vacuum_cleaner | 371: Vacuum cleaner |
| pouring_water | 443: Pour; 444: Trickle, dribble |
| water_drops | 442: Drip |
| breathing | 36: Breathing |
| coughing | 42: Cough |
| sneezing | 44: Sneeze |
| laughing | 13: Laughter |
| crying_baby | 20: Baby cry, infant cry |
| footsteps | 48: Walk, footsteps |
| door_wood_knock | 353: Knock |
| door_wood_creaks | 355: Squeak |
| keyboard_typing | 378: Typing; 380: Computer keyboard |
| clock_alarm | 389: Alarm clock |
| clock_tick | 400: Clock; 401: Tick; 402: Tick-tock |
| glass_breaking | 437: Shatter |
| clapping | 58: Clapping |

ESC-50: [pinned dataset і атрибуція](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6), колекція CC BY-NC 3.0; ліцензії/атрибуція individual recordings збережені в локальних LICENSE. FSD50K: локальні official ground truth/metadata та per-clip Freesound license у plan. Аудіо не копіювалося за межі наявних наборів.


### Збережені діагностичні спроби

Перший запуск `pilot-01` виконав 180 optimizer steps, але post-training BN gate виявив зміну beta: TF-MOT QuantizeWrapperV2 продовжував повертати tracked BN weights попри `inner_layer.trainable=False`. Фінальний trained INT8 не експортувався, test/guard не оцінювалися. `pilot-02` із замороженням wrapper також відхилено новою preflight-перевіркою до optimizer steps. У коректному запуску BN tensors явно виключено з optimizer variables; усі BN values додатково звірено після навчання. Це технічне виправлення протоколу зроблено до отримання test/guard результатів.

Обидві невдалі спроби, їхні точні scripts, логи, checkpoints і failure records збережено. Вони не використовуються як успішні QAT-результати. Поточний training script містить SHA-256 у frozen plan; вихідний порядок класів, походження ваг та INT8 I/O описано в [artifact-manifest.json](runs/pilot-03/artifact-manifest.json).
