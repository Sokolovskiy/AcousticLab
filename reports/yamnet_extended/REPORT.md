# REPORT — розширення YAMNet класом Drone

Дата: 11 грудня 2026 року. Реалізовано й виконано пілотний офлайн-експеримент із **однією моделлю, одним backbone і 522 sigmoid-виходами**. Обидва TFLite-експорти створено. **Extended FP32 зберігає початкові категорії; Extended INT8 має регресії й не замінює чинний Improved INT8. Якість Drone недостатня для твердження про готовий детектор.** Незалежність Drone-тесту за первинними сесіями не підтверджена.

## Фактично реалізовано

- Аудит наявної архітектури, даних, квантування й попередніх звітів: [AUDIT.md](AUDIT.md).
- Відтворювана підготовка реальних WAV із перевіркою цілісності, діапазону PCM, SHA256, декодованих дублікатів, split та статистик.
- Заморожений transfer learning із YAMNet FP32, навчена лише нова колонка Drone; карта з індексом 521 і власним ID `custom:drone`.
- FP32 та integer-only INT8 TFLite; метадані, хеші, форми, scale/zero point, оператори й вимірювання на ПК.
- Повний повторний інференс на наявному тесті старих класів; усі per-class метрики та регресії збережено.
- Вибір моделей у наявному Model Manager, одна динамічна панель, офлайн-порівняння, підтримка часткової розмітки `known_mids`.
- Повторне навчання в окремій директорії та повний автоматичний набір тестів.

## Архітектура та незмінність ваг

Audio → наявний mono16k Log-Mel → один MobileNetV1 backbone → embedding1024 → Dense522 → independent sigmoid. Перші 521 колонка та bias копіюються точно; нова колонка додає **1025 параметрів**. Загалом Keras count_params: **3,752,394**, включно зі станами BatchNorm; це не вимірювання Flash або tensor arena. Новий Dense обчислює всі класи одним вихідним тензором. Після навчання окремий sklearn-класифікатор для інференсу не завантажується.

Backbone FP32 та старий classifier не тренувалися. Максимальна різниця Keras old/extended на нових реальних патчах: 1.86264515e-09. Для INT8 алгебраїчно згорнуто BN й вирівняно канали; масиви ваг цього графа змінюються, але помилка FP32-функції до PTQ на 12 train-перевірках становить не більше 1.4603138e-06. Точна FP32-рівність не переноситься на INT8.

Метод спирається на [TensorFlow transfer learning із YAMNet](https://www.tensorflow.org/tutorials/audio/transfer_learning_audio) та [офіційну документацію](https://www.tensorflow.org/hub/tutorials/yamnet). На відміну від звичайного перенавчання нового набору класів тут збережено старий sigmoid-classifier й додано одну колонку.

## Джерела й дані

Використано [Svanström Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset), immutable commit `442d0c6750708cc221636f7a1fd31cbd8cb0aeb8`, [CC0-1.0](https://github.com/DroneDetectionThesis/Drone-detection-dataset/blob/442d0c6750708cc221636f7a1fd31cbd8cb0aeb8/LICENSE). Завантажено 90 реальних WAV; **BACKGROUND_019 — точний дублікат BACKGROUND_010**, вилучений до навчання. Залишилося **89 записів / 890.003 с**: 30 Drone, 30 Helicopter, 29 Background. Оригінали 44.1 kHz; фактичні channels і duration кожного файла зафіксовані в manifest. Оброблені копії — mono16k FLOAT WAV; вони зберігаються окремо.

| Split | Drone | Helicopter | Background | Разом |
|---|---:|---:|---:|---:|
| train | 18 | 18 | 18 | 54 |
| validation | 6 | 6 | 6 | 18 |
| test | 6 | 6 | 5 | 17 |

Реєстр: [datasets_manifest.csv](../../research/yamnet_extended/datasets/datasets_manifest.csv). Усі 12 запитаних полів заповнено, checksum — SHA256 оригіналу; URL містить зафіксований commit і шлях WAV. [Причини виключення](../../research/yamnet_extended/datasets/exclusions.json), [статистика](../../research/yamnet_extended/datasets/preparation.json), [огляд інших джерел та ліцензій](../../research/yamnet_extended/datasets/SOURCES.md). Великі сирі набори в Git не додаються.

Розділення детерміноване за вихідним файлом; патчі одного файла не перетинають split. Точні й декодовані дублікати вилучені. ID довших первинних сесій невідомі, тому неможливо довести session-disjointness; це суттєве відкрите обмеження, а не підтверджена незалежна оцінка. Неточні дублікати/суміжні відрізки також потребують окремого аудиту. Відсутні 521 мітки не використовуються як негативи. Новий класифікатор спирається лише на заявлені source-категорії Drone/Background/Helicopter; можливі помилки й неповнота такої розмітки не виключені.

## Навчання та результати Drone

Seed 20261211; 1080 train-патчів. L2 logistic regression, balanced class weights, lbfgs, max_iter2000, tol1e-8. C обрано серед 0.01/0.1/1 на validation; при рівності — найменше C. Обрано C=0.01. Поріг обирається за validation clip-F1 із сітки 0.001–0.999; при рівності — найбільший. Оцінка файла — mean patch sigmoid. Патчі мають слабку розмітку всього кліпа.

| Модель | Drone-поріг | Val F1 | Test Precision | Test Recall | Test F1 | Test AP |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 0.781 | 100.0000% | 100.0000% | 33.3333% | 50.0000% | 94.4444% |
| INT8 | 0.768 | 100.0000% | 100.0000% | 33.3333% | 50.0000% | 89.5833% |

У тесті лише шість Drone-позитивів: **2 TP, 4 FN, 0 FP** для обох моделей. Висока precision на такій малій вибірці не підтверджує низьку частоту хибних спрацьовувань у реальному використанні. Великий розрив validation/test показує слабку узагальнюваність/нестабільний вибір порога на малій вибірці. Test не використовувався для підбору C або порогів; після результату пороги не змінювалися. 0.085 на Drone не переносився. Деталі кожного файла: [drone_results.json](drone_results.json), масиви — `drone_scores.npz`.

## Збереження початкових категорій

Перевірено **361 відео / 6768 вікон**, 0.975 с / hop0.5 / 48 kHz. Повторно прочитано ті самі аудіофайли з перевіркою їхніх SHA256 і часових інтервалів. Кількісні метрики нижче стосуються **103 розмічених категорій**, числова близькість — усіх 521 старих виходів. Drone тут не оцінювався й не вважався відсутнім.

| Модель | Старий поріг | Precision micro | Recall micro | F1 micro | F1 macro |
|---|---:|---:|---:|---:|---:|
| Original FP32, повторний інференс | 0.049 | 45.7134% | 42.4943% | 44.0451% | 23.5946% |
| Improved INT8, заморожені оцінки | 0.085 | 44.0454% | 38.0754% | 40.8434% | 20.4487% |
| Extended FP32 | 0.049 | 45.7134% | 42.4943% | 44.0451% | 23.5946% |
| Extended INT8 | 0.085 | 41.4326% | 39.5623% | 40.4758% | 20.1770% |

Попередньо опубліковані значення: FP32 44.04%, Improved INT8 40.84%. Повторний FP32 forward використовує спільний numpy frontend і поточний CPU runtime; максимальна відмінність від попереднього кешу 9.52482224e-05. Тут наведені фактичні перераховані числа, а обидва FP32 порівнюються на однакових mel-патчах. Improved INT8 використовує незмінні scores попереднього повного тесту.

Extended FP32: micro/macro/per-class Precision/Recall/F1 збігаються з повторним Original FP32; Top1 збіг **100.0000%**; MAE **3.65678932e-09**, max error **3.84449959e-06**. Це числова еквівалентність у перевіреному допуску, не побітова рівність TFLite й TensorFlow.

Extended INT8: micro-F1 нижчий за Improved на **0.3676 в.п.**, за FP32 на **3.5693 в.п.**; MAE до Original FP32 **0.0031834587**, max error **0.99609375**, Top1 збіг **67.7748%**. Малий середній MAE не приховує дуже великих окремих помилок.

Пороги початкових категорій 0.049/0.085 успадковані з попереднього frozen протоколу для перевірки при незмінному порозі; вони не оптимізовані на цьому тесті й не оголошені оптимальними для нового INT8. Усі результати й пороги нової моделі зафіксовані до читання цього тесту в [frozen.json](frozen.json).

## Регресії за категоріями

| Порівняння | Precision погіршився | Recall погіршився | F1 погіршився |
|---|---:|---:|---:|
| fp32_vs_original_fp32 | 0 | 0 | 0 |
| int8_vs_original_fp32 | 55 | 54 | 67 |
| int8_vs_improved_int8 | 47 | 25 | 38 |

Найбільші F1-погіршення нового INT8 відносно Improved INT8:

| Індекс | Категорія | Improved F1 | Extended F1 | Δ, в.п. |
|---|---|---:|---:|---:|
| 35 | Whistling | 50.0000% | 0.0000% | -50.000 |
| 285 | Rain on surface | 44.4444% | 35.1351% | -9.309 |
| 42 | Cough | 18.5185% | 10.3448% | -8.174 |
| 117 | Canidae, dogs, wolves | 21.0526% | 14.5455% | -6.507 |
| 437 | Shatter | 10.5263% | 4.4444% | -6.082 |
| 56 | Hands | 26.3889% | 22.2222% | -4.167 |
| 383 | Telephone | 23.5294% | 19.5122% | -4.017 |
| 64 | Crowd | 24.2915% | 20.4255% | -3.866 |
| 518 | Television | 7.5472% | 3.9216% | -3.626 |
| 283 | Rain | 44.7205% | 41.1429% | -3.578 |

Повний список усіх погіршень Precision/Recall/F1, включно з випадками покращення іншої метрики: [regressions_all_comparisons.json](regressions_all_comparisons.json). Метрики кожної з 103 категорій і всіх чотирьох порівнюваних моделей: [original_per_class.csv](original_per_class.csv). [Підсумки](original_results.json), усі 521-вектори — `original_scores.npz`. Погіршення не усувалися підбором за test.

## Експорт, квантування й ПК

| Експорт | Розмір, байтів | MB | Float-тензори | Mean / P95, мс на patch |
|---|---:|---:|---:|---:|
| FP32 | 14,938,916 | 14.938916 | 103 | 8.951 / 23.852 |
| INT8 | 4,045,200 | 4.045200 | 0 | 10.574 / 15.800 |

PC timing: 2 TFLite threads, builtin CPU kernels без default delegates, три прогріви +30 вимірювань, один реальний patch, без frontend/GUI. Це не повний end-to-end benchmark і не прогноз ESP32. Original Improved INT8: 4 044 176 байтів, новий INT8 більший на 1024 байти. Вхід `[1,96,64]`, вихід `[1,522]`; dtype FP32 або INT8 відповідно. Оператори обох експортів: CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, LOGISTIC, MEAN, RESHAPE. Імена операторів не доводять підтримку конкретною збіркою TFLM.

INT8: calibration1080 реальних train-патчів, observer200 train-патчів; validation/test для PTQ не використовувалися. Logit scale1/16 і range[-8,7.9375] повторно використовують наявний bounded-logit рецепт. Вхід scale=0.04186844081, zero=37; вихід scale1/256, zero−128. Bias/службові тензори INT32; neural activations/weights INT8; float frontend знаходиться поза графом.

На 89 нових записах FP32/INT8 all-output MAE=0.00325996871, max=0.442565292. Окремий перший технічний INT8-експорт зупинився на старій перевірці розмірності521; функцію параметризовано й конвертацію успішно повторено. Це не зміна параметрів за результатами test; лог першої спроби збережений у `attempt-1.log`.

Артефакти: [FP32 TFLite](../../research/yamnet_extended/models/yamnet_extended_fp32.tflite), [INT8 TFLite](../../research/yamnet_extended/models/yamnet_extended_int8.tflite), [карта522](../../research/yamnet_extended/models/yamnet_extended_class_map.csv), [model_metadata.json](../../research/yamnet_extended/models/model_metadata.json). Метадані містять повні SHA256, quantization, dtype, shapes, versions і вимірювання. ESP32-S3 N16R8 фізично не тестувався: немає вимірювань RAM, tensor arena, latency, живлення чи підтвердження TFLM/ESP-NN.

## Інтеграція та автоматичні перевірки

Чинний Improved INT8 збережено default; контрольні H5/TFLite/PT hashes до й після збігаються: [control_integrity.json](control_integrity.json). Model Manager пропонує Original FP32, Improved INT8, EfficientAT MN04 FP32 і два Extended; панелі/Classes/Input Mels/Benchmark/Evaluation повторно використовуються. Захоплення для Extended заблоковане. `Compare offline models…` працює через існуючу Evaluation на однакових файлах; кількість класів береться з карти.

Реально виконано порівняння **всіх п'яти моделей** на чотирьох однакових фрагментах старого тесту з явно відомими 103 мітками. [Результати](offline_comparison/results.json), [походження PCM](offline_comparison/provenance.json). Це integration smoke, не окрема оцінка загальної якості EfficientAT. `known_mids` маскує неперевірені класи; Drone не перетворюється на негатив через відсутність мітки. Legacy annotations без `known_mids` оголошують розмітку повною; це явно зазначено в UI і документації.

Повторне навчання: **kernel/bias побітово однакові = True**, вибрані C/поріг та training configuration також збігаються: [reproduction/results.json](reproduction/results.json). Це перевірка відтворення навчання; дві окремі TFLite-конвертації на побітову рівність не порівнювалися.

Повний pytest: **86 тестів, failures=0, errors=0, skipped=0**, 19.64 с. [Протокол](pytest.txt), [JUnit](pytest.xml). Усі попередні тести включені. Перевірені actual bundle loading, tensor count/dtype, старі IDs, checksum tampering, preprocessing, детермінований split, train/test disjointness, повторне навчання, числова еквівалентність старих FP32 виходів, offline partial-label semantics та Qt selection. Попередження залежностей збережені в протоколі; pip check: No broken requirements found.

## Відтворення й обмеження

Python 3.11.9, TensorFlow 2.15.1, Windows x64 CPU; повний [freeze залежностей](dependencies.txt). Конфігурація: [experiment.json](../../research/yamnet_extended/configs/experiment.json), хеші фінальних файлів для відтворення: [reproduction_sources.json](reproduction_sources.json). Вихідна папка не є Git checkout; експеримент ізольовано директорією. Вимоги: наявні контрольні ваги й локальний frozen AudioSet Strong test.

```powershell
.\.venv\Scripts\python.exe research/yamnet_extended/scripts/run_experiment.py
.\.venv\Scripts\python.exe research/yamnet_extended/scripts/verify_reproduction.py
.\.venv\Scripts\python.exe research/yamnet_extended/scripts/compare_offline.py
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/yamnet_extended/pytest.xml
.\.venv\Scripts\python.exe research/yamnet_extended/scripts/summarize.py
```

Не завершені незалежна session-disjoint оцінка Drone, аудит близьких дублікатів, широка акустична різноманітність і фізичні вимірювання ESP32. Часткова розмітка старого тесту обмежує висновки 103 класами. Новий INT8-калібрувальний набір вузький, що може спричиняти регресії старих класів. Модель не замінена й до застосування поза офлайн-лабораторією не рекомендована.

Наступні дослідження: отримати дані з первинними session IDs та однозначними ліцензіями, розділити за сесіями/апаратами/умовами; розширити явні негативи й перевірити співіснування подій; повторно навчити та обирати пороги лише за новою валідацією, зберігши новий незалежний test; для INT8 забезпечити різноманітну train-калібровку й порівняти регресії за класами; лише після прийнятної якості виміряти повний inference pipeline на ESP32-S3 N16R8.
