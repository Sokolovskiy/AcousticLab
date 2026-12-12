# Діагностика регресії YAMNet Extended після V3

Дата: 12 грудня 2026 року. Локальний аудит `AcousticLab`, без навчання, конвертації моделей, зміни ваг, порогів, preprocessing чи постобробки. Наявні артефакти не перезаписувалися. Нові скрипти та результати містяться лише в `reports/regression-audit-20261212-01/`.

## Висновок і межі встановленої причини

**Регресію Drone у кандидатів V3 відтворено.** За однакових аудіоданих, preprocessing, runtime і незмінних порогів кандидат C=0.01 FP32 втрачає старі позитивні спрацьовування: на пілотному clip-test TP=2/6 → 0/6; на відповідних коротких вікнах TP=39/114 → 2/114. На публічному validation FP=4/177 → 21/177. У FP32 незмінні всі 58 перевірених константних тензорів поза новою колонкою Drone, а початкові 521 вихід збігаються точно. Отже, для цього контрольного порівняння погіршення Drone локалізовано в заміненій колонці Drone; пошкодження старих FP32-категорій не підтверджено.

**У V3 INT8 додатково змінено обчислення старих категорій.** Змінилися квантувальні параметри й константи поза Drone; на спільних 1087 входах C=0.01 має 98 238 відмінних старих score, max error=0,99609375. Це підтверджена втрата збереження старої функції після експорту, а не доказ погіршення accuracy кожного з 521 класів: для всіх цих входів повної розмітки немає. Окремий внесок CLE, observer, representative dataset і PTQ кількісно не розділено.

**Зв'язок із конкретним live-епізодом установлено лише частково.** Перший знімок процесів показував запуск `research/drone_only_v3/launch_candidate.py`; журнал містить READY саме для неприйнятого C=0.01 FP32. Це інший bundle, ніж попередній launcher Extended FP32. Під час пізнішого знімка процесів цього launcher вже не було; доступного вікна AcousticLab інструмент огляду UI не знайшов. Тому зчитати SHA256 моделі з пам'яті процесу, його актуальні налаштування, джерело і останній прогноз не вдалося. Завантаження INT8 саме в користувацькій GUI-сесії не підтверджене; усі вісім Extended-артефактів фактично завантажено та перевірено в окремому процесі аудиту.

## Ідентифікація моделей

Усі шляхи нижче відносні до `C:/Projects/AcousticLab`; повні абсолютні шляхи та перевірені tensor contracts збережено в [model_inventory.json](run-01/model_inventory.json) і [standard_models.json](run-01/standard_models.json). Усі вісім SHA256 Extended збігаються з їхніми manifest. Усі карти класів Extended мають SHA256 `0ab739025688d9f1dea8a78c7168dcfb6533a43a63e158be721eb30e14c3d287`, індекс 521=`custom:drone`.

| Версія / precision | Шлях | Фактичний SHA256 |
|---|---|---|
| baseline FP32 | `research/yamnet_extended/models/yamnet_extended_fp32.tflite` | `e6e7af8e1899229f2f8b582c7b9360e10874cf591c9411045fb7ffc61d2f0cff` |
| baseline INT8 | `research/yamnet_extended/models/yamnet_extended_int8.tflite` | `fc276339bff8cda2021728f97917d05029f875c17835d7d7ff9329d997195ae7` |
| C-0.01 FP32 | `research/drone_only_v3/runs/public-20261212/candidates/C-0.01/yamnet_extended_fp32.tflite` | `d2e66e5841a091b1cbd101d4248d813e6654beb0fdebda065118d874bb818d0d` |
| C-0.01 INT8 | `research/drone_only_v3/runs/public-20261212/candidates/C-0.01/yamnet_extended_int8.tflite` | `ca3d168394353810517cdd6488fc119fb224f544083e7b9366e6cf90cc22147b` |
| C-0.1 FP32 | `research/drone_only_v3/runs/public-20261212/candidates/C-0.1/yamnet_extended_fp32.tflite` | `c07e144362e641fd01940364fd0393da4c6d8a504beef2fd0e52756aa5574ed6` |
| C-0.1 INT8 | `research/drone_only_v3/runs/public-20261212/candidates/C-0.1/yamnet_extended_int8.tflite` | `4fd5e4c2da670de9c18fd83f77d8e0faac4b90865cd503144c8e4913525eb196` |
| C-1 FP32 | `research/drone_only_v3/runs/public-20261212/candidates/C-1/yamnet_extended_fp32.tflite` | `dc00966968222afe54f4a91a29fe615f4e844e888e9b0bffc584bf0d4f0fd8d4` |
| C-1 INT8 | `research/drone_only_v3/runs/public-20261212/candidates/C-1/yamnet_extended_int8.tflite` | `c646f1bca345b4469575b5a67bc66d15a933b709c47f6ba1e7bf05885b872714` |
| original_fp32 | `models/yamnet-reference.h5` | `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744` |
| improved_int8 | `models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite` | `96c61c5f144e449728843b89141e318e2749c6b96addf4621704abb9f38c38f4` |

Baseline — чинний bundle початкового пілота, використаний у V2 і як база V3. Окремого bundle з новими «вагами V2» у досліджених каталогах немає; перевірені історичні fingerprints цих baseline-моделей збігаються з поточними. V3 містить три окремі неприйняті кандидати; `selected_C=null`, автоматичного просування немає. Старі PTQ-кандидати для 521 класу, зокрема каталог `models/candidate-real-ptq-v3`, не є версіями Extended із цього експерименту; вони не включені до Drone-порівняння.

Extended FP32: вхід `[1,96,64] float32`, вихід `[1,522] float32`; INT8 має ті самі форми з `int8`. Вихідне квантування INT8 в усіх випадках scale=1/256, zero point=−128. Вхідне квантування змінилося:

| INT8 bundle | Input scale | Input zero point |
|---|---:|---:|
| baseline | 0.041868440807 | 37 |
| C-0.01 | 0.040187899023 | 43 |
| C-0.1 | 0.040187899023 | 43 |
| C-1 | 0.040187899023 | 43 |

Статичний аудит також виявив зміни старих FC-ваг/bias і констант backbone у INT8. У FP32 константи поза Drone лишилися побітово однаковими. Докази: [integer_graph_audits.json](run-01/integer_graph_audits.json), [fp32_constant_audit.json](run-01/fp32_constant_audit.json).

## Конфігурація, preprocessing і відображення

Збережені налаштування: `C:/Users/SumFa/AppData/Local/AcousticModelLab/settings.json`. Повторне `Settings.load()` дає ті самі значення. Це перевірка поточного файла і коду, не читання стану вже запущеної GUI.

| Параметр | Поточне значення / перевірка |
|---|---|
| Capture rate | 48 000 Hz |
| Зовнішнє вікно / hop | 0,975 с / 0,5 с, відповідає протоколу V3 та live-profile |
| Threads / queue | TFLite=2, Torch=2, queue_size=1 |
| Saved variant / стандартний вибір | improved; Extended catalog вказує на baseline, V3 launcher явно обходить цей вибір |
| Поріг Drone | FP32=0,781; INT8=0,768, однакові у baseline, кандидатах, config V3 і live policy |
| Інші класи Extended | 0,3; live-profile для стандартних моделей тут не застосовується |
| Improved INT8 у звичайному застосунку | 0,085; для Original FP32 103 підтримані класи мають 0,049, решта — поточне manual=0,085 |
| Generic Evaluation | `settings.threshold=0,3`; це окремий шлях, він не використовує Drone-поріг із live policy |
| V3 manual launcher | C=0.01 FP32; `show_below.setChecked(True)`; source combo=Windows Loopback |
| Попередній V2 live launcher | baseline Extended FP32; Windows Loopback; окремого ввімкнення show-below немає |

Отже, порівняння стандартного Improved INT8 із Extended не є порівнянням за однаковими порогами старих класів. Порівняння V2 Extended FP32 із V3 Extended FP32 має однакові пороги й preprocessing, але іншу колонку Drone та інший початковий режим показу підпорогових score. Наявність рядка Drone в таблиці за ввімкненого show-below не означає positive detection; статус визначається порогом. Це підтверджена відмінність launcher, але немає доказу, що саме її користувач сприйняв як регресію.

Preprocessing Extended у всіх версіях використовує той самий `src.models.yamnet.patches`: середнє каналів → `resample_poly` до 16 kHz → magnitude STFT (Hann periodic 400, hop160, FFT512) → 64 mel-канали 125–7500 Hz → log(offset=0,001) → патчі 96×64 з внутрішнім hop48 кадрів/0,48 с; sigmoid-score усереднюються за патчами. Внутрішній hop0,48 с і зовнішній live-hop0,5 с — різні рівні pipeline.

На всіх 222 validation-вікнах ознаки наново обчислені з локального PCM й точно збігаються зі збереженими mel (`max abs error=0`). Усі 135 checksum публічних аудіофайлів збігаються; список вікон також відтворюється точно. Хеші `src/dsp.py`, `src/models/yamnet.py`, `src/audio.py`, `src/engine.py` збігаються з pre-V3 snapshot. Original FP32 використовує офіційний TF frontend: у трьох перевірених фрагментах різниця mel до NumPy frontend ≤9,45e−5, тому побітової ідентичності між цими двома реалізаціями немає. Між baseline Extended і V3 frontend ідентичний.

Окремо відтворено граничну поведінку: 0,975 с при 44,1 kHz округлюється до 42 998 samples, resampling дає 15 601 samples, а `patches` створює два патчі й додає 0,4799375 с padding. При 48 kHz повне вікно дає один патч без padding. Офіційний frontend на перевіреному 44,1-kHz фрагменті поводиться так само. Це пояснює AssertionError старого `diagnose_retention.py` і є ризиком порівняння сирого 44,1-kHz файла з підготовленою 16-kHz копією; це не нова зміна V3 і не встановлена причина поточного loopback-епізоду. Доказ: [standard_frontend_check.json](run-01/standard_frontend_check.json).

Поточні 330 файлів із pre-V3 snapshot не змінилися. Відносно більш раннього V2 snapshot змінилися шість файлів: `src/live_thresholds.py`, `src/models/catalog.py`, `src/models/yamnet_extended.py`, `src/ui/widgets.py`, `tests/test_live_thresholds.py`, `tests/test_yamnet_extended.py`. Це не датування змін саме експериментом V3: відповідний pre-V3 snapshot уже містить поточні версії. Попередній вміст усіх шести файлів і історична копія settings.json відсутні; повну відповідність усієї попередньої GUI-конфігурації довести неможливо. Каталог не є Git checkout, тому commit/diff історія недоступна. Доказ: [configuration.json](run-01/configuration.json).

## Відтворюване порівняння

Новий інференс виконано з Python3.11.9, TensorFlow2.15.1, NumPy1.26.4, TFLite builtin CPU без default delegates, 2 threads. Для всіх восьми Extended використано ідентичні 1087 входів: 222 публічні validation-вікна (45 positive/177 negative, 8 записів), 665 вікон старих validation+test (35 записів) і 200 патчів перших 20 ESC-50 control-файлів зі збереженого `controls.json`. Додатково виконано повний clip-інференс на тих самих 35 старих записах. Стандартні Original FP32 і Improved INT8 отримали ті самі 1087 mel-входів для контролю старих класів. Склад, порядок, SHA256 аудіо й features — у [corpus.json](run-01/corpus.json); масиви — `fresh_features.npz`, `fresh_scores.npz`, `standard_model_scores.npz`.

У таблиці public — development validation V3 із 45 positive/177 negative. Старий clip-test — 17 записів, 6 positive/11 negative; старі test-вікна — 323 вікна, 114 positive/209 negative. Це різні одиниці оцінювання, їх не об'єднано в один показник. Старі позначки є слабкими мітками джерела, без незалежної часової перевірки.

| Модель | Public TP/FN | Public FP/TN | Public recall | Public FPR | Public AP | Старий clip-test TP | Старі test-вікна TP | Max Δ старих 521 score до baseline тієї ж precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_fp32 | 0/45 | 4/173 | 0.00% | 2.26% | 0.120488 | 2/6 | 39/114 | — |
| baseline_int8 | 0/45 | 4/173 | 0.00% | 2.26% | 0.131806 | 2/6 | 36/114 | — |
| C-0.01_fp32 | 12/33 | 21/156 | 26.67% | 11.86% | 0.435781 | 0/6 | 2/114 | 0.00000000 |
| C-0.01_int8 | 17/28 | 22/155 | 37.78% | 12.43% | 0.466839 | 0/6 | 4/114 | 0.99609375 |
| C-0.1_fp32 | 15/30 | 23/154 | 33.33% | 12.99% | 0.420739 | 0/6 | 3/114 | 0.00000000 |
| C-0.1_int8 | 14/31 | 23/154 | 31.11% | 12.99% | 0.397694 | 0/6 | 2/114 | 0.99609375 |
| C-1_fp32 | 17/28 | 24/153 | 37.78% | 13.56% | 0.459861 | 0/6 | 4/114 | 0.00000000 |
| C-1_int8 | 15/30 | 27/150 | 33.33% | 15.25% | 0.398228 | 0/6 | 4/114 | 0.99609375 |

На старому clip-test усі моделі мають FP=0/11, але це малий і залежний тест. На старих test-вікнах baseline INT8 має FP=3/209; baseline FP32 і всі V3 — 0/209. Падіння recall V3 не можна описувати як загальне поліпшення лише через зменшення false positives. У public validation C=0.01 зменшує частку негативів зі score≥0,5 (FP32 51,98% → 18,64%), водночас збільшує частку перевищень незмінного робочого 0,781 (2,26% → 11,86%). Поріг 0,5 не є робочим критерієм.

| Кандидат | Відмінних старих score / 1087×521 | Max Δ | Top-1 agreement серед старих класів | Змін рішень при незмінному 0,3 |
|---|---:|---:|---:|---:|
| C-0.01_fp32 | 0 | 0.00000000 | 100.00% | 0 |
| C-0.01_int8 | 98238 | 0.99609375 | 55.93% | 1229 |
| C-0.1_fp32 | 0 | 0.00000000 | 100.00% | 0 |
| C-0.1_int8 | 98238 | 0.99609375 | 55.93% | 1229 |
| C-1_fp32 | 0 | 0.00000000 | 100.00% | 0 |
| C-1_int8 | 98206 | 0.99609375 | 55.84% | 1228 |

FP32 V3 не погіршує raw-score початкових категорій на цьому корпусі. INT8 має суттєвий дрейф старої функції. Наведений top-1 обчислено лише серед перших 521 класу; він не є accuracy. Раніше зафіксовані 398 118/398 097 INT8-розбіжностей отримані на більшому корпусі train+validation+всіх controls; ці числа не слід порівнювати як однакові знаменники з новими 98 238/98 206.

Додатковий контроль показує, що baseline Extended INT8 уже відрізнявся від стандартного Improved INT8 до V3: на спільних 1087 mel-входах max Δ=0,97265625, top-1 agreement=61,55%. Original FP32 проти старих виходів baseline Extended FP32: max Δ=3,16e−6, top-1 agreement=100%. Цю давню різницю INT8 не можна приписувати лише V3.

## Достовірність попередніх метрик та незалежність даних

1. **Метрики V3 validation відтворилися точно.** Для всіх восьми моделей свіжі 222×522 score побітово збігаються з попередніми масивами; max error=0. TP/FP/FN/TN та AP повторно обчислені. Train-метрики перераховані зі збережених score; train-інференс повторно не виконувався. Доказ: [metrics.json](run-01/metrics.json).
2. **Старі Drone clip-метрики арифметично правильні.** Повний повторний інференс baseline на 35 validation/test записах точно збігається з `drone_scores.npz`; test precision=1, recall=1/3, F1=0,5; AP FP32=0,944444, INT8=0,895833. «Validation=1» не означало високого recall на test або live. Доказ: [legacy_metric_check.json](run-01/legacy_metric_check.json).
3. **Раніше наведені метрики старих класів теж сходяться арифметично.** На збережених 6768 вікнах і 103 класах повторно отримано micro-F1: Original FP32=0,440451; Improved INT8=0,408434; Extended FP32=0,440451; Extended INT8=0,404758. Повний інференс цих 6768 вікон у цьому аудиті не повторювався. Це обмежений піднабір AudioSet-Strong, не всі 521 класи й не незалежний тест Drone; відсутність Drone-анотації не підтверджує no-drone. Доказ: [prior_old_class_metric_arithmetic.json](run-01/prior_old_class_metric_arithmetic.json).
4. **Старий тест не підтверджений як незалежний за джерелами.** Повторно обчислені кореляції збережених PCM на раніше зафіксованих лагах: BACKGROUND_027(train)/BACKGROUND_005(test), r=0,991218, overlap6,552с; HELICOPTER_007(train)/HELICOPTER_001(test), r=0,979763, overlap3,313с. Також є train/validation-пари BACKGROUND_016/008 (r=0,996024) і HELICOPTER_009/003 (r=0,997006). Це сильні ознаки споріднених фрагментів і порушення припущення незалежних записів; вони не доводять походження всіх файлів або величину зміщення метрик. Доказ: [legacy_overlap_recheck.json](run-01/legacy_overlap_recheck.json).
5. **У V3 незалежного final test немає.** 135 записів згруповані в чотири source-групи: train127/2001 вікно, validation8/222 вікна, test0. Validation містить п'ять коротких DDL-positive і три source-only negative; вікна перекриваються. Не можна вважати 222 вікна 222 незалежними подіями, оцінювати з них alarms/hour або заявляти 70/15/15. Мітки засновані на публічній анотації/протоколі, власне експертне прослуховування не проводилось. Розмітка окремих складних негативів speech, podcast, diesel, engine, helicopter, vacuum_cleaner, chainsaw, whistle, household не підтверджена. Загальна family `speech_and_ambient` цього не замінює.

Публічні джерела в цьому аудиті не завантажувалися й не перевірялися онлайн: перевірено локальну provenance-документацію, мітки та checksum. Висока training-якість за низької validation-якості узгоджується з вузьким покриттям і зміною домену, але сама по собі не встановлює точну статистичну причину.

## Підтверджено, припускається, бракує доказів

| Статус | Твердження |
|---|---|
| Підтверджено | Інший FP32 bundle у V3 manual launcher; журнал READY вказує C=0.01 UNACCEPTED. Стандартний каталог лишився на baseline Extended / default Improved. |
| Підтверджено | Заміна Drone-колонки у FP32 погіршує старий Drone retention і збільшує FP на public validation за однакових входів та порога. Старі 521 score V3 FP32 збережені. |
| Підтверджено | Експорт V3 INT8 змінив quantization/константи старих класів і їхні виходи; вимога збереження не виконана. |
| Підтверджено | Clip-протокол, live-вікна, generic Evaluation та стандартні 521-class моделі використовують різні одиниці/політики; пряме зіставлення їхніх чисел некоректне. |
| Підтверджено | V3 launcher початково показує підпорогові score. Є слабкість незалежності старих split і відсутній final test V3. |
| Гіпотеза | Domain shift / недостатнє покриття старих Drone-сцен навчальними DDL-позитивами та DADS-негативами є причиною втрати retention. Для розділення внесків потрібні незалежні дані й додатковий аналіз; тут навчання не виконувалося. |
| Гіпотеза | Саме show-below, вибір джерела, рівень loopback або конкретні параметри GUI пояснюють суб'єктивне live-погіршення. Синхронного запису проблемного епізоду немає. |
| Не встановлено | Єдина причина всіх спостережених live-помилок; активний INT8 у GUI; зміни налаштувань у пам'яті; точний окремий внесок CLE і PTQ; узагальнення на нові сесії. |

Для закриття невирішених питань бракує: PCM і часових меж конкретного невдалого live-епізоду; журналу session/model-path/SHA256/source/window/threshold/score на цей момент; історичної копії робочого settings.json та UI-стану; незалежних за первинними сесіями positive і негативних записів з перевіреною часовою Drone-розміткою та підтипами складних негативів. Дані мають бути відкладені до подальшого відбору; старий уже переглянутий test і controls такими даними не є. Зміни моделі для отримання цього діагнозу не потрібні й не виконувались.

## Відтворення та цілісність

З кореня проєкту, для нового імені вихідного каталогу:

```powershell
.\.venv\Scripts\python.exe -B reports/regression-audit-20261212-01/audit.py --output reports/regression-audit-20261212-01/run-02
.\.venv\Scripts\python.exe -B reports/regression-audit-20261212-01/supplement.py --output reports/regression-audit-20261212-01/run-02
```

`audit.py` відмовляється використовувати наявний output-каталог; supplement створює JSON через exclusive mode. Жоден скрипт не запускає training/conversion або завантаження мережевих даних. Скрипти використовують наявні адаптери без їх редагування. Числові відмінності на іншій версії runtime/CPU можливі; фактичне середовище зафіксовано в [environment.json](run-01/environment.json).

До і після основного аудиту перевірено 452 наявні файли; після додаткових read-only перевірок SHA256 цих самих файлів повторно звірені: **змінених 0**. Історичний pre-V3 контроль: **330/330 без змін**. Дані й пороги не редагувалися. Нові вихідні масиви відокремлені від усіх попередніх результатів. Новий pytest не запускався: виробничий код не змінено, доказами є прямий повторний інференс, перерахунок метрик і статичний аудит. Попередні pytest-результати V3 не приймались за доказ якості класифікатора.

Додаткові файли: [початкові fingerprints](run-01/integrity_before.json), [кінцева перевірка](run-01/final_integrity.json), [пізніший знімок процесів](run-01/processes.json), [скрипт аудиту](audit.py), [додаткові перевірки](supplement.py). Початковий знімок процесів і результат спроби огляду UI наведено в [runtime_observation.json](run-01/runtime_observation.json); це спостереження інструментів цієї діагностики, а не telemetry застосунку.
