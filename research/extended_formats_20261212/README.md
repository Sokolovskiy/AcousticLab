# Альтернативні формати YAMNet Extended

Окремий експеримент із незмінною картою 522 класів, справжнім Drone на індексі 521
та наявним frontend `src.models.yamnet.patches`. Застосунок, реєстр моделей,
налаштування, пороги, попередні досліди й ваги не змінюються.

Підсумок: [REPORT.uk.md](REPORT.uk.md). Завершений запуск: `runs/extended-04`.
`extended-01` зупинено до QAT через виявлене обмеження старої числової метрики
на 521 вихід; його частковий FP16-файл не є фінальним артефактом.
`extended-02` завершився помилкою в успадкованому graph audit на scalar shape.
Локальний аудит виправлено; попередній скрипт і traceback збережені.
`extended-03` завершив усі 180 кроків QAT та експортував моделі, але натрапив
на SymbolicTensor під час запису метаданих Drone. Ваги відновлено з вибраного
checkpoint у новому `extended-04`; повторно звірено всі trainable arrays і BN.
`recovery-lineage.json` прив'язує копії до вихідних хешів. Test/guard раніше не
обчислювались. `recover_evaluation.py` не продовжує Adam і не змінює джерело.

Відтворення з кореня проєкту, кожен раз із новою назвою:

```powershell
.venv/Scripts/python.exe research/extended_formats_20261212/run_experiment.py --run-name extended-05
.venv/Scripts/python.exe research/extended_formats_20261212/audit_tflm.py --run-name extended-05
.venv/Scripts/python.exe research/extended_formats_20261212/verify_experiment.py --run-name extended-05
.venv/Scripts/python.exe research/extended_formats_20261212/write_report.py --run-name extended-05 --output REPORT-extended-05.uk.md
```

Використовується наявне Python 3.11 / TensorFlow 2.15.1 середовище та ізольовані
TF-MOT 0.7.5 залежності попереднього досліду. `dependencies.txt` містить базове
середовище; точні TF-MOT та TF версії також збережені в plan.json. Попередні
скрипти та залежності входять у захищений SHA256-знімок.

Потрібні локальні ваги `models/yamnet-reference.h5`, Extended FP32/PTQ INT8,
`drone_column.npz`, дані й план `research/qat_household_20261212/runs/pilot-03`,
оригінальний Extended manifest та WAV. Нове завантаження даних не потрібне.
ESC-50 має CC BY-NC 3.0 та атрибуції окремих записів; FSD50K має покліпові
ліцензії, записані у plan.json. Аудіо не копіюється та не публікується.

Запуск відхиляє наявний каталог, verifier і генератор звіту — наявні результати.
Усі три епохи зберігаються. Checkpoints містять ваги, а не повний стан Adam;
відтворюється повний запуск із seed, не resume оптимізатора. Увімкнені
детерміновані CPU-операції; побітова однаковість між платформами не заявляється.

Перед benchmark слід завершити інші обчислювальні експерименти. Host benchmark
не включає frontend/allocate та не прогнозує швидкість ESP32. Статична пам'ять
не є tensor arena. Апаратна перевірка ESP32-S3 N16R8 не проводилася.

Ненавчений QAT-контроль збережений лише для порівняння. Фінальна QAT-модель
має реальні optimizer steps і перевірені зміни ваг, але залишається пілотним
експериментом із обмеженою оцінкою якості. Автоматичне підключення відсутнє.
