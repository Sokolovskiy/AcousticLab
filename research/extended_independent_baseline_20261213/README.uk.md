# Extended Independent Baseline — 2026-12-13

Результати: [REPORT.uk.md](REPORT.uk.md). Лише Development/Validation, усі п’ять наявних Extended-моделей, 522 виходи. За вказівкою користувача обсяг обмежено вже завершеними записами: 743 (548 Development, 195 Validation), із 820 запланованих. Це не випадкова вибірка. Точні записи — evaluated-records.json; scope-amendment.json фіксує зміну обсягу. Подальший корпусний інференс зупинено; run відтворює лише зафіксований піднабір.

Відтворення з кореня репозиторію у Python 3.11.9 із requirements-lock.txt:

```powershell
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/evaluate.py run
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/summarize.py
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/benchmark.py
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/document.py
.venv/Scripts/python.exe -X utf8 -m pytest tests research/annotation_quality_audit_20261213/test_audit.py research/human_annotation_review_20261213/test_analysis.py --junitxml=research/extended_independent_baseline_20261213/tests-regression.xml
.venv/Scripts/python.exe -X utf8 -m pytest research/extended_independent_baseline_20261213/test_evaluation.py --junitxml=research/extended_independent_baseline_20261213/tests-research.xml
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/normalize_text.py
.venv/Scripts/python.exe -X utf8 research/extended_independent_baseline_20261213/verify.py --seal
```

Спочатку збережіть sealed результати в окреме місце. Скрипти підсумків записують похідні файли лише цього дослідження; не запускайте prepare повторно над sealed baseline. Для нового експерименту використовуйте новий каталог. Для відтворення raw потрібні точні локальні моделі й дозволене аудіо за manifests; SHA-256 перевіряються до обробки. `run` пропускає наявні per-record raw із тотожним record_id; перед resume перевірте їх за excluded-artifacts.json. Не змішуйте raw різних запусків.

JSON null і порожні поля CSV означають N/A. Маска 0 означає Unknown або виключену пару. Локальний .gitattributes зберігає точні байти артефактів для SHA-256 після checkout.

Команда --seal призначена лише для окремого повторного прогону після збереження початкових результатів. Для read-only аудиту початкового baseline запускайте verify.py без --seal; latency і hashes raw із timings при повторному вимірюванні природно зміняться.

Фінальний offline інференс виконано шістьма незалежними процесами `run --worker 0 --workers 6` (також workers 1–5) із неперетинними record indices; послідовний запуск дає ті самі входи й результати. TFLite: 2 threads; BLAS: 1 thread (execution-profile.json). Початковий незавершений прогін із BLAS 12 збережено в diagnostics/initial-raw та повністю виключено з baseline; фінальний прогін виконано заново на всіх записах. Синтетичний integration test перевіряє числову еквівалентність frontend між BLAS 12/1 до 1e-6; сам алгоритм preprocessing незмінний. Паралельні timings лише діагностичні. Основний desktop benchmark виконується окремо, послідовно, після завершення всіх workers і тестів.

Raw `raw/*.npz` виключено з Git: window scores усіх 522 категорій, mel hashes, starts і timings; clip-scores містить агреговані scores і маски. Для кожного файла в excluded-artifacts.json зафіксовано шлях, SHA-256, розмір, призначення та умови відновлення. Backup — лише локальний, незалежний не підтверджено. Моделі та аудіо залишаються за попередніми шляхами й ліцензіями; права на них не змінюються. Нових даних не завантажено.

`protocol.json` і `input-locks.json` — зафіксовані до inference. Human overlay застосовано лише у review_scope; Unknown не є Negative. FMA окремо. Final Holdout не відкривається. Наявні manifests попередніх досліджень, що об’єднують усі splits, навмисно не читаються.
