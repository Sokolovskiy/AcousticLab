# Stage 6 — відтворення

Результати та межі висновків — [REPORT.uk.md](REPORT.uk.md).

Використати незмінне локальне середовище
`research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe`.
Для нового запуску скопіювати тільки `evaluate.py`, `test_evaluation.py`,
`freeze.py` та цей README в окремий research-каталог такого самого рівня.
Не запускати поверх завершеного Stage 6: `summary.json` захищений від перезапису.
Після перерваного незавершеного запуску існуючі arrays лише перевіряються
на повну тотожність повторно обчисленим; не перезаписуються.

1. `python evaluate.py` — перевірка Stage 4/5 manifests, 432 inference,
   порівняння 144 patches, старих симуляцій і архівних фізичних виходів.
2. Тим самим Python: `-m unittest discover -s NEW_DIRECTORY -p test_evaluation.py -v`;
   зберегти в `stage6-tests.txt`.
3. `.venv/Scripts/python.exe -m pytest -q` → `repository-tests.txt`;
   тим самим Python `-m unittest discover -s research/esp32s3_stage4_20261215 -p test_benchmark.py -v`
   → `stage4-tests.txt`, а для Stage 5 — `-s research/esp32s3_stage5_20261215 -p test_audit.py -v`
   → `stage5-tests.txt`. Перевірити exit codes усіх команд.
4. Зберегти `python -m pip freeze` в `esp-ppq-pip-lock.txt`; виконати `python freeze.py`.
   Фіналізатор очікує початковий HEAD Stage 5; для відтворення після коміту
   запускати з checkout цього HEAD або адаптувати лише перевірку HEAD в новій копії,
   явно зафіксувавши це в provenance.
5. Перевірити manifests, `git diff --check`, staged diff і створити окремий commit.

Плата не потрібна: фізичні вимірювання повторно читаються із захищених hashes
Stage 4 (3 boots) і Stage 5 (1 boot). Нових апаратних вимірювань тут немає.
Моделі, аудіо, калібрування та Final Holdout не створюються й не змінюються.
Stage 4/5 attribution та ліцензії залишаються чинними; нових сторонніх
моделей, даних або бібліотек не додано.
